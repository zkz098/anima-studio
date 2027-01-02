use anima_tensor::nn::RmsNorm;
use anima_tensor::{DType, Device, Tensor, VarPrefix};
use anyhow::{Result, bail};

use super::dit::ZImageConfig;
use super::dit_blocks::NORM_EPS;
use super::native_block::NativeZImageBlock;
use crate::common::native::{NativeLinearLayer, native_embed_nd_rope, native_timestep_embedding};

const FINAL_LN_EPS: f32 = 1e-6;
const AXES_DIMS: [usize; 3] = [32, 48, 48];
const ROPE_THETA: f64 = 256.0;
const TIME_SCALE: f32 = 1000.0;

/// Precomputed caption embedding, RoPE tables, and `context_refiner` hidden states.
#[derive(Clone)]
pub struct NativeZImagePreparedCap {
    pub cap: Tensor,
    pub cap_cos: Tensor,
    pub cap_sin: Tensor,
    pub cap_len: usize,
}

fn native_pad_to_multiple(
    feats: &Tensor,
    pad_token: &Tensor,
    mult: usize,
) -> Result<(Tensor, usize)> {
    let (b, seq, _d) = feats.dims3()?;
    let rem = seq % mult;
    if rem == 0 {
        return Ok((feats.clone(), 0));
    }
    let extra = mult - rem;
    let tok = pad_token
        .to_device(&feats.device())?
        .to_dtype(feats.dtype())?
        .unsqueeze(0)?;
    let seq_refs: Vec<&Tensor> = std::iter::repeat_n(&tok, extra).collect();
    let row = Tensor::cat(&seq_refs, 1)?;
    let pad = if b == 1 {
        row
    } else {
        let batch_refs: Vec<&Tensor> = std::iter::repeat_n(&row, b).collect();
        Tensor::cat(&batch_refs, 0)?
    };
    Ok((Tensor::cat(&[feats, &pad], 1)?, extra))
}

fn build_cap_pos_ids_flat(padded_len: usize) -> Vec<f32> {
    let mut ids = Vec::with_capacity(padded_len * 3);
    for i in 0..padded_len {
        ids.push((i + 1) as f32);
        ids.push(0.0);
        ids.push(0.0);
    }
    ids
}

fn build_img_pos_ids_flat(start_t: usize, hp: usize, wp: usize, pad_extra: usize) -> Vec<f32> {
    let total = hp * wp + pad_extra;
    let mut ids = Vec::with_capacity(total * 3);
    let st = start_t as f32;
    for r in 0..hp {
        for c in 0..wp {
            ids.push(st);
            ids.push(r as f32);
            ids.push(c as f32);
        }
    }
    ids.resize(total * 3, 0.0);
    ids
}

fn load_blocks(
    vb: &VarPrefix,
    sub: &str,
    count: usize,
    cfg: &ZImageConfig,
    with_modulation: bool,
) -> Result<Vec<NativeZImageBlock>> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(NativeZImageBlock::load(
            &vb.pp(format!("{sub}.{i}")),
            cfg,
            with_modulation,
        )?);
    }
    Ok(out)
}

/// Full zero-Candle Z-Image / Z-Image-Turbo DiT running 100% on `anima-tensor` + `anima_cuda_ops::native`.
pub struct NativeZImageDiT {
    pub config: ZImageConfig,
    x_embedder: NativeLinearLayer,
    cap_norm: RmsNorm,
    cap_linear: NativeLinearLayer,
    t_mlp0: NativeLinearLayer,
    t_mlp2: NativeLinearLayer,
    noise_refiner: Vec<NativeZImageBlock>,
    context_refiner: Vec<NativeZImageBlock>,
    layers: Vec<NativeZImageBlock>,
    final_ada_ln: NativeLinearLayer,
    final_linear: NativeLinearLayer,
    x_pad_token: Option<Tensor>,
    cap_pad_token: Option<Tensor>,
    resident_blocks: usize,
}

impl NativeZImageDiT {
    pub fn from_var_prefix(cfg: ZImageConfig, vb: &VarPrefix) -> Result<Self> {
        let head_dim = cfg.head_dim();
        let axes_sum: usize = AXES_DIMS.iter().sum();
        if head_dim != axes_sum {
            bail!("NativeZImageDiT expects head_dim == {axes_sum}, got {head_dim}");
        }
        let p2c = cfg.patch_size * cfg.patch_size * cfg.in_channels;
        let mod_in = cfg.dim.min(256);
        let t_hidden = cfg.dim.min(1024);

        let noise_refiner = load_blocks(vb, "noise_refiner", cfg.n_refiner_layers, &cfg, true)?;
        let context_refiner =
            load_blocks(vb, "context_refiner", cfg.n_refiner_layers, &cfg, false)?;
        let layers = load_blocks(vb, "layers", cfg.n_layers, &cfg, true)?;
        let (x_pad_token, cap_pad_token) = if cfg.pad_tokens_multiple.is_some() {
            (
                Some(vb.get((1, cfg.dim), "x_pad_token")?),
                Some(vb.get((1, cfg.dim), "cap_pad_token")?),
            )
        } else {
            (None, None)
        };
        let resident_blocks = layers.len();
        Ok(Self {
            x_embedder: NativeLinearLayer::load_dense(&vb.pp("x_embedder"), p2c, cfg.dim, true)?,
            cap_norm: RmsNorm::load(&vb.pp("cap_embedder.0"), cfg.cap_feat_dim, NORM_EPS as f32)?,
            cap_linear: NativeLinearLayer::load_dense(
                &vb.pp("cap_embedder.1"),
                cfg.cap_feat_dim,
                cfg.dim,
                true,
            )?,
            t_mlp0: NativeLinearLayer::load_dense(&vb.pp("t_embedder.mlp.0"), 256, t_hidden, true)?,
            t_mlp2: NativeLinearLayer::load_dense(
                &vb.pp("t_embedder.mlp.2"),
                t_hidden,
                mod_in,
                true,
            )?,
            noise_refiner,
            context_refiner,
            layers,
            final_ada_ln: NativeLinearLayer::load_dense(
                &vb.pp("final_layer.adaLN_modulation.1"),
                mod_in,
                cfg.dim,
                true,
            )?,
            final_linear: NativeLinearLayer::load_dense(
                &vb.pp("final_layer.linear"),
                cfg.dim,
                p2c,
                true,
            )?,
            x_pad_token,
            cap_pad_token,
            config: cfg,
            resident_blocks,
        })
    }

    pub fn load(
        path: &std::path::Path,
        device: &Device,
        dtype: DType,
        resident_blocks: Option<usize>,
    ) -> Result<Self> {
        let info = anima_weights::inspect_safetensors(path, "diffusion_models")?;
        if info.architecture != anima_weights::ModelArchitecture::ZImageDiT {
            bail!(
                "expected ZImageDiT checkpoint at {}, got {:?}",
                path.display(),
                info.architecture
            );
        }
        let meta = info
            .zimage_meta
            .ok_or_else(|| anyhow::anyhow!("ZImageDiT checkpoint missing zimage_meta"))?;
        let ckpt =
            crate::common::native::load_native_checkpoint(path, device, dtype, resident_blocks)?;
        let root = ckpt.var_prefix().pp(meta.prefix.trim_end_matches('.'));
        let ffn_hidden_dim = ckpt
            .store
            .load_tensor(
                &format!("{}context_refiner.0.feed_forward.w1.weight", meta.prefix),
                None,
                None,
            )
            .ok()
            .map(|t| t.dims()[0])
            .unwrap_or(10240);
        let cfg = ZImageConfig {
            dim: meta.dim,
            n_layers: meta.n_layers,
            n_refiner_layers: meta.n_refiner_layers,
            n_heads: meta.n_heads,
            n_kv_heads: meta.n_kv_heads,
            ffn_hidden_dim,
            cap_feat_dim: meta.cap_feat_dim,
            in_channels: meta.in_channels,
            patch_size: meta.patch_size,
            pad_tokens_multiple: meta.pad_tokens_multiple,
        };
        let mut dit = Self::from_var_prefix(cfg, &root)?;
        if let Some(keep) = resident_blocks {
            dit.set_resident_blocks(keep);
        }
        Ok(dit)
    }

    pub fn set_resident_blocks(&mut self, count: usize) {
        self.resident_blocks = count.min(self.layers.len());
    }

    pub fn total_block_count(&self) -> usize {
        self.layers.len()
    }

    /// Precompute caption embedding, padding, RoPE tables, and `context_refiner` hidden states.
    pub fn prepare_cap(&self, cap_feats: &Tensor) -> Result<NativeZImagePreparedCap> {
        let dev = cap_feats.device();
        let cap_in = if cap_feats.dtype() == DType::BF16 {
            cap_feats.clone()
        } else {
            cap_feats.to_dtype(DType::BF16)?
        };
        let cap_n = anima_cuda_ops::native::fused_rmsnorm_bf16(
            &cap_in,
            self.cap_norm.weight(),
            NORM_EPS as f32,
        )?;
        let mut cap = self.cap_linear.forward(&cap_n)?;
        if let (Some(mult), Some(ptok)) = (self.config.pad_tokens_multiple, &self.cap_pad_token) {
            cap = native_pad_to_multiple(&cap, ptok, mult)?.0;
        }
        let cap_len = cap.dims()[1];
        let cap_ids = build_cap_pos_ids_flat(cap_len);
        let (cap_cos, cap_sin) =
            native_embed_nd_rope(&cap_ids, 1, cap_len, &AXES_DIMS, ROPE_THETA, &dev)?;
        let cap_cos_c = cap_cos.contiguous()?;
        let cap_sin_c = cap_sin.contiguous()?;
        for blk in &self.context_refiner {
            cap = blk.forward(&cap, &cap_cos_c, &cap_sin_c, None)?;
        }
        Ok(NativeZImagePreparedCap {
            cap,
            cap_cos: cap_cos_c,
            cap_sin: cap_sin_c,
            cap_len,
        })
    }

    /// Full Z-Image forward pass (inverted timestep `(1 - sigma) * 1000`, negated velocity output).
    pub fn forward_zimage(&self, x: &Tensor, sigma: &[f32], cap_feats: &Tensor) -> Result<Tensor> {
        let prepared = self.prepare_cap(cap_feats)?;
        self.forward_zimage_prepared(x, sigma, &prepared)
    }

    /// Forward pass reusing a precomputed [`NativeZImagePreparedCap`] across denoising steps.
    pub fn forward_zimage_prepared(
        &self,
        x: &Tensor,
        sigma: &[f32],
        prepared: &NativeZImagePreparedCap,
    ) -> Result<Tensor> {
        let (b, c, orig_h, orig_w) = x.dims4()?;
        let p = self.config.patch_size;
        let dev = x.device();

        let pad_h = (p - (orig_h % p)) % p;
        let pad_w = (p - (orig_w % p)) % p;
        let mut x_p = if x.dtype() == DType::BF16 {
            x.clone()
        } else {
            x.to_dtype(DType::BF16)?
        };
        if pad_h > 0 {
            let z = Tensor::zeros((b, c, pad_h, orig_w), DType::BF16, &dev)?;
            x_p = Tensor::cat(&[&x_p, &z], 2)?;
        }
        if pad_w > 0 {
            let cur_h = orig_h + pad_h;
            let z = Tensor::zeros((b, c, cur_h, pad_w), DType::BF16, &dev)?;
            x_p = Tensor::cat(&[&x_p, &z], 3)?;
        }
        let (_b, _c, h, w) = x_p.dims4()?;
        let (hp, wp) = (h / p, w / p);

        let t_scaled: Vec<f32> = sigma.iter().map(|&s| (1.0 - s) * TIME_SCALE).collect();
        let t_freq = native_timestep_embedding(&t_scaled, 256, 10_000.0, 1.0, &dev, DType::BF16)?;
        let t_emb = self
            .t_mlp2
            .forward(&self.t_mlp0.forward(&t_freq)?.silu()?)?;

        let x_tok = x_p
            .reshape([b, c, hp, p, wp, p])?
            .permute(&[0, 2, 4, 3, 5, 1])?
            .contiguous()?
            .reshape((b, hp * wp, p * p * c))?;
        let mut img = self.x_embedder.forward(&x_tok)?;
        let mut img_pad_extra = 0usize;
        if let (Some(mult), Some(ptok)) = (self.config.pad_tokens_multiple, &self.x_pad_token) {
            let (padded, extra) = native_pad_to_multiple(&img, ptok, mult)?;
            img = padded;
            img_pad_extra = extra;
        }
        let img_len = hp * wp + img_pad_extra;
        let img_ids = build_img_pos_ids_flat(prepared.cap_len + 1, hp, wp, img_pad_extra);
        let (img_cos, img_sin) =
            native_embed_nd_rope(&img_ids, 1, img_len, &AXES_DIMS, ROPE_THETA, &dev)?;
        let img_cos_c = img_cos.contiguous()?;
        let img_sin_c = img_sin.contiguous()?;
        for blk in &self.noise_refiner {
            img = blk.forward(&img, &img_cos_c, &img_sin_c, Some(&t_emb))?;
        }

        let mut joint = Tensor::cat(&[&prepared.cap, &img], 1)?;
        let joint_cos = Tensor::cat(&[&prepared.cap_cos, &img_cos_c], 2)?.contiguous()?;
        let joint_sin = Tensor::cat(&[&prepared.cap_sin, &img_sin_c], 2)?.contiguous()?;
        for (i, blk) in self.layers.iter().enumerate() {
            if i >= self.resident_blocks && dev.is_cuda() {
                let mut tmp = blk.clone();
                tmp.move_to_device(&dev)?;
                joint = tmp.forward(&joint, &joint_cos, &joint_sin, Some(&t_emb))?;
            } else {
                joint = blk.forward(&joint, &joint_cos, &joint_sin, Some(&t_emb))?;
            }
        }

        let scale = self.final_ada_ln.forward(&t_emb.silu()?)?;
        let zeros_shift = Tensor::zeros((b, self.config.dim), DType::BF16, &dev)?;
        let img_out = joint.narrow(1, prepared.cap_len, hp * wp)?.contiguous()?;
        let norm_out = anima_cuda_ops::native::fused_adaln_layernorm_bf16(
            &img_out,
            &scale,
            &zeros_shift,
            FINAL_LN_EPS,
        )?;
        let pred = self.final_linear.forward(&norm_out)?;

        let un = pred
            .reshape([b, hp, wp, p, p, c])?
            .permute(&[0, 5, 1, 3, 2, 4])?
            .contiguous()?
            .reshape((b, c, h, w))?;
        let cropped = if pad_h > 0 || pad_w > 0 {
            un.narrow(2, 0, orig_h)?
                .narrow(3, 0, orig_w)?
                .contiguous()?
        } else {
            un
        };
        Ok(cropped.neg()?)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.x_embedder.move_to_device(dev)?;
        self.cap_norm = self.cap_norm.to_device(dev)?;
        self.cap_linear.move_to_device(dev)?;
        self.t_mlp0.move_to_device(dev)?;
        self.t_mlp2.move_to_device(dev)?;
        for b in &mut self.noise_refiner {
            b.move_to_device(dev)?;
        }
        for b in &mut self.context_refiner {
            b.move_to_device(dev)?;
        }
        for b in &mut self.layers {
            b.move_to_device(dev)?;
        }
        self.final_ada_ln.move_to_device(dev)?;
        self.final_linear.move_to_device(dev)?;
        if let Some(t) = &mut self.x_pad_token {
            *t = t.to_device(dev)?;
        }
        if let Some(t) = &mut self.cap_pad_token {
            *t = t.to_device(dev)?;
        }
        self.resident_blocks = if dev.is_cuda() { self.layers.len() } else { 0 };
        Ok(())
    }

    pub fn estimated_bytes(&self) -> usize {
        let sum_b = |v: &[NativeZImageBlock]| {
            v.iter()
                .map(NativeZImageBlock::estimated_bytes)
                .sum::<usize>()
        };
        self.x_embedder.estimated_bytes()
            + self.cap_norm.weight().nbytes()
            + self.cap_linear.estimated_bytes()
            + self.t_mlp0.estimated_bytes()
            + self.t_mlp2.estimated_bytes()
            + sum_b(&self.noise_refiner)
            + sum_b(&self.context_refiner)
            + sum_b(&self.layers)
            + self.final_ada_ln.estimated_bytes()
            + self.final_linear.estimated_bytes()
            + self.x_pad_token.as_ref().map(Tensor::nbytes).unwrap_or(0)
            + self.cap_pad_token.as_ref().map(Tensor::nbytes).unwrap_or(0)
    }
}

impl anima_core::native::NativeOffloadable for NativeZImageDiT {
    fn name(&self) -> &str {
        "z-image"
    }

    fn estimated_bytes(&self) -> usize {
        self.estimated_bytes()
    }

    fn is_on_gpu(&self) -> bool {
        self.resident_blocks > 0
    }

    fn move_to_device(&mut self, device: &Device) -> Result<()> {
        self.move_to_device(device)
    }
}

impl anima_core::native::NativeDenoiserModel for NativeZImageDiT {
    fn name(&self) -> &str {
        "z-image"
    }

    fn forward(
        &self,
        latent: &Tensor,
        timestep: &[f32],
        cond: &[anima_core::native::NativeConditioningEntry],
        _hooks: &mut anima_core::ForwardHooks,
    ) -> Result<Tensor> {
        let entry = cond
            .first()
            .ok_or_else(|| anyhow::anyhow!("NativeZImageDiT requires at least one conditioning"))?;
        self.forward_zimage(latent, timestep, &entry.embeds)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use anima_tensor::WeightStore;
    use candle_core::{DType as CDType, Device as CDevice, Tensor as CTensor};
    use candle_nn::VarBuilder;
    use half::bf16;

    use super::*;
    use crate::common::native::default_cuda_device;
    use crate::zimage::dit::ZImageDiT;

    fn det(n: usize, seed: usize, scale: f32, bias: f32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 29 + seed * 23 + 5) % 97) as f32 / 97.0 - 0.5) * scale + bias)
            .collect()
    }

    fn push_f32(
        raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        name: &str,
        shape: Vec<usize>,
        seed: usize,
        scale: f32,
        bias: f32,
    ) {
        let count: usize = shape.iter().product();
        let bytes: Vec<u8> = det(count, seed, scale, bias)
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect();
        raw.push((name.to_string(), shape, bytes));
    }

    fn push_block(
        raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        cfg: &ZImageConfig,
        with_mod: bool,
        seed: usize,
    ) {
        let d = cfg.dim;
        let ffn = cfg.ffn_hidden_dim;
        let hd = cfg.head_dim();
        let entries = [
            ("attention.qkv.weight", vec![3 * d, d], 0.15, 0.0),
            ("attention.out.weight", vec![d, d], 0.15, 0.0),
            ("attention.q_norm.weight", vec![hd], 0.25, 1.0),
            ("attention.k_norm.weight", vec![hd], 0.25, 1.0),
            ("feed_forward.w1.weight", vec![ffn, d], 0.15, 0.0),
            ("feed_forward.w2.weight", vec![d, ffn], 0.15, 0.0),
            ("feed_forward.w3.weight", vec![ffn, d], 0.15, 0.0),
            ("attention_norm1.weight", vec![d], 0.25, 1.0),
            ("attention_norm2.weight", vec![d], 0.25, 1.0),
            ("ffn_norm1.weight", vec![d], 0.25, 1.0),
            ("ffn_norm2.weight", vec![d], 0.25, 1.0),
        ];
        for (i, (name, shape, scale, bias)) in entries.into_iter().enumerate() {
            push_f32(
                raw,
                &format!("{prefix}.{name}"),
                shape,
                seed + i,
                scale,
                bias,
            );
        }
        if with_mod {
            let mod_in = d.min(256);
            push_f32(
                raw,
                &format!("{prefix}.adaLN_modulation.0.weight"),
                vec![4 * d, mod_in],
                seed + 20,
                0.15,
                0.0,
            );
            push_f32(
                raw,
                &format!("{prefix}.adaLN_modulation.0.bias"),
                vec![4 * d],
                seed + 21,
                0.1,
                0.0,
            );
        }
    }

    #[test]
    fn parity_native_zimage_dit_vs_candle() {
        let cfg = ZImageConfig {
            dim: 128,
            n_layers: 2,
            n_refiner_layers: 1,
            n_heads: 1,
            n_kv_heads: 1,
            ffn_hidden_dim: 256,
            cap_feat_dim: 64,
            in_channels: 16,
            patch_size: 2,
            pad_tokens_multiple: Some(32),
        };
        let d = cfg.dim;
        let p2c = cfg.patch_size * cfg.patch_size * cfg.in_channels;
        let mut raw = Vec::new();
        push_f32(&mut raw, "x_embedder.weight", vec![d, p2c], 1, 0.15, 0.0);
        push_f32(&mut raw, "x_embedder.bias", vec![d], 2, 0.1, 0.0);
        push_f32(
            &mut raw,
            "cap_embedder.0.weight",
            vec![cfg.cap_feat_dim],
            3,
            0.25,
            1.0,
        );
        push_f32(
            &mut raw,
            "cap_embedder.1.weight",
            vec![d, cfg.cap_feat_dim],
            4,
            0.15,
            0.0,
        );
        push_f32(&mut raw, "cap_embedder.1.bias", vec![d], 5, 0.1, 0.0);
        push_f32(
            &mut raw,
            "t_embedder.mlp.0.weight",
            vec![d, 256],
            6,
            0.15,
            0.0,
        );
        push_f32(&mut raw, "t_embedder.mlp.0.bias", vec![d], 7, 0.1, 0.0);
        push_f32(
            &mut raw,
            "t_embedder.mlp.2.weight",
            vec![d, d],
            8,
            0.15,
            0.0,
        );
        push_f32(&mut raw, "t_embedder.mlp.2.bias", vec![d], 9, 0.1, 0.0);
        push_f32(&mut raw, "x_pad_token", vec![1, d], 10, 0.1, 0.0);
        push_f32(&mut raw, "cap_pad_token", vec![1, d], 11, 0.1, 0.0);
        push_block(&mut raw, "context_refiner.0", &cfg, false, 20);
        push_block(&mut raw, "noise_refiner.0", &cfg, true, 50);
        push_block(&mut raw, "layers.0", &cfg, true, 80);
        push_block(&mut raw, "layers.1", &cfg, true, 110);
        push_f32(
            &mut raw,
            "final_layer.adaLN_modulation.1.weight",
            vec![d, d],
            140,
            0.15,
            0.0,
        );
        push_f32(
            &mut raw,
            "final_layer.adaLN_modulation.1.bias",
            vec![d],
            141,
            0.1,
            0.0,
        );
        push_f32(
            &mut raw,
            "final_layer.linear.weight",
            vec![p2c, d],
            142,
            0.15,
            0.0,
        );
        push_f32(
            &mut raw,
            "final_layer.linear.bias",
            vec![p2c],
            143,
            0.1,
            0.0,
        );

        let mut views = HashMap::new();
        for (k, shape, bytes) in &raw {
            views.insert(
                k.clone(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), bytes)
                    .expect("view"),
            );
        }
        let encoded = safetensors::serialize(&views, None).expect("serialize");
        let tmp_path = std::env::temp_dir().join(format!(
            "anima_zimage_dit_parity_{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&tmp_path, encoded).expect("write tmp");

        let c_dev = CDevice::new_cuda(0).expect("candle cuda 0");
        let a_dev = default_cuda_device().expect("anima cuda 0");
        let ctx = Arc::clone(a_dev.cuda_context().expect("ctx"));

        let c_vb = unsafe {
            // SAFETY: Temp file created right above is immutable for the duration of this test.
            VarBuilder::from_mmaped_safetensors(&[&tmp_path], CDType::BF16, &c_dev)
        }
        .expect("candle vb");
        let c_dit = ZImageDiT::from_varbuilder(cfg.clone(), c_vb, None, "", &c_dev, CDType::BF16)
            .expect("c dit");

        let store = Arc::new(
            WeightStore::from_safetensors_file(&tmp_path, DType::BF16, &a_dev).expect("store"),
        );
        let a_dit = NativeZImageDiT::from_var_prefix(cfg, &store.var_prefix()).expect("a dit");

        let x_bf: Vec<bf16> = det(16 * 4 * 4, 200, 0.8, 0.0)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let cap_bf: Vec<bf16> = det(5 * 64, 201, 0.8, 0.0)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let cx = CTensor::from_vec(x_bf, (1, 16, 4, 4), &c_dev).expect("cx");
        let ccap = CTensor::from_vec(cap_bf, (1, 5, 64), &c_dev).expect("ccap");
        let csigma = CTensor::from_slice(&[0.35f32], 1, &c_dev).expect("csigma");

        let ax = Tensor::from_candle(&cx, Some(&ctx)).expect("ax");
        let acap = Tensor::from_candle(&ccap, Some(&ctx)).expect("acap");

        let cy = c_dit.forward_zimage(&cx, &csigma, &ccap).expect("c fwd");
        let ay = a_dit.forward_zimage(&ax, &[0.35f32], &acap).expect("a fwd");
        let prepared = a_dit.prepare_cap(&acap).expect("prepare cap");
        let ay_prep = a_dit
            .forward_zimage_prepared(&ax, &[0.35f32], &prepared)
            .expect("a fwd prepared");

        let cv = cy.flatten_all().expect("cf").to_vec1::<bf16>().expect("cv");
        let av = ay.to_vec1::<bf16>().expect("av");
        let apv = ay_prep.to_vec1::<bf16>().expect("apv");
        let max_diff = cv
            .iter()
            .zip(av.iter())
            .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 2e-2,
            "NativeZImageDiT parity max_diff={max_diff} exceeds 2e-2"
        );
        assert_eq!(av, apv, "prepare_cap path mismatch vs forward_zimage");

        let _ = std::fs::remove_file(&tmp_path);
    }
}
