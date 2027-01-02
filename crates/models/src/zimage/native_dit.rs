use anima_tensor::nn::RmsNorm;
use anima_tensor::{DType, Device, Tensor, VarPrefix};
use anyhow::{Result, bail};

use super::dit::{NORM_EPS, ZImageConfig};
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
    quant: Option<&std::collections::HashMap<String, NativeLinearLayer>>,
    prefix: &str,
) -> Result<Vec<NativeZImageBlock>> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(NativeZImageBlock::load_with_quant(
            &vb.pp(format!("{sub}.{i}")),
            cfg,
            with_modulation,
            quant,
            &format!("{prefix}{sub}.{i}."),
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
        Self::from_var_prefix_with_quant(cfg, vb, None, "")
    }

    pub fn from_var_prefix_with_quant(
        cfg: ZImageConfig,
        vb: &VarPrefix,
        quant: Option<&std::collections::HashMap<String, NativeLinearLayer>>,
        prefix: &str,
    ) -> Result<Self> {
        let head_dim = cfg.head_dim();
        let axes_sum: usize = AXES_DIMS.iter().sum();
        if head_dim != axes_sum {
            bail!("NativeZImageDiT expects head_dim == {axes_sum}, got {head_dim}");
        }
        let p2c = cfg.patch_size * cfg.patch_size * cfg.in_channels;
        let mod_in = cfg.dim.min(256);
        let t_hidden = cfg.dim.min(1024);

        let noise_refiner = load_blocks(
            vb,
            "noise_refiner",
            cfg.n_refiner_layers,
            &cfg,
            true,
            quant,
            prefix,
        )?;
        let context_refiner = load_blocks(
            vb,
            "context_refiner",
            cfg.n_refiner_layers,
            &cfg,
            false,
            quant,
            prefix,
        )?;
        let layers = load_blocks(vb, "layers", cfg.n_layers, &cfg, true, quant, prefix)?;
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
            .quant_layers
            .get(&format!("{}layers.0.feed_forward.w1", meta.prefix))
            .and_then(NativeLinearLayer::out_features)
            .or_else(|| {
                ckpt.store
                    .load_tensor(
                        &format!("{}context_refiner.0.feed_forward.w1.weight", meta.prefix),
                        None,
                        None,
                    )
                    .ok()
                    .map(|t| t.dims()[0])
            })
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
        let mut dit =
            Self::from_var_prefix_with_quant(cfg, &root, Some(&ckpt.quant_layers), &meta.prefix)?;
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
