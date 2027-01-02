use std::path::Path;

use super::dit_blocks::{
    NORM_EPS, ZImageBlock, ZImageLinearWithBias, build_cap_pos_ids, build_img_pos_ids,
    pad_to_multiple, rms_bytes, rms_to_dev,
};
use anima_core::{ConditioningEntry, DenoiserModel, ForwardHooks, Offloadable};
use anima_weights::{LoraPatch, ModelArchitecture, inspect_safetensors};
use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::{Module, RmsNorm, VarBuilder, rms_norm};

use crate::common::{
    LayerNormNoAffine, LinearLayer, NativeQuantWeights, embed_nd_rope,
    load_native_blackwell_weights_ex,
};
use crate::flux3::flux_timestep_embedding;

const FINAL_LN_EPS: f64 = 1e-6;
const AXES_DIMS: [usize; 3] = [32, 48, 48];
const ROPE_THETA: f64 = 256.0;
const TIME_SCALE: f64 = 1000.0;

#[derive(Debug, Clone)]
pub struct ZImageConfig {
    pub dim: usize,
    pub n_layers: usize,
    pub n_refiner_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub ffn_hidden_dim: usize,
    pub cap_feat_dim: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub pad_tokens_multiple: Option<usize>,
}

impl Default for ZImageConfig {
    fn default() -> Self {
        Self {
            dim: 3840,
            n_layers: 30,
            n_refiner_layers: 2,
            n_heads: 30,
            n_kv_heads: 30,
            ffn_hidden_dim: 10240,
            cap_feat_dim: 2560,
            in_channels: 16,
            patch_size: 2,
            pad_tokens_multiple: Some(32),
        }
    }
}

impl ZImageConfig {
    pub fn head_dim(&self) -> usize {
        self.dim / self.n_heads
    }
}

/// Cached caption embedding, RoPE tables, and `context_refiner` output reused across steps.
#[derive(Debug, Clone)]
pub struct ZImagePreparedCap {
    pub cap: Tensor,
    pub cap_cos: Tensor,
    pub cap_sin: Tensor,
    pub cap_len: usize,
}

/// Z-Image / Z-Image-Turbo DiT (`NextDiT` with `z_image_modulation = true`).
pub struct ZImageDiT {
    pub config: ZImageConfig,
    x_embedder: ZImageLinearWithBias,
    cap_norm: RmsNorm,
    cap_linear: ZImageLinearWithBias,
    t_mlp0: ZImageLinearWithBias,
    t_mlp2: ZImageLinearWithBias,
    noise_refiner: Vec<ZImageBlock>,
    context_refiner: Vec<ZImageBlock>,
    layers: Vec<ZImageBlock>,
    final_norm: LayerNormNoAffine,
    final_ada_ln: ZImageLinearWithBias,
    final_linear: ZImageLinearWithBias,
    x_pad_token: Option<Tensor>,
    cap_pad_token: Option<Tensor>,
    compute_dtype: DType,
    on_gpu: bool,
    resident_blocks: usize,
}

impl ZImageDiT {
    pub fn load(
        path: &Path,
        _patches: &[LoraPatch],
        device: &Device,
        dtype: DType,
        resident_blocks: Option<usize>,
    ) -> Result<Self> {
        let info = inspect_safetensors(path, "diffusion_models")?;
        if info.architecture != ModelArchitecture::ZImageDiT {
            bail!(
                "expected ZImageDiT checkpoint at {}, got {:?}",
                path.display(),
                info.architecture
            );
        }
        let meta = info
            .zimage_meta
            .context("ZImageDiT checkpoint missing zimage_meta")?;
        let (dense_gpu, dense_cpu, quant) =
            load_native_blackwell_weights_ex(path, device, dtype, resident_blocks)?;
        let mut all_dense = dense_gpu;
        all_dense.extend(dense_cpu);
        let ffn_hidden_dim = quant
            .layers
            .get(&format!("{}layers.0.feed_forward.w1", meta.prefix))
            .map(|l| match l {
                LinearLayer::Dense(d) => d.weight().dims()[0],
                LinearLayer::Mxfp8 { weight, .. }
                | LinearLayer::Nvfp4 { weight, .. }
                | LinearLayer::Int8Rowwise { weight, .. } => weight.dims()[0],
                LinearLayer::Bypass { base, .. } => match base.as_ref() {
                    LinearLayer::Dense(d) => d.weight().dims()[0],
                    LinearLayer::Mxfp8 { weight, .. }
                    | LinearLayer::Nvfp4 { weight, .. }
                    | LinearLayer::Int8Rowwise { weight, .. } => weight.dims()[0],
                    LinearLayer::Bypass { .. } => 10240,
                },
            })
            .or_else(|| {
                all_dense
                    .get(&format!(
                        "{}context_refiner.0.feed_forward.w1.weight",
                        meta.prefix
                    ))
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
        let vb = VarBuilder::from_tensors(all_dense, dtype, device);
        let mut dit = Self::from_varbuilder(cfg, vb, Some(&quant), &meta.prefix, device, dtype)?;
        let total = dit.total_block_count();
        dit.resident_blocks = if device.is_cuda() {
            resident_blocks.unwrap_or(total).min(total)
        } else {
            0
        };
        Ok(dit)
    }

    pub fn from_varbuilder(
        cfg: ZImageConfig,
        vb: VarBuilder,
        quant: Option<&NativeQuantWeights>,
        prefix: &str,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let pvb = if prefix.is_empty() {
            vb
        } else {
            vb.pp(prefix.trim_end_matches('.'))
        };
        let p2c = cfg.patch_size * cfg.patch_size * cfg.in_channels;
        let mod_in = cfg.dim.min(256);

        let mut noise_refiner = Vec::with_capacity(cfg.n_refiner_layers);
        for i in 0..cfg.n_refiner_layers {
            noise_refiner.push(ZImageBlock::load(
                pvb.pp(format!("noise_refiner.{i}")),
                &format!("{prefix}noise_refiner.{i}."),
                &cfg,
                true,
                quant,
            )?);
        }
        let mut context_refiner = Vec::with_capacity(cfg.n_refiner_layers);
        for i in 0..cfg.n_refiner_layers {
            context_refiner.push(ZImageBlock::load(
                pvb.pp(format!("context_refiner.{i}")),
                &format!("{prefix}context_refiner.{i}."),
                &cfg,
                false,
                quant,
            )?);
        }
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(ZImageBlock::load(
                pvb.pp(format!("layers.{i}")),
                &format!("{prefix}layers.{i}."),
                &cfg,
                true,
                quant,
            )?);
        }
        let (x_pad_token, cap_pad_token) = if cfg.pad_tokens_multiple.is_some() {
            (
                Some(pvb.get((1, cfg.dim), "x_pad_token")?),
                Some(pvb.get((1, cfg.dim), "cap_pad_token")?),
            )
        } else {
            (None, None)
        };
        let total = layers.len();
        Ok(Self {
            x_embedder: ZImageLinearWithBias::load(
                pvb.pp("x_embedder"),
                p2c,
                cfg.dim,
                quant,
                &format!("{prefix}x_embedder"),
            )?,
            cap_norm: rms_norm(cfg.cap_feat_dim, NORM_EPS, pvb.pp("cap_embedder.0"))?,
            cap_linear: ZImageLinearWithBias::load(
                pvb.pp("cap_embedder.1"),
                cfg.cap_feat_dim,
                cfg.dim,
                quant,
                &format!("{prefix}cap_embedder.1"),
            )?,
            t_mlp0: ZImageLinearWithBias::load(
                pvb.pp("t_embedder.mlp.0"),
                256,
                cfg.dim.min(1024),
                quant,
                &format!("{prefix}t_embedder.mlp.0"),
            )?,
            t_mlp2: ZImageLinearWithBias::load(
                pvb.pp("t_embedder.mlp.2"),
                cfg.dim.min(1024),
                mod_in,
                quant,
                &format!("{prefix}t_embedder.mlp.2"),
            )?,
            noise_refiner,
            context_refiner,
            layers,
            final_norm: LayerNormNoAffine::new(FINAL_LN_EPS),
            final_ada_ln: ZImageLinearWithBias::load(
                pvb.pp("final_layer.adaLN_modulation.1"),
                mod_in,
                cfg.dim,
                quant,
                &format!("{prefix}final_layer.adaLN_modulation.1"),
            )?,
            final_linear: ZImageLinearWithBias::load(
                pvb.pp("final_layer.linear"),
                cfg.dim,
                p2c,
                quant,
                &format!("{prefix}final_layer.linear"),
            )?,
            x_pad_token,
            cap_pad_token,
            config: cfg,
            compute_dtype: dtype,
            on_gpu: device.is_cuda(),
            resident_blocks: if device.is_cuda() { total } else { 0 },
        })
    }

    pub fn total_block_count(&self) -> usize {
        self.layers.len()
    }

    pub fn gpu_block_count(&self) -> usize {
        self.resident_blocks
    }

    pub fn all_blocks_on_gpu(&self) -> bool {
        self.on_gpu && self.resident_blocks >= self.layers.len()
    }

    /// Precompute caption embedding, padding, RoPE tables, and `context_refiner` hidden states.
    pub fn prepare_cap(&self, cap_feats: &Tensor) -> Result<ZImagePreparedCap> {
        let dtype = self.compute_dtype;
        let device = cap_feats.device();
        let cap_in = cap_feats.to_dtype(dtype)?;
        let cap_n = if anima_cuda_ops::cuda_available() && device.is_cuda() && dtype == DType::BF16
        {
            anima_cuda_ops::fused_rmsnorm_bf16(&cap_in, self.cap_norm.weight(), NORM_EPS as f32)?
        } else {
            self.cap_norm.forward(&cap_in)?
        };
        let mut cap = self.cap_linear.forward(&cap_n)?;
        if let (Some(mult), Some(ptok)) = (self.config.pad_tokens_multiple, &self.cap_pad_token) {
            cap = pad_to_multiple(&cap, ptok, mult)?.0;
        }
        let cap_len = cap.dims()[1];
        let cap_ids = build_cap_pos_ids(cap_len, device)?;
        let (cap_cos, cap_sin) = embed_nd_rope(&cap_ids, &AXES_DIMS, ROPE_THETA)?;
        let cap_cos_c = cap_cos.contiguous()?;
        let cap_sin_c = cap_sin.contiguous()?;
        for blk in &self.context_refiner {
            cap = blk.forward(&cap, &cap_cos_c, &cap_sin_c, None)?;
        }
        Ok(ZImagePreparedCap {
            cap,
            cap_cos: cap_cos_c,
            cap_sin: cap_sin_c,
            cap_len,
        })
    }

    /// Forward pass matching ComfyUI `NextDiT._forward` with `z_image_modulation = true`:
    /// - Inverts timestep: `t = (1.0 - sigma) * 1000.0`
    /// - Negates predicted velocity output: returns `-img`.
    pub fn forward_zimage(&self, x: &Tensor, sigma: &Tensor, cap_feats: &Tensor) -> Result<Tensor> {
        let prepared = self.prepare_cap(cap_feats)?;
        self.forward_zimage_prepared(x, sigma, &prepared)
    }

    /// Forward pass reusing a precomputed [`ZImagePreparedCap`] across denoising steps.
    pub fn forward_zimage_prepared(
        &self,
        x: &Tensor,
        sigma: &Tensor,
        prepared: &ZImagePreparedCap,
    ) -> Result<Tensor> {
        let (b, c, orig_h, orig_w) = x.dims4()?;
        let p = self.config.patch_size;
        let device = x.device();
        let dtype = self.compute_dtype;

        let pad_h = (p - (orig_h % p)) % p;
        let pad_w = (p - (orig_w % p)) % p;
        let x_p = x.to_dtype(dtype)?;
        let x_p = if pad_h > 0 || pad_w > 0 {
            x_p.pad_with_zeros(2, 0, pad_h)?
                .pad_with_zeros(3, 0, pad_w)?
        } else {
            x_p
        };
        let (_b, _c, h, w) = x_p.dims4()?;
        let (hp, wp) = (h / p, w / p);

        // Inverted timestep: t = (1 - sigma) * 1000.0
        let sigma_f32 = sigma.to_device(device)?.to_dtype(DType::F32)?;
        let t_scaled = ((Tensor::ones_like(&sigma_f32)? - &sigma_f32)? * TIME_SCALE)?;
        let t_freq = flux_timestep_embedding(&t_scaled, 256, 10_000.0, 1.0, device, dtype)?;
        let t_emb = self
            .t_mlp2
            .forward(&self.t_mlp0.forward(&t_freq)?.silu()?)?;

        let cap = &prepared.cap;
        let cap_len = prepared.cap_len;

        // Patchify [B, C, hp, p, wp, p] -> permute(0, 2, 4, 3, 5, 1) -> [B, hp*wp, p*p*C]
        let x_tok = x_p
            .reshape((b, c, hp, p, wp, p))?
            .permute([0, 2, 4, 3, 5, 1])?
            .contiguous()?
            .reshape((b, hp * wp, p * p * c))?;
        let mut img = self.x_embedder.forward(&x_tok)?;
        let mut img_pad_extra = 0usize;
        if let (Some(mult), Some(ptok)) = (self.config.pad_tokens_multiple, &self.x_pad_token) {
            let (padded, extra) = pad_to_multiple(&img, ptok, mult)?;
            img = padded;
            img_pad_extra = extra;
        }
        let img_ids = build_img_pos_ids(cap_len + 1, hp, wp, img_pad_extra, device)?;
        let (img_cos, img_sin) = embed_nd_rope(&img_ids, &AXES_DIMS, ROPE_THETA)?;
        let img_cos_c = img_cos.contiguous()?;
        let img_sin_c = img_sin.contiguous()?;
        for blk in &self.noise_refiner {
            img = blk.forward(&img, &img_cos_c, &img_sin_c, Some(&t_emb))?;
        }

        let mut joint = Tensor::cat(&[cap, &img], 1)?;
        let joint_cos = Tensor::cat(&[&prepared.cap_cos, &img_cos_c], 2)?.contiguous()?;
        let joint_sin = Tensor::cat(&[&prepared.cap_sin, &img_sin_c], 2)?.contiguous()?;
        for (i, blk) in self.layers.iter().enumerate() {
            let streaming = i >= self.resident_blocks && device.is_cuda();
            joint = if streaming {
                let mut tmp = blk.clone();
                tmp.move_to_device(device)?;
                tmp.forward(&joint, &joint_cos, &joint_sin, Some(&t_emb))?
            } else {
                blk.forward(&joint, &joint_cos, &joint_sin, Some(&t_emb))?
            };
        }

        let scale = self.final_ada_ln.forward(&t_emb.silu()?)?.unsqueeze(1)?;
        let img_out = joint.narrow(1, cap_len, hp * wp)?;
        let norm_out = self
            .final_norm
            .forward(&img_out)?
            .broadcast_mul(&(&scale + 1.0)?)?;
        let pred = self.final_linear.forward(&norm_out)?;

        // Unpatchify [B, hp, wp, p, p, C] -> permute(0, 5, 1, 3, 2, 4) -> [B, C, h, w]
        let un = pred
            .reshape((b, hp, wp, p, p, c))?
            .permute([0, 5, 1, 3, 2, 4])?
            .contiguous()?
            .reshape((b, c, h, w))?;
        let cropped = if pad_h > 0 || pad_w > 0 {
            un.narrow(2, 0, orig_h)?
                .narrow(3, 0, orig_w)?
                .contiguous()?
        } else {
            un
        };
        // NextDiT returns negated velocity.
        Ok(cropped.neg()?)
    }
}

impl Offloadable for ZImageDiT {
    fn name(&self) -> &str {
        "z-image"
    }

    fn estimated_bytes(&self) -> usize {
        let sum_b = |v: &[ZImageBlock]| v.iter().map(ZImageBlock::estimated_bytes).sum::<usize>();
        self.x_embedder.estimated_bytes()
            + rms_bytes(&self.cap_norm)
            + self.cap_linear.estimated_bytes()
            + self.t_mlp0.estimated_bytes()
            + self.t_mlp2.estimated_bytes()
            + sum_b(&self.noise_refiner)
            + sum_b(&self.context_refiner)
            + sum_b(&self.layers)
            + self.final_ada_ln.estimated_bytes()
            + self.final_linear.estimated_bytes()
    }

    fn is_on_gpu(&self) -> bool {
        self.on_gpu
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.x_embedder.move_to_device(dev)?;
        rms_to_dev(&mut self.cap_norm, dev)?;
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
        self.on_gpu = dev.is_cuda();
        self.resident_blocks = if self.on_gpu { self.layers.len() } else { 0 };
        Ok(())
    }
}

impl DenoiserModel for ZImageDiT {
    fn name(&self) -> &str {
        "z-image"
    }

    fn forward(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        cond: &[ConditioningEntry],
        _hooks: &mut ForwardHooks,
    ) -> Result<Tensor> {
        let entry = cond
            .first()
            .context("ZImageDiT::forward requires at least one ConditioningEntry")?;
        self.forward_zimage(latent, timestep, &entry.embeds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn zimage_synthetic_forward() -> Result<()> {
        let dev = Device::Cpu;
        let cfg = ZImageConfig {
            dim: 128,
            n_layers: 1,
            n_refiner_layers: 1,
            n_heads: 1,
            n_kv_heads: 1,
            ffn_hidden_dim: 256,
            cap_feat_dim: 64,
            in_channels: 16,
            patch_size: 2,
            pad_tokens_multiple: Some(32),
        };
        let mut t = HashMap::new();
        let z = |s: &[usize]| Tensor::zeros(s, DType::F32, &dev);
        let o = |n: usize| Tensor::ones(n, DType::F32, &dev);
        t.insert("x_embedder.weight".into(), z(&[128, 64])?);
        t.insert("x_embedder.bias".into(), z(&[128])?);
        t.insert("cap_embedder.0.weight".into(), o(64)?);
        t.insert("cap_embedder.1.weight".into(), z(&[128, 64])?);
        t.insert("cap_embedder.1.bias".into(), z(&[128])?);
        t.insert("t_embedder.mlp.0.weight".into(), z(&[128, 256])?);
        t.insert("t_embedder.mlp.0.bias".into(), z(&[128])?);
        t.insert("t_embedder.mlp.2.weight".into(), z(&[128, 128])?);
        t.insert("t_embedder.mlp.2.bias".into(), z(&[128])?);
        t.insert("x_pad_token".into(), z(&[1, 128])?);
        t.insert("cap_pad_token".into(), z(&[1, 128])?);
        for (b, has_mod) in [
            ("context_refiner.0", false),
            ("noise_refiner.0", true),
            ("layers.0", true),
        ] {
            t.insert(format!("{b}.attention.qkv.weight"), z(&[384, 128])?);
            t.insert(format!("{b}.attention.out.weight"), z(&[128, 128])?);
            t.insert(format!("{b}.attention.q_norm.weight"), o(128)?);
            t.insert(format!("{b}.attention.k_norm.weight"), o(128)?);
            t.insert(format!("{b}.feed_forward.w1.weight"), z(&[256, 128])?);
            t.insert(format!("{b}.feed_forward.w2.weight"), z(&[128, 256])?);
            t.insert(format!("{b}.feed_forward.w3.weight"), z(&[256, 128])?);
            t.insert(format!("{b}.attention_norm1.weight"), o(128)?);
            t.insert(format!("{b}.attention_norm2.weight"), o(128)?);
            t.insert(format!("{b}.ffn_norm1.weight"), o(128)?);
            t.insert(format!("{b}.ffn_norm2.weight"), o(128)?);
            if has_mod {
                t.insert(format!("{b}.adaLN_modulation.0.weight"), z(&[512, 128])?);
                t.insert(format!("{b}.adaLN_modulation.0.bias"), z(&[512])?);
            }
        }
        t.insert(
            "final_layer.adaLN_modulation.1.weight".into(),
            z(&[128, 128])?,
        );
        t.insert("final_layer.adaLN_modulation.1.bias".into(), z(&[128])?);
        t.insert("final_layer.linear.weight".into(), z(&[64, 128])?);
        t.insert("final_layer.linear.bias".into(), z(&[64])?);

        let vb = VarBuilder::from_tensors(t, DType::F32, &dev);
        let dit = ZImageDiT::from_varbuilder(cfg, vb, None, "", &dev, DType::F32)?;
        let x = Tensor::zeros((1, 16, 4, 4), DType::F32, &dev)?;
        let cap = Tensor::zeros((1, 5, 64), DType::F32, &dev)?;
        let sigma = Tensor::from_slice(&[0.5f32], 1, &dev)?;
        let out = dit.forward_zimage(&x, &sigma, &cap)?;
        assert_eq!(out.dims(), &[1, 16, 4, 4]);
        Ok(())
    }
}
