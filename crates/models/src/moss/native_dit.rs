use anima_tensor::nn::RmsNorm;
use anima_tensor::{DType, Device, Tensor, VarPrefix};
use anyhow::Result;

use super::dit::MossImageConfig;
use super::native_block::NativeMossBlock;
use crate::common::native::{NativeLinearLayer, native_timestep_embedding};

const EPS: f32 = 1e-6;
const ROPE_THETA: f64 = 10_000.0;

/// Compute 4-axis `(r, f, h, w)` split-half RoPE tables `(cos, sin)` of shape `[1, N, 1, head_dim/2]`.
pub fn native_compute_moss_rope(
    h: usize,
    w: usize,
    text_len: usize,
    head_dim: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let axis_dim = head_dim / 4;
    let half_axis = axis_dim / 2;
    let img_len = h * w;
    let total_len = img_len + text_len;

    let inv_freq: Vec<f64> = (0..half_axis)
        .map(|i| 1.0 / ROPE_THETA.powf((2 * i) as f64 / axis_dim as f64))
        .collect();

    let half_head = head_dim / 2;
    let mut cos_buf = vec![0.0f32; total_len * half_head];
    let mut sin_buf = vec![0.0f32; total_len * half_head];
    let h_center = (h.saturating_sub(1)) as f64 * 0.5;
    let w_center = (w.saturating_sub(1)) as f64 * 0.5;

    for tok in 0..total_len {
        let coords = if tok < img_len {
            let iy = tok / w;
            let ix = tok % w;
            [
                0.0f64,
                text_len as f64,
                iy as f64 - h_center,
                ix as f64 - w_center,
            ]
        } else {
            [0.0f64, (tok - img_len) as f64, 0.0f64, 0.0f64]
        };
        let row_off = tok * half_head;
        for (ax, &pos) in coords.iter().enumerate() {
            let ax_off = row_off + ax * half_axis;
            for (k, &w_k) in inv_freq.iter().enumerate() {
                let ang = pos * w_k;
                cos_buf[ax_off + k] = ang.cos() as f32;
                sin_buf[ax_off + k] = ang.sin() as f32;
            }
        }
    }

    let cos = Tensor::from_slice(&cos_buf, (1, total_len, 1, half_head), device)?;
    let sin = Tensor::from_slice(&sin_buf, (1, total_len, 1, half_head), device)?;
    Ok((cos, sin))
}

#[derive(Clone)]
struct NativeMossTextBlock {
    num_heads: usize,
    head_dim: usize,
    norm1: RmsNorm,
    norm2: RmsNorm,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    qkv: NativeLinearLayer,
    proj: NativeLinearLayer,
    ffn_gate: NativeLinearLayer,
    ffn_up: NativeLinearLayer,
    ffn_down: NativeLinearLayer,
}

impl NativeMossTextBlock {
    fn load(vb: &VarPrefix, dim: usize, ffn_dim: usize, num_heads: usize) -> Result<Self> {
        let head_dim = dim / num_heads;
        Ok(Self {
            num_heads,
            head_dim,
            norm1: RmsNorm::load(&vb.pp("norm1"), dim, EPS)?,
            norm2: RmsNorm::load(&vb.pp("norm2"), dim, EPS)?,
            q_norm: RmsNorm::load(&vb.pp("q_norm"), head_dim, EPS)?,
            k_norm: RmsNorm::load(&vb.pp("k_norm"), head_dim, EPS)?,
            qkv: NativeLinearLayer::load_dense(&vb.pp("qkv"), dim, 3 * dim, true)?,
            proj: NativeLinearLayer::load_dense(&vb.pp("proj"), dim, dim, true)?,
            ffn_gate: NativeLinearLayer::load_dense(&vb.pp("ffn_gate"), dim, ffn_dim, true)?,
            ffn_up: NativeLinearLayer::load_dense(&vb.pp("ffn_up"), dim, ffn_dim, true)?,
            ffn_down: NativeLinearLayer::load_dense(&vb.pp("ffn_down"), ffn_dim, dim, true)?,
        })
    }

    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let (b, s, dim) = x.dims3()?;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let h = anima_cuda_ops::native::fused_modulated_rmsnorm_bf16(
            x,
            self.norm1.weight(),
            None,
            None,
            EPS,
        )?;
        let qkv = self.qkv.forward(&h)?;
        let stride = 3 * dim;
        let q_b = anima_cuda_ops::native::fused_rmsnorm_rope_split_half_bshd_bf16(
            &qkv,
            self.q_norm.weight(),
            cos,
            sin,
            self.num_heads,
            self.head_dim,
            stride,
            0,
            EPS,
        )?;
        let k_b = anima_cuda_ops::native::fused_rmsnorm_rope_split_half_bshd_bf16(
            &qkv,
            self.k_norm.weight(),
            cos,
            sin,
            self.num_heads,
            self.head_dim,
            stride,
            dim,
            EPS,
        )?;
        let v_b = qkv.narrow(2, 2 * dim, dim)?.contiguous()?.reshape((
            b,
            s,
            self.num_heads,
            self.head_dim,
        ))?;
        let q_h = q_b.transpose(1, 2)?.contiguous()?;
        let k_h = k_b.transpose(1, 2)?.contiguous()?;
        let v_h = v_b.transpose(1, 2)?.contiguous()?;
        let attn = anima_cuda_ops::native::flash_attn_bf16(&q_h, &k_h, &v_h, scale, false)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, dim))?;
        let x = x.add(&self.proj.forward(&attn)?)?;

        let y = anima_cuda_ops::native::fused_modulated_rmsnorm_bf16(
            &x,
            self.norm2.weight(),
            None,
            None,
            EPS,
        )?;
        let g = self.ffn_gate.forward(&y)?;
        let u = self.ffn_up.forward(&y)?;
        let dt = u.dtype();
        let u32 = u.to_dtype(DType::F32)?;
        let g32 = g.to_dtype(DType::F32)?;
        let g_sig = g32.sigmoid()?;
        let g_cap = g32
            .affine(0.25, 0.0)?
            .tanh()?
            .affine(4.0, 0.0)?
            .mul(&g_sig)?;
        let u_cap = u32.affine(0.04, 0.0)?.tanh()?.affine(25.0, 0.0)?;
        let act = g_cap.mul(&u_cap)?.to_dtype(dt)?;
        Ok(x.add(&self.ffn_down.forward(&act)?)?)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.norm1 = self.norm1.to_device(dev)?;
        self.norm2 = self.norm2.to_device(dev)?;
        self.q_norm = self.q_norm.to_device(dev)?;
        self.k_norm = self.k_norm.to_device(dev)?;
        self.qkv.move_to_device(dev)?;
        self.proj.move_to_device(dev)?;
        self.ffn_gate.move_to_device(dev)?;
        self.ffn_up.move_to_device(dev)?;
        self.ffn_down.move_to_device(dev)
    }

    fn estimated_bytes(&self) -> usize {
        self.norm1.weight().nbytes()
            + self.norm2.weight().nbytes()
            + self.q_norm.weight().nbytes()
            + self.k_norm.weight().nbytes()
            + self.qkv.estimated_bytes()
            + self.proj.estimated_bytes()
            + self.ffn_gate.estimated_bytes()
            + self.ffn_up.estimated_bytes()
            + self.ffn_down.estimated_bytes()
    }
}

#[derive(Clone)]
struct NativeMossTextEmbedder {
    proj: NativeLinearLayer,
    blocks: Vec<NativeMossTextBlock>,
}

impl NativeMossTextEmbedder {
    fn load(
        vb: &VarPrefix,
        text_dim: usize,
        dim: usize,
        ffn_dim: usize,
        num_heads: usize,
    ) -> Result<Self> {
        let proj = NativeLinearLayer::load_dense(&vb.pp("proj"), text_dim, dim, true)?;
        let b0 = NativeMossTextBlock::load(&vb.pp("blocks.0"), dim, ffn_dim, num_heads)?;
        let b1 = NativeMossTextBlock::load(&vb.pp("blocks.1"), dim, ffn_dim, num_heads)?;
        Ok(Self {
            proj,
            blocks: vec![b0, b1],
        })
    }

    fn forward(&self, context: &Tensor, cos_txt: &Tensor, sin_txt: &Tensor) -> Result<Tensor> {
        let mut x = self.proj.forward(context)?;
        for b in &self.blocks {
            x = b.forward(&x, cos_txt, sin_txt)?;
        }
        Ok(x)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.proj.move_to_device(dev)?;
        for b in &mut self.blocks {
            b.move_to_device(dev)?;
        }
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        self.proj.estimated_bytes()
            + self
                .blocks
                .iter()
                .map(NativeMossTextBlock::estimated_bytes)
                .sum::<usize>()
    }
}

/// Full zero-Candle MOSS-Image DiT running 100% on `anima-tensor` + `anima_cuda_ops::native`,
/// with native pinned host offload and async H2D streaming prefetch.
pub struct NativeMossImageDiT {
    pub config: MossImageConfig,
    video_embedder: NativeLinearLayer,
    text_embedder: NativeMossTextEmbedder,
    time_embed_0: NativeLinearLayer,
    time_embed_2: NativeLinearLayer,
    shared_block_modulation: NativeLinearLayer,
    layers: Vec<NativeMossBlock>,
    final_norm_video: RmsNorm,
    final_linear_video: NativeLinearLayer,
    video_head_modulation: NativeLinearLayer,
    resident_blocks: usize,
}

impl NativeMossImageDiT {
    pub fn from_var_prefix(cfg: MossImageConfig, vb: &VarPrefix) -> Result<Self> {
        let dim = cfg.dim;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            layers.push(NativeMossBlock::load(&vb.pp(format!("layers.{i}")), &cfg)?);
        }
        let resident_blocks = layers.len();
        Ok(Self {
            video_embedder: NativeLinearLayer::load_dense(
                &vb.pp("video_embedder"),
                cfg.latent_channels,
                dim,
                true,
            )?,
            text_embedder: NativeMossTextEmbedder::load(
                &vb.pp("text_embedder"),
                cfg.text_dim,
                dim,
                cfg.ffn_dim,
                cfg.num_heads,
            )?,
            time_embed_0: NativeLinearLayer::load_dense(
                &vb.pp("time_embedding.0"),
                256,
                dim,
                true,
            )?,
            time_embed_2: NativeLinearLayer::load_dense(
                &vb.pp("time_embedding.2"),
                dim,
                dim,
                true,
            )?,
            shared_block_modulation: NativeLinearLayer::load_dense(
                &vb.pp("shared_block_modulation"),
                dim,
                6 * dim,
                true,
            )?,
            layers,
            final_norm_video: RmsNorm::load(&vb.pp("final_norm_video"), dim, EPS)?,
            final_linear_video: NativeLinearLayer::load_dense(
                &vb.pp("final_linear_video"),
                dim,
                cfg.latent_channels,
                false,
            )?,
            video_head_modulation: NativeLinearLayer::load_dense(
                &vb.pp("video_head_modulation"),
                dim,
                2 * dim,
                true,
            )?,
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
        if info.architecture != anima_weights::ModelArchitecture::MossImageDiT {
            anyhow::bail!(
                "expected MossImageDiT checkpoint at {}, got {:?}",
                path.display(),
                info.architecture
            );
        }
        let meta = info
            .moss_meta
            .ok_or_else(|| anyhow::anyhow!("MossImageDiT checkpoint missing moss_meta"))?;
        let cfg = MossImageConfig::from_moss_meta(&meta);
        let ckpt =
            crate::common::native::load_native_checkpoint(path, device, dtype, resident_blocks)?;
        let root = ckpt.var_prefix().pp(meta.prefix.trim_end_matches('.'));
        let mut dit = Self::from_var_prefix(cfg, &root)?;
        if let Some(keep) = resident_blocks {
            dit.configure_resident_blocks(keep, device)?;
        }
        Ok(dit)
    }

    pub fn configure_resident_blocks(&mut self, keep: usize, dev: &Device) -> Result<()> {
        let keep = keep.min(self.layers.len());
        for layer in self.layers.iter_mut().skip(keep) {
            layer.move_to_device(&Device::Cpu)?;
            layer.to_pinned()?;
        }
        for layer in self.layers.iter_mut().take(keep) {
            layer.move_to_device(dev)?;
        }
        self.resident_blocks = keep;
        Ok(())
    }

    pub fn forward_image(
        &self,
        x: &Tensor,
        timestep: &[f32],
        context: &Tensor,
        skip_layers: &[usize],
    ) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let img_len = h * w;
        let text_len = context.dims()[1];
        let dim = self.config.dim;
        let dev = x.device();

        let x_bf = if x.dtype() == DType::BF16 {
            x.clone()
        } else {
            x.to_dtype(DType::BF16)?
        };
        let ctx_bf = if context.dtype() == DType::BF16 {
            context.clone()
        } else {
            context.to_dtype(DType::BF16)?
        };

        let (cos, sin) = native_compute_moss_rope(h, w, text_len, self.config.head_dim(), &dev)?;
        let cos_txt = cos.narrow(1, img_len, text_len)?.contiguous()?;
        let sin_txt = sin.narrow(1, img_len, text_len)?.contiguous()?;

        let t_emb = native_timestep_embedding(timestep, 256, 10_000.0, 1000.0, &dev, DType::BF16)?;
        let vec = self
            .time_embed_2
            .forward(&self.time_embed_0.forward(&t_emb)?.silu()?)?;
        let mod_raw = self.shared_block_modulation.forward(&vec)?;
        let mods: [Tensor; 6] = [
            mod_raw.narrow(1, 0, dim)?.contiguous()?.unsqueeze(1)?,
            mod_raw.narrow(1, dim, dim)?.contiguous()?.unsqueeze(1)?,
            mod_raw
                .narrow(1, 2 * dim, dim)?
                .contiguous()?
                .unsqueeze(1)?,
            mod_raw
                .narrow(1, 3 * dim, dim)?
                .contiguous()?
                .unsqueeze(1)?,
            mod_raw
                .narrow(1, 4 * dim, dim)?
                .contiguous()?
                .unsqueeze(1)?,
            mod_raw
                .narrow(1, 5 * dim, dim)?
                .contiguous()?
                .unsqueeze(1)?,
        ];
        let head_raw = self.video_head_modulation.forward(&vec)?;
        let head_shift = head_raw.narrow(1, 0, dim)?.contiguous()?.unsqueeze(1)?;
        let head_scale = head_raw.narrow(1, dim, dim)?.contiguous()?.unsqueeze(1)?;

        let img_seq = x_bf
            .reshape((b, c, img_len))?
            .permute(&[0, 2, 1])?
            .contiguous()?;
        let img_tok = self.video_embedder.forward(&img_seq)?;
        let txt_tok = self.text_embedder.forward(&ctx_bf, &cos_txt, &sin_txt)?;
        let mut hidden = Tensor::cat(&[&img_tok, &txt_tok], 1)?;

        let ctx_opt = dev.cuda_context();
        for (i, layer) in self.layers.iter().enumerate() {
            if skip_layers.contains(&i) {
                continue;
            }
            if i >= self.resident_blocks
                && let Some(cuda_ctx) = ctx_opt
            {
                let gpu_layer = layer.clone_to_gpu_async(&dev)?;
                cuda_ctx.copy_commit()?;
                cuda_ctx.compute_wait_copy()?;
                hidden = gpu_layer.forward(&hidden, &mods, &cos, &sin)?;
            } else {
                hidden = layer.forward(&hidden, &mods, &cos, &sin)?;
            }
        }

        let img_out = hidden.narrow(1, 0, img_len)?.contiguous()?;
        let normed = anima_cuda_ops::native::fused_modulated_rmsnorm_bf16(
            &img_out,
            self.final_norm_video.weight(),
            Some(&head_scale),
            Some(&head_shift),
            EPS,
        )?;
        let out_seq = self.final_linear_video.forward(&normed)?;
        Ok(out_seq
            .permute(&[0, 2, 1])?
            .contiguous()?
            .reshape((b, c, h, w))?)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.video_embedder.move_to_device(dev)?;
        self.text_embedder.move_to_device(dev)?;
        self.time_embed_0.move_to_device(dev)?;
        self.time_embed_2.move_to_device(dev)?;
        self.shared_block_modulation.move_to_device(dev)?;
        for layer in &mut self.layers {
            layer.move_to_device(dev)?;
        }
        self.final_norm_video = self.final_norm_video.to_device(dev)?;
        self.final_linear_video.move_to_device(dev)?;
        self.video_head_modulation.move_to_device(dev)?;
        self.resident_blocks = if dev.is_cuda() { self.layers.len() } else { 0 };
        Ok(())
    }

    pub fn estimated_bytes(&self) -> usize {
        self.video_embedder.estimated_bytes()
            + self.text_embedder.estimated_bytes()
            + self.time_embed_0.estimated_bytes()
            + self.time_embed_2.estimated_bytes()
            + self.shared_block_modulation.estimated_bytes()
            + self
                .layers
                .iter()
                .map(NativeMossBlock::estimated_bytes)
                .sum::<usize>()
            + self.final_norm_video.weight().nbytes()
            + self.final_linear_video.estimated_bytes()
            + self.video_head_modulation.estimated_bytes()
    }
}

impl anima_core::native::NativeOffloadable for NativeMossImageDiT {
    fn name(&self) -> &str {
        "moss-image"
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

impl anima_core::native::NativeDenoiserModel for NativeMossImageDiT {
    fn name(&self) -> &str {
        "moss-image"
    }

    fn forward(
        &self,
        latent: &Tensor,
        timestep: &[f32],
        cond: &[anima_core::native::NativeConditioningEntry],
        _hooks: &mut anima_core::ForwardHooks,
    ) -> Result<Tensor> {
        let entry = cond.first().ok_or_else(|| {
            anyhow::anyhow!("NativeMossImageDiT requires at least one conditioning")
        })?;
        self.forward_image(latent, timestep, &entry.embeds, &[])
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
    use crate::moss::dit::MossImageDiT;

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

    fn push_lin(
        raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        out_d: usize,
        in_d: usize,
        bias: bool,
        seed: usize,
    ) {
        push_f32(
            raw,
            &format!("{prefix}.weight"),
            vec![out_d, in_d],
            seed,
            0.15,
            0.0,
        );
        if bias {
            push_f32(
                raw,
                &format!("{prefix}.bias"),
                vec![out_d],
                seed + 1,
                0.1,
                0.0,
            );
        }
    }

    fn push_text_block(
        raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        d: usize,
        ffn: usize,
        hd: usize,
        seed: usize,
    ) {
        push_f32(
            raw,
            &format!("{prefix}.norm1.weight"),
            vec![d],
            seed,
            0.25,
            1.0,
        );
        push_f32(
            raw,
            &format!("{prefix}.norm2.weight"),
            vec![d],
            seed + 1,
            0.25,
            1.0,
        );
        push_f32(
            raw,
            &format!("{prefix}.q_norm.weight"),
            vec![hd],
            seed + 2,
            0.25,
            1.0,
        );
        push_f32(
            raw,
            &format!("{prefix}.k_norm.weight"),
            vec![hd],
            seed + 3,
            0.25,
            1.0,
        );
        push_lin(raw, &format!("{prefix}.qkv"), 3 * d, d, true, seed + 4);
        push_lin(raw, &format!("{prefix}.proj"), d, d, true, seed + 6);
        push_lin(raw, &format!("{prefix}.ffn_gate"), ffn, d, true, seed + 8);
        push_lin(raw, &format!("{prefix}.ffn_up"), ffn, d, true, seed + 10);
        push_lin(raw, &format!("{prefix}.ffn_down"), d, ffn, true, seed + 12);
    }

    fn push_layer(
        raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        d: usize,
        ffn: usize,
        hd: usize,
        seed: usize,
    ) {
        push_f32(
            raw,
            &format!("{prefix}.norm1.weight"),
            vec![d],
            seed,
            0.25,
            1.0,
        );
        push_f32(
            raw,
            &format!("{prefix}.norm2.weight"),
            vec![d],
            seed + 1,
            0.25,
            1.0,
        );
        push_f32(
            raw,
            &format!("{prefix}.q_norm.weight"),
            vec![hd],
            seed + 2,
            0.25,
            1.0,
        );
        push_f32(
            raw,
            &format!("{prefix}.k_norm.weight"),
            vec![hd],
            seed + 3,
            0.25,
            1.0,
        );
        push_lin(
            raw,
            &format!("{prefix}.proj.qkv"),
            3 * d,
            d,
            false,
            seed + 4,
        );
        push_lin(raw, &format!("{prefix}.proj.o"), d, d, false, seed + 5);
        push_lin(
            raw,
            &format!("{prefix}.proj.ffn_up_gate"),
            2 * ffn,
            d,
            false,
            seed + 6,
        );
        push_lin(
            raw,
            &format!("{prefix}.proj.ffn_down"),
            d,
            ffn,
            false,
            seed + 7,
        );
    }

    #[test]
    fn parity_native_moss_dit_vs_candle() {
        let cfg = MossImageConfig {
            dim: 128,
            ffn_dim: 256,
            num_heads: 2,
            num_layers: 2,
            text_dim: 64,
            latent_channels: 16,
            fused_qkv: true,
        };
        let (d, ffn, hd) = (cfg.dim, cfg.ffn_dim, cfg.head_dim());
        let mut raw = Vec::new();
        push_lin(&mut raw, "video_embedder", d, cfg.latent_channels, true, 1);
        push_lin(&mut raw, "text_embedder.proj", d, cfg.text_dim, true, 3);
        push_text_block(&mut raw, "text_embedder.blocks.0", d, ffn, hd, 10);
        push_text_block(&mut raw, "text_embedder.blocks.1", d, ffn, hd, 30);
        push_lin(&mut raw, "time_embedding.0", d, 256, true, 50);
        push_lin(&mut raw, "time_embedding.2", d, d, true, 52);
        push_lin(&mut raw, "shared_block_modulation", 6 * d, d, true, 54);
        push_f32(&mut raw, "final_norm_video.weight", vec![d], 56, 0.25, 1.0);
        push_lin(
            &mut raw,
            "final_linear_video",
            cfg.latent_channels,
            d,
            false,
            57,
        );
        push_lin(&mut raw, "video_head_modulation", 2 * d, d, true, 58);
        push_layer(&mut raw, "layers.0", d, ffn, hd, 70);
        push_layer(&mut raw, "layers.1", d, ffn, hd, 90);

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
            "anima_moss_dit_parity_{}.safetensors",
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
        let c_dit =
            MossImageDiT::from_varbuilder(cfg.clone(), c_vb, &c_dev, CDType::BF16).expect("c dit");

        let store = Arc::new(
            WeightStore::from_safetensors_file(&tmp_path, DType::BF16, &a_dev).expect("store"),
        );
        let mut a_dit =
            NativeMossImageDiT::from_var_prefix(cfg, &store.var_prefix()).expect("a dit");

        let x_bf: Vec<bf16> = det(16 * 2 * 3, 120, 0.8, 0.0)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let ctx_bf: Vec<bf16> = det(5 * 64, 121, 0.8, 0.0)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let cx = CTensor::from_vec(x_bf, (1, 16, 2, 3), &c_dev).expect("cx");
        let cctx = CTensor::from_vec(ctx_bf, (1, 5, 64), &c_dev).expect("cctx");
        let ct = CTensor::from_slice(&[0.5f32], 1, &c_dev).expect("ct");

        let ax = Tensor::from_candle(&cx, Some(&ctx)).expect("ax");
        let actx = Tensor::from_candle(&cctx, Some(&ctx)).expect("actx");

        let cy = c_dit.forward_image(&cx, &ct, &cctx, &[]).expect("c fwd");
        let ay = a_dit
            .forward_image(&ax, &[0.5f32], &actx, &[])
            .expect("a fwd");

        let cv = cy.flatten_all().expect("cf").to_vec1::<bf16>().expect("cv");
        let av = ay.to_vec1::<bf16>().expect("av");
        let max_diff = cv
            .iter()
            .zip(av.iter())
            .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
            .fold(0.0f32, f32::max);
        let mean_diff: f32 = cv
            .iter()
            .zip(av.iter())
            .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
            .sum::<f32>()
            / (cv.len() as f32);
        let max_mag = cv.iter().map(|x| x.to_f32().abs()).fold(0.0f32, f32::max);
        assert!(
            max_diff <= 5e-2 && mean_diff <= 1.5e-2,
            "NativeMossImageDiT parity max_diff={max_diff}, mean_diff={mean_diff}, max_mag={max_mag}"
        );

        // Verify native pinned async streaming offload is bit-exact vs all-GPU execution.
        a_dit
            .configure_resident_blocks(1, &a_dev)
            .expect("configure offload");
        let ay_stream = a_dit
            .forward_image(&ax, &[0.5f32], &actx, &[])
            .expect("stream fwd");
        assert_eq!(
            ay_stream.to_vec1::<bf16>().expect("stream vec"),
            av,
            "NativeMossImageDiT streaming offload mismatch"
        );

        let _ = std::fs::remove_file(&tmp_path);
    }
}
