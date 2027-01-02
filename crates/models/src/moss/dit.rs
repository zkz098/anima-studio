use std::path::Path;

use anima_core::{ConditioningEntry, DenoiserModel, ForwardHooks, Offloadable};
use anima_weights::{LoraPatch, ModelArchitecture, MossModelMeta, inspect_safetensors};
use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Linear, Module, RmsNorm, VarBuilder};

use crate::common::{LinearLayer, NativeQuantWeights, load_native_blackwell_weights_ex};

#[derive(Debug, Clone)]
pub struct MossImageConfig {
    pub dim: usize,
    pub ffn_dim: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub text_dim: usize,
    pub latent_channels: usize,
    pub fused_qkv: bool,
}

impl MossImageConfig {
    pub fn from_moss_meta(meta: &MossModelMeta) -> Self {
        Self {
            dim: meta.dim,
            ffn_dim: meta.ffn_dim,
            num_heads: meta.num_heads,
            num_layers: meta.num_layers,
            text_dim: meta.text_dim,
            latent_channels: meta.latent_channels,
            fused_qkv: meta.fused_qkv,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.dim / self.num_heads
    }
}

use super::dit_ops::{
    EPS, compute_moss_rope, modulated_rms_norm, rms_norm_weight, run_moss_attention, situ,
    timestep_embedding,
};

fn load_dense_linear(vb: VarBuilder, in_dim: usize, out_dim: usize, bias: bool) -> Result<Linear> {
    let w = vb.get((out_dim, in_dim), "weight")?;
    let b = if bias {
        vb.get(out_dim, "bias").ok()
    } else {
        None
    };
    Ok(Linear::new(w, b))
}

fn load_linear_layer(
    vb: VarBuilder,
    in_dim: usize,
    out_dim: usize,
    quant: Option<&NativeQuantWeights>,
    full_key: &str,
) -> Result<LinearLayer> {
    if let Some(q) = quant
        && let Some(layer) = q.layers.get(full_key)
    {
        return Ok(layer.clone());
    }
    Ok(LinearLayer::Dense(load_dense_linear(
        vb, in_dim, out_dim, false,
    )?))
}

fn load_rms_norm(vb: VarBuilder, dim: usize) -> Result<RmsNorm> {
    Ok(RmsNorm::new(vb.get(dim, "weight")?, EPS))
}

fn linear_to_device(l: &mut Linear, dev: &Device) -> Result<()> {
    let w = l.weight().to_device(dev)?;
    let b = match l.bias() {
        Some(b) => Some(b.to_device(dev)?),
        None => None,
    };
    *l = Linear::new(w, b);
    Ok(())
}

fn rms_to_device(r: &mut RmsNorm, dev: &Device) -> Result<()> {
    let w = r.weight().to_device(dev)?;
    *r = RmsNorm::new(w, EPS);
    Ok(())
}

fn lin_bytes(l: &Linear) -> usize {
    let wb = l.weight().elem_count() * l.weight().dtype().size_in_bytes();
    let bb = l
        .bias()
        .map(|b| b.elem_count() * b.dtype().size_in_bytes())
        .unwrap_or(0);
    wb + bb
}

fn rms_bytes(r: &RmsNorm) -> usize {
    r.weight().elem_count() * r.weight().dtype().size_in_bytes()
}

fn apply_linear_3d(l: &Linear, x: &Tensor) -> Result<Tensor> {
    Ok(l.forward(x)?)
}

#[derive(Debug, Clone)]
struct MossTextBlock {
    num_heads: usize,
    norm1: RmsNorm,
    norm2: RmsNorm,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    qkv: Linear,
    proj: Linear,
    ffn_gate: Linear,
    ffn_up: Linear,
    ffn_down: Linear,
}

impl MossTextBlock {
    fn load(vb: VarBuilder, dim: usize, ffn_dim: usize, num_heads: usize) -> Result<Self> {
        let head_dim = dim / num_heads;
        Ok(Self {
            num_heads,
            norm1: load_rms_norm(vb.pp("norm1"), dim)?,
            norm2: load_rms_norm(vb.pp("norm2"), dim)?,
            q_norm: load_rms_norm(vb.pp("q_norm"), head_dim)?,
            k_norm: load_rms_norm(vb.pp("k_norm"), head_dim)?,
            qkv: load_dense_linear(vb.pp("qkv"), dim, 3 * dim, true)?,
            proj: load_dense_linear(vb.pp("proj"), dim, dim, true)?,
            ffn_gate: load_dense_linear(vb.pp("ffn_gate"), dim, ffn_dim, true)?,
            ffn_up: load_dense_linear(vb.pp("ffn_up"), dim, ffn_dim, true)?,
            ffn_down: load_dense_linear(vb.pp("ffn_down"), ffn_dim, dim, true)?,
        })
    }

    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let h = rms_norm_weight(x, self.norm1.weight(), EPS)?;
        let qkv = apply_linear_3d(&self.qkv, &h)?;
        let dim = h.dims()[2];
        let q = qkv.narrow(2, 0, dim)?;
        let k = qkv.narrow(2, dim, dim)?;
        let v = qkv.narrow(2, 2 * dim, dim)?;
        let attn = run_moss_attention(
            &q,
            &k,
            &v,
            &self.q_norm,
            &self.k_norm,
            cos,
            sin,
            self.num_heads,
        )?;
        let x = (x + apply_linear_3d(&self.proj, &attn)?)?;
        let y = rms_norm_weight(&x, self.norm2.weight(), EPS)?;
        let g = apply_linear_3d(&self.ffn_gate, &y)?;
        let u = apply_linear_3d(&self.ffn_up, &y)?;
        let act = situ(&u, &g)?;
        Ok((x + apply_linear_3d(&self.ffn_down, &act)?)?)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        rms_to_device(&mut self.norm1, dev)?;
        rms_to_device(&mut self.norm2, dev)?;
        rms_to_device(&mut self.q_norm, dev)?;
        rms_to_device(&mut self.k_norm, dev)?;
        linear_to_device(&mut self.qkv, dev)?;
        linear_to_device(&mut self.proj, dev)?;
        linear_to_device(&mut self.ffn_gate, dev)?;
        linear_to_device(&mut self.ffn_up, dev)?;
        linear_to_device(&mut self.ffn_down, dev)?;
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        rms_bytes(&self.norm1)
            + rms_bytes(&self.norm2)
            + rms_bytes(&self.q_norm)
            + rms_bytes(&self.k_norm)
            + lin_bytes(&self.qkv)
            + lin_bytes(&self.proj)
            + lin_bytes(&self.ffn_gate)
            + lin_bytes(&self.ffn_up)
            + lin_bytes(&self.ffn_down)
    }
}

#[derive(Debug, Clone)]
struct MossTextEmbedder {
    proj: Linear,
    blocks: Vec<MossTextBlock>,
}

impl MossTextEmbedder {
    fn load(
        vb: VarBuilder,
        text_dim: usize,
        dim: usize,
        ffn_dim: usize,
        num_heads: usize,
    ) -> Result<Self> {
        let proj = load_dense_linear(vb.pp("proj"), text_dim, dim, true)?;
        let b0 = MossTextBlock::load(vb.pp("blocks.0"), dim, ffn_dim, num_heads)?;
        let b1 = MossTextBlock::load(vb.pp("blocks.1"), dim, ffn_dim, num_heads)?;
        Ok(Self {
            proj,
            blocks: vec![b0, b1],
        })
    }

    fn forward(&self, context: &Tensor, cos_txt: &Tensor, sin_txt: &Tensor) -> Result<Tensor> {
        let mut x = apply_linear_3d(&self.proj, context)?;
        for b in &self.blocks {
            x = b.forward(&x, cos_txt, sin_txt)?;
        }
        Ok(x)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        linear_to_device(&mut self.proj, dev)?;
        for b in &mut self.blocks {
            b.move_to_device(dev)?;
        }
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        lin_bytes(&self.proj)
            + self
                .blocks
                .iter()
                .map(MossTextBlock::estimated_bytes)
                .sum::<usize>()
    }
}

#[derive(Debug, Clone)]
enum MossQkv {
    Fused(LinearLayer),
    Separate {
        q: LinearLayer,
        k: LinearLayer,
        v: LinearLayer,
    },
}

impl MossQkv {
    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        match self {
            MossQkv::Fused(l) => Ok(l.move_to_device(dev)?),
            MossQkv::Separate { q, k, v } => {
                q.move_to_device(dev)?;
                k.move_to_device(dev)?;
                Ok(v.move_to_device(dev)?)
            }
        }
    }

    fn estimated_bytes(&self) -> usize {
        match self {
            MossQkv::Fused(l) => l.estimated_bytes(),
            MossQkv::Separate { q, k, v } => {
                q.estimated_bytes() + k.estimated_bytes() + v.estimated_bytes()
            }
        }
    }

    fn is_on_gpu(&self) -> bool {
        match self {
            MossQkv::Fused(l) => l.is_on_gpu(),
            MossQkv::Separate { q, .. } => q.is_on_gpu(),
        }
    }
}

#[derive(Debug, Clone)]
struct MossBlock {
    num_heads: usize,
    dim: usize,
    ffn_dim: usize,
    norm1: RmsNorm,
    norm2: RmsNorm,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    qkv: MossQkv,
    o: LinearLayer,
    ffn_up_gate: LinearLayer,
    ffn_down: LinearLayer,
}

impl MossBlock {
    fn load(
        vb: VarBuilder,
        full_prefix: &str,
        cfg: &MossImageConfig,
        quant: Option<&NativeQuantWeights>,
    ) -> Result<Self> {
        let dim = cfg.dim;
        let ffn_dim = cfg.ffn_dim;
        let head_dim = cfg.head_dim();
        let proj_vb = vb.pp("proj");
        let qkv = if cfg.fused_qkv {
            MossQkv::Fused(load_linear_layer(
                proj_vb.pp("qkv"),
                dim,
                3 * dim,
                quant,
                &format!("{full_prefix}proj.qkv"),
            )?)
        } else {
            MossQkv::Separate {
                q: load_linear_layer(
                    proj_vb.pp("q"),
                    dim,
                    dim,
                    quant,
                    &format!("{full_prefix}proj.q"),
                )?,
                k: load_linear_layer(
                    proj_vb.pp("k"),
                    dim,
                    dim,
                    quant,
                    &format!("{full_prefix}proj.k"),
                )?,
                v: load_linear_layer(
                    proj_vb.pp("v"),
                    dim,
                    dim,
                    quant,
                    &format!("{full_prefix}proj.v"),
                )?,
            }
        };
        Ok(Self {
            num_heads: cfg.num_heads,
            dim,
            ffn_dim,
            norm1: load_rms_norm(vb.pp("norm1"), dim)?,
            norm2: load_rms_norm(vb.pp("norm2"), dim)?,
            q_norm: load_rms_norm(vb.pp("q_norm"), head_dim)?,
            k_norm: load_rms_norm(vb.pp("k_norm"), head_dim)?,
            qkv,
            o: load_linear_layer(
                proj_vb.pp("o"),
                dim,
                dim,
                quant,
                &format!("{full_prefix}proj.o"),
            )?,
            ffn_up_gate: load_linear_layer(
                proj_vb.pp("ffn_up_gate"),
                dim,
                2 * ffn_dim,
                quant,
                &format!("{full_prefix}proj.ffn_up_gate"),
            )?,
            ffn_down: load_linear_layer(
                proj_vb.pp("ffn_down"),
                ffn_dim,
                dim,
                quant,
                &format!("{full_prefix}proj.ffn_down"),
            )?,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        mods: &[Tensor; 6],
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let y = modulated_rms_norm(x, &self.norm1, &mods[1], &mods[0])?;
        let (q, k, v) = match &self.qkv {
            MossQkv::Fused(l) => {
                let qkv = l.forward(&y)?;
                (
                    qkv.narrow(2, 0, self.dim)?,
                    qkv.narrow(2, self.dim, self.dim)?,
                    qkv.narrow(2, 2 * self.dim, self.dim)?,
                )
            }
            MossQkv::Separate { q, k, v } => (q.forward(&y)?, k.forward(&y)?, v.forward(&y)?),
        };
        let attn_out = run_moss_attention(
            &q,
            &k,
            &v,
            &self.q_norm,
            &self.k_norm,
            cos,
            sin,
            self.num_heads,
        )?;
        let o_out = self.o.forward(&attn_out)?;
        let x = (x + o_out.broadcast_mul(&mods[2])?)?;

        let y2 = modulated_rms_norm(&x, &self.norm2, &mods[4], &mods[3])?;
        let ug = self.ffn_up_gate.forward(&y2)?;
        let hidden = ug.narrow(2, 0, self.ffn_dim)?;
        let gate = ug.narrow(2, self.ffn_dim, self.ffn_dim)?;
        let act = situ(&hidden, &gate)?;
        let ffn_out = self.ffn_down.forward(&act)?;
        Ok((x + ffn_out.broadcast_mul(&mods[5])?)?)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        rms_to_device(&mut self.norm1, dev)?;
        rms_to_device(&mut self.norm2, dev)?;
        rms_to_device(&mut self.q_norm, dev)?;
        rms_to_device(&mut self.k_norm, dev)?;
        self.qkv.move_to_device(dev)?;
        self.o.move_to_device(dev)?;
        self.ffn_up_gate.move_to_device(dev)?;
        self.ffn_down.move_to_device(dev)?;
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        rms_bytes(&self.norm1)
            + rms_bytes(&self.norm2)
            + rms_bytes(&self.q_norm)
            + rms_bytes(&self.k_norm)
            + self.qkv.estimated_bytes()
            + self.o.estimated_bytes()
            + self.ffn_up_gate.estimated_bytes()
            + self.ffn_down.estimated_bytes()
    }

    fn is_on_gpu(&self) -> bool {
        self.qkv.is_on_gpu()
    }
}

/// MOSS-Image 5B single-stream Diffusion Transformer matching `comfy/ldm/moss_image/model.py`.
#[derive(Debug, Clone)]
pub struct MossImageDiT {
    pub config: MossImageConfig,
    video_embedder: Linear,
    text_embedder: MossTextEmbedder,
    time_embed_0: Linear,
    time_embed_2: Linear,
    shared_block_modulation: Linear,
    layers: Vec<MossBlock>,
    final_norm_video: RmsNorm,
    final_linear_video: Linear,
    video_head_modulation: Linear,
    compute_device: Device,
    compute_dtype: DType,
}

impl MossImageDiT {
    pub fn load(
        path: &Path,
        _patches: &[LoraPatch],
        device: &Device,
        dtype: DType,
        resident_blocks: Option<usize>,
    ) -> Result<Self> {
        let info = inspect_safetensors(path, "diffusion_models")?;
        if info.architecture != ModelArchitecture::MossImageDiT {
            bail!(
                "expected MossImageDiT checkpoint at {}, got {:?}",
                path.display(),
                info.architecture
            );
        }
        let meta = info
            .moss_meta
            .context("MossImageDiT checkpoint missing moss_meta")?;
        let cfg = MossImageConfig::from_moss_meta(&meta);
        let prefix = meta.prefix.as_str();

        let (dense_gpu, dense_cpu, quant_store) =
            load_native_blackwell_weights_ex(path, device, dtype, resident_blocks)?;
        let vb_gpu = VarBuilder::from_tensors(dense_gpu, dtype, device);
        let vb_cpu = VarBuilder::from_tensors(dense_cpu, dtype, &Device::Cpu);
        let root_gpu = if prefix.is_empty() {
            vb_gpu.clone()
        } else {
            vb_gpu.pp(prefix.trim_end_matches('.'))
        };
        let root_cpu = if prefix.is_empty() {
            vb_cpu.clone()
        } else {
            vb_cpu.pp(prefix.trim_end_matches('.'))
        };

        let dim = cfg.dim;
        let video_embedder = load_dense_linear(
            root_gpu.pp("video_embedder"),
            cfg.latent_channels,
            dim,
            true,
        )?;
        let text_embedder = MossTextEmbedder::load(
            root_gpu.pp("text_embedder"),
            cfg.text_dim,
            dim,
            cfg.ffn_dim,
            cfg.num_heads,
        )?;
        let time_embed_0 = load_dense_linear(root_gpu.pp("time_embedding.0"), 256, dim, true)?;
        let time_embed_2 = load_dense_linear(root_gpu.pp("time_embedding.2"), dim, dim, true)?;
        let shared_block_modulation =
            load_dense_linear(root_gpu.pp("shared_block_modulation"), dim, 6 * dim, true)?;
        let final_norm_video = load_rms_norm(root_gpu.pp("final_norm_video"), dim)?;
        let final_linear_video = load_dense_linear(
            root_gpu.pp("final_linear_video"),
            dim,
            cfg.latent_channels,
            false,
        )?;
        let video_head_modulation =
            load_dense_linear(root_gpu.pp("video_head_modulation"), dim, 2 * dim, true)?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let on_cpu = resident_blocks.is_some_and(|keep| i >= keep) && device.is_cuda();
            let block_vb = if on_cpu {
                root_cpu.pp(format!("layers.{i}"))
            } else {
                root_gpu.pp(format!("layers.{i}"))
            };
            let full_prefix = format!("{prefix}layers.{i}.");
            layers.push(MossBlock::load(
                block_vb,
                &full_prefix,
                &cfg,
                Some(&quant_store),
            )?);
        }

        Ok(Self {
            config: cfg,
            video_embedder,
            text_embedder,
            time_embed_0,
            time_embed_2,
            shared_block_modulation,
            layers,
            final_norm_video,
            final_linear_video,
            video_head_modulation,
            compute_device: device.clone(),
            compute_dtype: dtype,
        })
    }

    pub fn total_block_count(&self) -> usize {
        self.layers.len()
    }

    pub fn all_blocks_on_gpu(&self) -> bool {
        self.layers.iter().all(MossBlock::is_on_gpu)
    }

    pub fn gpu_block_count(&self) -> usize {
        self.layers.iter().filter(|b| b.is_on_gpu()).count()
    }

    pub fn estimated_block_bytes(&self) -> usize {
        self.layers
            .first()
            .map(MossBlock::estimated_bytes)
            .unwrap_or(0)
    }

    pub fn load_all_blocks_to_gpu(&mut self, device: &Device) -> Result<()> {
        for layer in &mut self.layers {
            if !layer.is_on_gpu() {
                layer.move_to_device(device)?;
            }
        }
        Ok(())
    }

    pub fn offload_blocks_from(&mut self, start_idx: usize) -> Result<()> {
        for layer in self.layers.iter_mut().skip(start_idx) {
            if layer.is_on_gpu() {
                layer.move_to_device(&Device::Cpu)?;
            }
        }
        Ok(())
    }

    /// Forward pass matching `MOSSImage._forward(x, timestep, context)`:
    /// - `x`: `[B, 128, H, W]`
    /// - `timestep`: `[B]` (flow sigma in `[0, 1]`; multiplied by 1000 inside `timestep_embedding`)
    /// - `context`: `[B, text_len, text_dim]`
    /// - `skip_layers`: optional layer indices to skip (e.g. `&[22]` for SLG)
    pub fn forward_image(
        &self,
        x: &Tensor,
        timestep: &Tensor,
        context: &Tensor,
        skip_layers: &[usize],
    ) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let img_len = h * w;
        let text_len = context.dims()[1];
        let x_in = x.to_dtype(self.compute_dtype)?;
        let ctx_in = context.to_dtype(self.compute_dtype)?;
        let dim = self.config.dim;

        let (cos, sin) = compute_moss_rope(h, w, text_len, self.config.head_dim(), x_in.device())?;
        let cos_txt = cos.i((.., img_len..img_len + text_len, .., ..))?;
        let sin_txt = sin.i((.., img_len..img_len + text_len, .., ..))?;

        let t_emb = timestep_embedding(timestep, 256, self.compute_dtype)?;
        let vec = self
            .time_embed_2
            .forward(&self.time_embed_0.forward(&t_emb)?.silu()?)?;
        let mod_raw = self.shared_block_modulation.forward(&vec)?; // [B, 6*dim]
        let mods: [Tensor; 6] = [
            mod_raw.narrow(1, 0, dim)?.unsqueeze(1)?,
            mod_raw.narrow(1, dim, dim)?.unsqueeze(1)?,
            mod_raw.narrow(1, 2 * dim, dim)?.unsqueeze(1)?,
            mod_raw.narrow(1, 3 * dim, dim)?.unsqueeze(1)?,
            mod_raw.narrow(1, 4 * dim, dim)?.unsqueeze(1)?,
            mod_raw.narrow(1, 5 * dim, dim)?.unsqueeze(1)?,
        ];
        let head_raw = self.video_head_modulation.forward(&vec)?; // [B, 2*dim]
        let head_shift = head_raw.narrow(1, 0, dim)?.unsqueeze(1)?;
        let head_scale = head_raw.narrow(1, dim, dim)?.unsqueeze(1)?;

        let img_seq = x_in
            .reshape((b, c, img_len))?
            .permute([0, 2, 1])?
            .contiguous()?;
        let img_tok = apply_linear_3d(&self.video_embedder, &img_seq)?;
        let txt_tok = self.text_embedder.forward(&ctx_in, &cos_txt, &sin_txt)?;
        let mut hidden = Tensor::cat(&[&img_tok, &txt_tok], 1)?;

        let needs_stream = !self.all_blocks_on_gpu() && self.compute_device.is_cuda();
        for (i, layer) in self.layers.iter().enumerate() {
            if skip_layers.contains(&i) {
                continue;
            }
            if needs_stream && !layer.is_on_gpu() {
                let mut temp = layer.clone();
                temp.move_to_device(&self.compute_device)?;
                hidden = temp.forward(&hidden, &mods, &cos, &sin)?;
            } else {
                hidden = layer.forward(&hidden, &mods, &cos, &sin)?;
            }
        }

        let img_out = hidden.narrow(1, 0, img_len)?;
        let normed =
            modulated_rms_norm(&img_out, &self.final_norm_video, &head_scale, &head_shift)?;
        let out_seq = apply_linear_3d(&self.final_linear_video, &normed)?;
        Ok(out_seq
            .permute([0, 2, 1])?
            .contiguous()?
            .reshape((b, c, h, w))?)
    }
}

impl Offloadable for MossImageDiT {
    fn name(&self) -> &str {
        "moss-image-dit"
    }

    fn estimated_bytes(&self) -> usize {
        lin_bytes(&self.video_embedder)
            + self.text_embedder.estimated_bytes()
            + lin_bytes(&self.time_embed_0)
            + lin_bytes(&self.time_embed_2)
            + lin_bytes(&self.shared_block_modulation)
            + self
                .layers
                .iter()
                .map(MossBlock::estimated_bytes)
                .sum::<usize>()
            + rms_bytes(&self.final_norm_video)
            + lin_bytes(&self.final_linear_video)
            + lin_bytes(&self.video_head_modulation)
    }

    fn is_on_gpu(&self) -> bool {
        self.video_embedder.weight().device().is_cuda()
    }

    fn move_to_device(&mut self, device: &Device) -> Result<()> {
        linear_to_device(&mut self.video_embedder, device)?;
        self.text_embedder.move_to_device(device)?;
        linear_to_device(&mut self.time_embed_0, device)?;
        linear_to_device(&mut self.time_embed_2, device)?;
        linear_to_device(&mut self.shared_block_modulation, device)?;
        for layer in &mut self.layers {
            layer.move_to_device(device)?;
        }
        rms_to_device(&mut self.final_norm_video, device)?;
        linear_to_device(&mut self.final_linear_video, device)?;
        linear_to_device(&mut self.video_head_modulation, device)?;
        Ok(())
    }
}

impl DenoiserModel for MossImageDiT {
    fn name(&self) -> &str {
        "moss-image-dit"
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
            .context("MossImageDiT::forward requires at least one ConditioningEntry")?;
        self.forward_image(latent, timestep, &entry.embeds, &[])
    }
}
