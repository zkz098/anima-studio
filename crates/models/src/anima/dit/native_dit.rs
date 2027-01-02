use anima_tensor::nn::RmsNorm;
use anima_tensor::{DType, Device, Tensor, VarPrefix};
use anyhow::{Result, bail};

use super::AnimaConfig;
use super::native_adapter::NativeLLMAdapter;
use super::native_block::{NativeAnimaDiTBlock, NativeAnimaFinalLayer};
use crate::common::native::NativeLinearLayer;

const NORM_EPS: f32 = 1e-6;
const BASE_FPS: f64 = 24.0;

/// Cross-attention conditioning tensor guaranteed to have passed through
/// `NativeAnimaDiT::preprocess_text_embeds` or `NativeAnimaDiT::prepare_conditioning`.
///
/// Keeping the inner `Tensor` private prevents callers at compile time from
/// passing raw Qwen3-0.6B embeddings (which share the 1024-dim width of Anima's
/// cross-attention) directly into `NativeAnimaDiT::forward_video*` without
/// running `NativeLLMAdapter`.
#[derive(Debug, Clone)]
pub struct AnimaContext(Tensor);

impl AnimaContext {
    /// Read-only view of the underlying `[B, seq, crossattn_emb_channels]` tensor.
    pub fn tensor(&self) -> &Tensor {
        &self.0
    }

    /// Concatenate multiple validated contexts along the batch dimension (e.g. for batched CFG).
    pub fn cat_batch(contexts: &[&Self]) -> Result<Self> {
        let tensors: Vec<&Tensor> = contexts.iter().map(|c| &c.0).collect();
        Ok(Self(Tensor::cat(&tensors, 0)?))
    }
}

/// Zero-Candle timestep embedding MLP matching `block::TimestepEmbedding`.
#[derive(Clone)]
pub struct NativeTimestepEmbedding {
    pub linear_1: NativeLinearLayer,
    pub linear_2: NativeLinearLayer,
}

impl NativeTimestepEmbedding {
    pub fn load(in_channels: usize, vb: &VarPrefix) -> Result<Self> {
        Ok(Self {
            linear_1: NativeLinearLayer::load_dense(
                &vb.pp("linear_1"),
                in_channels,
                in_channels,
                false,
            )?,
            linear_2: NativeLinearLayer::load_dense(
                &vb.pp("linear_2"),
                in_channels,
                3 * in_channels,
                false,
            )?,
        })
    }

    pub fn forward(&self, sample: &Tensor) -> Result<(Tensor, Tensor)> {
        let h = self.linear_1.forward(sample)?.silu()?;
        let adaln_lora = self.linear_2.forward(&h)?;
        Ok((sample.clone(), adaln_lora))
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.linear_1.move_to_device(dev)?;
        self.linear_2.move_to_device(dev)
    }

    pub fn estimated_bytes(&self) -> usize {
        self.linear_1.estimated_bytes() + self.linear_2.estimated_bytes()
    }
}

/// Zero-Candle 3D video/image split-half RoPE table matching `VideoRopePosition3DEmb::generate_cos_sin`.
/// Returns `(cos, sin)` shaped `[1, 1, t * h * w, head_dim]` in `BF16`.
pub fn native_video_rope_3d(
    cfg: &AnimaConfig,
    t: usize,
    h: usize,
    w: usize,
    fps: Option<f64>,
    dev: &Device,
) -> Result<(Tensor, Tensor)> {
    let head_dim = cfg.model_channels / cfg.num_heads;
    let dim_h = head_dim / 6 * 2;
    let dim_w = dim_h;
    let dim_t = head_dim - 2 * dim_h;
    let h_ntk = cfg
        .rope_h_extrapolation_ratio
        .powf(dim_h as f64 / (dim_h - 2) as f64);
    let w_ntk = cfg
        .rope_w_extrapolation_ratio
        .powf(dim_w as f64 / (dim_w - 2) as f64);
    let t_ntk = cfg
        .rope_t_extrapolation_ratio
        .powf(dim_t as f64 / (dim_t - 2) as f64);

    let t_freqs: Vec<f32> = (0..(dim_t / 2))
        .map(|i| (1.0 / (10000.0 * t_ntk).powf((2 * i) as f64 / dim_t as f64)) as f32)
        .collect();
    let h_freqs: Vec<f32> = (0..(dim_h / 2))
        .map(|i| (1.0 / (10000.0 * h_ntk).powf((2 * i) as f64 / dim_h as f64)) as f32)
        .collect();
    let w_freqs: Vec<f32> = (0..(dim_w / 2))
        .map(|i| (1.0 / (10000.0 * w_ntk).powf((2 * i) as f64 / dim_w as f64)) as f32)
        .collect();

    let seq_len = t * h * w;
    let half_dim = head_dim / 2;
    let mut cos_vals = Vec::with_capacity(seq_len * head_dim);
    let mut sin_vals = Vec::with_capacity(seq_len * head_dim);
    let t_scale = match (fps, cfg.rope_enable_fps_modulation) {
        (Some(f), true) if f > 0.0 => BASE_FPS / f,
        _ => 1.0,
    };

    let mut c_half = Vec::with_capacity(half_dim);
    let mut s_half = Vec::with_capacity(half_dim);
    for ti in 0..t {
        let t_pos = (ti as f64 * t_scale) as f32;
        for hi in 0..h {
            let h_pos = hi as f32;
            for wi in 0..w {
                let w_pos = wi as f32;
                c_half.clear();
                s_half.clear();
                for &f in &t_freqs {
                    let ang = t_pos * f;
                    c_half.push(ang.cos());
                    s_half.push(ang.sin());
                }
                for &f in &h_freqs {
                    let ang = h_pos * f;
                    c_half.push(ang.cos());
                    s_half.push(ang.sin());
                }
                for &f in &w_freqs {
                    let ang = w_pos * f;
                    c_half.push(ang.cos());
                    s_half.push(ang.sin());
                }
                cos_vals.extend_from_slice(&c_half);
                cos_vals.extend_from_slice(&c_half);
                sin_vals.extend_from_slice(&s_half);
                sin_vals.extend_from_slice(&s_half);
            }
        }
    }

    let cos =
        Tensor::from_slice(&cos_vals, (1, 1, seq_len, head_dim), dev)?.to_dtype(DType::BF16)?;
    let sin =
        Tensor::from_slice(&sin_vals, (1, 1, seq_len, head_dim), dev)?.to_dtype(DType::BF16)?;
    Ok((cos, sin))
}

/// Precomputed per-run GPU constants reused across denoising steps (CUDA Graph safe).
#[derive(Clone)]
pub struct NativeAnimaRunCache {
    pub rope: (Tensor, Tensor),
    pub padding_mask: Option<Tensor>,
    pub cross_kv: Vec<(Tensor, Tensor)>,
}

/// Full zero-Candle Anima DiT running 100% on `anima-tensor` + `anima_cuda_ops::native`.
pub struct NativeAnimaDiT {
    pub cfg: AnimaConfig,
    llm_adapter: Option<NativeLLMAdapter>,
    x_embedder: NativeLinearLayer,
    t_embedder: NativeTimestepEmbedding,
    t_embedding_norm: RmsNorm,
    blocks: Vec<NativeAnimaDiTBlock>,
    final_layer: NativeAnimaFinalLayer,
    sin_freqs: Vec<f32>,
}

impl NativeAnimaDiT {
    pub fn from_var_prefix(cfg: AnimaConfig, vb: &VarPrefix) -> Result<Self> {
        Self::from_var_prefix_with_quant(cfg, vb, None, "")
    }

    pub fn from_var_prefix_with_quant(
        cfg: AnimaConfig,
        vb: &VarPrefix,
        quant: Option<&std::collections::HashMap<String, NativeLinearLayer>>,
        prefix: &str,
    ) -> Result<Self> {
        let in_ch = cfg.in_channels + usize::from(cfg.concat_padding_mask);
        let patch_dim = in_ch * cfg.patch_spatial * cfg.patch_spatial * cfg.patch_temporal;
        let d = cfg.model_channels;

        let x_embedder =
            NativeLinearLayer::load_dense(&vb.pp("x_embedder.proj.1"), patch_dim, d, false)?;
        let t_embedder = NativeTimestepEmbedding::load(d, &vb.pp("t_embedder.1"))?;
        let t_embedding_norm = RmsNorm::load(&vb.pp("t_embedding_norm"), d, NORM_EPS)?;

        let mut blocks = Vec::with_capacity(cfg.num_blocks);
        for i in 0..cfg.num_blocks {
            blocks.push(NativeAnimaDiTBlock::load_with_quant(
                &cfg,
                &vb.pp(format!("blocks.{i}")),
                quant,
                &format!("{prefix}blocks.{i}."),
            )?);
        }
        let final_layer = NativeAnimaFinalLayer::load(&cfg, &vb.pp("final_layer"))?;
        let adapter_vb = vb.pp("llm_adapter");
        let llm_adapter = if adapter_vb.contains_tensor("embed.weight") {
            Some(NativeLLMAdapter::load(cfg.adapter.clone(), &adapter_vb)?)
        } else {
            None
        };

        let half_dim = d / 2;
        let log_10000 = -(10000.0f64.ln());
        let sin_freqs = (0..half_dim)
            .map(|i| (log_10000 * (i as f64 / half_dim as f64)).exp() as f32)
            .collect();

        Ok(Self {
            cfg,
            llm_adapter,
            x_embedder,
            t_embedder,
            t_embedding_norm,
            blocks,
            final_layer,
            sin_freqs,
        })
    }

    pub fn has_llm_adapter(&self) -> bool {
        self.llm_adapter.is_some()
    }

    pub fn preprocess_text_embeds(
        &self,
        qwen_embeds: &Tensor,
        t5_ids: &[u32],
        t5_weights: Option<&[f32]>,
    ) -> Result<AnimaContext> {
        let adapted = match &self.llm_adapter {
            Some(adapter) => adapter.preprocess_text_embeds(qwen_embeds, t5_ids, t5_weights)?,
            None => qwen_embeds.clone(),
        };
        Ok(AnimaContext(adapted))
    }

    /// Convert a `NativeConditioningEntry` into a validated `AnimaContext`,
    /// failing fast if the checkpoint contains an `LLMAdapter` but `t5xxl_ids`
    /// is missing (preventing silent pass-through of raw Qwen3 embeddings).
    pub fn prepare_conditioning(
        &self,
        entry: &anima_core::native::NativeConditioningEntry,
        device: &Device,
    ) -> Result<AnimaContext> {
        let embeds = entry.embeds.to_device(device)?.to_dtype(DType::BF16)?;
        if let Some(ids_t) = &entry.t5xxl_ids {
            let t5_ids = ids_t.to_device(&Device::Cpu)?.to_vec1::<u32>()?;
            let t5_weights = entry
                .t5xxl_weights
                .as_ref()
                .map(|w| -> Result<Vec<f32>> {
                    Ok(w.to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?
                        .to_vec1::<f32>()?)
                })
                .transpose()?;
            return self.preprocess_text_embeds(&embeds, &t5_ids, t5_weights.as_deref());
        }
        if self.has_llm_adapter() {
            bail!(
                "Anima DiT checkpoint requires LLMAdapter preprocessing, but ConditioningEntry \
                 is missing `t5xxl_ids` (encode prompts via `anima_models::anima::encode_anima_prompt`)"
            );
        }
        Ok(AnimaContext(embeds))
    }

    pub fn load(
        path: &std::path::Path,
        device: &Device,
        dtype: DType,
        resident_blocks: Option<usize>,
    ) -> Result<Self> {
        let info = anima_weights::inspect_safetensors(path, "diffusion_models")?;
        if info.architecture != anima_weights::ModelArchitecture::AnimaDiT {
            bail!(
                "expected AnimaDiT checkpoint at {}, got {:?}",
                path.display(),
                info.architecture
            );
        }
        let meta = info
            .anima_meta
            .ok_or_else(|| anyhow::anyhow!("AnimaDiT checkpoint missing anima_meta"))?;
        let cfg = AnimaConfig::from_anima_meta(&meta);
        let ckpt =
            crate::common::native::load_native_checkpoint(path, device, dtype, resident_blocks)?;
        let root = ckpt.var_prefix().pp(meta.prefix.trim_end_matches('.'));
        Self::from_var_prefix_with_quant(cfg, &root, Some(&ckpt.quant_layers), &meta.prefix)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_run_cache(
        &self,
        batch: usize,
        orig_t: usize,
        orig_h: usize,
        orig_w: usize,
        fps: Option<f64>,
        crossattn_emb: Option<&AnimaContext>,
        dev: &Device,
    ) -> Result<NativeAnimaRunCache> {
        let tp = orig_t / self.cfg.patch_temporal;
        let hp = orig_h / self.cfg.patch_spatial;
        let wp = orig_w / self.cfg.patch_spatial;
        let rope = native_video_rope_3d(&self.cfg, tp, hp, wp, fps, dev)?;
        let padding_mask = if self.cfg.concat_padding_mask {
            Some(Tensor::zeros(
                [batch, 1, orig_t, orig_h, orig_w],
                DType::BF16,
                dev,
            )?)
        } else {
            None
        };
        let cross_kv = match crossattn_emb {
            Some(ctx) => {
                let mut kvs = Vec::with_capacity(self.blocks.len());
                for blk in &self.blocks {
                    kvs.push(blk.precompute_cross_kv(ctx.tensor())?);
                }
                kvs
            }
            None => Vec::new(),
        };
        Ok(NativeAnimaRunCache {
            rope,
            padding_mask,
            cross_kv,
        })
    }

    pub fn encode_timesteps(&self, timesteps: &[f32], dev: &Device) -> Result<Tensor> {
        let d = self.cfg.model_channels;
        let mut out = Vec::with_capacity(timesteps.len() * d);
        for &tv in timesteps {
            for &f in &self.sin_freqs {
                out.push((tv * f).cos());
            }
            for &f in &self.sin_freqs {
                out.push((tv * f).sin());
            }
        }
        Ok(Tensor::from_slice(&out, (timesteps.len(), 1, d), dev)?.to_dtype(DType::BF16)?)
    }

    /// CUDA-Graph safe full-model forward using a pre-uploaded GPU `t_sin` `[B, 1, D]`.
    pub fn forward_video_cached_t(
        &self,
        x: &Tensor,
        t_sin: &Tensor,
        crossattn_emb: &AnimaContext,
        cache: &NativeAnimaRunCache,
    ) -> Result<Tensor> {
        let (b, orig_c, orig_t, orig_h, orig_w) = x.dims5()?;
        let pt = self.cfg.patch_temporal;
        let ps = self.cfg.patch_spatial;
        if !orig_t.is_multiple_of(pt) || !orig_h.is_multiple_of(ps) || !orig_w.is_multiple_of(ps) {
            bail!(
                "latent dims ({orig_t}, {orig_h}, {orig_w}) not divisible by patch ({pt}, {ps}, {ps})"
            );
        }
        let tp = orig_t / pt;
        let hp = orig_h / ps;
        let wp = orig_w / ps;

        let x_in = match &cache.padding_mask {
            Some(mask) => Tensor::cat(&[x, mask], 1)?,
            None => x.clone(),
        };
        let c_in = orig_c + usize::from(cache.padding_mask.is_some());
        let x_tok = x_in
            .reshape([b, c_in, tp, pt, hp, ps, wp, ps])?
            .permute(&[0, 2, 4, 6, 1, 3, 5, 7])?
            .contiguous()?
            .reshape((b, tp, hp, wp, c_in * pt * ps * ps))?;
        let mut hidden = self.x_embedder.forward(&x_tok)?;

        let (t_emb, adaln_lora) = self.t_embedder.forward(t_sin)?;
        let t_emb_silu = anima_cuda_ops::native::fused_rmsnorm_bf16(
            &t_emb,
            self.t_embedding_norm.weight(),
            NORM_EPS,
        )?
        .silu()?;

        for (i, blk) in self.blocks.iter().enumerate() {
            hidden = blk.forward(
                &hidden,
                &t_emb_silu,
                &adaln_lora,
                crossattn_emb.tensor(),
                cache.cross_kv.get(i),
                &cache.rope,
            )?;
        }

        let pred = self
            .final_layer
            .forward(&hidden, &t_emb_silu, &adaln_lora)?;
        let c_out = self.cfg.out_channels;
        let out = pred
            .reshape([b, tp, hp, wp, ps, ps, pt, c_out])?
            .permute(&[0, 7, 1, 6, 2, 4, 3, 5])?
            .contiguous()?
            .reshape([b, c_out, tp * pt, hp * ps, wp * ps])?;
        Ok(out
            .narrow(2, 0, orig_t)?
            .narrow(3, 0, orig_h)?
            .narrow(4, 0, orig_w)?
            .contiguous()?)
    }

    pub fn forward_video_cached(
        &self,
        x: &Tensor,
        timesteps: &[f32],
        crossattn_emb: &AnimaContext,
        cache: &NativeAnimaRunCache,
    ) -> Result<Tensor> {
        let t_sin = self.encode_timesteps(timesteps, &x.device())?;
        self.forward_video_cached_t(x, &t_sin, crossattn_emb, cache)
    }

    pub fn forward_video(
        &self,
        x: &Tensor,
        timesteps: &[f32],
        crossattn_emb: &AnimaContext,
        fps: Option<f64>,
    ) -> Result<Tensor> {
        let (b, _c, t, h, w) = x.dims5()?;
        let cache = self.prepare_run_cache(b, t, h, w, fps, Some(crossattn_emb), &x.device())?;
        self.forward_video_cached(x, timesteps, crossattn_emb, &cache)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        if let Some(adapter) = &mut self.llm_adapter {
            adapter.move_to_device(dev)?;
        }
        self.x_embedder.move_to_device(dev)?;
        self.t_embedder.move_to_device(dev)?;
        self.t_embedding_norm = self.t_embedding_norm.to_device(dev)?;
        for b in &mut self.blocks {
            b.move_to_device(dev)?;
        }
        self.final_layer.move_to_device(dev)
    }

    pub fn estimated_bytes(&self) -> usize {
        self.llm_adapter
            .as_ref()
            .map(NativeLLMAdapter::estimated_bytes)
            .unwrap_or(0)
            + self.x_embedder.estimated_bytes()
            + self.t_embedder.estimated_bytes()
            + self.t_embedding_norm.weight().nbytes()
            + self
                .blocks
                .iter()
                .map(NativeAnimaDiTBlock::estimated_bytes)
                .sum::<usize>()
            + self.final_layer.estimated_bytes()
    }
}

impl anima_core::native::NativeOffloadable for NativeAnimaDiT {
    fn name(&self) -> &str {
        "anima-dit"
    }

    fn estimated_bytes(&self) -> usize {
        self.estimated_bytes()
    }

    fn is_on_gpu(&self) -> bool {
        self.x_embedder.estimated_bytes() > 0
    }

    fn move_to_device(&mut self, device: &Device) -> Result<()> {
        self.move_to_device(device)
    }
}

impl anima_core::native::NativeDenoiserModel for NativeAnimaDiT {
    fn name(&self) -> &str {
        "anima-dit"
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
            .ok_or_else(|| anyhow::anyhow!("NativeAnimaDiT requires at least one conditioning"))?;
        let ctx = self.prepare_conditioning(entry, &latent.device())?;
        self.forward_video(latent, timestep, &ctx, None)
    }
}
