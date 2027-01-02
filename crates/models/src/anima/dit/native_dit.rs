use anima_tensor::nn::RmsNorm;
use anima_tensor::{DType, Device, Tensor, VarPrefix};
use anyhow::{Result, bail};

use super::AnimaConfig;
use super::native_block::{NativeAnimaDiTBlock, NativeAnimaFinalLayer};
use crate::common::native::NativeLinearLayer;

const NORM_EPS: f32 = 1e-6;
const BASE_FPS: f64 = 24.0;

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
    x_embedder: NativeLinearLayer,
    t_embedder: NativeTimestepEmbedding,
    t_embedding_norm: RmsNorm,
    blocks: Vec<NativeAnimaDiTBlock>,
    final_layer: NativeAnimaFinalLayer,
    sin_freqs: Vec<f32>,
}

impl NativeAnimaDiT {
    pub fn from_var_prefix(cfg: AnimaConfig, vb: &VarPrefix) -> Result<Self> {
        let in_ch = cfg.in_channels + usize::from(cfg.concat_padding_mask);
        let patch_dim = in_ch * cfg.patch_spatial * cfg.patch_spatial * cfg.patch_temporal;
        let d = cfg.model_channels;

        let x_embedder =
            NativeLinearLayer::load_dense(&vb.pp("x_embedder.proj.1"), patch_dim, d, false)?;
        let t_embedder = NativeTimestepEmbedding::load(d, &vb.pp("t_embedder.1"))?;
        let t_embedding_norm = RmsNorm::load(&vb.pp("t_embedding_norm"), d, NORM_EPS)?;

        let mut blocks = Vec::with_capacity(cfg.num_blocks);
        for i in 0..cfg.num_blocks {
            blocks.push(NativeAnimaDiTBlock::load(
                &cfg,
                &vb.pp(format!("blocks.{i}")),
            )?);
        }
        let final_layer = NativeAnimaFinalLayer::load(&cfg, &vb.pp("final_layer"))?;

        let half_dim = d / 2;
        let log_10000 = -(10000.0f64.ln());
        let sin_freqs = (0..half_dim)
            .map(|i| (log_10000 * (i as f64 / half_dim as f64)).exp() as f32)
            .collect();

        Ok(Self {
            cfg,
            x_embedder,
            t_embedder,
            t_embedding_norm,
            blocks,
            final_layer,
            sin_freqs,
        })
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
        Self::from_var_prefix(cfg, &root)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_run_cache(
        &self,
        batch: usize,
        orig_t: usize,
        orig_h: usize,
        orig_w: usize,
        fps: Option<f64>,
        crossattn_emb: Option<&Tensor>,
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
                    kvs.push(blk.precompute_cross_kv(ctx)?);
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
        crossattn_emb: &Tensor,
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
                crossattn_emb,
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
        crossattn_emb: &Tensor,
        cache: &NativeAnimaRunCache,
    ) -> Result<Tensor> {
        let t_sin = self.encode_timesteps(timesteps, &x.device())?;
        self.forward_video_cached_t(x, &t_sin, crossattn_emb, cache)
    }

    pub fn forward_video(
        &self,
        x: &Tensor,
        timesteps: &[f32],
        crossattn_emb: &Tensor,
        fps: Option<f64>,
    ) -> Result<Tensor> {
        let (b, _c, t, h, w) = x.dims5()?;
        let cache = self.prepare_run_cache(b, t, h, w, fps, Some(crossattn_emb), &x.device())?;
        self.forward_video_cached(x, timesteps, crossattn_emb, &cache)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.x_embedder.move_to_device(dev)?;
        self.t_embedder.move_to_device(dev)?;
        self.t_embedding_norm = self.t_embedding_norm.to_device(dev)?;
        for b in &mut self.blocks {
            b.move_to_device(dev)?;
        }
        self.final_layer.move_to_device(dev)
    }

    pub fn estimated_bytes(&self) -> usize {
        self.x_embedder.estimated_bytes()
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
        self.forward_video(latent, timestep, &entry.embeds, None)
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
    use crate::anima::dit::AnimaDiT;
    use crate::common::native::default_cuda_device;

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
        cfg: &AnimaConfig,
        seed: usize,
    ) {
        let d = cfg.model_channels;
        let hd = d / cfg.num_heads;
        let d_ff = (d as f64 * cfg.mlp_ratio) as usize;
        let ctx_d = cfg.crossattn_emb_channels;
        let ld = cfg.adaln_lora_dim;
        for (i, (sub, shape, scale, bias)) in [
            ("self_attn.q_proj", vec![d, d], 0.15, 0.0),
            ("self_attn.k_proj", vec![d, d], 0.15, 0.0),
            ("self_attn.v_proj", vec![d, d], 0.15, 0.0),
            ("self_attn.output_proj", vec![d, d], 0.15, 0.0),
            ("self_attn.q_norm", vec![hd], 0.25, 1.0),
            ("self_attn.k_norm", vec![hd], 0.25, 1.0),
            ("cross_attn.q_proj", vec![d, d], 0.15, 0.0),
            ("cross_attn.k_proj", vec![d, ctx_d], 0.15, 0.0),
            ("cross_attn.v_proj", vec![d, ctx_d], 0.15, 0.0),
            ("cross_attn.output_proj", vec![d, d], 0.15, 0.0),
            ("cross_attn.q_norm", vec![hd], 0.25, 1.0),
            ("cross_attn.k_norm", vec![hd], 0.25, 1.0),
            ("mlp.layer1", vec![d_ff, d], 0.15, 0.0),
            ("mlp.layer2", vec![d, d_ff], 0.15, 0.0),
            ("adaln_modulation_self_attn.1", vec![ld, d], 0.15, 0.0),
            ("adaln_modulation_self_attn.2", vec![3 * d, ld], 0.15, 0.0),
            ("adaln_modulation_cross_attn.1", vec![ld, d], 0.15, 0.0),
            ("adaln_modulation_cross_attn.2", vec![3 * d, ld], 0.15, 0.0),
            ("adaln_modulation_mlp.1", vec![ld, d], 0.15, 0.0),
            ("adaln_modulation_mlp.2", vec![3 * d, ld], 0.15, 0.0),
        ]
        .into_iter()
        .enumerate()
        {
            push_f32(
                raw,
                &format!("{prefix}.{sub}.weight"),
                shape,
                seed + i,
                scale,
                bias,
            );
        }
    }

    #[test]
    fn parity_native_anima_dit_vs_candle() {
        let mut cfg = AnimaConfig {
            model_channels: 128,
            num_blocks: 2,
            num_heads: 2,
            mlp_ratio: 4.0,
            crossattn_emb_channels: 64,
            adaln_lora_dim: 32,
            patch_spatial: 2,
            patch_temporal: 1,
            in_channels: 16,
            out_channels: 16,
            concat_padding_mask: true,
            ..Default::default()
        };
        cfg.adapter.vocab_size = 16;
        cfg.adapter.source_dim = 64;
        cfg.adapter.target_dim = 64;
        cfg.adapter.model_dim = 64;
        cfg.adapter.num_heads = 2;
        cfg.adapter.num_layers = 0;

        let d = cfg.model_channels;
        let in_ch = cfg.in_channels + usize::from(cfg.concat_padding_mask);
        let patch_dim = in_ch * cfg.patch_spatial * cfg.patch_spatial * cfg.patch_temporal;
        let out_dim = cfg.patch_spatial * cfg.patch_spatial * cfg.patch_temporal * cfg.out_channels;

        let mut raw = Vec::new();
        push_f32(
            &mut raw,
            "x_embedder.proj.1.weight",
            vec![d, patch_dim],
            1,
            0.15,
            0.0,
        );
        push_f32(
            &mut raw,
            "t_embedder.1.linear_1.weight",
            vec![d, d],
            2,
            0.15,
            0.0,
        );
        push_f32(
            &mut raw,
            "t_embedder.1.linear_2.weight",
            vec![3 * d, d],
            3,
            0.15,
            0.0,
        );
        push_f32(&mut raw, "t_embedding_norm.weight", vec![d], 4, 0.25, 1.0);
        push_block(&mut raw, "blocks.0", &cfg, 10);
        push_block(&mut raw, "blocks.1", &cfg, 40);
        push_f32(
            &mut raw,
            "final_layer.adaln_modulation.1.weight",
            vec![cfg.adaln_lora_dim, d],
            70,
            0.15,
            0.0,
        );
        push_f32(
            &mut raw,
            "final_layer.adaln_modulation.2.weight",
            vec![2 * d, cfg.adaln_lora_dim],
            71,
            0.15,
            0.0,
        );
        push_f32(
            &mut raw,
            "final_layer.linear.weight",
            vec![out_dim, d],
            72,
            0.15,
            0.0,
        );
        push_f32(
            &mut raw,
            "llm_adapter.in_proj.weight",
            vec![64, 64],
            80,
            0.15,
            0.0,
        );
        push_f32(
            &mut raw,
            "llm_adapter.out_proj.weight",
            vec![64, 64],
            81,
            0.15,
            0.0,
        );
        push_f32(
            &mut raw,
            "llm_adapter.out_proj.bias",
            vec![64],
            84,
            0.0,
            0.0,
        );
        push_f32(&mut raw, "llm_adapter.norm.weight", vec![64], 82, 0.25, 1.0);
        push_f32(
            &mut raw,
            "llm_adapter.embed.weight",
            vec![16, 64],
            83,
            0.15,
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
            "anima_full_dit_parity_{}.safetensors",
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
        let c_dit = AnimaDiT::new(cfg.clone(), c_vb).expect("c dit");

        let store = Arc::new(
            WeightStore::from_safetensors_file(&tmp_path, DType::BF16, &a_dev).expect("store"),
        );
        let a_dit = NativeAnimaDiT::from_var_prefix(cfg, &store.var_prefix()).expect("a dit");

        let (b, t, h, w, sk) = (1usize, 1usize, 4usize, 8usize, 6usize);
        let x_bf: Vec<bf16> = det(b * 16 * t * h * w, 100, 0.8, 0.0)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let x2_bf: Vec<bf16> = det(b * 16 * t * h * w, 105, 1.0, 0.1)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let ctx_bf: Vec<bf16> = det(b * sk * 64, 101, 0.8, 0.0)
            .into_iter()
            .map(bf16::from_f32)
            .collect();

        let cx = CTensor::from_vec(x_bf.clone(), (b, 16, t, h, w), &c_dev).expect("cx");
        let cctx = CTensor::from_vec(ctx_bf, (b, sk, 64), &c_dev).expect("cctx");
        let ct = CTensor::from_slice(&[0.5f32], b, &c_dev).expect("ct");
        let c_cache = c_dit
            .prepare_run_cache(b, t, h, w, None, Some(&cctx), &c_dev, CDType::BF16)
            .expect("c cache");
        let cy = c_dit
            .forward_video_cached(&cx, &ct, &cctx, &c_cache)
            .expect("c fwd");

        let ax = Tensor::from_candle(&cx, Some(&ctx)).expect("ax");
        let ax2 = Tensor::from_candle(
            &CTensor::from_vec(x2_bf, (b, 16, t, h, w), &c_dev).expect("cx2"),
            Some(&ctx),
        )
        .expect("ax2");
        let actx = Tensor::from_candle(&cctx, Some(&ctx)).expect("actx");
        let a_cache = a_dit
            .prepare_run_cache(b, t, h, w, None, Some(&actx), &a_dev)
            .expect("a cache");
        let t_sin = a_dit.encode_timesteps(&[0.5f32], &a_dev).expect("t sin");
        let ay = a_dit
            .forward_video_cached_t(&ax, &t_sin, &actx, &a_cache)
            .expect("a fwd");

        let cv = cy.flatten_all().expect("cf").to_vec1::<bf16>().expect("cv");
        let av = ay.to_vec1::<bf16>().expect("av");
        let max_diff = cv
            .iter()
            .zip(av.iter())
            .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 2e-2,
            "NativeAnimaDiT parity max_diff={max_diff} exceeds 2e-2"
        );

        // Full-model native CUDA Graph capture & replay (bit-exact vs eager).
        let x_buf = Tensor::from_candle(
            &CTensor::from_vec(x_bf, (b, 16, t, h, w), &c_dev).expect("x_buf c"),
            Some(&ctx),
        )
        .expect("x_buf");
        let out_buf = Tensor::from_candle(
            &CTensor::zeros((b, 16, t, h, w), CDType::BF16, &c_dev).expect("out_buf c"),
            Some(&ctx),
        )
        .expect("out_buf");
        let _warmup = a_dit
            .forward_video_cached_t(&x_buf, &t_sin, &actx, &a_cache)
            .expect("warmup");
        ctx.sync_compute().expect("warmup sync");

        let graph = anima_cuda_ops::native::capture_cuda_graph(&ctx, || {
            let y = a_dit
                .forward_video_cached_t(&x_buf, &t_sin, &actx, &a_cache)
                .map_err(|e| anima_tensor::Error::InvalidArg(e.to_string()))?;
            anima_cuda_ops::native::copy_tensor_inplace(&out_buf, &y)?;
            Ok(())
        })
        .expect("capture full AnimaDiT graph");

        anima_cuda_ops::native::launch_cuda_graph(&ctx, &graph).expect("launch 1");
        ctx.sync_compute().expect("sync 1");
        assert_eq!(
            out_buf.to_vec1::<bf16>().expect("g1"),
            av,
            "full graph replay 1 mismatch"
        );

        let ay2 = a_dit
            .forward_video_cached_t(&ax2, &t_sin, &actx, &a_cache)
            .expect("eager 2")
            .to_vec1::<bf16>()
            .expect("ay2");
        anima_cuda_ops::native::copy_tensor_inplace(&x_buf, &ax2).expect("copy x2");
        anima_cuda_ops::native::launch_cuda_graph(&ctx, &graph).expect("launch 2");
        ctx.sync_compute().expect("sync 2");
        assert_eq!(
            out_buf.to_vec1::<bf16>().expect("g2"),
            ay2,
            "full graph replay 2 mismatch"
        );

        let _ = std::fs::remove_file(&tmp_path);
    }
}
