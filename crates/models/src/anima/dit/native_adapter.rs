use anima_tensor::nn::RmsNorm;
use anima_tensor::{DType, Device, Tensor, VarPrefix};
use anyhow::Result;

use super::LLMAdapterConfig;
use crate::common::native::NativeLinearLayer;

const NORM_EPS: f32 = 1e-6;
const ROPE_THETA: f32 = 10_000.0;

fn build_rope_1d_bf16(seq: usize, head_dim: usize, dev: &Device) -> Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / ROPE_THETA.powf((2 * i) as f32 / head_dim as f32))
        .collect();
    let mut cos_vals = Vec::with_capacity(seq * head_dim);
    let mut sin_vals = Vec::with_capacity(seq * head_dim);
    let mut c_half = Vec::with_capacity(half);
    let mut s_half = Vec::with_capacity(half);
    for p in 0..seq {
        let pf = p as f32;
        c_half.clear();
        s_half.clear();
        for &w in &inv_freq {
            let ang = pf * w;
            c_half.push(ang.cos());
            s_half.push(ang.sin());
        }
        cos_vals.extend_from_slice(&c_half);
        cos_vals.extend_from_slice(&c_half);
        sin_vals.extend_from_slice(&s_half);
        sin_vals.extend_from_slice(&s_half);
    }
    let cos = Tensor::from_slice(&cos_vals, (1, 1, seq, head_dim), dev)?.to_dtype(DType::BF16)?;
    let sin = Tensor::from_slice(&sin_vals, (1, 1, seq, head_dim), dev)?.to_dtype(DType::BF16)?;
    Ok((cos, sin))
}

#[derive(Clone)]
struct NativeAdapterAttn {
    n_heads: usize,
    head_dim: usize,
    q_proj: NativeLinearLayer,
    q_norm: RmsNorm,
    k_proj: NativeLinearLayer,
    k_norm: RmsNorm,
    v_proj: NativeLinearLayer,
    o_proj: NativeLinearLayer,
}

impl NativeAdapterAttn {
    fn load(
        query_dim: usize,
        context_dim: usize,
        n_heads: usize,
        head_dim: usize,
        vb: &VarPrefix,
    ) -> Result<Self> {
        let inner = n_heads * head_dim;
        Ok(Self {
            n_heads,
            head_dim,
            q_proj: NativeLinearLayer::load_dense(&vb.pp("q_proj"), query_dim, inner, false)?,
            q_norm: RmsNorm::load(&vb.pp("q_norm"), head_dim, NORM_EPS)?,
            k_proj: NativeLinearLayer::load_dense(&vb.pp("k_proj"), context_dim, inner, false)?,
            k_norm: RmsNorm::load(&vb.pp("k_norm"), head_dim, NORM_EPS)?,
            v_proj: NativeLinearLayer::load_dense(&vb.pp("v_proj"), context_dim, inner, false)?,
            o_proj: NativeLinearLayer::load_dense(&vb.pp("o_proj"), inner, query_dim, false)?,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        context: Option<&Tensor>,
        pos_q: &(Tensor, Tensor),
        pos_k: &(Tensor, Tensor),
    ) -> Result<Tensor> {
        let ctx = context.unwrap_or(x);
        let (b, sq, _) = x.dims3()?;
        let (_, sk, _) = ctx.dims3()?;
        let inner = self.n_heads * self.head_dim;
        let scale = (self.head_dim as f64).powf(-0.5) as f32;

        let q_lin = self.q_proj.forward(x)?;
        let k_lin = self.k_proj.forward(ctx)?;
        let v_bshd = self
            .v_proj
            .forward(ctx)?
            .reshape((b, sk, self.n_heads, self.head_dim))?;

        let q = anima_cuda_ops::native::fused_rmsnorm_rope_3d_bshd_bf16(
            &q_lin,
            self.q_norm.weight(),
            &pos_q.0,
            &pos_q.1,
            self.n_heads,
            self.head_dim,
            inner,
            0,
            NORM_EPS,
        )?;
        let k = anima_cuda_ops::native::fused_rmsnorm_rope_3d_bshd_bf16(
            &k_lin,
            self.k_norm.weight(),
            &pos_k.0,
            &pos_k.1,
            self.n_heads,
            self.head_dim,
            inner,
            0,
            NORM_EPS,
        )?;
        let out = anima_cuda_ops::native::attn_bshd_auto(&q, &k, &v_bshd, scale, false)?
            .reshape((b, sq, inner))?;
        self.o_proj.forward(&out)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.q_proj.move_to_device(dev)?;
        self.q_norm = self.q_norm.to_device(dev)?;
        self.k_proj.move_to_device(dev)?;
        self.k_norm = self.k_norm.to_device(dev)?;
        self.v_proj.move_to_device(dev)?;
        self.o_proj.move_to_device(dev)
    }

    fn estimated_bytes(&self) -> usize {
        self.q_proj.estimated_bytes()
            + self.q_norm.weight().nbytes()
            + self.k_proj.estimated_bytes()
            + self.k_norm.weight().nbytes()
            + self.v_proj.estimated_bytes()
            + self.o_proj.estimated_bytes()
    }
}

#[derive(Clone)]
struct NativeAdapterBlock {
    norm_self_attn: Option<RmsNorm>,
    self_attn: Option<NativeAdapterAttn>,
    norm_cross_attn: RmsNorm,
    cross_attn: NativeAdapterAttn,
    norm_mlp: RmsNorm,
    mlp_fc1: NativeLinearLayer,
    mlp_fc2: NativeLinearLayer,
}

impl NativeAdapterBlock {
    fn load(cfg: &LLMAdapterConfig, vb: &VarPrefix) -> Result<Self> {
        let head_dim = cfg.model_dim / cfg.num_heads;
        let mlp_dim = (cfg.model_dim as f64 * cfg.mlp_ratio) as usize;
        let (norm_self_attn, self_attn) = if cfg.use_self_attn {
            (
                Some(RmsNorm::load(
                    &vb.pp("norm_self_attn"),
                    cfg.model_dim,
                    NORM_EPS,
                )?),
                Some(NativeAdapterAttn::load(
                    cfg.model_dim,
                    cfg.model_dim,
                    cfg.num_heads,
                    head_dim,
                    &vb.pp("self_attn"),
                )?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            norm_self_attn,
            self_attn,
            norm_cross_attn: RmsNorm::load(&vb.pp("norm_cross_attn"), cfg.model_dim, NORM_EPS)?,
            cross_attn: NativeAdapterAttn::load(
                cfg.model_dim,
                cfg.source_dim,
                cfg.num_heads,
                head_dim,
                &vb.pp("cross_attn"),
            )?,
            norm_mlp: RmsNorm::load(&vb.pp("norm_mlp"), cfg.model_dim, NORM_EPS)?,
            mlp_fc1: NativeLinearLayer::load_dense(&vb.pp("mlp.0"), cfg.model_dim, mlp_dim, true)?,
            mlp_fc2: NativeLinearLayer::load_dense(&vb.pp("mlp.2"), mlp_dim, cfg.model_dim, true)?,
        })
    }

    fn forward(
        &self,
        mut x: Tensor,
        context: &Tensor,
        pos_q: &(Tensor, Tensor),
        pos_k: &(Tensor, Tensor),
    ) -> Result<Tensor> {
        if let (Some(norm), Some(attn)) = (&self.norm_self_attn, &self.self_attn) {
            let normed = anima_cuda_ops::native::fused_rmsnorm_bf16(&x, norm.weight(), NORM_EPS)?;
            let out = attn.forward(&normed, None, pos_q, pos_q)?;
            x = x.add(&out)?;
        }
        let normed = anima_cuda_ops::native::fused_rmsnorm_bf16(
            &x,
            self.norm_cross_attn.weight(),
            NORM_EPS,
        )?;
        let out = self
            .cross_attn
            .forward(&normed, Some(context), pos_q, pos_k)?;
        x = x.add(&out)?;

        let mlp_in =
            anima_cuda_ops::native::fused_rmsnorm_bf16(&x, self.norm_mlp.weight(), NORM_EPS)?;
        let mlp_h = self.mlp_fc1.forward(&mlp_in)?.gelu()?;
        let mlp_out = self.mlp_fc2.forward(&mlp_h)?;
        Ok(x.add(&mlp_out)?)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        if let Some(n) = &mut self.norm_self_attn {
            *n = n.to_device(dev)?;
        }
        if let Some(a) = &mut self.self_attn {
            a.move_to_device(dev)?;
        }
        self.norm_cross_attn = self.norm_cross_attn.to_device(dev)?;
        self.cross_attn.move_to_device(dev)?;
        self.norm_mlp = self.norm_mlp.to_device(dev)?;
        self.mlp_fc1.move_to_device(dev)?;
        self.mlp_fc2.move_to_device(dev)
    }

    fn estimated_bytes(&self) -> usize {
        self.norm_self_attn
            .as_ref()
            .map(|n| n.weight().nbytes())
            .unwrap_or(0)
            + self
                .self_attn
                .as_ref()
                .map(NativeAdapterAttn::estimated_bytes)
                .unwrap_or(0)
            + self.norm_cross_attn.weight().nbytes()
            + self.cross_attn.estimated_bytes()
            + self.norm_mlp.weight().nbytes()
            + self.mlp_fc1.estimated_bytes()
            + self.mlp_fc2.estimated_bytes()
    }
}

/// Zero-Candle Anima `LLMAdapter` bridging Qwen3-0.6B embeddings to the DiT cross-attention space.
pub struct NativeLLMAdapter {
    cfg: LLMAdapterConfig,
    embed: Tensor,
    in_proj: Option<NativeLinearLayer>,
    blocks: Vec<NativeAdapterBlock>,
    out_proj: NativeLinearLayer,
    norm: RmsNorm,
}

impl NativeLLMAdapter {
    pub fn load(cfg: LLMAdapterConfig, vb: &VarPrefix) -> Result<Self> {
        let embed = vb.get((cfg.vocab_size, cfg.target_dim), "embed.weight")?;
        let in_proj = if cfg.model_dim != cfg.target_dim {
            Some(NativeLinearLayer::load_dense(
                &vb.pp("in_proj"),
                cfg.target_dim,
                cfg.model_dim,
                true,
            )?)
        } else {
            None
        };
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(NativeAdapterBlock::load(
                &cfg,
                &vb.pp(format!("blocks.{i}")),
            )?);
        }
        let out_proj =
            NativeLinearLayer::load_dense(&vb.pp("out_proj"), cfg.model_dim, cfg.target_dim, true)?;
        let norm = RmsNorm::load(&vb.pp("norm"), cfg.target_dim, NORM_EPS)?;
        Ok(Self {
            cfg,
            embed,
            in_proj,
            blocks,
            out_proj,
            norm,
        })
    }

    pub fn forward(
        &self,
        source_hidden_states: &Tensor,
        target_input_ids: &[u32],
    ) -> Result<Tensor> {
        let dev = source_hidden_states.device();
        let (_b, sk, _) = source_hidden_states.dims3()?;
        let sq = target_input_ids.len();
        let src = if source_hidden_states.dtype() == DType::BF16 {
            source_hidden_states.clone()
        } else {
            source_hidden_states.to_dtype(DType::BF16)?
        };

        let idx = Tensor::from_slice(target_input_ids, (sq,), &self.embed.device())?;
        let mut x = self
            .embed
            .index_select(&idx, 0)?
            .to_device(&dev)?
            .to_dtype(DType::BF16)?
            .unsqueeze(0)?;
        if let Some(in_proj) = &self.in_proj {
            x = in_proj.forward(&x)?;
        }

        let head_dim = self.cfg.model_dim / self.cfg.num_heads;
        let pos_q = build_rope_1d_bf16(sq, head_dim, &dev)?;
        let pos_k = build_rope_1d_bf16(sk, head_dim, &dev)?;
        for blk in &self.blocks {
            x = blk.forward(x, &src, &pos_q, &pos_k)?;
        }

        let out = self.out_proj.forward(&x)?;
        Ok(anima_cuda_ops::native::fused_rmsnorm_bf16(
            &out,
            self.norm.weight(),
            NORM_EPS,
        )?)
    }

    /// Mirrors `Anima.preprocess_text_embeds`: run adapter, multiply by optional
    /// `t5_weights`, and zero-pad sequence length up to `pad_to_len` (512).
    pub fn preprocess_text_embeds(
        &self,
        text_embeds: &Tensor,
        t5_ids: &[u32],
        t5_weights: Option<&[f32]>,
    ) -> Result<Tensor> {
        let mut out = self.forward(text_embeds, t5_ids)?;
        if let Some(weights) = t5_weights {
            let w = Tensor::from_slice(weights, (1, weights.len(), 1), &out.device())?
                .to_dtype(out.dtype())?;
            out = out.broadcast_mul(&w)?;
        }
        let (b, s, d) = out.dims3()?;
        if s < self.cfg.pad_to_len {
            let pad = Tensor::zeros((b, self.cfg.pad_to_len - s, d), out.dtype(), &out.device())?;
            out = Tensor::cat(&[&out, &pad], 1)?;
        }
        Ok(out)
    }

    pub fn config(&self) -> &LLMAdapterConfig {
        &self.cfg
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.embed = self.embed.to_device(dev)?;
        if let Some(ip) = &mut self.in_proj {
            ip.move_to_device(dev)?;
        }
        for blk in &mut self.blocks {
            blk.move_to_device(dev)?;
        }
        self.out_proj.move_to_device(dev)?;
        self.norm = self.norm.to_device(dev)?;
        Ok(())
    }

    pub fn estimated_bytes(&self) -> usize {
        self.embed.nbytes()
            + self
                .in_proj
                .as_ref()
                .map(NativeLinearLayer::estimated_bytes)
                .unwrap_or(0)
            + self
                .blocks
                .iter()
                .map(NativeAdapterBlock::estimated_bytes)
                .sum::<usize>()
            + self.out_proj.estimated_bytes()
            + self.norm.weight().nbytes()
    }
}
