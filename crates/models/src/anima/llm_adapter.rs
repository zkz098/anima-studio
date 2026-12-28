use candle_core::{DType, Result, Tensor};
use candle_nn::{Embedding, Linear, Module, RmsNorm, VarBuilder, embedding, linear, linear_no_bias, rms_norm};

use crate::common::{RotaryEmbedding1D, apply_rotary_pos_emb};

/// Configuration for the Anima `LLMAdapter` bridging Qwen3-0.6B embeddings to the DiT.
#[derive(Debug, Clone)]
pub struct LLMAdapterConfig {
    pub vocab_size: usize,
    pub source_dim: usize,
    pub target_dim: usize,
    pub model_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub mlp_ratio: f64,
    pub use_self_attn: bool,
    pub pad_to_len: usize,
}

impl Default for LLMAdapterConfig {
    fn default() -> Self {
        Self {
            vocab_size: 32128,
            source_dim: 1024,
            target_dim: 1024,
            model_dim: 1024,
            num_layers: 6,
            num_heads: 16,
            mlp_ratio: 4.0,
            use_self_attn: true,
            pad_to_len: 512,
        }
    }
}

#[derive(Debug, Clone)]
struct AdapterAttention {
    n_heads: usize,
    head_dim: usize,
    q_proj: Linear,
    q_norm: RmsNorm,
    q_norm_w: Tensor,
    k_proj: Linear,
    k_norm: RmsNorm,
    k_norm_w: Tensor,
    v_proj: Linear,
    o_proj: Linear,
}

impl AdapterAttention {
    fn new(
        query_dim: usize,
        context_dim: usize,
        n_heads: usize,
        head_dim: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let inner_dim = n_heads * head_dim;
        let q_norm_w = vb.pp("q_norm").get(head_dim, "weight")?;
        let k_norm_w = vb.pp("k_norm").get(head_dim, "weight")?;
        Ok(Self {
            n_heads,
            head_dim,
            q_proj: linear_no_bias(query_dim, inner_dim, vb.pp("q_proj"))?,
            q_norm: rms_norm(head_dim, 1e-6, vb.pp("q_norm"))?,
            q_norm_w,
            k_proj: linear_no_bias(context_dim, inner_dim, vb.pp("k_proj"))?,
            k_norm: rms_norm(head_dim, 1e-6, vb.pp("k_norm"))?,
            k_norm_w,
            v_proj: linear_no_bias(context_dim, inner_dim, vb.pp("v_proj"))?,
            o_proj: linear_no_bias(inner_dim, query_dim, vb.pp("o_proj"))?,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        context: Option<&Tensor>,
        pos_q: Option<&(Tensor, Tensor)>,
        pos_k: Option<&(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let ctx = context.unwrap_or(x);
        let (b, sq, _) = x.dims3()?;
        let (_, sk, _) = ctx.dims3()?;
        let inner = self.n_heads * self.head_dim;
        let scale = (self.head_dim as f64).powf(-0.5);

        let q = self
            .q_proj
            .forward(x)?
            .reshape((b, sq, self.n_heads, self.head_dim))?;
        let k = self
            .k_proj
            .forward(ctx)?
            .reshape((b, sk, self.n_heads, self.head_dim))?;
        let v = self
            .v_proj
            .forward(ctx)?
            .reshape((b, sk, self.n_heads, self.head_dim))?;

        if b == 1 && anima_cuda_ops::supports_flash_attn_bshd(&q) {
            let q = match pos_q {
                Some((cos, sin)) => anima_cuda_ops::fused_rmsnorm_rope_3d_bshd_bf16(
                    &q,
                    &self.q_norm_w,
                    &cos.narrow(0, 0, 1)?,
                    &sin.narrow(0, 0, 1)?,
                    self.n_heads,
                    self.head_dim,
                    inner,
                    0,
                    1e-6,
                )?,
                None => anima_cuda_ops::fused_rmsnorm_bf16(&q, &self.q_norm_w, 1e-6)?,
            };
            let k = match pos_k {
                Some((cos, sin)) => anima_cuda_ops::fused_rmsnorm_rope_3d_bshd_bf16(
                    &k,
                    &self.k_norm_w,
                    &cos.narrow(0, 0, 1)?,
                    &sin.narrow(0, 0, 1)?,
                    self.n_heads,
                    self.head_dim,
                    inner,
                    0,
                    1e-6,
                )?,
                None => anima_cuda_ops::fused_rmsnorm_bf16(&k, &self.k_norm_w, 1e-6)?,
            };
            let out = anima_cuda_ops::flash_attn_fa2_bshd(&q, &k, &v, scale as f32, false)?;
            let out = out.reshape((b, sq, inner))?;
            return self.o_proj.forward(&out);
        }

        let q = self.q_norm.forward(&q)?.transpose(1, 2)?.contiguous()?;
        let k = self.k_norm.forward(&k)?.transpose(1, 2)?.contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;

        let q = match pos_q {
            Some((cos, sin)) => apply_rotary_pos_emb(&q, cos, sin)?,
            None => q,
        };
        let k = match pos_k {
            Some((cos, sin)) => apply_rotary_pos_emb(&k, cos, sin)?,
            None => k,
        };

        let out = if anima_cuda_ops::supports_flash_attn(&q) {
            anima_cuda_ops::flash_attn_bf16(&q, &k, &v, scale as f32, false)?
        } else {
            let attn = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
            let attn = candle_nn::ops::softmax_last_dim(&attn)?;
            attn.matmul(&v)?
        };
        let out = out
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, sq, inner))?;
        self.o_proj.forward(&out)
    }
}

#[derive(Debug, Clone)]
struct AdapterBlock {
    norm_self_attn: Option<RmsNorm>,
    self_attn: Option<AdapterAttention>,
    norm_cross_attn: RmsNorm,
    cross_attn: AdapterAttention,
    norm_mlp: RmsNorm,
    mlp_fc1: Linear,
    mlp_fc2: Linear,
}

impl AdapterBlock {
    fn new(cfg: &LLMAdapterConfig, vb: VarBuilder) -> Result<Self> {
        let head_dim = cfg.model_dim / cfg.num_heads;
        let mlp_dim = (cfg.model_dim as f64 * cfg.mlp_ratio) as usize;

        let (norm_self_attn, self_attn) = if cfg.use_self_attn {
            (
                Some(rms_norm(cfg.model_dim, 1e-6, vb.pp("norm_self_attn"))?),
                Some(AdapterAttention::new(
                    cfg.model_dim,
                    cfg.model_dim,
                    cfg.num_heads,
                    head_dim,
                    vb.pp("self_attn"),
                )?),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            norm_self_attn,
            self_attn,
            norm_cross_attn: rms_norm(cfg.model_dim, 1e-6, vb.pp("norm_cross_attn"))?,
            cross_attn: AdapterAttention::new(
                cfg.model_dim,
                cfg.source_dim,
                cfg.num_heads,
                head_dim,
                vb.pp("cross_attn"),
            )?,
            norm_mlp: rms_norm(cfg.model_dim, 1e-6, vb.pp("norm_mlp"))?,
            mlp_fc1: linear(cfg.model_dim, mlp_dim, vb.pp("mlp.0"))?,
            mlp_fc2: linear(mlp_dim, cfg.model_dim, vb.pp("mlp.2"))?,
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
            let normed = norm.forward(&x)?;
            let out = attn.forward(&normed, None, Some(pos_q), Some(pos_q))?;
            x = (x + out)?;
        }

        let normed = self.norm_cross_attn.forward(&x)?;
        let out = self
            .cross_attn
            .forward(&normed, Some(context), Some(pos_q), Some(pos_k))?;
        x = (x + out)?;

        let mlp_in = self.norm_mlp.forward(&x)?;
        let mlp_h = self.mlp_fc1.forward(&mlp_in)?.gelu_erf()?;
        let mlp_out = self.mlp_fc2.forward(&mlp_h)?;
        x + mlp_out
    }
}

/// Candle port of `LLMAdapter` from `/home/zkz098/ComfyUI/comfy/ldm/anima/model.py`.
#[derive(Debug, Clone)]
pub struct LLMAdapter {
    cfg: LLMAdapterConfig,
    embed: Embedding,
    in_proj: Option<Linear>,
    rotary_emb: RotaryEmbedding1D,
    blocks: Vec<AdapterBlock>,
    out_proj: Linear,
    norm: RmsNorm,
}

impl LLMAdapter {
    pub fn new(cfg: LLMAdapterConfig, vb: VarBuilder) -> Result<Self> {
        let head_dim = cfg.model_dim / cfg.num_heads;
        let embed = embedding(cfg.vocab_size, cfg.target_dim, vb.pp("embed"))?;
        let in_proj = if cfg.model_dim != cfg.target_dim {
            Some(linear(cfg.target_dim, cfg.model_dim, vb.pp("in_proj"))?)
        } else {
            None
        };
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(AdapterBlock::new(&cfg, vb.pp(format!("blocks.{i}")))?);
        }
        let out_proj = linear(cfg.model_dim, cfg.target_dim, vb.pp("out_proj"))?;
        let norm = rms_norm(cfg.target_dim, 1e-6, vb.pp("norm"))?;

        Ok(Self {
            cfg,
            embed,
            in_proj,
            rotary_emb: RotaryEmbedding1D::new(head_dim, 10000.0),
            blocks,
            out_proj,
            norm,
        })
    }

    pub fn forward(&self, source_hidden_states: &Tensor, target_input_ids: &Tensor) -> Result<Tensor> {
        let (b, sq) = target_input_ids.dims2()?;
        let (_, sk, _) = source_hidden_states.dims3()?;
        let compute_dtype = source_hidden_states.dtype();

        let mut x = self.embed.forward(target_input_ids)?.to_dtype(compute_dtype)?;
        if let Some(in_proj) = &self.in_proj {
            x = in_proj.forward(&x)?;
        }

        let pos_q = self
            .rotary_emb
            .forward(b, sq, source_hidden_states.device(), compute_dtype)?;
        let pos_k = self
            .rotary_emb
            .forward(b, sk, source_hidden_states.device(), compute_dtype)?;

        for block in &self.blocks {
            x = block.forward(x, source_hidden_states, &pos_q, &pos_k)?;
        }

        self.norm.forward(&self.out_proj.forward(&x)?)
    }

    /// Mirrors `Anima.preprocess_text_embeds`: run adapter, multiply by optional
    /// `t5xxl_weights`, and zero-pad sequence length up to `pad_to_len` (512).
    pub fn preprocess_text_embeds(
        &self,
        text_embeds: &Tensor,
        text_ids: &Tensor,
        t5xxl_weights: Option<&Tensor>,
    ) -> Result<Tensor> {
        let mut out = self.forward(text_embeds, text_ids)?;
        if let Some(weights) = t5xxl_weights {
            let w = if weights.rank() == 2 {
                weights.unsqueeze(2)?
            } else {
                weights.clone()
            };
            out = out.broadcast_mul(&w.to_dtype(out.dtype())?)?;
        }

        let (b, s, d) = out.dims3()?;
        if s < self.cfg.pad_to_len {
            let pad = Tensor::zeros(
                (b, self.cfg.pad_to_len - s, d),
                out.dtype(),
                out.device(),
            )?;
            out = Tensor::cat(&[&out, &pad], 1)?;
        }
        Ok(out)
    }

    pub fn config(&self) -> &LLMAdapterConfig {
        &self.cfg
    }

    pub fn estimated_bytes(&self) -> usize {
        let lin_b = |l: &Linear| {
            l.weight().elem_count() * l.weight().dtype().size_in_bytes()
                + l.bias()
                    .map(|b| b.elem_count() * b.dtype().size_in_bytes())
                    .unwrap_or(0)
        };
        let attn_b = |a: &AdapterAttention| {
            lin_b(&a.q_proj)
                + lin_b(&a.k_proj)
                + lin_b(&a.v_proj)
                + lin_b(&a.o_proj)
                + a.q_norm_w.elem_count() * a.q_norm_w.dtype().size_in_bytes()
                + a.k_norm_w.elem_count() * a.k_norm_w.dtype().size_in_bytes()
        };
        let mut total = self.embed.embeddings().elem_count()
            * self.embed.embeddings().dtype().size_in_bytes()
            + self.in_proj.as_ref().map(lin_b).unwrap_or(0)
            + lin_b(&self.out_proj)
            + self.norm.weight().elem_count() * self.norm.weight().dtype().size_in_bytes();
        for blk in &self.blocks {
            if let Some(ref sa) = blk.self_attn {
                total += attn_b(sa);
            }
            total += attn_b(&blk.cross_attn) + lin_b(&blk.mlp_fc1) + lin_b(&blk.mlp_fc2);
        }
        total
    }

    pub fn move_to_device(&mut self, device: &candle_core::Device) -> Result<()> {
        let move_lin = |l: &mut Linear| -> Result<()> {
            let w = l.weight().to_device(device)?;
            let b = match l.bias() {
                Some(b) => Some(b.to_device(device)?),
                None => None,
            };
            *l = Linear::new(w, b);
            Ok(())
        };
        let move_rms = |r: &mut RmsNorm| -> Result<()> {
            let w = r.weight().to_device(device)?;
            *r = RmsNorm::new(w, 1e-6);
            Ok(())
        };
        let move_attn = |a: &mut AdapterAttention| -> Result<()> {
            move_lin(&mut a.q_proj)?;
            move_lin(&mut a.k_proj)?;
            move_lin(&mut a.v_proj)?;
            move_lin(&mut a.o_proj)?;
            let qw = a.q_norm_w.to_device(device)?;
            a.q_norm = RmsNorm::new(qw.clone(), 1e-6);
            a.q_norm_w = qw;
            let kw = a.k_norm_w.to_device(device)?;
            a.k_norm = RmsNorm::new(kw.clone(), 1e-6);
            a.k_norm_w = kw;
            Ok(())
        };
        let ew = self.embed.embeddings().to_device(device)?;
        let ed = ew.dims()[1];
        self.embed = Embedding::new(ew, ed);
        if let Some(ref mut ip) = self.in_proj {
            move_lin(ip)?;
        }
        for blk in &mut self.blocks {
            if let Some(ref mut n) = blk.norm_self_attn {
                move_rms(n)?;
            }
            if let Some(ref mut sa) = blk.self_attn {
                move_attn(sa)?;
            }
            move_rms(&mut blk.norm_cross_attn)?;
            move_attn(&mut blk.cross_attn)?;
            move_rms(&mut blk.norm_mlp)?;
            move_lin(&mut blk.mlp_fc1)?;
            move_lin(&mut blk.mlp_fc2)?;
        }
        move_lin(&mut self.out_proj)?;
        move_rms(&mut self.norm)?;
        Ok(())
    }
}

pub fn default_dtype_or_f32(t: &Tensor) -> DType {
    t.dtype()
}
