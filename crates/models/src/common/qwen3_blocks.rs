use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::{Linear, Module, RmsNorm, VarBuilder, rms_norm};

use super::qwen3::Qwen3VariantConfig;
use crate::common::{LinearLayer, NativeQuantWeights, apply_rotary_pos_emb};

pub(super) fn load_linear_qwen(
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
    let w = vb.get((out_dim, in_dim), "weight")?;
    let b = vb.get(out_dim, "bias").ok();
    Ok(LinearLayer::Dense(Linear::new(w, b)))
}

pub(super) fn rms_norm_bytes(n: &RmsNorm) -> usize {
    let w = n.weight();
    w.elem_count() * w.dtype().size_in_bytes()
}

pub(super) fn rms_norm_to_device(n: &mut RmsNorm, dev: &Device, eps: f64) -> Result<()> {
    *n = RmsNorm::new(n.weight().to_device(dev)?, eps);
    Ok(())
}

#[derive(Debug, Clone)]
pub(super) struct Qwen3CommonAttn {
    q_proj: LinearLayer,
    k_proj: LinearLayer,
    v_proj: LinearLayer,
    o_proj: LinearLayer,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rms_eps: f64,
}

impl Qwen3CommonAttn {
    fn load(
        vb: VarBuilder,
        full_prefix: &str,
        cfg: &Qwen3VariantConfig,
        quant: Option<&NativeQuantWeights>,
    ) -> Result<Self> {
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        Ok(Self {
            q_proj: load_linear_qwen(
                vb.pp("q_proj"),
                cfg.hidden_size,
                q_dim,
                quant,
                &format!("{full_prefix}q_proj"),
            )?,
            k_proj: load_linear_qwen(
                vb.pp("k_proj"),
                cfg.hidden_size,
                kv_dim,
                quant,
                &format!("{full_prefix}k_proj"),
            )?,
            v_proj: load_linear_qwen(
                vb.pp("v_proj"),
                cfg.hidden_size,
                kv_dim,
                quant,
                &format!("{full_prefix}v_proj"),
            )?,
            o_proj: load_linear_qwen(
                vb.pp("o_proj"),
                q_dim,
                cfg.hidden_size,
                quant,
                &format!("{full_prefix}o_proj"),
            )?,
            q_norm: rms_norm(cfg.head_dim, cfg.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: rms_norm(cfg.head_dim, cfg.rms_norm_eps, vb.pp("k_norm"))?,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rms_eps: cfg.rms_norm_eps,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attn_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, seq, _) = x.dims3()?;
        let q = self
            .q_proj
            .forward(x)?
            .reshape((b, seq, self.num_heads, self.head_dim))?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape((b, seq, self.num_kv_heads, self.head_dim))?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, seq, self.num_kv_heads, self.head_dim))?;

        let q = self.q_norm.forward(&q)?.transpose(1, 2)?.contiguous()?;
        let k = self.k_norm.forward(&k)?.transpose(1, 2)?.contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;

        let q = apply_rotary_pos_emb(&q, cos, sin)?;
        let k = apply_rotary_pos_emb(&k, cos, sin)?;

        let n_rep = self.num_heads / self.num_kv_heads;
        let (k, v) = if n_rep > 1 {
            let k = k
                .unsqueeze(2)?
                .expand((b, self.num_kv_heads, n_rep, seq, self.head_dim))?
                .reshape((b, self.num_heads, seq, self.head_dim))?
                .contiguous()?;
            let v = v
                .unsqueeze(2)?
                .expand((b, self.num_kv_heads, n_rep, seq, self.head_dim))?
                .reshape((b, self.num_heads, seq, self.head_dim))?
                .contiguous()?;
            (k, v)
        } else {
            (k, v)
        };

        let scale = 1.0f64 / (self.head_dim as f64).sqrt();
        let mut att = (q
            .to_dtype(DType::F32)?
            .matmul(&k.to_dtype(DType::F32)?.t()?)?
            * scale)?;
        if let Some(mask) = attn_mask {
            att = att.broadcast_add(mask)?;
        }
        let probs = candle_nn::ops::softmax_last_dim(&att)?.to_dtype(v.dtype())?;
        let out = probs.matmul(&v)?;
        let out =
            out.transpose(1, 2)?
                .contiguous()?
                .reshape((b, seq, self.num_heads * self.head_dim))?;
        Ok(self.o_proj.forward(&out)?)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.q_proj.move_to_device(dev)?;
        self.k_proj.move_to_device(dev)?;
        self.v_proj.move_to_device(dev)?;
        self.o_proj.move_to_device(dev)?;
        rms_norm_to_device(&mut self.q_norm, dev, self.rms_eps)?;
        rms_norm_to_device(&mut self.k_norm, dev, self.rms_eps)?;
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        self.q_proj.estimated_bytes()
            + self.k_proj.estimated_bytes()
            + self.v_proj.estimated_bytes()
            + self.o_proj.estimated_bytes()
            + rms_norm_bytes(&self.q_norm)
            + rms_norm_bytes(&self.k_norm)
    }
}

#[derive(Debug, Clone)]
pub(super) struct Qwen3CommonMlp {
    gate_proj: LinearLayer,
    up_proj: LinearLayer,
    down_proj: LinearLayer,
}

impl Qwen3CommonMlp {
    fn load(
        vb: VarBuilder,
        full_prefix: &str,
        cfg: &Qwen3VariantConfig,
        quant: Option<&NativeQuantWeights>,
    ) -> Result<Self> {
        Ok(Self {
            gate_proj: load_linear_qwen(
                vb.pp("gate_proj"),
                cfg.hidden_size,
                cfg.intermediate_size,
                quant,
                &format!("{full_prefix}gate_proj"),
            )?,
            up_proj: load_linear_qwen(
                vb.pp("up_proj"),
                cfg.hidden_size,
                cfg.intermediate_size,
                quant,
                &format!("{full_prefix}up_proj"),
            )?,
            down_proj: load_linear_qwen(
                vb.pp("down_proj"),
                cfg.intermediate_size,
                cfg.hidden_size,
                quant,
                &format!("{full_prefix}down_proj"),
            )?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let g = self.gate_proj.forward(x)?.silu()?;
        let u = self.up_proj.forward(x)?;
        Ok(self.down_proj.forward(&(g * u)?)?)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.gate_proj.move_to_device(dev)?;
        self.up_proj.move_to_device(dev)?;
        self.down_proj.move_to_device(dev)?;
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        self.gate_proj.estimated_bytes()
            + self.up_proj.estimated_bytes()
            + self.down_proj.estimated_bytes()
    }
}

#[derive(Debug, Clone)]
pub(super) struct Qwen3CommonBlock {
    attn: Qwen3CommonAttn,
    mlp: Qwen3CommonMlp,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    rms_eps: f64,
}

impl Qwen3CommonBlock {
    pub(super) fn load(
        vb: VarBuilder,
        full_prefix: &str,
        cfg: &Qwen3VariantConfig,
        quant: Option<&NativeQuantWeights>,
    ) -> Result<Self> {
        Ok(Self {
            attn: Qwen3CommonAttn::load(
                vb.pp("self_attn"),
                &format!("{full_prefix}self_attn."),
                cfg,
                quant,
            )?,
            mlp: Qwen3CommonMlp::load(vb.pp("mlp"), &format!("{full_prefix}mlp."), cfg, quant)?,
            input_layernorm: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
            post_attention_layernorm: rms_norm(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            rms_eps: cfg.rms_norm_eps,
        })
    }

    pub(super) fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attn_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let h = self
            .attn
            .forward(&self.input_layernorm.forward(x)?, cos, sin, attn_mask)?;
        let x = (x + h)?;
        let m = self
            .mlp
            .forward(&self.post_attention_layernorm.forward(&x)?)?;
        Ok((x + m)?)
    }

    pub(super) fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.attn.move_to_device(dev)?;
        self.mlp.move_to_device(dev)?;
        rms_norm_to_device(&mut self.input_layernorm, dev, self.rms_eps)?;
        rms_norm_to_device(&mut self.post_attention_layernorm, dev, self.rms_eps)?;
        Ok(())
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.attn.estimated_bytes()
            + self.mlp.estimated_bytes()
            + rms_norm_bytes(&self.input_layernorm)
            + rms_norm_bytes(&self.post_attention_layernorm)
    }
}
