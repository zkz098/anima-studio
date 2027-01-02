use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::{Linear, Module, RmsNorm, VarBuilder, rms_norm};

use super::dit::ZImageConfig;
use crate::common::{LinearLayer, NativeQuantWeights, apply_rope_interleaved};

pub(super) const NORM_EPS: f64 = 1e-5;

fn load_lin(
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
    Ok(LinearLayer::Dense(Linear::new(w, None)))
}

pub(super) fn rms_bytes(n: &RmsNorm) -> usize {
    n.weight().elem_count() * n.weight().dtype().size_in_bytes()
}

pub(super) fn rms_to_dev(n: &mut RmsNorm, dev: &Device) -> Result<()> {
    *n = RmsNorm::new(n.weight().to_device(dev)?, NORM_EPS);
    Ok(())
}

#[derive(Debug, Clone)]
pub(super) struct ZImageLinearWithBias {
    inner: LinearLayer,
    extra_bias: Option<Tensor>,
}

impl ZImageLinearWithBias {
    pub(super) fn load(
        vb: VarBuilder,
        in_dim: usize,
        out_dim: usize,
        quant: Option<&NativeQuantWeights>,
        full_key: &str,
    ) -> Result<Self> {
        if let Some(q) = quant
            && let Some(layer) = q.layers.get(full_key)
        {
            let extra_bias = vb.get(out_dim, "bias").ok();
            return Ok(Self {
                inner: layer.clone(),
                extra_bias,
            });
        }
        let w = vb.get((out_dim, in_dim), "weight")?;
        let b = vb.get(out_dim, "bias").ok();
        Ok(Self {
            inner: LinearLayer::Dense(Linear::new(w, b)),
            extra_bias: None,
        })
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut out = self.inner.forward(x)?;
        if let Some(b) = &self.extra_bias {
            out = out.broadcast_add(b)?;
        }
        Ok(out)
    }

    pub(super) fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.inner.move_to_device(dev)?;
        if let Some(b) = &mut self.extra_bias {
            *b = b.to_device(dev)?;
        }
        Ok(())
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.inner.estimated_bytes()
            + self
                .extra_bias
                .as_ref()
                .map(|b| b.elem_count() * b.dtype().size_in_bytes())
                .unwrap_or(0)
    }
}

#[derive(Debug, Clone)]
pub(super) struct ZImageBlock {
    qkv: LinearLayer,
    out: LinearLayer,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    w1: LinearLayer,
    w2: LinearLayer,
    w3: LinearLayer,
    attn_norm1: RmsNorm,
    attn_norm2: RmsNorm,
    ffn_norm1: RmsNorm,
    ffn_norm2: RmsNorm,
    ada_ln: Option<ZImageLinearWithBias>,
    dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
}

impl ZImageBlock {
    pub(super) fn load(
        vb: VarBuilder,
        full_prefix: &str,
        cfg: &ZImageConfig,
        with_modulation: bool,
        quant: Option<&NativeQuantWeights>,
    ) -> Result<Self> {
        let hd = cfg.head_dim();
        let q_dim = cfg.n_heads * hd;
        let kv_dim = cfg.n_kv_heads * hd;
        let qkv_out = q_dim + 2 * kv_dim;
        let ada_ln = if with_modulation {
            Some(ZImageLinearWithBias::load(
                vb.pp("adaLN_modulation.0"),
                cfg.dim.min(256),
                4 * cfg.dim,
                quant,
                &format!("{full_prefix}adaLN_modulation.0"),
            )?)
        } else {
            None
        };
        Ok(Self {
            qkv: load_lin(
                vb.pp("attention.qkv"),
                cfg.dim,
                qkv_out,
                quant,
                &format!("{full_prefix}attention.qkv"),
            )?,
            out: load_lin(
                vb.pp("attention.out"),
                q_dim,
                cfg.dim,
                quant,
                &format!("{full_prefix}attention.out"),
            )?,
            q_norm: rms_norm(hd, NORM_EPS, vb.pp("attention.q_norm"))?,
            k_norm: rms_norm(hd, NORM_EPS, vb.pp("attention.k_norm"))?,
            w1: load_lin(
                vb.pp("feed_forward.w1"),
                cfg.dim,
                cfg.ffn_hidden_dim,
                quant,
                &format!("{full_prefix}feed_forward.w1"),
            )?,
            w2: load_lin(
                vb.pp("feed_forward.w2"),
                cfg.ffn_hidden_dim,
                cfg.dim,
                quant,
                &format!("{full_prefix}feed_forward.w2"),
            )?,
            w3: load_lin(
                vb.pp("feed_forward.w3"),
                cfg.dim,
                cfg.ffn_hidden_dim,
                quant,
                &format!("{full_prefix}feed_forward.w3"),
            )?,
            attn_norm1: rms_norm(cfg.dim, NORM_EPS, vb.pp("attention_norm1"))?,
            attn_norm2: rms_norm(cfg.dim, NORM_EPS, vb.pp("attention_norm2"))?,
            ffn_norm1: rms_norm(cfg.dim, NORM_EPS, vb.pp("ffn_norm1"))?,
            ffn_norm2: rms_norm(cfg.dim, NORM_EPS, vb.pp("ffn_norm2"))?,
            ada_ln,
            dim: cfg.dim,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: hd,
        })
    }

    fn run_attention(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let (b, seq, _) = x.dims3()?;
        let q_dim = self.n_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let qkv = self.qkv.forward(x)?;
        let scale = 1.0f64 / (self.head_dim as f64).sqrt();

        let use_bshd_fused = anima_cuda_ops::cuda_available()
            && x.device().is_cuda()
            && x.dtype() == DType::BF16
            && self.n_heads == self.n_kv_heads
            && matches!(self.head_dim, 64 | 128)
            && (b == 1 || cos.dims()[0] == 1)
            && matches!(
                anima_cuda_ops::selected_attn_backend(),
                anima_cuda_ops::AttnBackend::Sage
                    | anima_cuda_ops::AttnBackend::Fa2
                    | anima_cuda_ops::AttnBackend::CutileAot
            );
        if use_bshd_fused {
            let qkv_stride = q_dim + 2 * kv_dim;
            let eps = NORM_EPS as f32;
            let q_b = anima_cuda_ops::fused_rmsnorm_rope_interleaved_bshd_bf16(
                &qkv,
                self.q_norm.weight(),
                cos,
                sin,
                self.n_heads,
                self.head_dim,
                qkv_stride,
                0,
                eps,
            )?;
            let k_b = anima_cuda_ops::fused_rmsnorm_rope_interleaved_bshd_bf16(
                &qkv,
                self.k_norm.weight(),
                cos,
                sin,
                self.n_kv_heads,
                self.head_dim,
                qkv_stride,
                q_dim,
                eps,
            )?;
            let attn_out = anima_cuda_ops::attn_bshd_strided_v_auto(
                &q_b,
                &k_b,
                &qkv,
                qkv_stride,
                q_dim + kv_dim,
                scale as f32,
                false,
            )?;
            let ctx = attn_out.reshape((b, seq, q_dim))?;
            return Ok(self.out.forward(&ctx)?);
        }

        let q = qkv
            .narrow(2, 0, q_dim)?
            .reshape((b, seq, self.n_heads, self.head_dim))?;
        let k = qkv
            .narrow(2, q_dim, kv_dim)?
            .reshape((b, seq, self.n_kv_heads, self.head_dim))?;
        let v = qkv.narrow(2, q_dim + kv_dim, kv_dim)?.reshape((
            b,
            seq,
            self.n_kv_heads,
            self.head_dim,
        ))?;

        let q = self.q_norm.forward(&q)?.transpose(1, 2)?.contiguous()?;
        let k = self.k_norm.forward(&k)?.transpose(1, 2)?.contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;
        let q = apply_rope_interleaved(&q, cos, sin)?;
        let k = apply_rope_interleaved(&k, cos, sin)?;

        let n_rep = self.n_heads / self.n_kv_heads;
        let (k, v) = if n_rep > 1 {
            let k = k
                .unsqueeze(2)?
                .expand((b, self.n_kv_heads, n_rep, seq, self.head_dim))?
                .reshape((b, self.n_heads, seq, self.head_dim))?
                .contiguous()?;
            let v = v
                .unsqueeze(2)?
                .expand((b, self.n_kv_heads, n_rep, seq, self.head_dim))?
                .reshape((b, self.n_heads, seq, self.head_dim))?
                .contiguous()?;
            (k, v)
        } else {
            (k, v)
        };

        let ctx = if anima_cuda_ops::supports_flash_attn(&q) {
            let q_b = q.transpose(1, 2)?.contiguous()?;
            let k_b = k.transpose(1, 2)?.contiguous()?;
            let v_b = v.transpose(1, 2)?.contiguous()?;
            let attn_out = if anima_cuda_ops::supports_flash_attn_bshd(&q_b) {
                anima_cuda_ops::attn_bshd_auto(&q_b, &k_b, &v_b, scale as f32, false)?
            } else {
                anima_cuda_ops::flash_attn_bf16(&q, &k, &v, scale as f32, false)?
                    .transpose(1, 2)?
                    .contiguous()?
            };
            attn_out.reshape((b, seq, q_dim))?
        } else {
            let att = (q
                .to_dtype(DType::F32)?
                .matmul(&k.to_dtype(DType::F32)?.t()?)?
                * scale)?;
            let probs = candle_nn::ops::softmax_last_dim(&att)?.to_dtype(v.dtype())?;
            probs
                .matmul(&v)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b, seq, q_dim))?
        };
        Ok(self.out.forward(&ctx)?)
    }

    fn run_ffn(&self, x: &Tensor) -> Result<Tensor> {
        let x1 = self.w1.forward(x)?;
        let x3 = self.w3.forward(x)?;
        if anima_cuda_ops::cuda_available() && x.device().is_cuda() && x.dtype() == DType::BF16 {
            if let LinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            } = &self.w2
            {
                return Ok(anima_cuda_ops::swiglu_split_nvfp4_linear(
                    &x1, &x3, weight, scale, *scale_2,
                )?);
            }
            let h = anima_cuda_ops::fused_swiglu_split_bf16(&x1, &x3)?;
            return Ok(self.w2.forward(&h)?);
        }
        let h = (x1.silu()? * x3)?;
        Ok(self.w2.forward(&h)?)
    }

    pub(super) fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        adaln_input: Option<&Tensor>,
    ) -> Result<Tensor> {
        let use_cuda_bf16 =
            anima_cuda_ops::cuda_available() && x.device().is_cuda() && x.dtype() == DType::BF16;
        let eps = NORM_EPS as f32;
        if let Some(ada) = &self.ada_ln {
            let t_in = adaln_input.context("ZImage modulated block missing adaln_input")?;
            let mods = ada.forward(t_in)?;
            let scale_msa = mods.narrow(1, 0, self.dim)?.unsqueeze(1)?;
            let gate_msa = mods.narrow(1, self.dim, self.dim)?.unsqueeze(1)?;
            let scale_mlp = mods.narrow(1, 2 * self.dim, self.dim)?.unsqueeze(1)?;
            let gate_mlp = mods.narrow(1, 3 * self.dim, self.dim)?.unsqueeze(1)?;

            if use_cuda_bf16 {
                let a_in = anima_cuda_ops::fused_modulated_rmsnorm_bf16(
                    x,
                    self.attn_norm1.weight(),
                    Some(&scale_msa),
                    None,
                    eps,
                )?;
                let a_out = self.run_attention(&a_in, cos, sin)?;
                let x = anima_cuda_ops::fused_rmsnorm_tanh_gate_res_bf16(
                    x,
                    &a_out,
                    self.attn_norm2.weight(),
                    &gate_msa,
                    eps,
                )?;
                let f_in = anima_cuda_ops::fused_modulated_rmsnorm_bf16(
                    &x,
                    self.ffn_norm1.weight(),
                    Some(&scale_mlp),
                    None,
                    eps,
                )?;
                let f_out = self.run_ffn(&f_in)?;
                return Ok(anima_cuda_ops::fused_rmsnorm_tanh_gate_res_bf16(
                    &x,
                    &f_out,
                    self.ffn_norm2.weight(),
                    &gate_mlp,
                    eps,
                )?);
            }

            let gate_msa = gate_msa.tanh()?;
            let gate_mlp = gate_mlp.tanh()?;
            let a_in = self
                .attn_norm1
                .forward(x)?
                .broadcast_mul(&(&scale_msa + 1.0)?)?;
            let a_out = self
                .attn_norm2
                .forward(&self.run_attention(&a_in, cos, sin)?)?;
            let x = (x + a_out.broadcast_mul(&gate_msa)?)?;

            let f_in = self
                .ffn_norm1
                .forward(&x)?
                .broadcast_mul(&(&scale_mlp + 1.0)?)?;
            let f_out = self.ffn_norm2.forward(&self.run_ffn(&f_in)?)?;
            Ok((x + f_out.broadcast_mul(&gate_mlp)?)?)
        } else if use_cuda_bf16 {
            let a_in = anima_cuda_ops::fused_rmsnorm_bf16(x, self.attn_norm1.weight(), eps)?;
            let a_raw = self.run_attention(&a_in, cos, sin)?;
            let a_out = anima_cuda_ops::fused_rmsnorm_bf16(&a_raw, self.attn_norm2.weight(), eps)?;
            let x = (x + a_out)?;
            let f_in = anima_cuda_ops::fused_rmsnorm_bf16(&x, self.ffn_norm1.weight(), eps)?;
            let f_raw = self.run_ffn(&f_in)?;
            let f_out = anima_cuda_ops::fused_rmsnorm_bf16(&f_raw, self.ffn_norm2.weight(), eps)?;
            Ok((x + f_out)?)
        } else {
            let a_out = self.attn_norm2.forward(&self.run_attention(
                &self.attn_norm1.forward(x)?,
                cos,
                sin,
            )?)?;
            let x = (x + a_out)?;
            let f_out = self
                .ffn_norm2
                .forward(&self.run_ffn(&self.ffn_norm1.forward(&x)?)?)?;
            Ok((x + f_out)?)
        }
    }

    pub(super) fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.qkv.move_to_device(dev)?;
        self.out.move_to_device(dev)?;
        rms_to_dev(&mut self.q_norm, dev)?;
        rms_to_dev(&mut self.k_norm, dev)?;
        self.w1.move_to_device(dev)?;
        self.w2.move_to_device(dev)?;
        self.w3.move_to_device(dev)?;
        rms_to_dev(&mut self.attn_norm1, dev)?;
        rms_to_dev(&mut self.attn_norm2, dev)?;
        rms_to_dev(&mut self.ffn_norm1, dev)?;
        rms_to_dev(&mut self.ffn_norm2, dev)?;
        if let Some(ada) = &mut self.ada_ln {
            ada.move_to_device(dev)?;
        }
        Ok(())
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.qkv.estimated_bytes()
            + self.out.estimated_bytes()
            + rms_bytes(&self.q_norm)
            + rms_bytes(&self.k_norm)
            + self.w1.estimated_bytes()
            + self.w2.estimated_bytes()
            + self.w3.estimated_bytes()
            + rms_bytes(&self.attn_norm1)
            + rms_bytes(&self.attn_norm2)
            + rms_bytes(&self.ffn_norm1)
            + rms_bytes(&self.ffn_norm2)
            + self
                .ada_ln
                .as_ref()
                .map(ZImageLinearWithBias::estimated_bytes)
                .unwrap_or(0)
    }
}

pub(super) fn pad_to_multiple(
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
    let pad = pad_token
        .to_device(feats.device())?
        .to_dtype(feats.dtype())?
        .unsqueeze(0)?
        .repeat((b, extra, 1))?;
    Ok((Tensor::cat(&[feats, &pad], 1)?, extra))
}

pub(super) fn build_cap_pos_ids(padded_len: usize, device: &Device) -> Result<Tensor> {
    let mut ids = Vec::with_capacity(padded_len * 3);
    for i in 0..padded_len {
        ids.push((i + 1) as f32);
        ids.push(0.0);
        ids.push(0.0);
    }
    Ok(Tensor::from_vec(ids, (1, padded_len, 3), device)?)
}

pub(super) fn build_img_pos_ids(
    start_t: usize,
    hp: usize,
    wp: usize,
    pad_extra: usize,
    device: &Device,
) -> Result<Tensor> {
    let valid = hp * wp;
    let total = valid + pad_extra;
    let mut ids = Vec::with_capacity(total * 3);
    let st = start_t as f32;
    for r in 0..hp {
        for c in 0..wp {
            ids.push(st);
            ids.push(r as f32);
            ids.push(c as f32);
        }
    }
    for _ in 0..pad_extra {
        ids.push(0.0);
        ids.push(0.0);
        ids.push(0.0);
    }
    Ok(Tensor::from_vec(ids, (1, total, 3), device)?)
}
