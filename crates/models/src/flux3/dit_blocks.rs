use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::{Linear, Module, RmsNorm, VarBuilder};

use super::dit::Flux3Config;
use crate::common::{LayerNormNoAffine, LinearLayer, NativeQuantWeights, apply_rope_interleaved};

const EPS: f64 = 1e-6;

pub(super) fn load_lin_nb(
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

fn load_rms_norm_flex(vb: VarBuilder, dim: usize, eps: f64) -> Result<RmsNorm> {
    let w = vb.get(dim, "scale").or_else(|_| vb.get(dim, "weight"))?;
    Ok(RmsNorm::new(w, eps))
}

fn rms_bytes(n: &RmsNorm) -> usize {
    n.weight().elem_count() * n.weight().dtype().size_in_bytes()
}

fn rms_to_dev(n: &mut RmsNorm, dev: &Device) -> Result<()> {
    *n = RmsNorm::new(n.weight().to_device(dev)?, EPS);
    Ok(())
}

/// Sinusoidal timestep embedding matching `comfy/ldm/flux/layers.py::timestep_embedding`.
pub fn flux_timestep_embedding(
    t: &Tensor,
    dim: usize,
    max_period: f64,
    time_factor: f64,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let t_vals = t
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?;
    let half = dim / 2;
    let log_max = max_period.ln();
    let freqs: Vec<f32> = (0..half)
        .map(|i| (-(log_max * (i as f64) / (half as f64))).exp() as f32)
        .collect();
    let mut out = Vec::with_capacity(t_vals.len() * dim);
    for &tv in &t_vals {
        let scaled = tv * (time_factor as f32);
        for &f in &freqs {
            out.push((scaled * f).cos());
        }
        for &f in &freqs {
            out.push((scaled * f).sin());
        }
        if dim % 2 == 1 {
            out.push(0.0);
        }
    }
    Ok(Tensor::from_vec(out, (t_vals.len(), dim), device)?.to_dtype(dtype)?)
}

#[derive(Debug, Clone)]
pub(super) struct MlpEmbedder {
    in_layer: LinearLayer,
    out_layer: LinearLayer,
}

impl MlpEmbedder {
    pub(super) fn load(
        vb: VarBuilder,
        full_prefix: &str,
        in_dim: usize,
        hidden: usize,
        quant: Option<&NativeQuantWeights>,
    ) -> Result<Self> {
        Ok(Self {
            in_layer: load_lin_nb(
                vb.pp("in_layer"),
                in_dim,
                hidden,
                quant,
                &format!("{full_prefix}in_layer"),
            )?,
            out_layer: load_lin_nb(
                vb.pp("out_layer"),
                hidden,
                hidden,
                quant,
                &format!("{full_prefix}out_layer"),
            )?,
        })
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.out_layer.forward(&self.in_layer.forward(x)?.silu()?)?)
    }

    pub(super) fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.in_layer.move_to_device(dev)?;
        self.out_layer.move_to_device(dev)?;
        Ok(())
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.in_layer.estimated_bytes() + self.out_layer.estimated_bytes()
    }
}

#[derive(Debug, Clone)]
pub(super) struct ModOut {
    pub(super) shift: Tensor,
    pub(super) scale: Tensor,
    pub(super) gate: Tensor,
}

#[derive(Debug, Clone)]
pub(super) struct Modulation {
    lin: LinearLayer,
    hidden: usize,
}

impl Modulation {
    pub(super) fn load(
        vb: VarBuilder,
        full_prefix: &str,
        hidden: usize,
        quant: Option<&NativeQuantWeights>,
    ) -> Result<Self> {
        Ok(Self {
            lin: load_lin_nb(
                vb.pp("lin"),
                hidden,
                3 * hidden,
                quant,
                &format!("{full_prefix}lin"),
            )?,
            hidden,
        })
    }

    pub(super) fn forward(&self, vec: &Tensor) -> Result<ModOut> {
        let v = if vec.rank() == 2 {
            vec.unsqueeze(1)?
        } else {
            vec.clone()
        };
        let out = self.lin.forward(&v.silu()?)?;
        let shift = out.narrow(2, 0, self.hidden)?;
        let scale = out.narrow(2, self.hidden, self.hidden)?;
        let gate = out.narrow(2, 2 * self.hidden, self.hidden)?;
        Ok(ModOut { shift, scale, gate })
    }

    pub(super) fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.lin.move_to_device(dev)?;
        Ok(())
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.lin.estimated_bytes()
    }
}

#[derive(Debug, Clone)]
enum Flux3Qkv {
    Fused(LinearLayer),
    Split {
        q_proj: LinearLayer,
        k_proj: LinearLayer,
        v_proj: LinearLayer,
    },
}

impl Flux3Qkv {
    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        match self {
            Flux3Qkv::Fused(l) => l.move_to_device(dev)?,
            Flux3Qkv::Split {
                q_proj,
                k_proj,
                v_proj,
            } => {
                q_proj.move_to_device(dev)?;
                k_proj.move_to_device(dev)?;
                v_proj.move_to_device(dev)?;
            }
        }
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        match self {
            Flux3Qkv::Fused(l) => l.estimated_bytes(),
            Flux3Qkv::Split {
                q_proj,
                k_proj,
                v_proj,
            } => q_proj.estimated_bytes() + k_proj.estimated_bytes() + v_proj.estimated_bytes(),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct Flux3Block {
    qkv: Flux3Qkv,
    mlp_in: LinearLayer,
    attn_out: LinearLayer,
    mlp_out: LinearLayer,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    pre_norm: LayerNormNoAffine,
    hidden_size: usize,
    mlp_hidden_dim: usize,
    num_heads: usize,
    head_dim: usize,
}

enum QkvOut {
    Fused(Tensor),
    Split(Tensor, Tensor, Tensor),
}

impl Flux3Block {
    pub(super) fn load(
        vb: VarBuilder,
        full_prefix: &str,
        cfg: &Flux3Config,
        quant: Option<&NativeQuantWeights>,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let mlp_h = cfg.mlp_hidden_dim();
        let qkv = if cfg.fused_qkv {
            Flux3Qkv::Fused(load_lin_nb(
                vb.pp("qkv"),
                h,
                3 * h,
                quant,
                &format!("{full_prefix}qkv"),
            )?)
        } else {
            Flux3Qkv::Split {
                q_proj: load_lin_nb(
                    vb.pp("q_proj"),
                    h,
                    h,
                    quant,
                    &format!("{full_prefix}q_proj"),
                )?,
                k_proj: load_lin_nb(
                    vb.pp("k_proj"),
                    h,
                    h,
                    quant,
                    &format!("{full_prefix}k_proj"),
                )?,
                v_proj: load_lin_nb(
                    vb.pp("v_proj"),
                    h,
                    h,
                    quant,
                    &format!("{full_prefix}v_proj"),
                )?,
            }
        };
        Ok(Self {
            qkv,
            mlp_in: load_lin_nb(
                vb.pp("mlp_in"),
                h,
                2 * mlp_h,
                quant,
                &format!("{full_prefix}mlp_in"),
            )?,
            attn_out: load_lin_nb(
                vb.pp("attn_out"),
                h,
                h,
                quant,
                &format!("{full_prefix}attn_out"),
            )?,
            mlp_out: load_lin_nb(
                vb.pp("mlp_out"),
                mlp_h,
                h,
                quant,
                &format!("{full_prefix}mlp_out"),
            )?,
            q_norm: load_rms_norm_flex(vb.pp("norm.query_norm"), cfg.head_dim(), EPS)?,
            k_norm: load_rms_norm_flex(vb.pp("norm.key_norm"), cfg.head_dim(), EPS)?,
            pre_norm: LayerNormNoAffine::new(EPS),
            hidden_size: h,
            mlp_hidden_dim: mlp_h,
            num_heads: cfg.num_heads,
            head_dim: cfg.head_dim(),
        })
    }

    fn modulate_span(&self, x: &Tensor, m: &ModOut) -> Result<Tensor> {
        if anima_cuda_ops::cuda_available() && x.device().is_cuda() && x.dtype() == DType::BF16 {
            let b = m.scale.dims()[0];
            let scale_2d = m.scale.reshape((b, self.hidden_size))?;
            let shift_2d = m.shift.reshape((b, self.hidden_size))?;
            return Ok(anima_cuda_ops::fused_adaln_layernorm_bf16(
                x, &scale_2d, &shift_2d, EPS as f32,
            )?);
        }
        let n = self.pre_norm.forward(x)?;
        let scale_p1 = (&m.scale + 1.0)?;
        Ok(n.broadcast_mul(&scale_p1)?.broadcast_add(&m.shift)?)
    }

    fn try_prequant_qkv_mlp(
        &self,
        x: &Tensor,
        m: &ModOut,
        b: usize,
        n: usize,
    ) -> Result<Option<(QkvOut, Tensor)>> {
        if !anima_cuda_ops::cuda_available()
            || !x.device().is_cuda()
            || x.dtype() != DType::BF16
            || !self.hidden_size.is_multiple_of(16)
        {
            return Ok(None);
        }
        let LinearLayer::Nvfp4 {
            weight: mw,
            scale: ms,
            scale_2: ms2,
        } = &self.mlp_in
        else {
            return Ok(None);
        };
        let scale_2d = m.scale.reshape((b, self.hidden_size))?;
        let shift_2d = m.shift.reshape((b, self.hidden_size))?;
        match &self.qkv {
            Flux3Qkv::Fused(LinearLayer::Nvfp4 {
                weight: qw,
                scale: qs,
                scale_2: qs2,
            }) => {
                let xq =
                    anima_cuda_ops::adaln_quantize_nvfp4_bf16(x, &scale_2d, &shift_2d, EPS as f32)?;
                let qkv = anima_cuda_ops::nvfp4_linear_prequant(&xq, qw, qs, *qs2, &[b, n])?;
                let mlp = anima_cuda_ops::nvfp4_linear_prequant(&xq, mw, ms, *ms2, &[b, n])?;
                Ok(Some((QkvOut::Fused(qkv), mlp)))
            }
            Flux3Qkv::Split {
                q_proj:
                    LinearLayer::Nvfp4 {
                        weight: qw,
                        scale: qs,
                        scale_2: qs2,
                    },
                k_proj:
                    LinearLayer::Nvfp4 {
                        weight: kw,
                        scale: ks,
                        scale_2: ks2,
                    },
                v_proj:
                    LinearLayer::Nvfp4 {
                        weight: vw,
                        scale: vs,
                        scale_2: vs2,
                    },
            } => {
                let xq =
                    anima_cuda_ops::adaln_quantize_nvfp4_bf16(x, &scale_2d, &shift_2d, EPS as f32)?;
                let q = anima_cuda_ops::nvfp4_linear_prequant(&xq, qw, qs, *qs2, &[b, n])?;
                let k = anima_cuda_ops::nvfp4_linear_prequant(&xq, kw, ks, *ks2, &[b, n])?;
                let v = anima_cuda_ops::nvfp4_linear_prequant(&xq, vw, vs, *vs2, &[b, n])?;
                let mlp = anima_cuda_ops::nvfp4_linear_prequant(&xq, mw, ms, *ms2, &[b, n])?;
                Ok(Some((QkvOut::Split(q, k, v), mlp)))
            }
            _ => Ok(None),
        }
    }

    fn run_attention(
        &self,
        qkv: QkvOut,
        cos: &Tensor,
        sin: &Tensor,
        b: usize,
        n: usize,
        use_cuda_bf16: bool,
    ) -> Result<Tensor> {
        let scale = 1.0f64 / (self.head_dim as f64).sqrt();
        let can_bshd_fused = use_cuda_bf16
            && matches!(self.head_dim, 64 | 128)
            && (b == 1 || cos.dims()[0] == 1)
            && matches!(
                anima_cuda_ops::selected_attn_backend(),
                anima_cuda_ops::AttnBackend::Sage
                    | anima_cuda_ops::AttnBackend::Fa2
                    | anima_cuda_ops::AttnBackend::CutileAot
            );
        if can_bshd_fused {
            let eps = EPS as f32;
            let attn_out = match qkv {
                QkvOut::Fused(qkv) => {
                    let stride = 3 * self.hidden_size;
                    let q_b = anima_cuda_ops::fused_rmsnorm_rope_interleaved_bshd_bf16(
                        &qkv,
                        self.q_norm.weight(),
                        cos,
                        sin,
                        self.num_heads,
                        self.head_dim,
                        stride,
                        0,
                        eps,
                    )?;
                    let k_b = anima_cuda_ops::fused_rmsnorm_rope_interleaved_bshd_bf16(
                        &qkv,
                        self.k_norm.weight(),
                        cos,
                        sin,
                        self.num_heads,
                        self.head_dim,
                        stride,
                        self.hidden_size,
                        eps,
                    )?;
                    anima_cuda_ops::attn_bshd_strided_v_auto(
                        &q_b,
                        &k_b,
                        &qkv,
                        stride,
                        2 * self.hidden_size,
                        scale as f32,
                        false,
                    )?
                }
                QkvOut::Split(q, k, v) => {
                    let q_b = anima_cuda_ops::fused_rmsnorm_rope_interleaved_bshd_bf16(
                        &q,
                        self.q_norm.weight(),
                        cos,
                        sin,
                        self.num_heads,
                        self.head_dim,
                        self.hidden_size,
                        0,
                        eps,
                    )?;
                    let k_b = anima_cuda_ops::fused_rmsnorm_rope_interleaved_bshd_bf16(
                        &k,
                        self.k_norm.weight(),
                        cos,
                        sin,
                        self.num_heads,
                        self.head_dim,
                        self.hidden_size,
                        0,
                        eps,
                    )?;
                    let v_b = v.reshape((b, n, self.num_heads, self.head_dim))?;
                    anima_cuda_ops::attn_bshd_auto(&q_b, &k_b, &v_b, scale as f32, false)?
                }
            };
            return Ok(self
                .attn_out
                .forward(&attn_out.reshape((b, n, self.hidden_size))?)?);
        }

        let (q, k, v) = match qkv {
            QkvOut::Fused(qkv) => (
                qkv.narrow(2, 0, self.hidden_size)?,
                qkv.narrow(2, self.hidden_size, self.hidden_size)?,
                qkv.narrow(2, 2 * self.hidden_size, self.hidden_size)?,
            ),
            QkvOut::Split(q, k, v) => (q, k, v),
        };
        let q = self
            .q_norm
            .forward(&q.reshape((b, n, self.num_heads, self.head_dim))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_norm
            .forward(&k.reshape((b, n, self.num_heads, self.head_dim))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((b, n, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let q = apply_rope_interleaved(&q, cos, sin)?;
        let k = apply_rope_interleaved(&k, cos, sin)?;
        let attn_ctx = if anima_cuda_ops::supports_flash_attn(&q) {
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
            attn_out.reshape((b, n, self.hidden_size))?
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
                .reshape((b, n, self.hidden_size))?
        };
        Ok(self.attn_out.forward(&attn_ctx)?)
    }

    pub(super) fn forward(
        &self,
        x: &Tensor,
        spans: &[(usize, usize, &ModOut)],
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let (b, n, _) = x.dims3()?;
        let use_cuda_bf16 =
            anima_cuda_ops::cuda_available() && x.device().is_cuda() && x.dtype() == DType::BF16;

        let (qkv, mlp) = if spans.len() == 1
            && let Some(pre) = self.try_prequant_qkv_mlp(x, spans[0].2, b, n)?
        {
            pre
        } else {
            let x_mod = if spans.len() == 1 {
                self.modulate_span(x, spans[0].2)?
            } else {
                let mut segs = Vec::with_capacity(spans.len());
                for &(start, end, m) in spans {
                    segs.push(self.modulate_span(&x.narrow(1, start, end - start)?, m)?);
                }
                let refs: Vec<&Tensor> = segs.iter().collect();
                Tensor::cat(&refs, 1)?
            };
            let mlp = self.mlp_in.forward(&x_mod)?;
            let qkv = match &self.qkv {
                Flux3Qkv::Fused(lin) => QkvOut::Fused(lin.forward(&x_mod)?),
                Flux3Qkv::Split {
                    q_proj,
                    k_proj,
                    v_proj,
                } => QkvOut::Split(
                    q_proj.forward(&x_mod)?,
                    k_proj.forward(&x_mod)?,
                    v_proj.forward(&x_mod)?,
                ),
            };
            (qkv, mlp)
        };

        let attn_o = self.run_attention(qkv, cos, sin, b, n, use_cuda_bf16)?;

        let mlp_o = if use_cuda_bf16 {
            if let LinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            } = &self.mlp_out
            {
                anima_cuda_ops::swiglu_nvfp4_linear(&mlp, weight, scale, *scale_2)?
            } else {
                let h = anima_cuda_ops::fused_swiglu_bf16(&mlp)?;
                self.mlp_out.forward(&h)?
            }
        } else {
            let g = mlp.narrow(2, 0, self.mlp_hidden_dim)?.silu()?;
            let u = mlp.narrow(2, self.mlp_hidden_dim, self.mlp_hidden_dim)?;
            self.mlp_out.forward(&(g * u)?)?
        };
        let combined = (attn_o + mlp_o)?;

        if spans.len() == 1 {
            if use_cuda_bf16 {
                let gate_2d = spans[0].2.gate.reshape((b, self.hidden_size))?;
                return Ok(anima_cuda_ops::fused_residual_gate_bf16(
                    x, &combined, &gate_2d,
                )?);
            }
            return Ok((x + combined.broadcast_mul(&spans[0].2.gate)?)?);
        }
        let mut out_segs = Vec::with_capacity(spans.len());
        for &(start, end, m) in spans {
            let len = end - start;
            let xs = x.narrow(1, start, len)?;
            let cs = combined.narrow(1, start, len)?;
            if use_cuda_bf16 {
                let gate_2d = m.gate.reshape((b, self.hidden_size))?;
                out_segs.push(anima_cuda_ops::fused_residual_gate_bf16(
                    &xs, &cs, &gate_2d,
                )?);
            } else {
                out_segs.push((xs + cs.broadcast_mul(&m.gate)?)?);
            }
        }
        let refs: Vec<&Tensor> = out_segs.iter().collect();
        Ok(Tensor::cat(&refs, 1)?)
    }

    pub(super) fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.qkv.move_to_device(dev)?;
        self.mlp_in.move_to_device(dev)?;
        self.attn_out.move_to_device(dev)?;
        self.mlp_out.move_to_device(dev)?;
        rms_to_dev(&mut self.q_norm, dev)?;
        rms_to_dev(&mut self.k_norm, dev)?;
        Ok(())
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.qkv.estimated_bytes()
            + self.mlp_in.estimated_bytes()
            + self.attn_out.estimated_bytes()
            + self.mlp_out.estimated_bytes()
            + rms_bytes(&self.q_norm)
            + rms_bytes(&self.k_norm)
    }
}

#[derive(Debug, Clone)]
pub(super) struct FinalLayer {
    norm_final: LayerNormNoAffine,
    ada_ln: LinearLayer,
    linear: LinearLayer,
    hidden: usize,
}

impl FinalLayer {
    pub(super) fn load(
        vb: VarBuilder,
        full_prefix: &str,
        hidden: usize,
        out_channels: usize,
        quant: Option<&NativeQuantWeights>,
    ) -> Result<Self> {
        Ok(Self {
            norm_final: LayerNormNoAffine::new(EPS),
            ada_ln: load_lin_nb(
                vb.pp("adaLN_modulation.1"),
                hidden,
                2 * hidden,
                quant,
                &format!("{full_prefix}adaLN_modulation.1"),
            )?,
            linear: load_lin_nb(
                vb.pp("linear"),
                hidden,
                out_channels,
                quant,
                &format!("{full_prefix}linear"),
            )?,
            hidden,
        })
    }

    pub(super) fn forward(&self, x: &Tensor, vec: &Tensor) -> Result<Tensor> {
        let v = if vec.rank() == 2 {
            vec.unsqueeze(1)?
        } else {
            vec.clone()
        };
        let mod_out = self.ada_ln.forward(&v.silu()?)?;
        // Verified against ComfyUI comfy/ldm/flux/layers.py::LastLayer: (shift, scale).
        let shift = mod_out.narrow(2, 0, self.hidden)?;
        let scale = mod_out.narrow(2, self.hidden, self.hidden)?;
        let h =
            if anima_cuda_ops::cuda_available() && x.device().is_cuda() && x.dtype() == DType::BF16
            {
                let b = scale.dims()[0];
                let s_2d = scale.reshape((b, self.hidden))?;
                let sh_2d = shift.reshape((b, self.hidden))?;
                anima_cuda_ops::fused_adaln_layernorm_bf16(x, &s_2d, &sh_2d, EPS as f32)?
            } else {
                self.norm_final
                    .forward(x)?
                    .broadcast_mul(&(&scale + 1.0)?)?
                    .broadcast_add(&shift)?
            };
        Ok(self.linear.forward(&h)?)
    }

    pub(super) fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.ada_ln.move_to_device(dev)?;
        self.linear.move_to_device(dev)?;
        Ok(())
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.ada_ln.estimated_bytes() + self.linear.estimated_bytes()
    }
}
