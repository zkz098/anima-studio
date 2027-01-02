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
    fn forward(&self, x: &Tensor, hidden: usize) -> Result<(Tensor, Tensor, Tensor)> {
        match self {
            Flux3Qkv::Fused(lin) => {
                let qkv = lin.forward(x)?;
                Ok((
                    qkv.narrow(2, 0, hidden)?,
                    qkv.narrow(2, hidden, hidden)?,
                    qkv.narrow(2, 2 * hidden, hidden)?,
                ))
            }
            Flux3Qkv::Split {
                q_proj,
                k_proj,
                v_proj,
            } => Ok((q_proj.forward(x)?, k_proj.forward(x)?, v_proj.forward(x)?)),
        }
    }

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
        let n = self.pre_norm.forward(x)?;
        let scale_p1 = (&m.scale + 1.0)?;
        Ok(n.broadcast_mul(&scale_p1)?.broadcast_add(&m.shift)?)
    }

    pub(super) fn forward(
        &self,
        x: &Tensor,
        spans: &[(usize, usize, &ModOut)],
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let (b, n, _) = x.dims3()?;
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

        let (q, k, v) = self.qkv.forward(&x_mod, self.hidden_size)?;
        let mlp = self.mlp_in.forward(&x_mod)?;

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
        let scale = 1.0f64 / (self.head_dim as f64).sqrt();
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
        let attn_o = self.attn_out.forward(&attn_ctx)?;

        let g = mlp.narrow(2, 0, self.mlp_hidden_dim)?.silu()?;
        let u = mlp.narrow(2, self.mlp_hidden_dim, self.mlp_hidden_dim)?;
        let mlp_o = self.mlp_out.forward(&(g * u)?)?;
        let combined = (attn_o + mlp_o)?;

        if spans.len() == 1 {
            return Ok((x + combined.broadcast_mul(&spans[0].2.gate)?)?);
        }
        let mut out_segs = Vec::with_capacity(spans.len());
        for &(start, end, m) in spans {
            let len = end - start;
            let xs = x.narrow(1, start, len)?;
            let cs = combined.narrow(1, start, len)?;
            out_segs.push((xs + cs.broadcast_mul(&m.gate)?)?);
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
        let h = self
            .norm_final
            .forward(x)?
            .broadcast_mul(&(&scale + 1.0)?)?
            .broadcast_add(&shift)?;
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
