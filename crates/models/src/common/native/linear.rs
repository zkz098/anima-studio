use anima_tensor::nn::Linear;
use anima_tensor::{Device, Tensor, VarPrefix};
use anyhow::Result;

use super::lora::NativeLoraBypass;

/// Zero-Candle linear layer supporting dense BF16/F32 (cuBLASLt), Blackwell
/// quantized MXFP8, NVFP4, INT8 (+ ConvRot) weights, and runtime LoRA bypass.
#[derive(Clone)]
pub enum NativeLinearLayer {
    Dense(Linear),
    Mxfp8 {
        weight: Tensor,
        scale: Tensor,
    },
    Nvfp4 {
        weight: Tensor,
        scale: Tensor,
        scale_2: f32,
    },
    Int8Rowwise {
        weight: Tensor,
        scale: Tensor,
        convrot_groupsize: usize,
    },
    /// Low-rank BF16 SVD residual branch (`y = base(x) + (x @ down_t) @ up_t`),
    /// paired with SVDQuant quantized weights (`.svd_down` `[in_dim, rank]`, `.svd_up` `[rank, out_dim]`).
    SvdBranch {
        base: Box<NativeLinearLayer>,
        down_t: Tensor,
        up_t: Tensor,
    },
    Bypass {
        base: Box<NativeLinearLayer>,
        lora: NativeLoraBypass,
    },
    WithBias {
        inner: Box<NativeLinearLayer>,
        bias: Tensor,
    },
}

impl NativeLinearLayer {
    pub fn load_dense(
        vb: &VarPrefix,
        in_dim: usize,
        out_dim: usize,
        with_bias: bool,
    ) -> Result<Self> {
        let lin = Linear::load(vb, in_dim, out_dim, with_bias)?;
        Ok(Self::Dense(lin))
    }

    pub fn load_with_quant(
        vb: &VarPrefix,
        in_dim: usize,
        out_dim: usize,
        with_bias: bool,
        quant: Option<&std::collections::HashMap<String, NativeLinearLayer>>,
        full_key: &str,
    ) -> Result<Self> {
        if let Some(q) = quant
            && let Some(layer) = q.get(full_key)
        {
            let inner = layer.clone();
            if with_bias && let Some(bias) = vb.get_opt((out_dim,), "bias")? {
                return Ok(Self::WithBias {
                    inner: Box::new(inner),
                    bias,
                });
            }
            return Ok(inner);
        }
        Self::load_dense(vb, in_dim, out_dim, with_bias)
    }

    pub fn out_features(&self) -> Option<usize> {
        match self {
            Self::Dense(l) => l.weight().dims().first().copied(),
            Self::Mxfp8 { weight, .. }
            | Self::Nvfp4 { weight, .. }
            | Self::Int8Rowwise { weight, .. } => weight.dims().first().copied(),
            Self::SvdBranch { base, .. } | Self::Bypass { base, .. } => base.out_features(),
            Self::WithBias { inner, .. } => inner.out_features(),
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(l) => Ok(l.forward(x)?),
            Self::Mxfp8 { weight, scale } => {
                Ok(anima_cuda_ops::native::mxfp8_linear(x, weight, scale)?)
            }
            Self::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => Ok(anima_cuda_ops::native::nvfp4_linear(
                x, weight, scale, *scale_2,
            )?),
            Self::Int8Rowwise {
                weight,
                scale,
                convrot_groupsize,
            } => Ok(anima_cuda_ops::native::int8_convrot_linear_bf16(
                x,
                weight,
                scale,
                *convrot_groupsize,
            )?),
            Self::SvdBranch { base, down_t, up_t } => {
                let base_out = base.forward(x)?;
                let in_dim = down_t.dims()[0];
                let x_elems = x.elem_count();
                if in_dim == 0 || !x_elems.is_multiple_of(in_dim) {
                    anyhow::bail!(
                        "SvdBranch input shape {:?} incompatible with down_t {:?}",
                        x.dims(),
                        down_t.dims()
                    );
                }
                let m = x_elems / in_dim;
                let mut x2d = x.contiguous()?.reshape((m, in_dim))?;
                if x2d.dtype() != down_t.dtype() {
                    x2d = x2d.to_dtype(down_t.dtype())?;
                }
                let delta2d = x2d.matmul(down_t)?.matmul(up_t)?;
                let mut delta = delta2d.reshape(base_out.shape().clone())?;
                if delta.dtype() != base_out.dtype() {
                    delta = delta.to_dtype(base_out.dtype())?;
                }
                Ok(base_out.add(&delta)?)
            }
            Self::Bypass { base, lora } => {
                let base_out = base.forward(x)?;
                lora.apply(x, &base_out, None)
            }
            Self::WithBias { inner, bias } => {
                let out = inner.forward(x)?;
                Ok(out.broadcast_add(bias)?)
            }
        }
    }

    pub fn update_lora_strengths(&mut self, strengths: &[f32]) -> Result<bool> {
        match self {
            Self::SvdBranch { base, .. } => base.update_lora_strengths(strengths),
            Self::Bypass { base, lora } => {
                let a = base.update_lora_strengths(strengths)?;
                let b = lora.update_strengths(strengths)?;
                Ok(a && b)
            }
            Self::WithBias { inner, .. } => inner.update_lora_strengths(strengths),
            _ => Ok(true),
        }
    }

    pub fn nvfp4_parts(&self) -> Option<(&Tensor, &Tensor, f32)> {
        match self {
            Self::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => Some((weight, scale, *scale_2)),
            _ => None,
        }
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        match self {
            Self::Dense(l) => {
                *l = l.to_device(dev)?;
            }
            Self::Mxfp8 { weight, scale }
            | Self::Nvfp4 { weight, scale, .. }
            | Self::Int8Rowwise { weight, scale, .. } => {
                *weight = weight.to_device(dev)?;
                *scale = scale.to_device(dev)?;
            }
            Self::SvdBranch { base, down_t, up_t } => {
                base.move_to_device(dev)?;
                *down_t = down_t.to_device(dev)?;
                *up_t = up_t.to_device(dev)?;
            }
            Self::Bypass { base, lora } => {
                base.move_to_device(dev)?;
                lora.move_to_device(dev)?;
            }
            Self::WithBias { inner, bias } => {
                inner.move_to_device(dev)?;
                *bias = bias.to_device(dev)?;
            }
        }
        Ok(())
    }

    pub fn to_pinned(&mut self) -> Result<()> {
        match self {
            Self::Dense(l) => {
                let w = l.weight().to_pinned()?;
                let b = l.bias().map(Tensor::to_pinned).transpose()?;
                *l = Linear::new(w, b);
            }
            Self::Mxfp8 { weight, scale }
            | Self::Nvfp4 { weight, scale, .. }
            | Self::Int8Rowwise { weight, scale, .. } => {
                *weight = weight.to_pinned()?;
                *scale = scale.to_pinned()?;
            }
            Self::SvdBranch { base, down_t, up_t } => {
                base.to_pinned()?;
                *down_t = down_t.to_pinned()?;
                *up_t = up_t.to_pinned()?;
            }
            Self::Bypass { base, lora } => {
                base.to_pinned()?;
                lora.to_pinned()?;
            }
            Self::WithBias { inner, bias } => {
                inner.to_pinned()?;
                *bias = bias.to_pinned()?;
            }
        }
        Ok(())
    }

    pub fn clone_to_gpu_async(&self, dev: &Device) -> Result<Self> {
        Ok(match self {
            Self::Dense(l) => {
                let w = l.weight().to_device_async(dev)?;
                let b = l.bias().map(|t| t.to_device_async(dev)).transpose()?;
                Self::Dense(Linear::new(w, b))
            }
            Self::Mxfp8 { weight, scale } => Self::Mxfp8 {
                weight: weight.to_device_async(dev)?,
                scale: scale.to_device_async(dev)?,
            },
            Self::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => Self::Nvfp4 {
                weight: weight.to_device_async(dev)?,
                scale: scale.to_device_async(dev)?,
                scale_2: *scale_2,
            },
            Self::Int8Rowwise {
                weight,
                scale,
                convrot_groupsize,
            } => Self::Int8Rowwise {
                weight: weight.to_device_async(dev)?,
                scale: scale.to_device_async(dev)?,
                convrot_groupsize: *convrot_groupsize,
            },
            Self::SvdBranch { base, down_t, up_t } => Self::SvdBranch {
                base: Box::new(base.clone_to_gpu_async(dev)?),
                down_t: down_t.to_device_async(dev)?,
                up_t: up_t.to_device_async(dev)?,
            },
            Self::Bypass { base, lora } => Self::Bypass {
                base: Box::new(base.clone_to_gpu_async(dev)?),
                lora: lora.clone_to_gpu_async(dev)?,
            },
            Self::WithBias { inner, bias } => Self::WithBias {
                inner: Box::new(inner.clone_to_gpu_async(dev)?),
                bias: bias.to_device_async(dev)?,
            },
        })
    }

    pub fn estimated_bytes(&self) -> usize {
        match self {
            Self::Dense(l) => l.weight().nbytes() + l.bias().map(Tensor::nbytes).unwrap_or(0),
            Self::Mxfp8 { weight, scale }
            | Self::Nvfp4 { weight, scale, .. }
            | Self::Int8Rowwise { weight, scale, .. } => weight.nbytes() + scale.nbytes(),
            Self::SvdBranch { base, down_t, up_t } => {
                base.estimated_bytes() + down_t.nbytes() + up_t.nbytes()
            }
            Self::Bypass { base, lora } => base.estimated_bytes() + lora.estimated_bytes(),
            Self::WithBias { inner, bias } => inner.estimated_bytes() + bias.nbytes(),
        }
    }
}
