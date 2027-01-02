use std::sync::Arc;

use anima_tensor::nn::Linear;
use anima_tensor::{CudaContext, Device, Tensor, VarPrefix};
use anyhow::{Result, bail};

use super::import_candle_tensor;
use crate::common::LinearLayer;

/// Zero-Candle linear layer supporting dense BF16/F32 (cuBLASLt) and Blackwell
/// quantized MXFP8, NVFP4, and INT8 (+ ConvRot) weights.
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
            return Ok(layer.clone());
        }
        Self::load_dense(vb, in_dim, out_dim, with_bias)
    }

    pub fn from_candle(layer: &LinearLayer, ctx: &Arc<CudaContext>) -> Result<Self> {
        match layer {
            LinearLayer::Dense(l) => {
                let weight = import_candle_tensor(l.weight(), ctx)?;
                let bias = l.bias().map(|b| import_candle_tensor(b, ctx)).transpose()?;
                Ok(Self::Dense(Linear::new(weight, bias)))
            }
            LinearLayer::Mxfp8 { weight, scale } => Ok(Self::Mxfp8 {
                weight: import_candle_tensor(weight, ctx)?,
                scale: import_candle_tensor(scale, ctx)?,
            }),
            LinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => Ok(Self::Nvfp4 {
                weight: import_candle_tensor(weight, ctx)?,
                scale: import_candle_tensor(scale, ctx)?,
                scale_2: *scale_2,
            }),
            LinearLayer::Int8Rowwise {
                weight,
                scale,
                convrot_groupsize,
            } => Ok(Self::Int8Rowwise {
                weight: import_candle_tensor(weight, ctx)?,
                scale: import_candle_tensor(scale, ctx)?,
                convrot_groupsize: *convrot_groupsize,
            }),
            LinearLayer::Bypass { .. } => {
                bail!("NativeLinearLayer does not yet support LoRA Bypass layers")
            }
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
        })
    }

    pub fn estimated_bytes(&self) -> usize {
        match self {
            Self::Dense(l) => l.weight().nbytes() + l.bias().map(Tensor::nbytes).unwrap_or(0),
            Self::Mxfp8 { weight, scale }
            | Self::Nvfp4 { weight, scale, .. }
            | Self::Int8Rowwise { weight, scale, .. } => weight.nbytes() + scale.nbytes(),
        }
    }
}
