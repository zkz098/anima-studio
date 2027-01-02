use anyhow::Result;
use candle_core::{Device, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, GroupNorm, Module, VarBuilder};

/// Unified 2D convolution supporting fused NHWC BF16 (cuDNN 9 or cuBLASLt) and Candle NCHW.
#[derive(Debug, Clone)]
pub enum VaeConv2d {
    Nhwc {
        weight_nhwc: Tensor,
        bias: Option<Tensor>,
        kh: usize,
        padding: usize,
    },
    Nchw(Conv2d),
}

impl VaeConv2d {
    pub fn load(
        vb: VarBuilder,
        out_c: usize,
        in_c: usize,
        k: usize,
        padding: usize,
        stride: usize,
        use_nhwc: bool,
    ) -> Result<Self> {
        let w = vb.get((out_c, in_c, k, k), "weight")?;
        let b = vb.get(out_c, "bias").ok();
        if use_nhwc && stride == 1 && ((k == 1 && padding == 0) || (k == 3 && padding == 1)) {
            let weight_nhwc = w.permute([0, 2, 3, 1])?.contiguous()?;
            let bias = b.map(|t| t.contiguous()).transpose()?;
            Ok(Self::Nhwc {
                weight_nhwc,
                bias,
                kh: k,
                padding,
            })
        } else {
            Ok(Self::Nchw(Conv2d::new(
                w,
                b,
                Conv2dConfig {
                    padding,
                    stride,
                    dilation: 1,
                    groups: 1,
                    cudnn_fwd_algo: None,
                },
            )))
        }
    }

    pub fn forward(&self, x: &Tensor, skip: Option<&Tensor>) -> Result<Tensor> {
        match self {
            Self::Nhwc {
                weight_nhwc,
                bias,
                kh,
                padding,
            } => Ok(anima_cuda_ops::conv2d_nhwc_bf16(
                x,
                weight_nhwc,
                bias.as_ref(),
                skip,
                *kh,
                *padding,
            )?),
            Self::Nchw(conv) => {
                let out = conv.forward(x)?;
                match skip {
                    Some(s) => Ok((out + s)?),
                    None => Ok(out),
                }
            }
        }
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        match self {
            Self::Nhwc {
                weight_nhwc, bias, ..
            } => {
                *weight_nhwc = weight_nhwc.to_device(dev)?;
                if let Some(b) = bias {
                    *b = b.to_device(dev)?;
                }
            }
            Self::Nchw(conv) => {
                let w = conv.weight().to_device(dev)?;
                let b = conv.bias().map(|b| b.to_device(dev)).transpose()?;
                *conv = Conv2d::new(w, b, *conv.config());
            }
        }
        Ok(())
    }

    pub fn estimated_bytes(&self) -> usize {
        match self {
            Self::Nhwc {
                weight_nhwc, bias, ..
            } => {
                weight_nhwc.elem_count() * weight_nhwc.dtype().size_in_bytes()
                    + bias
                        .as_ref()
                        .map(|b| b.elem_count() * b.dtype().size_in_bytes())
                        .unwrap_or(0)
            }
            Self::Nchw(conv) => {
                conv.weight().elem_count() * conv.weight().dtype().size_in_bytes()
                    + conv
                        .bias()
                        .map(|b| b.elem_count() * b.dtype().size_in_bytes())
                        .unwrap_or(0)
            }
        }
    }
}

/// Unified 2D GroupNorm supporting fused NHWC BF16 (+ optional SiLU) and Candle NCHW.
#[derive(Debug, Clone)]
pub enum VaeGroupNorm {
    Nhwc {
        weight: Tensor,
        bias: Tensor,
        groups: usize,
        eps: f32,
    },
    Nchw {
        inner: GroupNorm,
        weight: Tensor,
        bias: Tensor,
        channels: usize,
        groups: usize,
        eps: f64,
    },
}

impl VaeGroupNorm {
    pub fn load(
        vb: VarBuilder,
        channels: usize,
        groups: usize,
        eps: f64,
        use_nhwc: bool,
    ) -> Result<Self> {
        let weight = vb.get(channels, "weight")?;
        let bias = vb.get(channels, "bias")?;
        if use_nhwc {
            Ok(Self::Nhwc {
                weight: weight.contiguous()?,
                bias: bias.contiguous()?,
                groups,
                eps: eps as f32,
            })
        } else {
            let inner = GroupNorm::new(weight.clone(), bias.clone(), channels, groups, eps)?;
            Ok(Self::Nchw {
                inner,
                weight,
                bias,
                channels,
                groups,
                eps,
            })
        }
    }

    pub fn forward(&self, x: &Tensor, apply_silu: bool) -> Result<Tensor> {
        match self {
            Self::Nhwc {
                weight,
                bias,
                groups,
                eps,
            } => Ok(anima_cuda_ops::fused_nhwc_groupnorm_bf16(
                x, weight, bias, *groups, *eps, apply_silu,
            )?),
            Self::Nchw { inner, .. } => {
                let y = inner.forward(x)?;
                if apply_silu { Ok(y.silu()?) } else { Ok(y) }
            }
        }
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        match self {
            Self::Nhwc { weight, bias, .. } => {
                *weight = weight.to_device(dev)?;
                *bias = bias.to_device(dev)?;
            }
            Self::Nchw {
                inner,
                weight,
                bias,
                channels,
                groups,
                eps,
            } => {
                *weight = weight.to_device(dev)?;
                *bias = bias.to_device(dev)?;
                *inner = GroupNorm::new(weight.clone(), bias.clone(), *channels, *groups, *eps)?;
            }
        }
        Ok(())
    }

    pub fn estimated_bytes(&self) -> usize {
        match self {
            Self::Nhwc { weight, bias, .. } | Self::Nchw { weight, bias, .. } => {
                weight.elem_count() * weight.dtype().size_in_bytes()
                    + bias.elem_count() * bias.dtype().size_in_bytes()
            }
        }
    }
}

/// 2× nearest-neighbor spatial upsample matching NHWC `[B, H, W, C]` or NCHW `[B, C, H, W]`.
pub fn vae_upsample_2x(x: &Tensor, is_nhwc: bool) -> Result<Tensor> {
    if is_nhwc {
        Ok(anima_cuda_ops::upsample_nearest2d_nhwc_bf16(x)?)
    } else {
        let (_b, _c, h, w) = x.dims4()?;
        Ok(x.upsample_nearest2d(h * 2, w * 2)?)
    }
}
