use std::collections::HashMap;

use candle_core::{DType, Device, Tensor};
use candle_nn::{Linear, Module};

use super::dequant::{f32_to_fp8_e4m3, fp8_e4m3_to_f32};
use super::{BlockSlabBuilder, LinearLayerLayout, LoraBypassLayout, SlabSliceDesc, slab_view};

/// Low-rank GPU runtime LoRA bypass adapter (`y += (x @ down_t) @ up_t`).
/// Scales are pre-multiplied into `up_t`, and multiple stacked LoRAs are concatenated
/// along the rank dimension so any number of LoRAs costs only 2 small matmuls + 1 add.
/// Fused 3-way projections (QKV / AdaLN L1) use `BlockDiag3` so zero blocks are never multiplied.
#[derive(Debug, Clone)]
pub enum LoraBypass {
    Dense {
        /// Concatenated transposed down weights `[in_dim, sum_r]`.
        down_t: Tensor,
        /// Concatenated transposed scaled up weights `[sum_r, out_dim]`.
        up_t: Tensor,
    },
    BlockDiag3 {
        parts: Box<[Option<(Tensor, Tensor)>; 3]>,
        out_slice_dim: usize,
    },
}

impl LoraBypass {
    pub fn from_pairs(pairs: &[(Tensor, Tensor)]) -> candle_core::Result<Self> {
        let down_t = if pairs.len() == 1 {
            pairs[0].0.contiguous()?
        } else {
            let refs: Vec<&Tensor> = pairs.iter().map(|(d, _)| d).collect();
            Tensor::cat(&refs, 1)?.contiguous()?
        };
        let up_t = if pairs.len() == 1 {
            pairs[0].1.contiguous()?
        } else {
            let refs: Vec<&Tensor> = pairs.iter().map(|(_, u)| u).collect();
            Tensor::cat(&refs, 0)?.contiguous()?
        };
        Ok(Self::Dense { down_t, up_t })
    }

    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let dims = x.dims();
        let last = dims[dims.len() - 1];
        let leading: usize = dims[..dims.len() - 1].iter().product();
        let x2 = if dims.len() == 2 {
            x.contiguous()?
        } else {
            x.reshape((leading, last))?.contiguous()?
        };
        let out = match self {
            Self::Dense { down_t, up_t } => x2.matmul(down_t)?.matmul(up_t)?,
            Self::BlockDiag3 {
                parts,
                out_slice_dim,
            } => {
                let mut slices: Vec<Tensor> = Vec::with_capacity(3);
                for slot in parts.iter() {
                    if let Some((dt, ut)) = slot {
                        slices.push(x2.matmul(dt)?.matmul(ut)?);
                    } else {
                        slices.push(Tensor::zeros((leading, *out_slice_dim), x2.dtype(), x2.device())?);
                    }
                }
                let refs: Vec<&Tensor> = slices.iter().collect();
                Tensor::cat(&refs, 1)?.contiguous()?
            }
        };
        let out_dim = out.dims()[1];
        if dims.len() == 2 {
            Ok(out)
        } else {
            let mut new_dims = dims[..dims.len() - 1].to_vec();
            new_dims.push(out_dim);
            out.reshape(new_dims)
        }
    }

    pub fn out_dim(&self) -> usize {
        match self {
            Self::Dense { up_t, .. } => up_t.dims()[1],
            Self::BlockDiag3 { out_slice_dim, .. } => out_slice_dim * 3,
        }
    }

    /// Build a sparse block-diagonal fused QKV/AdaLN LoRA bypass that skips multiplying zero blocks.
    pub fn fuse_three(
        qa: Option<&Self>,
        ka: Option<&Self>,
        va: Option<&Self>,
        inner: usize,
    ) -> candle_core::Result<Option<Self>> {
        if qa.is_none() && ka.is_none() && va.is_none() {
            return Ok(None);
        }
        let extract = |opt: Option<&Self>| -> Option<(Tensor, Tensor)> {
            match opt? {
                Self::Dense { down_t, up_t } => Some((down_t.clone(), up_t.clone())),
                Self::BlockDiag3 { .. } => None,
            }
        };
        let p0 = extract(qa);
        let p1 = extract(ka);
        let p2 = extract(va);
        if (qa.is_some() && p0.is_none())
            || (ka.is_some() && p1.is_none())
            || (va.is_some() && p2.is_none())
        {
            return Ok(None);
        }
        Ok(Some(Self::BlockDiag3 {
            parts: Box::new([p0, p1, p2]),
            out_slice_dim: inner,
        }))
    }

    pub fn estimated_bytes(&self) -> usize {
        match self {
            Self::Dense { down_t, up_t } => {
                down_t.elem_count() * down_t.dtype().size_in_bytes()
                    + up_t.elem_count() * up_t.dtype().size_in_bytes()
            }
            Self::BlockDiag3 { parts, .. } => parts
                .iter()
                .filter_map(|p| p.as_ref())
                .map(|(dt, ut)| {
                    dt.elem_count() * dt.dtype().size_in_bytes()
                        + ut.elem_count() * ut.dtype().size_in_bytes()
                })
                .sum(),
        }
    }

    pub fn move_to_device(&mut self, device: &Device) -> candle_core::Result<()> {
        match self {
            Self::Dense { down_t, up_t } => {
                *down_t = down_t.to_device(device)?;
                *up_t = up_t.to_device(device)?;
            }
            Self::BlockDiag3 { parts, .. } => {
                for (dt, ut) in parts.iter_mut().flatten() {
                    *dt = dt.to_device(device)?;
                    *ut = ut.to_device(device)?;
                }
            }
        }
        Ok(())
    }

    pub fn clone_to_device(&self, device: &Device) -> candle_core::Result<Self> {
        match self {
            Self::Dense { down_t, up_t } => Ok(Self::Dense {
                down_t: down_t.to_device(device)?,
                up_t: up_t.to_device(device)?,
            }),
            Self::BlockDiag3 {
                parts,
                out_slice_dim,
            } => {
                let mut out: [Option<(Tensor, Tensor)>; 3] = [None, None, None];
                for (i, slot) in parts.iter().enumerate() {
                    if let Some((dt, ut)) = slot {
                        out[i] = Some((dt.to_device(device)?, ut.to_device(device)?));
                    }
                }
                Ok(Self::BlockDiag3 {
                    parts: Box::new(out),
                    out_slice_dim: *out_slice_dim,
                })
            }
        }
    }

    pub fn pin_cpu_tensors(&self, out: &mut Vec<std::sync::Arc<anima_cuda_ops::PinnedHostGuard>>) {
        match self {
            Self::Dense { down_t, up_t } => {
                if let Some(g) = anima_cuda_ops::pin_cpu_tensor(down_t) {
                    out.push(std::sync::Arc::new(g));
                }
                if let Some(g) = anima_cuda_ops::pin_cpu_tensor(up_t) {
                    out.push(std::sync::Arc::new(g));
                }
            }
            Self::BlockDiag3 { parts, .. } => {
                for (dt, ut) in parts.iter().filter_map(|p| p.as_ref()) {
                    if let Some(g) = anima_cuda_ops::pin_cpu_tensor(dt) {
                        out.push(std::sync::Arc::new(g));
                    }
                    if let Some(g) = anima_cuda_ops::pin_cpu_tensor(ut) {
                        out.push(std::sync::Arc::new(g));
                    }
                }
            }
        }
    }

    pub fn clone_to_gpu_async(&self, gpu: &Device) -> candle_core::Result<Self> {
        match self {
            Self::Dense { down_t, up_t } => Ok(Self::Dense {
                down_t: anima_cuda_ops::copy_h2d_async_tensor(down_t, gpu)?,
                up_t: anima_cuda_ops::copy_h2d_async_tensor(up_t, gpu)?,
            }),
            Self::BlockDiag3 {
                parts,
                out_slice_dim,
            } => {
                let mut out: [Option<(Tensor, Tensor)>; 3] = [None, None, None];
                for (i, slot) in parts.iter().enumerate() {
                    if let Some((dt, ut)) = slot {
                        out[i] = Some((
                            anima_cuda_ops::copy_h2d_async_tensor(dt, gpu)?,
                            anima_cuda_ops::copy_h2d_async_tensor(ut, gpu)?,
                        ));
                    }
                }
                Ok(Self::BlockDiag3 {
                    parts: Box::new(out),
                    out_slice_dim: *out_slice_dim,
                })
            }
        }
    }

    pub fn pack_to_slabs(
        &self,
        builder: &mut BlockSlabBuilder,
    ) -> candle_core::Result<Option<LoraBypassLayout>> {
        match self {
            Self::Dense { down_t, up_t } => {
                let (Some(d), Some(u)) = (builder.push_bf16(down_t)?, builder.push_bf16(up_t)?) else {
                    return Ok(None);
                };
                Ok(Some(LoraBypassLayout::Dense { down_t: d, up_t: u }))
            }
            Self::BlockDiag3 {
                parts,
                out_slice_dim,
            } => {
                let mut out: [Option<(SlabSliceDesc, SlabSliceDesc)>; 3] = [None, None, None];
                for (i, slot) in parts.iter().enumerate() {
                    if let Some((dt, ut)) = slot {
                        let (Some(d), Some(u)) = (builder.push_bf16(dt)?, builder.push_bf16(ut)?) else {
                            return Ok(None);
                        };
                        out[i] = Some((d, u));
                    }
                }
                Ok(Some(LoraBypassLayout::BlockDiag3 {
                    parts: Box::new(out),
                    out_slice_dim: *out_slice_dim,
                }))
            }
        }
    }

    pub fn from_slab_views(layout: &LoraBypassLayout, bf16_slab: &Tensor) -> candle_core::Result<Self> {
        match layout {
            LoraBypassLayout::Dense { down_t, up_t } => Ok(Self::Dense {
                down_t: slab_view(bf16_slab, down_t)?,
                up_t: slab_view(bf16_slab, up_t)?,
            }),
            LoraBypassLayout::BlockDiag3 {
                parts,
                out_slice_dim,
            } => {
                let mut out: [Option<(Tensor, Tensor)>; 3] = [None, None, None];
                for (i, slot) in parts.iter().enumerate() {
                    if let Some((dt, ut)) = slot {
                        out[i] = Some((slab_view(bf16_slab, dt)?, slab_view(bf16_slab, ut)?));
                    }
                }
                Ok(Self::BlockDiag3 {
                    parts: Box::new(out),
                    out_slice_dim: *out_slice_dim,
                })
            }
        }
    }
}

/// Unified linear layer supporting dense BF16/F16/F32 weights,
/// GPU-resident Blackwell native `MXFP8` / `NVFP4` Tensor Core weights,
/// and lossless GPU runtime low-rank `Bypass` LoRA adapters.
#[derive(Debug, Clone)]
pub enum LinearLayer {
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
    Bypass {
        base: Box<LinearLayer>,
        lora: LoraBypass,
    },
}

impl LinearLayer {
    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            LinearLayer::Dense(l) => {
                let dims = x.dims();
                if dims.len() <= 3 {
                    return l.forward(x);
                }
                let last = dims[dims.len() - 1];
                let leading: usize = dims[..dims.len() - 1].iter().product();
                let flat = x.reshape((leading, last))?;
                let out = l.forward(&flat)?;
                let out_dim = out.dims()[1];
                let mut new_dims = dims[..dims.len() - 1].to_vec();
                new_dims.push(out_dim);
                out.reshape(new_dims)
            }
            LinearLayer::Mxfp8 { weight, scale } => anima_cuda_ops::mxfp8_linear(x, weight, scale),
            LinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => anima_cuda_ops::nvfp4_linear(x, weight, scale, *scale_2),
            LinearLayer::Bypass { base, lora } => {
                if anima_cuda_ops::cuda_available()
                    && x.device().is_cuda()
                    && x.dtype() == DType::BF16
                {
                    let lora_out = lora.forward(x)?;
                    if lora_out.is_contiguous() && lora_out.dtype() == DType::BF16 {
                        match base.as_ref() {
                            LinearLayer::Mxfp8 { weight, scale } => {
                                anima_cuda_ops::mxfp8_linear_add_inplace(
                                    x, weight, scale, &lora_out,
                                )?;
                                return Ok(lora_out);
                            }
                            LinearLayer::Nvfp4 {
                                weight,
                                scale,
                                scale_2,
                            } => {
                                anima_cuda_ops::nvfp4_linear_add_inplace(
                                    x, weight, scale, *scale_2, &lora_out,
                                )?;
                                return Ok(lora_out);
                            }
                            _ => return base.forward(x)? + lora_out,
                        }
                    }
                    return base.forward(x)? + lora_out;
                }
                base.forward(x)? + lora.forward(x)?
            }
        }
    }

    pub fn estimated_bytes(&self) -> usize {
        match self {
            LinearLayer::Dense(l) => {
                let w = l.weight();
                let wb = w.elem_count() * w.dtype().size_in_bytes();
                let bb = l
                    .bias()
                    .map(|b| b.elem_count() * b.dtype().size_in_bytes())
                    .unwrap_or(0);
                wb + bb
            }
            LinearLayer::Mxfp8 { weight, scale } | LinearLayer::Nvfp4 { weight, scale, .. } => {
                weight.elem_count() * weight.dtype().size_in_bytes()
                    + scale.elem_count() * scale.dtype().size_in_bytes()
            }
            LinearLayer::Bypass { base, lora } => base.estimated_bytes() + lora.estimated_bytes(),
        }
    }

    pub fn is_on_gpu(&self) -> bool {
        match self {
            LinearLayer::Dense(l) => l.weight().device().is_cuda(),
            LinearLayer::Mxfp8 { weight, .. } | LinearLayer::Nvfp4 { weight, .. } => {
                weight.device().is_cuda()
            }
            LinearLayer::Bypass { base, .. } => base.is_on_gpu(),
        }
    }

    pub fn move_to_device(&mut self, device: &Device) -> candle_core::Result<()> {
        match self {
            LinearLayer::Dense(l) => {
                let w = l.weight().to_device(device)?;
                let b = match l.bias() {
                    Some(b) => Some(b.to_device(device)?),
                    None => None,
                };
                *l = Linear::new(w, b);
                Ok(())
            }
            LinearLayer::Mxfp8 { weight, scale } | LinearLayer::Nvfp4 { weight, scale, .. } => {
                *weight = weight.to_device(device)?;
                *scale = scale.to_device(device)?;
                Ok(())
            }
            LinearLayer::Bypass { base, lora } => {
                base.move_to_device(device)?;
                lora.move_to_device(device)
            }
        }
    }

    pub fn clone_to_device(&self, device: &Device) -> candle_core::Result<Self> {
        match self {
            LinearLayer::Dense(l) => {
                let w = l.weight().to_device(device)?;
                let b = match l.bias() {
                    Some(b) => Some(b.to_device(device)?),
                    None => None,
                };
                Ok(LinearLayer::Dense(Linear::new(w, b)))
            }
            LinearLayer::Mxfp8 { weight, scale } => Ok(LinearLayer::Mxfp8 {
                weight: weight.to_device(device)?,
                scale: scale.to_device(device)?,
            }),
            LinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => Ok(LinearLayer::Nvfp4 {
                weight: weight.to_device(device)?,
                scale: scale.to_device(device)?,
                scale_2: *scale_2,
            }),
            LinearLayer::Bypass { base, lora } => Ok(LinearLayer::Bypass {
                base: Box::new(base.clone_to_device(device)?),
                lora: lora.clone_to_device(device)?,
            }),
        }
    }

    pub fn pin_cpu_tensors(&self, out: &mut Vec<std::sync::Arc<anima_cuda_ops::PinnedHostGuard>>) {
        match self {
            LinearLayer::Dense(l) => {
                if let Some(g) = anima_cuda_ops::pin_cpu_tensor(l.weight()) {
                    out.push(std::sync::Arc::new(g));
                }
                if let Some(b) = l.bias()
                    && let Some(g) = anima_cuda_ops::pin_cpu_tensor(b)
                {
                    out.push(std::sync::Arc::new(g));
                }
            }
            LinearLayer::Mxfp8 { weight, scale } | LinearLayer::Nvfp4 { weight, scale, .. } => {
                if let Some(g) = anima_cuda_ops::pin_cpu_tensor(weight) {
                    out.push(std::sync::Arc::new(g));
                }
                if let Some(g) = anima_cuda_ops::pin_cpu_tensor(scale) {
                    out.push(std::sync::Arc::new(g));
                }
            }
            LinearLayer::Bypass { base, lora } => {
                base.pin_cpu_tensors(out);
                lora.pin_cpu_tensors(out);
            }
        }
    }

    pub fn clone_to_gpu_async(&self, gpu: &Device) -> candle_core::Result<Self> {
        match self {
            LinearLayer::Dense(l) => {
                let w = anima_cuda_ops::copy_h2d_async_tensor(l.weight(), gpu)?;
                let b = match l.bias() {
                    Some(b) => Some(anima_cuda_ops::copy_h2d_async_tensor(b, gpu)?),
                    None => None,
                };
                Ok(LinearLayer::Dense(Linear::new(w, b)))
            }
            LinearLayer::Mxfp8 { weight, scale } => Ok(LinearLayer::Mxfp8 {
                weight: anima_cuda_ops::copy_h2d_async_tensor(weight, gpu)?,
                scale: anima_cuda_ops::copy_h2d_async_tensor(scale, gpu)?,
            }),
            LinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => Ok(LinearLayer::Nvfp4 {
                weight: anima_cuda_ops::copy_h2d_async_tensor(weight, gpu)?,
                scale: anima_cuda_ops::copy_h2d_async_tensor(scale, gpu)?,
                scale_2: *scale_2,
            }),
            LinearLayer::Bypass { base, lora } => Ok(LinearLayer::Bypass {
                base: Box::new(base.clone_to_gpu_async(gpu)?),
                lora: lora.clone_to_gpu_async(gpu)?,
            }),
        }
    }

    pub fn is_nvfp4(&self) -> bool {
        matches!(self, LinearLayer::Nvfp4 { .. })
    }

    pub fn is_mxfp8(&self) -> bool {
        matches!(self, LinearLayer::Mxfp8 { .. })
    }

    pub fn nvfp4_parts(&self) -> Option<(&Tensor, &Tensor, f32)> {
        match self {
            LinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => Some((weight, scale, *scale_2)),
            _ => None,
        }
    }

    pub fn mxfp8_parts(&self) -> Option<(&Tensor, &Tensor)> {
        match self {
            LinearLayer::Mxfp8 { weight, scale } => Some((weight, scale)),
            _ => None,
        }
    }

    pub fn base_nvfp4_parts(&self) -> Option<(&Tensor, &Tensor, f32, Option<&LoraBypass>)> {
        match self {
            LinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => Some((weight, scale, *scale_2, None)),
            LinearLayer::Bypass { base, lora } => match base.as_ref() {
                LinearLayer::Nvfp4 {
                    weight,
                    scale,
                    scale_2,
                } => Some((weight, scale, *scale_2, Some(lora))),
                _ => None,
            },
            LinearLayer::Dense(_) | LinearLayer::Mxfp8 { .. } => None,
        }
    }

    pub fn base_mxfp8_parts(&self) -> Option<(&Tensor, &Tensor, Option<&LoraBypass>)> {
        match self {
            LinearLayer::Mxfp8 { weight, scale } => Some((weight, scale, None)),
            LinearLayer::Bypass { base, lora } => match base.as_ref() {
                LinearLayer::Mxfp8 { weight, scale } => Some((weight, scale, Some(lora))),
                _ => None,
            },
            LinearLayer::Dense(_) | LinearLayer::Nvfp4 { .. } => None,
        }
    }

    pub fn pack_to_slabs(
        &self,
        builder: &mut BlockSlabBuilder,
    ) -> candle_core::Result<Option<LinearLayerLayout>> {
        match self {
            LinearLayer::Dense(l) => {
                let Some(w) = builder.push_bf16(l.weight())? else {
                    return Ok(None);
                };
                let b = match l.bias() {
                    Some(bias) => match builder.push_bf16(bias)? {
                        Some(d) => Some(d),
                        None => return Ok(None),
                    },
                    None => None,
                };
                Ok(Some(LinearLayerLayout::Dense { weight: w, bias: b }))
            }
            LinearLayer::Mxfp8 { weight, scale } => {
                let (Some(w), Some(s)) = (builder.push_u8(weight)?, builder.push_u8(scale)?) else {
                    return Ok(None);
                };
                Ok(Some(LinearLayerLayout::Mxfp8 { weight: w, scale: s }))
            }
            LinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => {
                let (Some(w), Some(s)) = (builder.push_u8(weight)?, builder.push_u8(scale)?) else {
                    return Ok(None);
                };
                Ok(Some(LinearLayerLayout::Nvfp4 {
                    weight: w,
                    scale: s,
                    scale_2: *scale_2,
                }))
            }
            LinearLayer::Bypass { base, lora } => {
                let (Some(bl), Some(ll)) = (base.pack_to_slabs(builder)?, lora.pack_to_slabs(builder)?)
                else {
                    return Ok(None);
                };
                Ok(Some(LinearLayerLayout::Bypass {
                    base: Box::new(bl),
                    lora: ll,
                }))
            }
        }
    }

    pub fn from_slab_views(
        layout: &LinearLayerLayout,
        u8_slab: &Tensor,
        bf16_slab: &Tensor,
    ) -> candle_core::Result<Self> {
        match layout {
            LinearLayerLayout::Dense { weight, bias } => {
                let w = slab_view(bf16_slab, weight)?;
                let b = match bias {
                    Some(bd) => Some(slab_view(bf16_slab, bd)?),
                    None => None,
                };
                Ok(LinearLayer::Dense(Linear::new(w, b)))
            }
            LinearLayerLayout::Mxfp8 { weight, scale } => Ok(LinearLayer::Mxfp8 {
                weight: slab_view(u8_slab, weight)?,
                scale: slab_view(u8_slab, scale)?,
            }),
            LinearLayerLayout::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => Ok(LinearLayer::Nvfp4 {
                weight: slab_view(u8_slab, weight)?,
                scale: slab_view(u8_slab, scale)?,
                scale_2: *scale_2,
            }),
            LinearLayerLayout::Bypass { base, lora } => Ok(LinearLayer::Bypass {
                base: Box::new(Self::from_slab_views(base, u8_slab, bf16_slab)?),
                lora: LoraBypass::from_slab_views(lora, bf16_slab)?,
            }),
        }
    }

    pub fn forward_after_gelu(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        if let LinearLayer::Bypass { base, lora } = self {
            let gx = x.gelu_erf()?;
            if anima_cuda_ops::cuda_available()
                && gx.device().is_cuda()
                && gx.dtype() == DType::BF16
            {
                let lora_out = lora.forward(&gx)?;
                if lora_out.is_contiguous() && lora_out.dtype() == DType::BF16 {
                    match base.as_ref() {
                        LinearLayer::Mxfp8 { weight, scale } => {
                            anima_cuda_ops::mxfp8_linear_add_inplace(
                                &gx, weight, scale, &lora_out,
                            )?;
                            return Ok(lora_out);
                        }
                        LinearLayer::Nvfp4 {
                            weight,
                            scale,
                            scale_2,
                        } => {
                            anima_cuda_ops::nvfp4_linear_add_inplace(
                                &gx, weight, scale, *scale_2, &lora_out,
                            )?;
                            return Ok(lora_out);
                        }
                        _ => return base.forward(&gx)? + lora_out,
                    }
                }
                return base.forward(&gx)? + lora_out;
            }
            return base.forward(&gx)? + lora.forward(&gx)?;
        }
        if anima_cuda_ops::cuda_available() && x.device().is_cuda() && x.dtype() == DType::BF16 {
            match self {
                LinearLayer::Nvfp4 {
                    weight,
                    scale,
                    scale_2,
                } => return anima_cuda_ops::gelu_nvfp4_linear(x, weight, scale, *scale_2),
                LinearLayer::Mxfp8 { weight, scale } => {
                    return anima_cuda_ops::gelu_mxfp8_linear(x, weight, scale);
                }
                LinearLayer::Dense(_) | LinearLayer::Bypass { .. } => {}
            }
        }
        self.forward(&x.gelu_erf()?)
    }

    /// Fuse 3 parallel projections (e.g. Q/K/V sharing the same input) into one GEMM
    /// for Dense (bias-free), MXFP8, NVFP4, and LoRA-`Bypass` variants.
    pub fn fuse_three(a: &Self, b: &Self, c: &Self) -> candle_core::Result<Option<Self>> {
        let (ba, la) = unwrap_bypass(a);
        let (bb, lb) = unwrap_bypass(b);
        let (bc, lc) = unwrap_bypass(c);

        if let Some(first_lora) = la.or(lb).or(lc) {
            let Some(base_fused) = Self::fuse_three(ba, bb, bc)? else {
                return Ok(None);
            };
            let Some(lora_fused) = LoraBypass::fuse_three(la, lb, lc, first_lora.out_dim())? else {
                return Ok(Some(base_fused));
            };
            return Ok(Some(LinearLayer::Bypass {
                base: Box::new(base_fused),
                lora: lora_fused,
            }));
        }

        match (a, b, c) {
            (LinearLayer::Dense(la), LinearLayer::Dense(lb), LinearLayer::Dense(lc)) => {
                fuse_three_dense(la, lb, lc)
            }
            (
                LinearLayer::Mxfp8 { weight: wa, scale: sa },
                LinearLayer::Mxfp8 { weight: wb, scale: sb },
                LinearLayer::Mxfp8 { weight: wc, scale: sc },
            ) => fuse_three_mxfp8(wa, sa, wb, sb, wc, sc),
            (
                LinearLayer::Nvfp4 { weight: wa, scale: sa, scale_2: s2a },
                LinearLayer::Nvfp4 { weight: wb, scale: sb, scale_2: s2b },
                LinearLayer::Nvfp4 { weight: wc, scale: sc, scale_2: s2c },
            ) => fuse_three_nvfp4(wa, sa, *s2a, wb, sb, *s2b, wc, sc, *s2c),
            _ => Ok(None),
        }
    }

pub fn forward_nvfp4_prequant(
        &self,
        xq: &anima_cuda_ops::Nvfp4Quantized,
        leading_dims: &[usize],
    ) -> candle_core::Result<Tensor> {
        match self {
            LinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => anima_cuda_ops::nvfp4_linear_prequant(xq, weight, scale, *scale_2, leading_dims),
            _ => candle_core::bail!("forward_nvfp4_prequant called on non-NVFP4 LinearLayer"),
        }
    }
}

/// Native GPU quantized weight store that keeps `.comfy_quant` MXFP8/NVFP4 linear
/// weights directly in raw packed format on CUDA (zero CPU dequantization!).
#[derive(Default)]
pub struct NativeQuantWeights {
    pub layers: HashMap<String, LinearLayer>,
}

fn unwrap_bypass(l: &LinearLayer) -> (&LinearLayer, Option<&LoraBypass>) {
    match l {
        LinearLayer::Bypass { base, lora } => (base.as_ref(), Some(lora)),
        other => (other, None),
    }
}

fn fuse_three_dense(la: &Linear, lb: &Linear, lc: &Linear) -> candle_core::Result<Option<LinearLayer>> {
    if la.bias().is_some() || lb.bias().is_some() || lc.bias().is_some() {
        return Ok(None);
    }
    let w = Tensor::cat(&[la.weight(), lb.weight(), lc.weight()], 0)?.contiguous()?;
    Ok(Some(LinearLayer::Dense(Linear::new(w, None))))
}

fn fuse_three_mxfp8(
    wa: &Tensor,
    sa: &Tensor,
    wb: &Tensor,
    sb: &Tensor,
    wc: &Tensor,
    sc: &Tensor,
) -> candle_core::Result<Option<LinearLayer>> {
    if !wa.dims()[0].is_multiple_of(128)
        || !wb.dims()[0].is_multiple_of(128)
        || !wc.dims()[0].is_multiple_of(128)
    {
        return Ok(None);
    }
    let w = Tensor::cat(&[wa, wb, wc], 0)?.contiguous()?;
    let s = Tensor::cat(&[sa, sb, sc], 0)?.contiguous()?;
    Ok(Some(LinearLayer::Mxfp8 { weight: w, scale: s }))
}

fn rescale_fp8_e4m3_tensor(t: &Tensor, s2: f32, s2_fused: f32) -> candle_core::Result<Tensor> {
    let ratio = s2 / s2_fused;
    if (ratio - 1.0).abs() < 1e-7 {
        return Ok(t.clone());
    }
    if anima_cuda_ops::cuda_available() && t.device().is_cuda() {
        return anima_cuda_ops::rescale_fp8_e4m3_u8(t, ratio);
    }
    let mut lut = [0u8; 256];
    for byte in 0u16..256u16 {
        let b = byte as u8;
        lut[byte as usize] = if b == 0 || b == 0x80 || (b & 0x7F) == 0x7F {
            b
        } else {
            f32_to_fp8_e4m3(fp8_e4m3_to_f32(b) * ratio)
        };
    }
    let shape = t.shape().clone();
    let dev = t.device();
    let raw = t.flatten_all()?.to_vec1::<u8>()?;
    let scaled: Vec<u8> = raw.into_iter().map(|b| lut[b as usize]).collect();
    Tensor::from_vec(scaled, shape, dev)
}

#[allow(clippy::too_many_arguments)]
fn fuse_three_nvfp4(
    wa: &Tensor,
    sa: &Tensor,
    s2a: f32,
    wb: &Tensor,
    sb: &Tensor,
    s2b: f32,
    wc: &Tensor,
    sc: &Tensor,
    s2c: f32,
) -> candle_core::Result<Option<LinearLayer>> {
    if !wa.dims()[0].is_multiple_of(128)
        || !wb.dims()[0].is_multiple_of(128)
        || !wc.dims()[0].is_multiple_of(128)
    {
        return Ok(None);
    }
    let s2_fused = s2a.max(s2b).max(s2c);
    if s2_fused <= 0.0 || !s2_fused.is_finite() {
        return Ok(None);
    }
    let min_s2 = s2a.min(s2b).min(s2c);
    if min_s2 <= 0.0 || (s2_fused / min_s2) > 4.0 {
        return Ok(None);
    }
    let sa_r = rescale_fp8_e4m3_tensor(sa, s2a, s2_fused)?;
    let sb_r = rescale_fp8_e4m3_tensor(sb, s2b, s2_fused)?;
    let sc_r = rescale_fp8_e4m3_tensor(sc, s2c, s2_fused)?;
    let w = Tensor::cat(&[wa, wb, wc], 0)?.contiguous()?;
    let s = Tensor::cat(&[&sa_r, &sb_r, &sc_r], 0)?.contiguous()?;
    Ok(Some(LinearLayer::Nvfp4 {
        weight: w,
        scale: s,
        scale_2: s2_fused,
    }))
}
