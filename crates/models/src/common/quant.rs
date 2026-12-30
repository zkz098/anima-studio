use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::Path;

use anima_weights::LoraPatch;
use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::{Linear, Module};
use memmap2::MmapOptions;
use safetensors::{Dtype as StDtype, SafeTensors};

/// Slab layout metadata for zero-copy typed GPU ping-pong streaming of offloaded DiT blocks.
#[derive(Debug, Clone)]
pub struct SlabSliceDesc {
    pub elem_offset: usize,
    pub elem_count: usize,
    pub shape: Vec<usize>,
}

/// CPU-side builder that packs all `U8` and `BF16` tensors of a DiT block into
/// two 256-byte-aligned contiguous slabs (enabling 2 large DMA copies per block).
pub struct BlockSlabBuilder {
    u8_data: Vec<u8>,
    bf16_data: Vec<u16>,
}

impl BlockSlabBuilder {
    pub fn new() -> Self {
        Self {
            u8_data: Vec::new(),
            bf16_data: Vec::new(),
        }
    }

    pub fn push_u8(&mut self, t: &Tensor) -> candle_core::Result<Option<SlabSliceDesc>> {
        if !t.device().is_cpu() || t.dtype() != DType::U8 || !t.is_contiguous() {
            return Ok(None);
        }
        let n = t.elem_count();
        let align = 256usize;
        let pad = (align - (self.u8_data.len() % align)) % align;
        self.u8_data.resize(self.u8_data.len() + pad, 0u8);
        let elem_offset = self.u8_data.len();
        let raw = t.flatten_all()?.to_vec1::<u8>()?;
        self.u8_data.extend_from_slice(&raw);
        Ok(Some(SlabSliceDesc {
            elem_offset,
            elem_count: n,
            shape: t.dims().to_vec(),
        }))
    }

    pub fn push_bf16(&mut self, t: &Tensor) -> candle_core::Result<Option<SlabSliceDesc>> {
        if !t.device().is_cpu() || t.dtype() != DType::BF16 || !t.is_contiguous() {
            return Ok(None);
        }
        let n = t.elem_count();
        // 128 BF16 elems = 256 bytes alignment
        let align = 128usize;
        let pad = (align - (self.bf16_data.len() % align)) % align;
        self.bf16_data.resize(self.bf16_data.len() + pad, 0u16);
        let elem_offset = self.bf16_data.len();
        let (storage, layout) = t.storage_and_layout();
        let candle_core::Storage::Cpu(candle_core::CpuStorage::BF16(v)) = &*storage else {
            return Ok(None);
        };
        let off = layout.start_offset();
        let slice = &v[off..off + n];
        // SAFETY: `half::bf16` is `#[repr(transparent)]` over `u16` (2 bytes, identical layout).
        let bits = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u16, n) };
        self.bf16_data.extend_from_slice(bits);
        Ok(Some(SlabSliceDesc {
            elem_offset,
            elem_count: n,
            shape: t.dims().to_vec(),
        }))
    }

    pub fn finish(self) -> candle_core::Result<(Tensor, Tensor)> {
        let u8_len = self.u8_data.len();
        let u8_t = if u8_len == 0 {
            Tensor::zeros((0,), DType::U8, &Device::Cpu)?
        } else {
            Tensor::from_vec(self.u8_data, (u8_len,), &Device::Cpu)?
        };
        let bf16_len = self.bf16_data.len();
        let bf16_t = if bf16_len == 0 {
            Tensor::zeros((0,), DType::BF16, &Device::Cpu)?
        } else {
            // SAFETY: `bf16_data` contains valid raw little-endian BF16 bit patterns matching `DType::BF16`.
            let raw_bytes = unsafe {
                std::slice::from_raw_parts(self.bf16_data.as_ptr() as *const u8, bf16_len * 2)
            };
            Tensor::from_raw_buffer(raw_bytes, DType::BF16, &[bf16_len], &Device::Cpu)?
        };
        Ok((u8_t, bf16_t))
    }
}

pub fn slab_view(slab: &Tensor, desc: &SlabSliceDesc) -> candle_core::Result<Tensor> {
    slab.narrow(0, desc.elem_offset, desc.elem_count)?
        .reshape(desc.shape.as_slice())
}

#[derive(Debug, Clone)]
pub enum LoraBypassLayout {
    Dense {
        down_t: SlabSliceDesc,
        up_t: SlabSliceDesc,
    },
    BlockDiag3 {
        parts: Box<[Option<(SlabSliceDesc, SlabSliceDesc)>; 3]>,
        out_slice_dim: usize,
    },
}

#[derive(Debug, Clone)]
pub enum LinearLayerLayout {
    Dense {
        weight: SlabSliceDesc,
        bias: Option<SlabSliceDesc>,
    },
    Mxfp8 {
        weight: SlabSliceDesc,
        scale: SlabSliceDesc,
    },
    Nvfp4 {
        weight: SlabSliceDesc,
        scale: SlabSliceDesc,
        scale_2: f32,
    },
    Bypass {
        base: Box<LinearLayerLayout>,
        lora: LoraBypassLayout,
    },
}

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
                for slot in parts.iter_mut() {
                    if let Some((dt, ut)) = slot {
                        *dt = dt.to_device(device)?;
                        *ut = ut.to_device(device)?;
                    }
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
        fn unwrap_bypass(l: &LinearLayer) -> (&LinearLayer, Option<&LoraBypass>) {
            match l {
                LinearLayer::Bypass { base, lora } => (base.as_ref(), Some(lora)),
                other => (other, None),
            }
        }
        let (ba, la) = unwrap_bypass(a);
        let (bb, lb) = unwrap_bypass(b);
        let (bc, lc) = unwrap_bypass(c);

        if la.is_some() || lb.is_some() || lc.is_some() {
            let Some(base_fused) = Self::fuse_three(ba, bb, bc)? else {
                return Ok(None);
            };
            let inner = la.or(lb).or(lc).unwrap().out_dim();
            let Some(lora_fused) = LoraBypass::fuse_three(la, lb, lc, inner)? else {
                return Ok(Some(base_fused));
            };
            return Ok(Some(LinearLayer::Bypass {
                base: Box::new(base_fused),
                lora: lora_fused,
            }));
        }

        match (a, b, c) {
            (LinearLayer::Dense(la), LinearLayer::Dense(lb), LinearLayer::Dense(lc)) => {
                if la.bias().is_some() || lb.bias().is_some() || lc.bias().is_some() {
                    return Ok(None);
                }
                let w = Tensor::cat(&[la.weight(), lb.weight(), lc.weight()], 0)?.contiguous()?;
                Ok(Some(LinearLayer::Dense(Linear::new(w, None))))
            }
            (
                LinearLayer::Mxfp8 {
                    weight: wa,
                    scale: sa,
                },
                LinearLayer::Mxfp8 {
                    weight: wb,
                    scale: sb,
                },
                LinearLayer::Mxfp8 {
                    weight: wc,
                    scale: sc,
                },
            ) => {
                let ra = wa.dims()[0];
                let rb = wb.dims()[0];
                let rc = wc.dims()[0];
                if ra % 128 != 0 || rb % 128 != 0 || rc % 128 != 0 {
                    return Ok(None);
                }
                let w = Tensor::cat(&[wa, wb, wc], 0)?.contiguous()?;
                let s = Tensor::cat(&[sa, sb, sc], 0)?.contiguous()?;
                Ok(Some(LinearLayer::Mxfp8 { weight: w, scale: s }))
            }
            (
                LinearLayer::Nvfp4 {
                    weight: wa,
                    scale: sa,
                    scale_2: s2a,
                },
                LinearLayer::Nvfp4 {
                    weight: wb,
                    scale: sb,
                    scale_2: s2b,
                },
                LinearLayer::Nvfp4 {
                    weight: wc,
                    scale: sc,
                    scale_2: s2c,
                },
            ) => {
                let ra = wa.dims()[0];
                let rb = wb.dims()[0];
                let rc = wc.dims()[0];
                if ra % 128 != 0 || rb % 128 != 0 || rc % 128 != 0 {
                    return Ok(None);
                }
                let s2_fused = s2a.max(*s2b).max(*s2c);
                if s2_fused <= 0.0 || !s2_fused.is_finite() {
                    return Ok(None);
                }
                // Check max ratio so rescaling FP8 E4M3 block scales does not lose precision excessively.
                let min_s2 = s2a.min(*s2b).min(*s2c);
                if min_s2 <= 0.0 || (s2_fused / min_s2) > 4.0 {
                    return Ok(None);
                }
                let rescale_fp8 = |t: &Tensor, s2: f32| -> candle_core::Result<Tensor> {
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
                };
                let sa_r = rescale_fp8(sa, *s2a)?;
                let sb_r = rescale_fp8(sb, *s2b)?;
                let sc_r = rescale_fp8(sc, *s2c)?;
                let w = Tensor::cat(&[wa, wb, wc], 0)?.contiguous()?;
                let s = Tensor::cat(&[&sa_r, &sb_r, &sc_r], 0)?.contiguous()?;
                Ok(Some(LinearLayer::Nvfp4 {
                    weight: w,
                    scale: s,
                    scale_2: s2_fused,
                }))
            }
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

/// Parse the transformer block index from a tensor name (e.g. `net.blocks.12.mlp.layer1.weight` -> `Some(12)`).
pub fn tensor_block_index(name: &str) -> Option<usize> {
    let pos = name.find("blocks.")?;
    let rest = &name[pos + 7..];
    let dot = rest.find('.')?;
    rest[..dot].parse::<usize>().ok()
}

/// Load a safetensors checkpoint for zero-dequantization Blackwell execution:
/// - Quantized `MXFP8`/`NVFP4` linear weights stay packed as `U8`.
/// - Non-quantized tensors are loaded normally into `VarBuilder`.
pub fn load_native_blackwell_weights(
    path: &Path,
    device: &Device,
    dtype: DType,
) -> Result<(HashMap<String, Tensor>, NativeQuantWeights)> {
    let (dense_gpu, _dense_cpu, quant_store) =
        load_native_blackwell_weights_ex(path, device, dtype, None)?;
    Ok((dense_gpu, quant_store))
}

/// Parallelized, Direct-to-CPU-aware Blackwell checkpoint loader.
/// When `resident_blocks = Some(keep)` and `device` is CUDA, all tensors belonging to
/// `blocks.<idx>.*` with `idx >= keep` are loaded directly from mmap into CPU RAM
/// (zero GPU allocation / HtoD / DtoH round-trip).
pub fn load_native_blackwell_weights_ex(
    path: &Path,
    device: &Device,
    dtype: DType,
    resident_blocks: Option<usize>,
) -> Result<(
    HashMap<String, Tensor>,
    HashMap<String, Tensor>,
    NativeQuantWeights,
)> {
    let file = File::open(path)
        .with_context(|| format!("failed to open checkpoint {}", path.display()))?;
    // SAFETY: read-only memory mapping of local safetensors file.
    let mmap = unsafe { MmapOptions::new().map(&file)? };
    anima_cuda_ops::madvise_willneed(&mmap);
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("failed to deserialize checkpoint {}", path.display()))?;

    let names: Vec<String> = st.names().into_iter().map(str::to_string).collect();
    let quant_bases: HashSet<String> = names
        .iter()
        .filter_map(|n| n.strip_suffix(".comfy_quant").map(str::to_string))
        .collect();

    let is_cpu_target = |name: &str| -> bool {
        if !device.is_cuda() {
            return true;
        }
        if let Some(keep) = resident_blocks
            && let Some(idx) = tensor_block_index(name)
        {
            return idx >= keep;
        }
        false
    };

    let mut dense_gpu: HashMap<String, Tensor> = HashMap::with_capacity(names.len());
    let mut dense_cpu: HashMap<String, Tensor> = HashMap::new();
    let mut quant_store = NativeQuantWeights::default();

    #[cfg(feature = "cuda")]
    if device.is_cuda() && anima_cuda_ops::cuda_available() {
        enum WorkItem<'a> {
            GpuUpload {
                dst_ptr: u64,
                src: &'a [u8],
            },
            CpuRaw {
                kind: CpuKind,
                key: String,
                src: &'a [u8],
                shape: Vec<usize>,
                dtype: DType,
            },
        }
        enum CpuKind {
            Dense,
            QuantWeight,
            QuantScale,
        }

        struct PendingQuant {
            base: String,
            is_mxfp8: bool,
            scale_2: f32,
            weight_gpu: Option<Tensor>,
            scale_gpu: Option<Tensor>,
        }

        let n_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 8);
        let stage_bytes = 32 * 1024 * 1024;
        let pool = anima_cuda_ops::ParallelUploadPool::new(n_workers, stage_bytes)?;

        let mut work: Vec<WorkItem<'_>> = Vec::with_capacity(names.len() * 2);
        let mut pending_quants: Vec<PendingQuant> = Vec::new();
        let mut cpu_q_weights: HashMap<String, Tensor> = HashMap::new();
        let mut cpu_q_scales: HashMap<String, Tensor> = HashMap::new();

        for name in &names {
            if name.ends_with(".comfy_quant")
                || name.ends_with(".weight_scale")
                || name.ends_with(".weight_scale_2")
                || name.ends_with(".input_scale")
            {
                continue;
            }

            let to_cpu = is_cpu_target(name);

            if let Some(base) = name.strip_suffix(".weight")
                && quant_bases.contains(base)
            {
                let cq_view = st.tensor(&format!("{base}.comfy_quant"))?;
                let cq_json = std::str::from_utf8(cq_view.data()).unwrap_or("{}");
                let is_mxfp8 = cq_json.contains("\"mxfp8\"");
                let is_nvfp4 = cq_json.contains("\"nvfp4\"");
                if !is_mxfp8 && !is_nvfp4 {
                    bail!("unsupported comfy_quant format for {base}: {cq_json}");
                }
                let scale_2 = if is_nvfp4 {
                    let s2_view = st.tensor(&format!("{base}.weight_scale_2"))?;
                    let s2_bytes: [u8; 4] = s2_view
                        .data()
                        .try_into()
                        .context("weight_scale_2 is not 4 bytes (F32)")?;
                    f32::from_le_bytes(s2_bytes)
                } else {
                    1.0f32
                };

                let w_view = st.tensor(name)?;
                let s_view = st.tensor(&format!("{base}.weight_scale"))?;

                if to_cpu {
                    work.push(WorkItem::CpuRaw {
                        kind: CpuKind::QuantWeight,
                        key: base.to_string(),
                        src: w_view.data(),
                        shape: w_view.shape().to_vec(),
                        dtype: DType::U8,
                    });
                    work.push(WorkItem::CpuRaw {
                        kind: CpuKind::QuantScale,
                        key: base.to_string(),
                        src: s_view.data(),
                        shape: s_view.shape().to_vec(),
                        dtype: DType::U8,
                    });
                    pending_quants.push(PendingQuant {
                        base: base.to_string(),
                        is_mxfp8,
                        scale_2,
                        weight_gpu: None,
                        scale_gpu: None,
                    });
                } else {
                    let (w_t, w_ptr) = anima_cuda_ops::ParallelUploadPool::alloc_uninit_tensor(
                        DType::U8,
                        w_view.shape(),
                        device,
                    )?;
                    let (s_t, s_ptr) = anima_cuda_ops::ParallelUploadPool::alloc_uninit_tensor(
                        DType::U8,
                        s_view.shape(),
                        device,
                    )?;
                    work.push(WorkItem::GpuUpload {
                        dst_ptr: w_ptr,
                        src: w_view.data(),
                    });
                    work.push(WorkItem::GpuUpload {
                        dst_ptr: s_ptr,
                        src: s_view.data(),
                    });
                    pending_quants.push(PendingQuant {
                        base: base.to_string(),
                        is_mxfp8,
                        scale_2,
                        weight_gpu: Some(w_t),
                        scale_gpu: Some(s_t),
                    });
                }
                continue;
            }

            let view = st.tensor(name)?;
            let dt = st_dtype_to_candle(view.dtype())
                .with_context(|| format!("unsupported safetensors dtype {:?}", view.dtype()))?;
            if to_cpu {
                let target_dt = if dt.is_float() { dtype } else { dt };
                work.push(WorkItem::CpuRaw {
                    kind: CpuKind::Dense,
                    key: name.clone(),
                    src: view.data(),
                    shape: view.shape().to_vec(),
                    dtype: if dt == target_dt { dt } else { dt },
                });
                // If float cast is needed on CPU, perform it after parallel copy below.
                if dt.is_float() && dt != dtype {
                    // Replace the raw entry with a direct view_to_tensor on CPU.
                    work.pop();
                    dense_cpu.insert(name.clone(), view_to_tensor(&view, &Device::Cpu, dtype)?);
                }
            } else if dt == dtype || (!dt.is_float() && matches!(dt, DType::U8)) {
                if matches!(dt, DType::U8 | DType::BF16 | DType::F16 | DType::F32) {
                    let (t, ptr) = anima_cuda_ops::ParallelUploadPool::alloc_uninit_tensor(
                        dt,
                        view.shape(),
                        device,
                    )?;
                    work.push(WorkItem::GpuUpload {
                        dst_ptr: ptr,
                        src: view.data(),
                    });
                    dense_gpu.insert(name.clone(), t);
                } else {
                    dense_gpu.insert(name.clone(), view_to_tensor(&view, device, dtype)?);
                }
            } else {
                dense_gpu.insert(name.clone(), view_to_tensor(&view, device, dtype)?);
            }
        }

        // Record event on compute stream after ALL GPU allocations, so worker streams wait safely.
        pool.mark_allocs(device)?;

        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let worker_results: Vec<Result<Vec<(CpuKind, String, Tensor)>>> =
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..n_workers)
                    .map(|wid| {
                        let pool = &pool;
                        let work = &work;
                        let next_idx = &next_idx;
                        scope.spawn(move || -> Result<Vec<(CpuKind, String, Tensor)>> {
                            let mut local_cpu: Vec<(CpuKind, String, Tensor)> = Vec::new();
                            loop {
                                let idx =
                                    next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if idx >= work.len() {
                                    break;
                                }
                                match &work[idx] {
                                    WorkItem::GpuUpload { dst_ptr, src } => {
                                        pool.upload_raw(wid, *dst_ptr, src)?;
                                    }
                                    WorkItem::CpuRaw {
                                        kind,
                                        key,
                                        src,
                                        shape,
                                        dtype: dt,
                                    } => {
                                        let t = Tensor::from_raw_buffer(
                                            src,
                                            *dt,
                                            shape.as_slice(),
                                            &Device::Cpu,
                                        )?;
                                        let k = match kind {
                                            CpuKind::Dense => CpuKind::Dense,
                                            CpuKind::QuantWeight => CpuKind::QuantWeight,
                                            CpuKind::QuantScale => CpuKind::QuantScale,
                                        };
                                        local_cpu.push((k, key.clone(), t));
                                    }
                                }
                            }
                            Ok(local_cpu)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("model loader worker panicked"))
                    .collect()
            });

        pool.finish()?;
        drop(pool);

        for res in worker_results {
            for (kind, key, t) in res? {
                match kind {
                    CpuKind::Dense => {
                        dense_cpu.insert(key, t);
                    }
                    CpuKind::QuantWeight => {
                        cpu_q_weights.insert(key, t);
                    }
                    CpuKind::QuantScale => {
                        cpu_q_scales.insert(key, t);
                    }
                }
            }
        }

        for pq in pending_quants {
            let (w_u8, s_u8) = match (pq.weight_gpu, pq.scale_gpu) {
                (Some(w), Some(s)) => (w, s),
                _ => {
                    let w = cpu_q_weights
                        .remove(&pq.base)
                        .with_context(|| format!("missing CPU weight for {}", pq.base))?;
                    let s = cpu_q_scales
                        .remove(&pq.base)
                        .with_context(|| format!("missing CPU scale for {}", pq.base))?;
                    (w, s)
                }
            };
            let layer = if pq.is_mxfp8 {
                LinearLayer::Mxfp8 {
                    weight: w_u8,
                    scale: s_u8,
                }
            } else {
                LinearLayer::Nvfp4 {
                    weight: w_u8,
                    scale: s_u8,
                    scale_2: pq.scale_2,
                }
            };
            quant_store.layers.insert(pq.base, layer);
        }

        return Ok((dense_gpu, dense_cpu, quant_store));
    }

    for name in &names {
        if name.ends_with(".comfy_quant")
            || name.ends_with(".weight_scale")
            || name.ends_with(".weight_scale_2")
            || name.ends_with(".input_scale")
        {
            continue;
        }
        let to_cpu = is_cpu_target(name);
        let target_dev = if to_cpu { &Device::Cpu } else { device };

        if let Some(base) = name.strip_suffix(".weight")
            && quant_bases.contains(base)
        {
            let cq_view = st.tensor(&format!("{base}.comfy_quant"))?;
            let cq_json = std::str::from_utf8(cq_view.data()).unwrap_or("{}");
            let w_view = st.tensor(name)?;
            let s_view = st.tensor(&format!("{base}.weight_scale"))?;
            let w_u8 = Tensor::from_raw_buffer(w_view.data(), DType::U8, w_view.shape(), target_dev)?;
            let s_u8 = Tensor::from_raw_buffer(s_view.data(), DType::U8, s_view.shape(), target_dev)?;

            let layer = if cq_json.contains("\"mxfp8\"") {
                LinearLayer::Mxfp8 {
                    weight: w_u8,
                    scale: s_u8,
                }
            } else if cq_json.contains("\"nvfp4\"") {
                let s2_view = st.tensor(&format!("{base}.weight_scale_2"))?;
                let s2_bytes: [u8; 4] = s2_view
                    .data()
                    .try_into()
                    .context("weight_scale_2 is not 4 bytes (F32)")?;
                let scale_2 = f32::from_le_bytes(s2_bytes);
                LinearLayer::Nvfp4 {
                    weight: w_u8,
                    scale: s_u8,
                    scale_2,
                }
            } else {
                bail!("unsupported comfy_quant format for {base}: {cq_json}");
            };
            quant_store.layers.insert(base.to_string(), layer);
            continue;
        }

        let view = st.tensor(name)?;
        let t = view_to_tensor(&view, target_dev, dtype)?;
        if to_cpu {
            dense_cpu.insert(name.clone(), t);
        } else {
            dense_gpu.insert(name.clone(), t);
        }
    }

    Ok((dense_gpu, dense_cpu, quant_store))
}

/// Load a quantized Blackwell checkpoint keeping all MXFP8/NVFP4 weights packed on GPU,
/// and attach any `LoraPatch`es as zero-dequantization GPU runtime low-rank `Bypass` adapters
/// (while merging any matching dense weights directly).
pub fn load_native_blackwell_weights_with_lora(
    path: &Path,
    prefix: &str,
    patches: &[LoraPatch],
    device: &Device,
    dtype: DType,
) -> Result<(HashMap<String, Tensor>, NativeQuantWeights)> {
    let (dense_gpu, _dense_cpu, quant_store) =
        load_native_blackwell_weights_with_lora_ex(path, prefix, patches, device, dtype, None)?;
    Ok((dense_gpu, quant_store))
}

/// Direct-to-CPU-aware parallel Blackwell loader with LoRA Bypass support.
pub fn load_native_blackwell_weights_with_lora_ex(
    path: &Path,
    prefix: &str,
    patches: &[LoraPatch],
    device: &Device,
    dtype: DType,
    resident_blocks: Option<usize>,
) -> Result<(
    HashMap<String, Tensor>,
    HashMap<String, Tensor>,
    NativeQuantWeights,
)> {
    let (mut dense_gpu, mut dense_cpu, mut quant_store) =
        load_native_blackwell_weights_ex(path, device, dtype, resident_blocks)?;
    if patches.is_empty() {
        return Ok((dense_gpu, dense_cpu, quant_store));
    }

    let clean_prefix = prefix.trim_end_matches('.');
    let mut quant_adapters: HashMap<String, Vec<(Tensor, Tensor)>> = HashMap::new();
    let mut dense_merged = 0usize;

    for patch in patches {
        if patch.strength_model.abs() < 1e-6 {
            continue;
        }
        let file = File::open(&patch.path)
            .with_context(|| format!("failed to open LoRA {}", patch.path.display()))?;
        // SAFETY: read-only memory mapping of local safetensors LoRA file.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let st = SafeTensors::deserialize(&mmap)
            .with_context(|| format!("failed to deserialize LoRA {}", patch.path.display()))?;

        let names: Vec<String> = st.names().into_iter().map(str::to_string).collect();
        let mut bases: HashSet<String> = HashSet::new();
        for name in &names {
            for suffix in [".lora_down.weight", ".lora_A.weight"] {
                if let Some(base) = name.strip_suffix(suffix) {
                    bases.insert(base.to_string());
                }
            }
        }

        let mut matched_this = 0usize;
        for base in bases {
            let (down_key, up_key) = if st.tensor(&format!("{base}.lora_down.weight")).is_ok() {
                (
                    format!("{base}.lora_down.weight"),
                    format!("{base}.lora_up.weight"),
                )
            } else {
                (
                    format!("{base}.lora_A.weight"),
                    format!("{base}.lora_B.weight"),
                )
            };
            let Ok(down_v) = st.tensor(&down_key) else {
                continue;
            };
            let Ok(up_v) = st.tensor(&up_key) else {
                continue;
            };

            let alpha = st
                .tensor(&format!("{base}.alpha"))
                .ok()
                .and_then(|v| view_to_tensor(&v, &Device::Cpu, DType::F32).ok())
                .and_then(|t| t.to_scalar::<f32>().ok())
                .map(|a| a as f64);

            let norm_base = normalize_lora_base_key(&base);
            let quant_candidates = [
                format!("{clean_prefix}.{norm_base}"),
                norm_base.clone(),
                format!("{clean_prefix}.{}", norm_base.replace('_', ".")),
            ];
            if let Some(qkey) = quant_candidates
                .iter()
                .find(|k| quant_store.layers.contains_key(*k))
                .cloned()
            {
                let target_dev = if quant_store.layers[&qkey].is_on_gpu() {
                    device
                } else {
                    &Device::Cpu
                };
                let down = view_to_tensor(&down_v, target_dev, dtype)?;
                let up = view_to_tensor(&up_v, target_dev, dtype)?;
                let rank = down.dims()[0] as f64;
                let scale = (patch.strength_model as f64) * (alpha.unwrap_or(rank) / rank.max(1.0));
                let down_t = down.transpose(0, 1)?.contiguous()?;
                let up_scaled = (up.to_dtype(DType::F32)? * scale)?.to_dtype(dtype)?;
                let up_t = up_scaled.transpose(0, 1)?.contiguous()?;
                quant_adapters.entry(qkey).or_default().push((down_t, up_t));
                matched_this += 1;
                continue;
            }

            let dense_candidates = [
                format!("{clean_prefix}.{norm_base}.weight"),
                format!("{norm_base}.weight"),
                format!("{clean_prefix}.{}.weight", norm_base.replace('_', ".")),
            ];
            if let Some(dkey) = dense_candidates
                .iter()
                .find(|k| dense_gpu.contains_key(*k) || dense_cpu.contains_key(*k))
                .cloned()
            {
                let on_cpu = dense_cpu.contains_key(&dkey);
                let target_dev = if on_cpu { &Device::Cpu } else { device };
                let down = view_to_tensor(&down_v, target_dev, dtype)?;
                let up = view_to_tensor(&up_v, target_dev, dtype)?;
                let rank = down.dims()[0] as f64;
                let scale = (patch.strength_model as f64) * (alpha.unwrap_or(rank) / rank.max(1.0));
                let map = if on_cpu { &mut dense_cpu } else { &mut dense_gpu };
                if let Some(orig) = map.get(&dkey) {
                    let delta = (up.to_dtype(DType::F32)?.matmul(&down.to_dtype(DType::F32)?)? * scale)?;
                    if orig.dims() == delta.dims() {
                        let merged = (orig.to_dtype(DType::F32)? + delta)?.to_dtype(dtype)?;
                        map.insert(dkey, merged);
                        dense_merged += 1;
                        matched_this += 1;
                    }
                }
            }
        }
        if matched_this == 0 {
            eprintln!(
                "warning: LoRA {} matched 0 layers in quantized model (prefix={clean_prefix})",
                patch.path.display()
            );
        }
    }

    let quant_attached = quant_adapters.len();
    for (qkey, pairs) in quant_adapters {
        if let Some(orig) = quant_store.layers.remove(&qkey) {
            let lora = LoraBypass::from_pairs(&pairs)?;
            quant_store.layers.insert(
                qkey,
                LinearLayer::Bypass {
                    base: Box::new(orig),
                    lora,
                },
            );
        }
    }
    println!(
        "attached GPU LoRA bypass to {quant_attached} quantized layers (merged {dense_merged} dense layers)"
    );
    Ok((dense_gpu, dense_cpu, quant_store))
}

/// Exact OCP FP4 E2M1 lookup table (sign in bit 3, exp in bits 2..1, mantissa in bit 0).
pub const FP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Exact OCP FP8 E4M3FN lookup table.
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 0 {
        sign * (mant / 8.0) * 2.0f32.powi(-6)
    } else if exp == 15 && (b & 0x07) == 7 {
        f32::NAN
    } else {
        sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    }
}

/// Exact OCP FP8 E4M3FN encoder using a static ascending magnitude table (binary search, ~7 ops).
pub fn f32_to_fp8_e4m3(v: f32) -> u8 {
    if v == 0.0 || v.is_nan() {
        return 0;
    }
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0x00u8 };
    let a = v.abs().min(448.0);
    // All non-negative E4M3FN finite codes (0..=126) are strictly monotonically ordered!
    let mut lo = 0u8;
    let mut hi = 126u8;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if fp8_e4m3_to_f32(mid) < a {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let best = if lo > 0 && (a - fp8_e4m3_to_f32(lo - 1)).abs() <= (fp8_e4m3_to_f32(lo) - a).abs() {
        lo - 1
    } else {
        lo
    };
    sign | best
}

/// Exact OCP E8M0 unsigned exponent-only scale lookup.
pub fn e8m0_to_f32(b: u8) -> f32 {
    if b == 255 {
        f32::NAN
    } else if b == 0 {
        2.0f32.powi(-127)
    } else {
        2.0f32.powi(b as i32 - 127)
    }
}

/// Inverse of ComfyUI `comfy/float.py::to_blocked` (cuBLAS 128×4 block-scaling swizzle).
///
/// Maps a padded swizzled buffer of shape `[32*ceil_div(rows,128), 16*ceil_div(cols,4)]`
/// back to row-major `[rows, cols]`.
pub fn from_blocked(blocked: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>> {
    let n_rb = rows.div_ceil(128);
    let n_cb = cols.div_ceil(4);
    let expected = n_rb * 128 * n_cb * 4;
    if blocked.len() < expected {
        bail!(
            "blocked scale buffer too small: got {} bytes, need at least {} for ({rows}, {cols})",
            blocked.len(),
            expected
        );
    }

    // Forward layout in to_blocked:
    //   padded[r, c] where r = rb*128 + g*32 + r_in (g in 0..4, r_in in 0..32), c = cb*4 + c_in (c_in in 0..4)
    //   goes to flat index (((rb * n_cb + cb) * 32 + r_in) * 4 + g) * 4 + c_in.
    let mut out = vec![0u8; rows * cols];
    for rb in 0..n_rb {
        for r_local in 0..128 {
            let r = rb * 128 + r_local;
            if r >= rows {
                break;
            }
            let g = r_local / 32;
            let r_in = r_local % 32;
            for cb in 0..n_cb {
                for c_in in 0..4 {
                    let c = cb * 4 + c_in;
                    if c >= cols {
                        break;
                    }
                    let src = (((rb * n_cb + cb) * 32 + r_in) * 4 + g) * 4 + c_in;
                    out[r * cols + c] = blocked[src];
                }
            }
        }
    }
    Ok(out)
}

/// Dequantize a ComfyUI MXFP8 linear weight (`F8_E4M3` data + swizzled `U8` E8M0 scales, group size 32).
pub fn dequantize_mxfp8(
    weight_bytes: &[u8],
    scale_bytes: &[u8],
    rows: usize,
    cols: usize,
    is_blocked: bool,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let scale_cols = cols / 32;
    let scales = if is_blocked {
        from_blocked(scale_bytes, rows, scale_cols)?
    } else {
        scale_bytes[..rows * scale_cols].to_vec()
    };

    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let w_row = &weight_bytes[r * cols..(r + 1) * cols];
        let s_row = &scales[r * scale_cols..(r + 1) * scale_cols];
        for (sc_idx, &sb) in s_row.iter().enumerate() {
            let s = e8m0_to_f32(sb);
            let start = sc_idx * 32;
            for &qb in &w_row[start..start + 32] {
                out.push(fp8_e4m3_to_f32(qb) * s);
            }
        }
    }

    Ok(Tensor::from_vec(out, (rows, cols), device)?.to_dtype(dtype)?)
}

/// Dequantize a ComfyUI NVFP4 linear weight (packed `U8` high-nibble-even + swizzled `F8_E4M3` block scales + `F32` tensor scale, group size 16).
pub fn dequantize_nvfp4(
    weight_bytes: &[u8],
    scale_bytes: &[u8],
    scale_2: f32,
    rows: usize,
    cols: usize,
    is_blocked: bool,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let packed_cols = cols / 2;
    let scale_cols = cols / 16;
    let scales = if is_blocked {
        from_blocked(scale_bytes, rows, scale_cols)?
    } else {
        scale_bytes[..rows * scale_cols].to_vec()
    };

    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let w_row = &weight_bytes[r * packed_cols..(r + 1) * packed_cols];
        let s_row = &scales[r * scale_cols..(r + 1) * scale_cols];
        for (sc_idx, &sb) in s_row.iter().enumerate() {
            let s = fp8_e4m3_to_f32(sb) * scale_2;
            let p_start = sc_idx * 8; // 8 packed bytes = 16 FP4 values
            for &pb in &w_row[p_start..p_start + 8] {
                let hi = ((pb >> 4) & 0x0F) as usize;
                let lo = (pb & 0x0F) as usize;
                out.push(FP4_E2M1_LUT[hi] * s);
                out.push(FP4_E2M1_LUT[lo] * s);
            }
        }
    }

    Ok(Tensor::from_vec(out, (rows, cols), device)?.to_dtype(dtype)?)
}

fn st_dtype_to_candle(dt: StDtype) -> Option<DType> {
    match dt {
        StDtype::BF16 => Some(DType::BF16),
        StDtype::F16 => Some(DType::F16),
        StDtype::F32 => Some(DType::F32),
        StDtype::F64 => Some(DType::F64),
        StDtype::U8 => Some(DType::U8),
        StDtype::U32 => Some(DType::U32),
        StDtype::I64 => Some(DType::I64),
        _ => None,
    }
}

fn view_to_tensor(view: &safetensors::tensor::TensorView<'_>, device: &Device, target_dtype: DType) -> Result<Tensor> {
    let dt = st_dtype_to_candle(view.dtype())
        .with_context(|| format!("unsupported safetensors dtype {:?}", view.dtype()))?;
    let t = Tensor::from_raw_buffer(view.data(), dt, view.shape(), device)?;
    if dt.is_float() && dt != target_dtype {
        Ok(t.to_dtype(target_dtype)?)
    } else {
        Ok(t)
    }
}

/// Normalize a LoRA tensor key prefix (supporting Kohya `lora_unet_*` / `diffusion_model.*` / `net.*`)
/// into the stripped module path matching `AnimaDiT` weights (e.g. `blocks.0.self_attn.q_proj`).
fn normalize_lora_base_key(raw: &str) -> String {
    let mut s = raw
        .trim_start_matches("diffusion_model.")
        .trim_start_matches("model.diffusion_model.")
        .trim_start_matches("net.")
        .trim_start_matches("transformer.");
    if let Some(rest) = s.strip_prefix("lora_unet_") {
        s = rest;
    }
    s.to_string()
}

/// Apply all `LoraPatch`es in order directly onto a loaded `HashMap<String, Tensor>`.
/// Supports standard `lora_up` / `lora_down` (+ optional `.alpha`) and `lora_A` / `lora_B` formats.
pub fn apply_lora_patches(
    tensors: &mut HashMap<String, Tensor>,
    prefix: &str,
    patches: &[LoraPatch],
    device: &Device,
    dtype: DType,
) -> Result<()> {
    let clean_prefix = prefix.trim_end_matches('.');

    for patch in patches {
        if patch.strength_model.abs() < 1e-6 {
            continue;
        }
        let file = File::open(&patch.path)
            .with_context(|| format!("failed to open LoRA {}", patch.path.display()))?;
        // SAFETY: read-only memory mapping of local safetensors LoRA file.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let st = SafeTensors::deserialize(&mmap)
            .with_context(|| format!("failed to deserialize LoRA {}", patch.path.display()))?;

        let names: Vec<String> = st.names().into_iter().map(str::to_string).collect();
        let mut bases: HashSet<String> = HashSet::new();
        for name in &names {
            for suffix in [".lora_down.weight", ".lora_A.weight"] {
                if let Some(base) = name.strip_suffix(suffix) {
                    bases.insert(base.to_string());
                }
            }
        }

        let mut applied = 0usize;
        for base in bases {
            let (down_key, up_key) = if st.tensor(&format!("{base}.lora_down.weight")).is_ok() {
                (format!("{base}.lora_down.weight"), format!("{base}.lora_up.weight"))
            } else {
                (format!("{base}.lora_A.weight"), format!("{base}.lora_B.weight"))
            };
            let Ok(down_v) = st.tensor(&down_key) else {
                continue;
            };
            let Ok(up_v) = st.tensor(&up_key) else {
                continue;
            };

            let down = view_to_tensor(&down_v, device, DType::F32)?;
            let up = view_to_tensor(&up_v, device, DType::F32)?;
            let rank = down.dims()[0] as f64;
            let alpha = st
                .tensor(&format!("{base}.alpha"))
                .ok()
                .and_then(|v| view_to_tensor(&v, &Device::Cpu, DType::F32).ok())
                .and_then(|t| t.to_scalar::<f32>().ok())
                .map(|a| a as f64)
                .unwrap_or(rank);
            let scale = (patch.strength_model as f64) * (alpha / rank.max(1.0));

            let norm_base = normalize_lora_base_key(&base);
            let candidates = [
                format!("{clean_prefix}.{norm_base}.weight"),
                format!("{norm_base}.weight"),
                format!("{clean_prefix}.{}.weight", norm_base.replace('_', ".")),
            ];
            if let Some(target_key) = candidates.iter().find(|k| tensors.contains_key(*k)).cloned()
                && let Some(orig) = tensors.get(&target_key)
            {
                let delta = (up.matmul(&down)? * scale)?;
                if orig.dims() == delta.dims() {
                    let merged = (orig.to_dtype(DType::F32)? + delta)?.to_dtype(dtype)?;
                    tensors.insert(target_key, merged);
                    applied += 1;
                }
            }
        }
        if applied == 0 {
            eprintln!(
                "warning: LoRA {} matched 0 layers in model (prefix={clean_prefix})",
                patch.path.display()
            );
        }
    }
    Ok(())
}

/// Load a safetensors checkpoint into a `HashMap<String, Tensor>`, transparently
/// dequantizing ComfyUI `MXFP8` and `NVFP4` weights (with cuBLAS `to_blocked` swizzle)
/// and merging optional `LoraPatch`es.
pub fn load_safetensors_with_quant_and_lora(
    path: &Path,
    prefix: &str,
    patches: &[LoraPatch],
    device: &Device,
    dtype: DType,
) -> Result<HashMap<String, Tensor>> {
    let file = File::open(path)
        .with_context(|| format!("failed to open checkpoint {}", path.display()))?;
    // SAFETY: read-only memory mapping of local safetensors file.
    let mmap = unsafe { MmapOptions::new().map(&file)? };
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("failed to deserialize checkpoint {}", path.display()))?;

    let names: Vec<String> = st.names().into_iter().map(str::to_string).collect();
    let quant_bases: HashSet<String> = names
        .iter()
        .filter_map(|n| n.strip_suffix(".comfy_quant").map(str::to_string))
        .collect();

    let mut tensors: HashMap<String, Tensor> = HashMap::with_capacity(names.len());
    for name in &names {
        if name.ends_with(".comfy_quant")
            || name.ends_with(".weight_scale")
            || name.ends_with(".weight_scale_2")
            || name.ends_with(".input_scale")
        {
            continue;
        }

        if let Some(base) = name.strip_suffix(".weight")
            && quant_bases.contains(base)
        {
            let cq_view = st.tensor(&format!("{base}.comfy_quant"))?;
            let cq_json = std::str::from_utf8(cq_view.data())
                .unwrap_or("{}");
            let w_view = st.tensor(name)?;
            let s_view = st.tensor(&format!("{base}.weight_scale"))?;
            let rows = w_view.shape()[0];

            let deq = if cq_json.contains("\"mxfp8\"") {
                let cols = w_view.shape()[1];
                dequantize_mxfp8(w_view.data(), s_view.data(), rows, cols, true, device, dtype)?
            } else if cq_json.contains("\"nvfp4\"") {
                let cols = w_view.shape()[1] * 2;
                let s2_view = st.tensor(&format!("{base}.weight_scale_2"))?;
                let s2_bytes: [u8; 4] = s2_view
                    .data()
                    .try_into()
                    .context("weight_scale_2 is not 4 bytes (F32)")?;
                let scale_2 = f32::from_le_bytes(s2_bytes);
                dequantize_nvfp4(
                    w_view.data(),
                    s_view.data(),
                    scale_2,
                    rows,
                    cols,
                    true,
                    device,
                    dtype,
                )?
            } else {
                bail!("unsupported comfy_quant format for {base}: {cq_json}");
            };
            tensors.insert(name.clone(), deq);
            continue;
        }

        let view = st.tensor(name)?;
        tensors.insert(name.clone(), view_to_tensor(&view, device, dtype)?);
    }

    if !patches.is_empty() {
        apply_lora_patches(&mut tensors, prefix, patches, device, dtype)?;
    }

    Ok(tensors)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_blocked(input: &[u8], rows: usize, cols: usize) -> Vec<u8> {
        let n_rb = rows.div_ceil(128);
        let n_cb = cols.div_ceil(4);
        let mut out = vec![0u8; n_rb * 128 * n_cb * 4];
        for rb in 0..n_rb {
            for r_local in 0..128 {
                let r = rb * 128 + r_local;
                let g = r_local / 32;
                let r_in = r_local % 32;
                for cb in 0..n_cb {
                    for c_in in 0..4 {
                        let c = cb * 4 + c_in;
                        let val = if r < rows && c < cols {
                            input[r * cols + c]
                        } else {
                            0
                        };
                        let dst = (((rb * n_cb + cb) * 32 + r_in) * 4 + g) * 4 + c_in;
                        out[dst] = val;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn from_blocked_roundtrip_padded_and_aligned() -> Result<()> {
        for &(rows, cols) in &[(128, 4), (256, 8), (130, 6)] {
            let input: Vec<u8> = (0..(rows * cols)).map(|i| (i % 251) as u8).collect();
            let blocked = to_blocked(&input, rows, cols);
            let recovered = from_blocked(&blocked, rows, cols)?;
            assert_eq!(recovered, input);
        }
        Ok(())
    }

    #[test]
    fn fp8_and_e8m0_and_nvfp4_sanity() -> Result<()> {
        // 1.0 in E4M3FN: exp=7 (0b0111), mant=0 => 0x38
        assert!((fp8_e4m3_to_f32(0x38) - 1.0).abs() < 1e-6);
        assert!((fp8_e4m3_to_f32(0xB8) + 1.0).abs() < 1e-6);
        assert!((e8m0_to_f32(127) - 1.0).abs() < 1e-6);
        assert!((e8m0_to_f32(128) - 2.0).abs() < 1e-6);

        // NVFP4: byte 0x32 -> high=3 (1.5), low=2 (1.0)
        let w = vec![0x32u8; 16]; // 1 row x 32 cols
        let s = vec![0x38u8; 2]; // scale = 1.0 for both groups of 16
        let t = dequantize_nvfp4(&w, &s, 0.5, 1, 32, false, &Device::Cpu, DType::F32)?;
        let vals = t.flatten_all()?.to_vec1::<f32>()?;
        assert!((vals[0] - 0.75).abs() < 1e-6);
        assert!((vals[1] - 0.50).abs() < 1e-6);

        // MXFP8: 1 row x 32 cols, all 1.0 with scale 2.0 (128)
        let mw = vec![0x38u8; 32];
        let ms = vec![128u8; 1];
        let mt = dequantize_mxfp8(&mw, &ms, 1, 32, false, &Device::Cpu, DType::F32)?;
        let mvals = mt.flatten_all()?.to_vec1::<f32>()?;
        assert!((mvals[0] - 2.0).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn lora_bypass_and_fuse_three_accuracy() -> Result<()> {
        let dev = Device::Cpu;
        let (in_d, out_d, rank) = (16usize, 8usize, 4usize);
        let x = Tensor::randn(0.0f32, 0.5, (2, 3, in_d), &dev)?;

        let make_bypass = |seed_off: f32| -> Result<(LinearLayer, Tensor, Tensor, Tensor, f64)> {
            let w = (Tensor::randn(0.0f32, 0.2, (out_d, in_d), &dev)? + seed_off as f64)?;
            let down = Tensor::randn(0.0f32, 0.3, (rank, in_d), &dev)?;
            let up = Tensor::randn(0.0f32, 0.3, (out_d, rank), &dev)?;
            let scale = 0.75f64;
            let down_t = down.transpose(0, 1)?.contiguous()?;
            let up_t = ((&up * scale)?).transpose(0, 1)?.contiguous()?;
            let layer = LinearLayer::Bypass {
                base: Box::new(LinearLayer::Dense(Linear::new(w.clone(), None))),
                lora: LoraBypass::Dense { down_t, up_t },
            };
            Ok((layer, w, down, up, scale))
        };

        let (la, wa, da, ua, sa) = make_bypass(0.0)?;
        let (lb, wb, db, ub, sb) = make_bypass(0.1)?;
        let (lc, wc, dc, uc, sc) = make_bypass(-0.1)?;

        // Single bypass forward check
        let ref_a = (x.reshape((6, in_d))?.matmul(&wa.transpose(0, 1)?)?
            + (x.reshape((6, in_d))?
                .matmul(&da.transpose(0, 1)?)?
                .matmul(&ua.transpose(0, 1)?)?
                * sa)?)?
            .reshape((2, 3, out_d))?;
        let got_a = la.forward(&x)?;
        let err_a = (&got_a - &ref_a)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(err_a < 1e-4, "single bypass max_err={err_a}");

        // Fused QKV bypass check
        let fused = LinearLayer::fuse_three(&la, &lb, &lc)?.expect("expected fused bypass");
        let got_f = fused.forward(&x)?;
        let ref_b = (x.reshape((6, in_d))?.matmul(&wb.transpose(0, 1)?)?
            + (x.reshape((6, in_d))?
                .matmul(&db.transpose(0, 1)?)?
                .matmul(&ub.transpose(0, 1)?)?
                * sb)?)?
            .reshape((2, 3, out_d))?;
        let ref_c = (x.reshape((6, in_d))?.matmul(&wc.transpose(0, 1)?)?
            + (x.reshape((6, in_d))?
                .matmul(&dc.transpose(0, 1)?)?
                .matmul(&uc.transpose(0, 1)?)?
                * sc)?)?
            .reshape((2, 3, out_d))?;
        let ref_f = Tensor::cat(&[&ref_a, &ref_b, &ref_c], 2)?;
        let err_f = (&got_f - &ref_f)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(err_f < 1e-4, "fused QKV bypass max_err={err_f}");
        assert!(fused.estimated_bytes() > 0);
        Ok(())
    }
}
