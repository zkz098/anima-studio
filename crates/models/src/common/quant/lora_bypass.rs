use candle_core::{Device, Tensor};

use super::{BlockSlabBuilder, LoraBypassLayout, SlabSliceDesc, slab_view};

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
                        slices.push(Tensor::zeros(
                            (leading, *out_slice_dim),
                            x2.dtype(),
                            x2.device(),
                        )?);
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
                let (Some(d), Some(u)) = (builder.push_bf16(down_t)?, builder.push_bf16(up_t)?)
                else {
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
                        let (Some(d), Some(u)) = (builder.push_bf16(dt)?, builder.push_bf16(ut)?)
                        else {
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

    pub fn from_slab_views(
        layout: &LoraBypassLayout,
        bf16_slab: &Tensor,
    ) -> candle_core::Result<Self> {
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
