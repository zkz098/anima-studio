use std::cell::Cell;

use candle_core::{DType, Device, Tensor};

use super::{BlockSlabBuilder, LoraBypassLayout, SlabSliceDesc, slab_view};

thread_local! {
    static ACTIVE_LORA_SIGMA: Cell<Option<f32>> = const { Cell::new(None) };
}

/// RAII guard setting the active denoising `sigma` for timestep-gated LoRA bypass adapters.
pub struct LoraSigmaGuard {
    prev: Option<f32>,
}

impl Drop for LoraSigmaGuard {
    fn drop(&mut self) {
        ACTIVE_LORA_SIGMA.with(|c| c.set(self.prev));
    }
}

/// Set the current denoising `sigma` for the duration of the returned guard.
pub fn set_active_lora_sigma(sigma: Option<f32>) -> LoraSigmaGuard {
    let prev = ACTIVE_LORA_SIGMA.with(|c| {
        let old = c.get();
        c.set(sigma);
        old
    });
    LoraSigmaGuard { prev }
}

fn current_lora_sigma() -> Option<f32> {
    ACTIVE_LORA_SIGMA.with(Cell::get)
}

/// Per-adapter metadata enabling dynamic strength updates and `timestep_range` gating.
#[derive(Debug, Clone)]
pub struct LoraAdapterEntry {
    pub patch_idx: usize,
    pub down_t: Tensor,
    /// Transposed up weight pre-scaled by `alpha / rank` only (without `strength_model`).
    pub raw_up_t: Tensor,
    pub strength: f32,
    pub timestep_range: Option<(f32, f32)>,
}

impl LoraAdapterEntry {
    pub fn scaled_up_t(&self) -> candle_core::Result<Tensor> {
        let dt = self.raw_up_t.dtype();
        let scaled = (self.raw_up_t.to_dtype(DType::F32)? * self.strength as f64)?;
        scaled.to_dtype(dt)
    }

    pub fn is_active(&self, sigma: Option<f32>) -> bool {
        if self.strength.abs() < 1e-6 {
            return false;
        }
        match (self.timestep_range, sigma) {
            (Some((lo, hi)), Some(s)) => s >= lo && s <= hi,
            _ => true,
        }
    }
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
        /// Optional per-adapter entries for dynamic strength updates / timestep gating.
        entries: Vec<LoraAdapterEntry>,
    },
    BlockDiag3 {
        parts: Box<[Option<LoraBypass>; 3]>,
        out_slice_dim: usize,
    },
}

fn concat_entries(entries: &[LoraAdapterEntry]) -> candle_core::Result<(Tensor, Tensor)> {
    let down_t = if entries.len() == 1 {
        entries[0].down_t.contiguous()?
    } else {
        let refs: Vec<&Tensor> = entries.iter().map(|e| &e.down_t).collect();
        Tensor::cat(&refs, 1)?.contiguous()?
    };
    let scaled_ups: Vec<Tensor> = entries
        .iter()
        .map(LoraAdapterEntry::scaled_up_t)
        .collect::<candle_core::Result<_>>()?;
    let up_t = if scaled_ups.len() == 1 {
        scaled_ups[0].contiguous()?
    } else {
        let refs: Vec<&Tensor> = scaled_ups.iter().collect();
        Tensor::cat(&refs, 0)?.contiguous()?
    };
    Ok((down_t, up_t))
}

fn forward_entries_gated(
    x2: &Tensor,
    entries: &[LoraAdapterEntry],
    sigma: Option<f32>,
    out_dim: usize,
) -> candle_core::Result<Tensor> {
    let mut acc: Option<Tensor> = None;
    for entry in entries {
        if !entry.is_active(sigma) {
            continue;
        }
        let part = x2.matmul(&entry.down_t)?.matmul(&entry.raw_up_t)?;
        let part_f = (part.to_dtype(DType::F32)? * entry.strength as f64)?.to_dtype(x2.dtype())?;
        acc = Some(match acc {
            Some(prev) => (prev + part_f)?,
            None => part_f,
        });
    }
    match acc {
        Some(t) => Ok(t),
        None => Tensor::zeros((x2.dims()[0], out_dim), x2.dtype(), x2.device()),
    }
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
        Ok(Self::Dense {
            down_t,
            up_t,
            entries: Vec::new(),
        })
    }

    pub fn from_entries(entries: Vec<LoraAdapterEntry>) -> candle_core::Result<Self> {
        let (down_t, up_t) = concat_entries(&entries)?;
        Ok(Self::Dense {
            down_t,
            up_t,
            entries,
        })
    }

    pub fn has_timestep_range(&self) -> bool {
        match self {
            Self::Dense { entries, .. } => entries.iter().any(|e| e.timestep_range.is_some()),
            Self::BlockDiag3 { parts, .. } => parts
                .iter()
                .filter_map(|p| p.as_ref())
                .any(Self::has_timestep_range),
        }
    }

    /// Recompute `up_t` from `raw_up_t` using updated `strength_model` values indexed by `patch_idx`.
    /// Returns `Ok(false)` if this bypass lacks per-adapter entries (e.g. reconstructed from slab views).
    pub fn set_strengths(&mut self, strengths: &[f32]) -> candle_core::Result<bool> {
        match self {
            Self::Dense { up_t, entries, .. } => {
                if entries.is_empty() {
                    return Ok(false);
                }
                let mut changed = false;
                for entry in entries.iter_mut() {
                    if let Some(&new_s) = strengths.get(entry.patch_idx)
                        && (entry.strength - new_s).abs() > 1e-7
                    {
                        entry.strength = new_s;
                        changed = true;
                    }
                }
                if changed {
                    let scaled_ups: Vec<Tensor> = entries
                        .iter()
                        .map(LoraAdapterEntry::scaled_up_t)
                        .collect::<candle_core::Result<_>>()?;
                    *up_t = if scaled_ups.len() == 1 {
                        scaled_ups[0].contiguous()?
                    } else {
                        let refs: Vec<&Tensor> = scaled_ups.iter().collect();
                        Tensor::cat(&refs, 0)?.contiguous()?
                    };
                }
                Ok(true)
            }
            Self::BlockDiag3 { parts, .. } => {
                let mut ok = true;
                for part in parts.iter_mut().flatten() {
                    ok &= part.set_strengths(strengths)?;
                }
                Ok(ok)
            }
        }
    }

    fn forward_2d(&self, x2: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            Self::Dense {
                down_t,
                up_t,
                entries,
            } => {
                if !entries.is_empty() && entries.iter().any(|e| e.timestep_range.is_some()) {
                    return forward_entries_gated(
                        x2,
                        entries,
                        current_lora_sigma(),
                        up_t.dims()[1],
                    );
                }
                x2.matmul(down_t)?.matmul(up_t)
            }
            Self::BlockDiag3 {
                parts,
                out_slice_dim,
            } => {
                let leading = x2.dims()[0];
                let mut slices: Vec<Tensor> = Vec::with_capacity(3);
                for slot in parts.iter() {
                    if let Some(sub) = slot {
                        slices.push(sub.forward_2d(x2)?);
                    } else {
                        slices.push(Tensor::zeros(
                            (leading, *out_slice_dim),
                            x2.dtype(),
                            x2.device(),
                        )?);
                    }
                }
                let refs: Vec<&Tensor> = slices.iter().collect();
                Tensor::cat(&refs, 1)?.contiguous()
            }
        }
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
        let out = self.forward_2d(&x2)?;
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
        if matches!(qa, Some(Self::BlockDiag3 { .. }))
            || matches!(ka, Some(Self::BlockDiag3 { .. }))
            || matches!(va, Some(Self::BlockDiag3 { .. }))
        {
            return Ok(None);
        }
        Ok(Some(Self::BlockDiag3 {
            parts: Box::new([qa.cloned(), ka.cloned(), va.cloned()]),
            out_slice_dim: inner,
        }))
    }

    pub fn estimated_bytes(&self) -> usize {
        match self {
            Self::Dense { down_t, up_t, .. } => {
                down_t.elem_count() * down_t.dtype().size_in_bytes()
                    + up_t.elem_count() * up_t.dtype().size_in_bytes()
            }
            Self::BlockDiag3 { parts, .. } => parts
                .iter()
                .filter_map(|p| p.as_ref())
                .map(Self::estimated_bytes)
                .sum(),
        }
    }

    pub fn move_to_device(&mut self, device: &Device) -> candle_core::Result<()> {
        match self {
            Self::Dense {
                down_t,
                up_t,
                entries,
            } => {
                *down_t = down_t.to_device(device)?;
                *up_t = up_t.to_device(device)?;
                for e in entries.iter_mut() {
                    e.down_t = e.down_t.to_device(device)?;
                    e.raw_up_t = e.raw_up_t.to_device(device)?;
                }
            }
            Self::BlockDiag3 { parts, .. } => {
                for sub in parts.iter_mut().flatten() {
                    sub.move_to_device(device)?;
                }
            }
        }
        Ok(())
    }

    pub fn clone_to_device(&self, device: &Device) -> candle_core::Result<Self> {
        match self {
            Self::Dense {
                down_t,
                up_t,
                entries,
            } => {
                let cloned_entries = entries
                    .iter()
                    .map(|e| {
                        Ok(LoraAdapterEntry {
                            patch_idx: e.patch_idx,
                            down_t: e.down_t.to_device(device)?,
                            raw_up_t: e.raw_up_t.to_device(device)?,
                            strength: e.strength,
                            timestep_range: e.timestep_range,
                        })
                    })
                    .collect::<candle_core::Result<Vec<_>>>()?;
                Ok(Self::Dense {
                    down_t: down_t.to_device(device)?,
                    up_t: up_t.to_device(device)?,
                    entries: cloned_entries,
                })
            }
            Self::BlockDiag3 {
                parts,
                out_slice_dim,
            } => {
                let mut out: [Option<LoraBypass>; 3] = [None, None, None];
                for (i, slot) in parts.iter().enumerate() {
                    if let Some(sub) = slot {
                        out[i] = Some(sub.clone_to_device(device)?);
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
            Self::Dense { down_t, up_t, .. } => {
                if let Some(g) = anima_cuda_ops::pin_cpu_tensor(down_t) {
                    out.push(std::sync::Arc::new(g));
                }
                if let Some(g) = anima_cuda_ops::pin_cpu_tensor(up_t) {
                    out.push(std::sync::Arc::new(g));
                }
            }
            Self::BlockDiag3 { parts, .. } => {
                for sub in parts.iter().filter_map(|p| p.as_ref()) {
                    sub.pin_cpu_tensors(out);
                }
            }
        }
    }

    pub fn clone_to_gpu_async(&self, gpu: &Device) -> candle_core::Result<Self> {
        match self {
            Self::Dense { down_t, up_t, .. } => Ok(Self::Dense {
                down_t: anima_cuda_ops::copy_h2d_async_tensor(down_t, gpu)?,
                up_t: anima_cuda_ops::copy_h2d_async_tensor(up_t, gpu)?,
                entries: Vec::new(),
            }),
            Self::BlockDiag3 {
                parts,
                out_slice_dim,
            } => {
                let mut out: [Option<LoraBypass>; 3] = [None, None, None];
                for (i, slot) in parts.iter().enumerate() {
                    if let Some(sub) = slot {
                        out[i] = Some(sub.clone_to_gpu_async(gpu)?);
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
            Self::Dense { down_t, up_t, .. } => {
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
                    if let Some(Self::Dense { down_t, up_t, .. }) = slot {
                        let (Some(d), Some(u)) =
                            (builder.push_bf16(down_t)?, builder.push_bf16(up_t)?)
                        else {
                            return Ok(None);
                        };
                        out[i] = Some((d, u));
                    } else if slot.is_some() {
                        return Ok(None);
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
                entries: Vec::new(),
            }),
            LoraBypassLayout::BlockDiag3 {
                parts,
                out_slice_dim,
            } => {
                let mut out: [Option<LoraBypass>; 3] = [None, None, None];
                for (i, slot) in parts.iter().enumerate() {
                    if let Some((dt, ut)) = slot {
                        out[i] = Some(Self::Dense {
                            down_t: slab_view(bf16_slab, dt)?,
                            up_t: slab_view(bf16_slab, ut)?,
                            entries: Vec::new(),
                        });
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
