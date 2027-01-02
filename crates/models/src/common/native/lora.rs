use anima_tensor::{DType, Device, Tensor};
use anyhow::{Result, bail};

/// Per-adapter metadata enabling dynamic strength updates and `timestep_range` gating.
#[derive(Clone)]
pub struct NativeLoraAdapterEntry {
    pub patch_idx: usize,
    pub down_t: Tensor,
    /// Transposed up weight pre-scaled by `alpha / rank` only (without `strength_model`).
    pub raw_up_t: Tensor,
    pub strength: f32,
    pub timestep_range: Option<(f32, f32)>,
}

impl NativeLoraAdapterEntry {
    pub fn scaled_up_t(&self) -> Result<Tensor> {
        let dt = self.raw_up_t.dtype();
        let scaled = self
            .raw_up_t
            .to_dtype(DType::F32)?
            .affine(self.strength, 0.0)?;
        if dt == DType::F32 {
            Ok(scaled)
        } else {
            Ok(scaled.to_dtype(dt)?)
        }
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

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.down_t = self.down_t.to_device(dev)?;
        self.raw_up_t = self.raw_up_t.to_device(dev)?;
        Ok(())
    }

    pub fn to_pinned(&mut self) -> Result<()> {
        self.down_t = self.down_t.to_pinned()?;
        self.raw_up_t = self.raw_up_t.to_pinned()?;
        Ok(())
    }

    pub fn clone_to_gpu_async(&self, dev: &Device) -> Result<Self> {
        Ok(Self {
            patch_idx: self.patch_idx,
            down_t: self.down_t.to_device_async(dev)?,
            raw_up_t: self.raw_up_t.to_device_async(dev)?,
            strength: self.strength,
            timestep_range: self.timestep_range,
        })
    }

    pub fn estimated_bytes(&self) -> usize {
        self.down_t.nbytes() + self.raw_up_t.nbytes()
    }
}

fn concat_entries(entries: &[NativeLoraAdapterEntry]) -> Result<(Tensor, Tensor)> {
    if entries.is_empty() {
        bail!("NativeLoraBypass requires at least one adapter entry");
    }
    let down_t = if entries.len() == 1 {
        entries[0].down_t.contiguous()?
    } else {
        let refs: Vec<&Tensor> = entries.iter().map(|e| &e.down_t).collect();
        Tensor::cat(&refs, 1)?.contiguous()?
    };
    let scaled_ups: Vec<Tensor> = entries
        .iter()
        .map(NativeLoraAdapterEntry::scaled_up_t)
        .collect::<Result<_>>()?;
    let up_t = if scaled_ups.len() == 1 {
        scaled_ups[0].contiguous()?
    } else {
        let refs: Vec<&Tensor> = scaled_ups.iter().collect();
        Tensor::cat(&refs, 0)?.contiguous()?
    };
    Ok((down_t, up_t))
}

/// Zero-Candle GPU runtime LoRA bypass adapter (`y = base_out + (x @ down_t) @ up_t`).
#[derive(Clone)]
pub struct NativeLoraBypass {
    pub down_t: Tensor,
    pub up_t: Tensor,
    pub entries: Vec<NativeLoraAdapterEntry>,
}

impl NativeLoraBypass {
    pub fn from_entries(entries: Vec<NativeLoraAdapterEntry>) -> Result<Self> {
        let (down_t, up_t) = concat_entries(&entries)?;
        Ok(Self {
            down_t,
            up_t,
            entries,
        })
    }

    pub fn apply(&self, x: &Tensor, base_out: &Tensor, sigma: Option<f32>) -> Result<Tensor> {
        let in_dim = self.down_t.dims()[0];
        let x_elems = x.elem_count();
        if in_dim == 0 || !x_elems.is_multiple_of(in_dim) {
            bail!(
                "NativeLoraBypass input shape {:?} incompatible with down_t {:?}",
                x.dims(),
                self.down_t.dims()
            );
        }
        let m = x_elems / in_dim;
        let x2d = x.contiguous()?.reshape((m, in_dim))?;

        let delta2d = if let Some(s) = sigma
            && self.entries.iter().any(|e| e.timestep_range.is_some())
        {
            let active: Vec<&NativeLoraAdapterEntry> = self
                .entries
                .iter()
                .filter(|e| e.is_active(Some(s)))
                .collect();
            if active.is_empty() {
                return Ok(base_out.clone());
            }
            let owned: Vec<NativeLoraAdapterEntry> = active.into_iter().cloned().collect();
            let (dt, ut) = concat_entries(&owned)?;
            x2d.matmul(&dt)?.matmul(&ut)?
        } else {
            x2d.matmul(&self.down_t)?.matmul(&self.up_t)?
        };

        let delta = delta2d.reshape(base_out.shape().clone())?;
        Ok(base_out.add(&delta)?)
    }

    pub fn update_strengths(&mut self, strengths: &[f32]) -> Result<bool> {
        if self.entries.is_empty() {
            return Ok(false);
        }
        let mut changed = false;
        for entry in &mut self.entries {
            if let Some(&s) = strengths.get(entry.patch_idx)
                && (entry.strength - s).abs() > 1e-7
            {
                entry.strength = s;
                changed = true;
            }
        }
        if changed {
            let (down_t, up_t) = concat_entries(&self.entries)?;
            self.down_t = down_t;
            self.up_t = up_t;
        }
        Ok(true)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.down_t = self.down_t.to_device(dev)?;
        self.up_t = self.up_t.to_device(dev)?;
        for e in &mut self.entries {
            e.move_to_device(dev)?;
        }
        Ok(())
    }

    pub fn to_pinned(&mut self) -> Result<()> {
        self.down_t = self.down_t.to_pinned()?;
        self.up_t = self.up_t.to_pinned()?;
        for e in &mut self.entries {
            e.to_pinned()?;
        }
        Ok(())
    }

    pub fn clone_to_gpu_async(&self, dev: &Device) -> Result<Self> {
        let mut entries = Vec::with_capacity(self.entries.len());
        for e in &self.entries {
            entries.push(e.clone_to_gpu_async(dev)?);
        }
        Ok(Self {
            down_t: self.down_t.to_device_async(dev)?,
            up_t: self.up_t.to_device_async(dev)?,
            entries,
        })
    }

    pub fn estimated_bytes(&self) -> usize {
        self.down_t.nbytes()
            + self.up_t.nbytes()
            + self
                .entries
                .iter()
                .map(NativeLoraAdapterEntry::estimated_bytes)
                .sum::<usize>()
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use anima_tensor::nn::Linear;
    use half::bf16;

    use super::*;
    use crate::common::native::{NativeLinearLayer, default_cuda_device};

    fn det(n: usize, seed: usize, scale: f32) -> Vec<bf16> {
        (0..n)
            .map(|i| bf16::from_f32((((i * 23 + seed * 19 + 3) % 97) as f32 / 97.0 - 0.5) * scale))
            .collect()
    }

    #[test]
    fn parity_native_lora_bypass_gpu() -> Result<()> {
        let dev = default_cuda_device()?;
        let (in_d, out_d, rank) = (64usize, 32usize, 8usize);
        let w = Tensor::from_slice(&det(out_d * in_d, 1, 0.3), (out_d, in_d), &dev)?;
        let x = Tensor::from_slice(&det(2 * 4 * in_d, 2, 0.5), (2, 4, in_d), &dev)?;

        let e0 = NativeLoraAdapterEntry {
            patch_idx: 0,
            down_t: Tensor::from_slice(&det(in_d * rank, 3, 0.3), (in_d, rank), &dev)?,
            raw_up_t: Tensor::from_slice(&det(rank * out_d, 4, 0.3), (rank, out_d), &dev)?,
            strength: 0.75,
            timestep_range: None,
        };
        let e1 = NativeLoraAdapterEntry {
            patch_idx: 1,
            down_t: Tensor::from_slice(&det(in_d * rank, 5, 0.3), (in_d, rank), &dev)?,
            raw_up_t: Tensor::from_slice(&det(rank * out_d, 6, 0.3), (rank, out_d), &dev)?,
            strength: 0.5,
            timestep_range: None,
        };
        let lora = NativeLoraBypass::from_entries(vec![e0.clone(), e1.clone()])?;
        let mut layer = NativeLinearLayer::Bypass {
            base: Box::new(NativeLinearLayer::Dense(Linear::new(w.clone(), None))),
            lora,
        };

        let base_out = Linear::new(w.clone(), None).forward(&x)?;
        let x2d = x.reshape((8, in_d))?;
        let d0 = x2d.matmul(&e0.down_t)?.matmul(&e0.scaled_up_t()?)?;
        let d1 = x2d.matmul(&e1.down_t)?.matmul(&e1.scaled_up_t()?)?;
        let expected = base_out.add(&d0.add(&d1)?.reshape((2, 4, out_d))?)?;

        let got = layer.forward(&x)?;
        let diff = got
            .to_vec1::<bf16>()?
            .iter()
            .zip(expected.to_vec1::<bf16>()?.iter())
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(diff <= 1e-2, "NativeLoraBypass diff={diff} exceeds 1e-2");

        // Dynamic strength update to [1.0, 0.0] must match single adapter e0.
        assert!(layer.update_lora_strengths(&[1.0, 0.0])?);
        let mut e0_full = e0;
        e0_full.strength = 1.0;
        let expected2 = base_out.add(
            &x2d.matmul(&e0_full.down_t)?
                .matmul(&e0_full.scaled_up_t()?)?
                .reshape((2, 4, out_d))?,
        )?;
        let got2 = layer.forward(&x)?;
        let diff2 = got2
            .to_vec1::<bf16>()?
            .iter()
            .zip(expected2.to_vec1::<bf16>()?.iter())
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(diff2 <= 1e-2, "NativeLoraBypass updated diff={diff2}");
        Ok(())
    }
}
