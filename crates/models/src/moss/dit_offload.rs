use std::sync::Arc;

use anyhow::Result;
use candle_core::{Device, Tensor};
use candle_nn::RmsNorm;

use super::{EPS, MossBlock, MossImageDiT, MossPreparedForward, MossQkv};

fn pin_rms_norm(norm: &RmsNorm, out: &mut Vec<Arc<anima_cuda_ops::PinnedHostGuard>>) {
    if let Some(g) = anima_cuda_ops::pin_cpu_tensor(norm.weight()) {
        out.push(Arc::new(g));
    }
}

fn clone_rms_norm_async(norm: &RmsNorm, gpu: &Device) -> Result<RmsNorm> {
    let w = anima_cuda_ops::copy_h2d_async_tensor(norm.weight(), gpu)?;
    Ok(RmsNorm::new(w, EPS))
}

impl MossQkv {
    pub(super) fn pin_cpu_tensors(&self, out: &mut Vec<Arc<anima_cuda_ops::PinnedHostGuard>>) {
        match self {
            MossQkv::Fused(l) => l.pin_cpu_tensors(out),
            MossQkv::Separate { q, k, v } => {
                q.pin_cpu_tensors(out);
                k.pin_cpu_tensors(out);
                v.pin_cpu_tensors(out);
            }
        }
    }

    pub(super) fn clone_to_gpu_async(&self, gpu: &Device) -> Result<Self> {
        Ok(match self {
            MossQkv::Fused(l) => MossQkv::Fused(l.clone_to_gpu_async(gpu)?),
            MossQkv::Separate { q, k, v } => MossQkv::Separate {
                q: q.clone_to_gpu_async(gpu)?,
                k: k.clone_to_gpu_async(gpu)?,
                v: v.clone_to_gpu_async(gpu)?,
            },
        })
    }
}

impl MossBlock {
    pub(super) fn pin_cpu_tensors(&self, out: &mut Vec<Arc<anima_cuda_ops::PinnedHostGuard>>) {
        pin_rms_norm(&self.norm1, out);
        pin_rms_norm(&self.norm2, out);
        pin_rms_norm(&self.q_norm, out);
        pin_rms_norm(&self.k_norm, out);
        self.qkv.pin_cpu_tensors(out);
        self.o.pin_cpu_tensors(out);
        self.ffn_up_gate.pin_cpu_tensors(out);
        self.ffn_down.pin_cpu_tensors(out);
    }

    pub(super) fn clone_to_gpu_async(&self, gpu: &Device) -> Result<Self> {
        Ok(Self {
            num_heads: self.num_heads,
            norm1: clone_rms_norm_async(&self.norm1, gpu)?,
            norm2: clone_rms_norm_async(&self.norm2, gpu)?,
            q_norm: clone_rms_norm_async(&self.q_norm, gpu)?,
            k_norm: clone_rms_norm_async(&self.k_norm, gpu)?,
            qkv: self.qkv.clone_to_gpu_async(gpu)?,
            o: self.o.clone_to_gpu_async(gpu)?,
            ffn_up_gate: self.ffn_up_gate.clone_to_gpu_async(gpu)?,
            ffn_down: self.ffn_down.clone_to_gpu_async(gpu)?,
        })
    }
}

impl MossImageDiT {
    /// Pin all CPU-resident layers for async DMA prefetch on `copy_stream`.
    pub(super) fn refresh_pinned_cpu_layers(&mut self) {
        self.pinned_regs.clear();
        if !self.compute_device.is_cuda() || !anima_cuda_ops::cuda_available() {
            return;
        }
        for layer in &self.layers {
            if !layer.is_on_gpu() {
                layer.pin_cpu_tensors(&mut self.pinned_regs);
            }
        }
    }

    /// Execute `range` with pinned double-buffered async H2D prefetching so DMA transfers
    /// overlap with GPU compute (including overlapping the first CPU layer with the last GPU layer).
    pub(super) fn run_block_range_async(
        &self,
        h_start: &Tensor,
        prep: &MossPreparedForward,
        range: std::ops::Range<usize>,
        skip_layers: &[usize],
    ) -> Result<Tensor> {
        let gpu = &self.compute_device;
        let end = range.end.min(self.layers.len());
        let active: Vec<usize> = (range.start..end)
            .filter(|i| !skip_layers.contains(i))
            .collect();
        let mut hidden = h_start.clone();
        let mut prefetched: Option<(usize, MossBlock)> = None;

        for (pos, &idx) in active.iter().enumerate() {
            let next_cpu = active
                .get(pos + 1)
                .copied()
                .filter(|&ni| !self.layers[ni].is_on_gpu());
            let layer = &self.layers[idx];

            if layer.is_on_gpu() {
                if let Some(ni) = next_cpu
                    && prefetched.is_none()
                {
                    let blk = self.layers[ni].clone_to_gpu_async(gpu)?;
                    anima_cuda_ops::copy_stream_commit()?;
                    prefetched = Some((ni, blk));
                }
                hidden = layer.forward(&hidden, &prep.mods, &prep.cos, &prep.sin)?;
                continue;
            }

            let cur_gpu = match prefetched.take() {
                Some((pi, blk)) if pi == idx => {
                    anima_cuda_ops::copy_stream_wait(gpu)?;
                    blk
                }
                _ => {
                    let blk = layer.clone_to_gpu_async(gpu)?;
                    anima_cuda_ops::copy_stream_commit()?;
                    anima_cuda_ops::copy_stream_wait(gpu)?;
                    blk
                }
            };
            if let Some(ni) = next_cpu {
                let blk = self.layers[ni].clone_to_gpu_async(gpu)?;
                anima_cuda_ops::copy_stream_commit()?;
                prefetched = Some((ni, blk));
            }
            hidden = cur_gpu.forward(&hidden, &prep.mods, &prep.cos, &prep.sin)?;
            drop(cur_gpu);
        }
        Ok(hidden)
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn from_varbuilder(
        cfg: super::MossImageConfig,
        vb: candle_nn::VarBuilder,
        device: &candle_core::Device,
        dtype: candle_core::DType,
    ) -> anyhow::Result<Self> {
        Self::build_from_roots(cfg, "", &vb, &vb, None, device, dtype, None)
    }
}
