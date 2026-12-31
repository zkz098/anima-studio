use candle_core::{DType, Device, Result, Tensor};

use super::adaln::{AdalnLoraModulation, AdalnModSet, GPT2FeedForward};
use super::attention::{DiTAttention, QkvProj};
use super::block::DiTBlock;
use crate::common::{
    BlockSlabBuilder, LayerNormNoAffine, LinearLayer, LinearLayerLayout, SlabSliceDesc, slab_view,
};

impl AdalnLoraModulation {
    pub(super) fn estimated_bytes(&self) -> usize {
        self.linear_1.estimated_bytes() + self.linear_2.estimated_bytes()
    }

    pub(super) fn move_to_device(&mut self, device: &Device) -> Result<()> {
        self.linear_1.move_to_device(device)?;
        self.linear_2.move_to_device(device)
    }

    pub(super) fn pin_cpu_tensors(
        &self,
        out: &mut Vec<std::sync::Arc<anima_cuda_ops::PinnedHostGuard>>,
    ) {
        self.linear_1.pin_cpu_tensors(out);
        self.linear_2.pin_cpu_tensors(out);
    }

    pub(super) fn clone_to_gpu_async(&self, gpu: &Device) -> Result<Self> {
        Ok(Self {
            linear_1: self.linear_1.clone_to_gpu_async(gpu)?,
            linear_2: self.linear_2.clone_to_gpu_async(gpu)?,
        })
    }
}

impl DiTAttention {
    pub(super) fn estimated_bytes(&self) -> usize {
        let qkv_b = match &self.qkv {
            QkvProj::Fused(l) => l.estimated_bytes(),
            QkvProj::Separate { q, k, v } => {
                q.estimated_bytes() + k.estimated_bytes() + v.estimated_bytes()
            }
        };
        qkv_b
            + self.output_proj.estimated_bytes()
            + self.q_norm_w.elem_count() * self.q_norm_w.dtype().size_in_bytes()
            + self.k_norm_w.elem_count() * self.k_norm_w.dtype().size_in_bytes()
    }

    pub(super) fn move_to_device(&mut self, device: &Device) -> Result<()> {
        match &mut self.qkv {
            QkvProj::Fused(l) => l.move_to_device(device)?,
            QkvProj::Separate { q, k, v } => {
                q.move_to_device(device)?;
                k.move_to_device(device)?;
                v.move_to_device(device)?;
            }
        }
        self.q_norm_w = self.q_norm_w.to_device(device)?;
        self.k_norm_w = self.k_norm_w.to_device(device)?;
        self.output_proj.move_to_device(device)
    }

    #[allow(dead_code)]
    pub(super) fn clone_to_device(&self, device: &Device) -> Result<Self> {
        let qkv = match &self.qkv {
            QkvProj::Fused(l) => QkvProj::Fused(l.clone_to_device(device)?),
            QkvProj::Separate { q, k, v } => QkvProj::Separate {
                q: q.clone_to_device(device)?,
                k: k.clone_to_device(device)?,
                v: v.clone_to_device(device)?,
            },
        };
        Ok(Self {
            is_self_attn: self.is_self_attn,
            n_heads: self.n_heads,
            head_dim: self.head_dim,
            qkv,
            q_norm_w: self.q_norm_w.to_device(device)?,
            k_norm_w: self.k_norm_w.to_device(device)?,
            output_proj: self.output_proj.clone_to_device(device)?,
        })
    }

    pub(super) fn pin_cpu_tensors(
        &self,
        out: &mut Vec<std::sync::Arc<anima_cuda_ops::PinnedHostGuard>>,
    ) {
        match &self.qkv {
            QkvProj::Fused(l) => l.pin_cpu_tensors(out),
            QkvProj::Separate { q, k, v } => {
                q.pin_cpu_tensors(out);
                k.pin_cpu_tensors(out);
                v.pin_cpu_tensors(out);
            }
        }
        if let Some(g) = anima_cuda_ops::pin_cpu_tensor(&self.q_norm_w) {
            out.push(std::sync::Arc::new(g));
        }
        if let Some(g) = anima_cuda_ops::pin_cpu_tensor(&self.k_norm_w) {
            out.push(std::sync::Arc::new(g));
        }
        self.output_proj.pin_cpu_tensors(out);
    }

    pub(super) fn clone_to_gpu_async(&self, gpu: &Device) -> Result<Self> {
        let qkv = match &self.qkv {
            QkvProj::Fused(l) => QkvProj::Fused(l.clone_to_gpu_async(gpu)?),
            QkvProj::Separate { q, k, v } => QkvProj::Separate {
                q: q.clone_to_gpu_async(gpu)?,
                k: k.clone_to_gpu_async(gpu)?,
                v: v.clone_to_gpu_async(gpu)?,
            },
        };
        Ok(Self {
            is_self_attn: self.is_self_attn,
            n_heads: self.n_heads,
            head_dim: self.head_dim,
            qkv,
            q_norm_w: anima_cuda_ops::copy_h2d_async_tensor(&self.q_norm_w, gpu)?,
            k_norm_w: anima_cuda_ops::copy_h2d_async_tensor(&self.k_norm_w, gpu)?,
            output_proj: self.output_proj.clone_to_gpu_async(gpu)?,
        })
    }
}

impl GPT2FeedForward {
    pub(super) fn estimated_bytes(&self) -> usize {
        self.layer1.estimated_bytes() + self.layer2.estimated_bytes()
    }

    pub(super) fn move_to_device(&mut self, device: &Device) -> Result<()> {
        self.layer1.move_to_device(device)?;
        self.layer2.move_to_device(device)
    }

    pub(super) fn pin_cpu_tensors(
        &self,
        out: &mut Vec<std::sync::Arc<anima_cuda_ops::PinnedHostGuard>>,
    ) {
        self.layer1.pin_cpu_tensors(out);
        self.layer2.pin_cpu_tensors(out);
    }

    pub(super) fn clone_to_gpu_async(&self, gpu: &Device) -> Result<Self> {
        Ok(Self {
            layer1: self.layer1.clone_to_gpu_async(gpu)?,
            layer2: self.layer2.clone_to_gpu_async(gpu)?,
        })
    }
}

#[derive(Debug, Clone)]
pub(super) enum QkvProjSlabLayout {
    Fused(LinearLayerLayout),
    Separate {
        q: LinearLayerLayout,
        k: LinearLayerLayout,
        v: LinearLayerLayout,
    },
}

#[derive(Debug, Clone)]
pub(super) struct DiTAttentionSlabLayout {
    is_self_attn: bool,
    n_heads: usize,
    head_dim: usize,
    qkv: QkvProjSlabLayout,
    q_norm_w: SlabSliceDesc,
    k_norm_w: SlabSliceDesc,
    output_proj: LinearLayerLayout,
}

#[derive(Debug, Clone)]
pub(super) struct GPT2FeedForwardSlabLayout {
    layer1: LinearLayerLayout,
    layer2: LinearLayerLayout,
}

#[derive(Debug, Clone)]
pub(super) enum AdalnModSetSlabLayout {
    FusedL1 {
        l1: LinearLayerLayout,
        l2_sa: LinearLayerLayout,
        l2_ca: LinearLayerLayout,
        l2_mlp: LinearLayerLayout,
        lora_dim: usize,
    },
    Separate {
        sa_l1: LinearLayerLayout,
        sa_l2: LinearLayerLayout,
        ca_l1: LinearLayerLayout,
        ca_l2: LinearLayerLayout,
        mlp_l1: LinearLayerLayout,
        mlp_l2: LinearLayerLayout,
    },
}

#[derive(Debug, Clone)]
pub(super) struct DiTBlockSlabLayout {
    self_attn: DiTAttentionSlabLayout,
    cross_attn: DiTAttentionSlabLayout,
    mlp: GPT2FeedForwardSlabLayout,
    adaln: AdalnModSetSlabLayout,
    hidden_size: usize,
}

#[derive(Debug, Clone)]
pub(super) struct PackedBlockCpu {
    pub(super) u8_slab: Tensor,
    pub(super) bf16_slab: Tensor,
    pub(super) layout: DiTBlockSlabLayout,
}

impl DiTAttention {
    pub(super) fn pack_to_slabs(
        &self,
        builder: &mut BlockSlabBuilder,
    ) -> Result<Option<DiTAttentionSlabLayout>> {
        let qkv = match &self.qkv {
            QkvProj::Fused(l) => {
                let Some(ll) = l.pack_to_slabs(builder)? else {
                    return Ok(None);
                };
                QkvProjSlabLayout::Fused(ll)
            }
            QkvProj::Separate { q, k, v } => {
                let (Some(ql), Some(kl), Some(vl)) = (
                    q.pack_to_slabs(builder)?,
                    k.pack_to_slabs(builder)?,
                    v.pack_to_slabs(builder)?,
                ) else {
                    return Ok(None);
                };
                QkvProjSlabLayout::Separate {
                    q: ql,
                    k: kl,
                    v: vl,
                }
            }
        };
        let (Some(qnw), Some(knw), Some(op)) = (
            builder.push_bf16(&self.q_norm_w)?,
            builder.push_bf16(&self.k_norm_w)?,
            self.output_proj.pack_to_slabs(builder)?,
        ) else {
            return Ok(None);
        };
        Ok(Some(DiTAttentionSlabLayout {
            is_self_attn: self.is_self_attn,
            n_heads: self.n_heads,
            head_dim: self.head_dim,
            qkv,
            q_norm_w: qnw,
            k_norm_w: knw,
            output_proj: op,
        }))
    }

    pub(super) fn from_slab_views(
        layout: &DiTAttentionSlabLayout,
        u8_slab: &Tensor,
        bf16_slab: &Tensor,
    ) -> Result<Self> {
        let qkv = match &layout.qkv {
            QkvProjSlabLayout::Fused(ll) => {
                QkvProj::Fused(LinearLayer::from_slab_views(ll, u8_slab, bf16_slab)?)
            }
            QkvProjSlabLayout::Separate { q, k, v } => QkvProj::Separate {
                q: LinearLayer::from_slab_views(q, u8_slab, bf16_slab)?,
                k: LinearLayer::from_slab_views(k, u8_slab, bf16_slab)?,
                v: LinearLayer::from_slab_views(v, u8_slab, bf16_slab)?,
            },
        };
        Ok(Self {
            is_self_attn: layout.is_self_attn,
            n_heads: layout.n_heads,
            head_dim: layout.head_dim,
            qkv,
            q_norm_w: slab_view(bf16_slab, &layout.q_norm_w)?,
            k_norm_w: slab_view(bf16_slab, &layout.k_norm_w)?,
            output_proj: LinearLayer::from_slab_views(&layout.output_proj, u8_slab, bf16_slab)?,
        })
    }
}

impl GPT2FeedForward {
    pub(super) fn pack_to_slabs(
        &self,
        builder: &mut BlockSlabBuilder,
    ) -> Result<Option<GPT2FeedForwardSlabLayout>> {
        let (Some(l1), Some(l2)) = (
            self.layer1.pack_to_slabs(builder)?,
            self.layer2.pack_to_slabs(builder)?,
        ) else {
            return Ok(None);
        };
        Ok(Some(GPT2FeedForwardSlabLayout {
            layer1: l1,
            layer2: l2,
        }))
    }

    pub(super) fn from_slab_views(
        layout: &GPT2FeedForwardSlabLayout,
        u8_slab: &Tensor,
        bf16_slab: &Tensor,
    ) -> Result<Self> {
        Ok(Self {
            layer1: LinearLayer::from_slab_views(&layout.layer1, u8_slab, bf16_slab)?,
            layer2: LinearLayer::from_slab_views(&layout.layer2, u8_slab, bf16_slab)?,
        })
    }
}

impl AdalnModSet {
    pub(super) fn pack_to_slabs(
        &self,
        builder: &mut BlockSlabBuilder,
    ) -> Result<Option<AdalnModSetSlabLayout>> {
        match self {
            Self::FusedL1 {
                l1,
                l2_sa,
                l2_ca,
                l2_mlp,
                lora_dim,
            } => {
                let (Some(p1), Some(p2s), Some(p2c), Some(p2m)) = (
                    l1.pack_to_slabs(builder)?,
                    l2_sa.pack_to_slabs(builder)?,
                    l2_ca.pack_to_slabs(builder)?,
                    l2_mlp.pack_to_slabs(builder)?,
                ) else {
                    return Ok(None);
                };
                Ok(Some(AdalnModSetSlabLayout::FusedL1 {
                    l1: p1,
                    l2_sa: p2s,
                    l2_ca: p2c,
                    l2_mlp: p2m,
                    lora_dim: *lora_dim,
                }))
            }
            Self::Separate { sa, ca, mlp } => {
                let (Some(s1), Some(s2), Some(c1), Some(c2), Some(m1), Some(m2)) = (
                    sa.linear_1.pack_to_slabs(builder)?,
                    sa.linear_2.pack_to_slabs(builder)?,
                    ca.linear_1.pack_to_slabs(builder)?,
                    ca.linear_2.pack_to_slabs(builder)?,
                    mlp.linear_1.pack_to_slabs(builder)?,
                    mlp.linear_2.pack_to_slabs(builder)?,
                ) else {
                    return Ok(None);
                };
                Ok(Some(AdalnModSetSlabLayout::Separate {
                    sa_l1: s1,
                    sa_l2: s2,
                    ca_l1: c1,
                    ca_l2: c2,
                    mlp_l1: m1,
                    mlp_l2: m2,
                }))
            }
        }
    }

    pub(super) fn from_slab_views(
        layout: &AdalnModSetSlabLayout,
        u8_slab: &Tensor,
        bf16_slab: &Tensor,
    ) -> Result<Self> {
        match layout {
            AdalnModSetSlabLayout::FusedL1 {
                l1,
                l2_sa,
                l2_ca,
                l2_mlp,
                lora_dim,
            } => Ok(Self::FusedL1 {
                l1: LinearLayer::from_slab_views(l1, u8_slab, bf16_slab)?,
                l2_sa: LinearLayer::from_slab_views(l2_sa, u8_slab, bf16_slab)?,
                l2_ca: LinearLayer::from_slab_views(l2_ca, u8_slab, bf16_slab)?,
                l2_mlp: LinearLayer::from_slab_views(l2_mlp, u8_slab, bf16_slab)?,
                lora_dim: *lora_dim,
            }),
            AdalnModSetSlabLayout::Separate {
                sa_l1,
                sa_l2,
                ca_l1,
                ca_l2,
                mlp_l1,
                mlp_l2,
            } => Ok(Self::Separate {
                sa: AdalnLoraModulation {
                    linear_1: LinearLayer::from_slab_views(sa_l1, u8_slab, bf16_slab)?,
                    linear_2: LinearLayer::from_slab_views(sa_l2, u8_slab, bf16_slab)?,
                },
                ca: AdalnLoraModulation {
                    linear_1: LinearLayer::from_slab_views(ca_l1, u8_slab, bf16_slab)?,
                    linear_2: LinearLayer::from_slab_views(ca_l2, u8_slab, bf16_slab)?,
                },
                mlp: AdalnLoraModulation {
                    linear_1: LinearLayer::from_slab_views(mlp_l1, u8_slab, bf16_slab)?,
                    linear_2: LinearLayer::from_slab_views(mlp_l2, u8_slab, bf16_slab)?,
                },
            }),
        }
    }
}

impl DiTBlock {
    pub(super) fn pack_to_slabs(&self) -> Result<Option<PackedBlockCpu>> {
        let mut builder = BlockSlabBuilder::new();
        let (Some(sa), Some(ca), Some(mlp), Some(adaln)) = (
            self.self_attn.pack_to_slabs(&mut builder)?,
            self.cross_attn.pack_to_slabs(&mut builder)?,
            self.mlp.pack_to_slabs(&mut builder)?,
            self.adaln.pack_to_slabs(&mut builder)?,
        ) else {
            return Ok(None);
        };
        let (u8_slab, bf16_slab) = builder.finish()?;
        Ok(Some(PackedBlockCpu {
            u8_slab,
            bf16_slab,
            layout: DiTBlockSlabLayout {
                self_attn: sa,
                cross_attn: ca,
                mlp,
                adaln,
                hidden_size: self.hidden_size,
            },
        }))
    }

    pub(super) fn from_slab_views(
        layout: &DiTBlockSlabLayout,
        u8_slab: &Tensor,
        bf16_slab: &Tensor,
    ) -> Result<Self> {
        Ok(Self {
            norm_self_attn: LayerNormNoAffine::new(1e-6),
            self_attn: DiTAttention::from_slab_views(&layout.self_attn, u8_slab, bf16_slab)?,
            norm_cross_attn: LayerNormNoAffine::new(1e-6),
            cross_attn: DiTAttention::from_slab_views(&layout.cross_attn, u8_slab, bf16_slab)?,
            norm_mlp: LayerNormNoAffine::new(1e-6),
            mlp: GPT2FeedForward::from_slab_views(&layout.mlp, u8_slab, bf16_slab)?,
            adaln: AdalnModSet::from_slab_views(&layout.adaln, u8_slab, bf16_slab)?,
            hidden_size: layout.hidden_size,
        })
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.self_attn.estimated_bytes()
            + self.cross_attn.estimated_bytes()
            + self.mlp.estimated_bytes()
            + self.adaln.estimated_bytes()
    }

    pub(super) fn move_to_device(&mut self, device: &Device) -> Result<()> {
        self.self_attn.move_to_device(device)?;
        self.cross_attn.move_to_device(device)?;
        self.mlp.move_to_device(device)?;
        self.adaln.move_to_device(device)
    }

    pub(super) fn pin_cpu_tensors(
        &self,
        out: &mut Vec<std::sync::Arc<anima_cuda_ops::PinnedHostGuard>>,
    ) {
        self.self_attn.pin_cpu_tensors(out);
        self.cross_attn.pin_cpu_tensors(out);
        self.mlp.pin_cpu_tensors(out);
        self.adaln.pin_cpu_tensors(out);
    }

    pub(super) fn clone_to_gpu_async(&self, gpu: &Device) -> Result<Self> {
        Ok(Self {
            norm_self_attn: self.norm_self_attn.clone(),
            self_attn: self.self_attn.clone_to_gpu_async(gpu)?,
            norm_cross_attn: self.norm_cross_attn.clone(),
            cross_attn: self.cross_attn.clone_to_gpu_async(gpu)?,
            norm_mlp: self.norm_mlp.clone(),
            mlp: self.mlp.clone_to_gpu_async(gpu)?,
            adaln: self.adaln.clone_to_gpu_async(gpu)?,
            hidden_size: self.hidden_size,
        })
    }
}

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub(super) enum OffloadBlock {
    Packed(PackedBlockCpu),
    /// Outlier unquantized BF16 block inside a quantized checkpoint — streamed directly
    /// so it does not inflate `slab_max_bf16` for all quantized blocks.
    Direct,
}

pub(super) fn alloc_uninit_slab(dtype: DType, len: usize, gpu: &Device) -> Result<Tensor> {
    if len == 0 {
        return Tensor::zeros((0,), dtype, gpu);
    }
    #[cfg(feature = "cuda")]
    if gpu.is_cuda() {
        return Ok(anima_cuda_ops::ParallelUploadPool::alloc_uninit_tensor(dtype, &[len], gpu)?.0);
    }
    Tensor::zeros((len,), dtype, gpu)
}

pub(super) fn build_packed_offload(
    blocks: &[DiTBlock],
    keep: usize,
    pinned_regs: &mut Vec<std::sync::Arc<anima_cuda_ops::PinnedHostGuard>>,
) -> Result<(Vec<OffloadBlock>, usize, usize)> {
    let mut raw: Vec<Option<PackedBlockCpu>> =
        Vec::with_capacity(blocks.len().saturating_sub(keep));
    let mut any_quant = false;
    let mut all_packed = true;
    for blk in blocks.iter().skip(keep) {
        if let Some(pb) = blk.pack_to_slabs()? {
            if pb.u8_slab.elem_count() > 0 {
                any_quant = true;
            }
            raw.push(Some(pb));
        } else {
            all_packed = false;
            break;
        }
    }
    if !all_packed {
        for blk in blocks.iter().skip(keep) {
            blk.pin_cpu_tensors(pinned_regs);
        }
        return Ok((Vec::new(), 0, 0));
    }

    const OUTLIER_BF16_THRESHOLD: usize = 2 * 1024 * 1024;
    let mut offload_blocks = Vec::with_capacity(raw.len());
    let mut max_u8 = 0usize;
    let mut max_bf16 = 0usize;
    for (idx, item) in raw.into_iter().enumerate() {
        let pb = item.ok_or_else(|| {
            candle_core::Error::Msg(format!("missing packed offload block at index {idx}"))
        })?;
        let u8_len = pb.u8_slab.elem_count();
        let bf16_len = pb.bf16_slab.elem_count();
        if any_quant && u8_len == 0 && bf16_len > OUTLIER_BF16_THRESHOLD {
            // Pin original CPU tensors for direct streaming; exclude from shared BF16 ping-pong slab.
            blocks[keep + idx].pin_cpu_tensors(pinned_regs);
            offload_blocks.push(OffloadBlock::Direct);
        } else {
            max_u8 = max_u8.max(u8_len);
            max_bf16 = max_bf16.max(bf16_len);
            if let Some(g) = anima_cuda_ops::pin_cpu_tensor(&pb.u8_slab) {
                pinned_regs.push(std::sync::Arc::new(g));
            }
            if let Some(g) = anima_cuda_ops::pin_cpu_tensor(&pb.bf16_slab) {
                pinned_regs.push(std::sync::Arc::new(g));
            }
            offload_blocks.push(OffloadBlock::Packed(pb));
        }
    }
    Ok((offload_blocks, max_u8, max_bf16))
}
