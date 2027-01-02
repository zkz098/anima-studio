use std::path::Path;

use anima_weights::{AnimaModelMeta, LoraPatch, ModelArchitecture, inspect_safetensors};
use anyhow::bail;
use candle_core::{DType, Device, Result};
use candle_nn::{VarBuilder, linear_no_bias, rms_norm};

use super::block::{DiTBlock, TimestepEmbedding};
use super::final_layer::FinalLayer;
use super::offload::build_packed_offload;
use super::{AnimaConfig, AnimaDiT};
use crate::anima::llm_adapter::LLMAdapter;
use crate::common::{
    NativeQuantWeights, VideoRopePosition3DEmb, load_native_blackwell_weights_with_lora_ex,
    load_safetensors_with_quant_and_lora,
};

fn build_sub_vb<'a>(vb: VarBuilder<'a>, prefix: &str) -> VarBuilder<'a> {
    if prefix.is_empty() { vb } else { vb.pp(prefix) }
}

impl AnimaDiT {
    pub fn new(cfg: AnimaConfig, vb: VarBuilder) -> Result<Self> {
        Self::new_with_quant(cfg, vb, None, None, "", None)
    }

    pub fn new_with_quant(
        cfg: AnimaConfig,
        vb: VarBuilder,
        vb_cpu: Option<VarBuilder>,
        quant: Option<&NativeQuantWeights>,
        raw_prefix: &str,
        resident_blocks: Option<usize>,
    ) -> Result<Self> {
        let in_ch = cfg.in_channels + usize::from(cfg.concat_padding_mask);
        let patch_dim = in_ch * cfg.patch_spatial * cfg.patch_spatial * cfg.patch_temporal;
        let head_dim = cfg.model_channels / cfg.num_heads;

        let x_embedder = linear_no_bias(patch_dim, cfg.model_channels, vb.pp("x_embedder.proj.1"))?;
        let t_embedder = TimestepEmbedding::new(cfg.model_channels, vb.pp("t_embedder.1"))?;
        let t_embedding_norm = rms_norm(cfg.model_channels, 1e-6, vb.pp("t_embedding_norm"))?;

        let pos_embedder = VideoRopePosition3DEmb::new(
            head_dim,
            cfg.rope_h_extrapolation_ratio,
            cfg.rope_w_extrapolation_ratio,
            cfg.rope_t_extrapolation_ratio,
            cfg.rope_enable_fps_modulation,
        );

        let keep = resident_blocks
            .map(|k| k.max(1).min(cfg.num_blocks))
            .unwrap_or(cfg.num_blocks);

        let mut blocks = Vec::with_capacity(cfg.num_blocks);
        for i in 0..cfg.num_blocks {
            let block_key = format!("{raw_prefix}blocks.{i}");
            let b_vb = if i >= keep
                && let Some(ref vc) = vb_cpu
            {
                vc.pp(format!("blocks.{i}"))
            } else {
                vb.pp(format!("blocks.{i}"))
            };
            blocks.push(DiTBlock::new(&cfg, b_vb, quant, &block_key)?);
        }

        let final_layer = FinalLayer::new(&cfg, vb.pp("final_layer"))?;
        let llm_adapter = LLMAdapter::new(cfg.adapter.clone(), vb.pp("llm_adapter"))?;
        let compute_device = vb.device().clone();
        let mut pinned_regs = Vec::new();
        let (offload_blocks, slab_max_u8, slab_max_bf16) = if compute_device.is_cuda()
            && anima_cuda_ops::cuda_available()
            && keep < blocks.len()
        {
            build_packed_offload(&blocks, keep, &mut pinned_regs)?
        } else {
            (Vec::new(), 0, 0)
        };

        Ok(Self {
            cfg,
            x_embedder,
            t_embedder,
            t_embedding_norm,
            pos_embedder,
            pinned_regs,
            offload_blocks,
            slab_max_u8,
            slab_max_bf16,
            blocks,
            final_layer,
            llm_adapter,
            resident_blocks: if compute_device.is_cuda() { keep } else { 0 },
            compute_device,
        })
    }

    /// Estimate how many DiT blocks can stay GPU-resident within `max_vram_bytes`
    /// without loading the checkpoint first (enabling Direct-to-CPU `LowVram` loading).
    pub fn estimate_lowvram_blocks(path: &Path, max_vram_bytes: usize) -> anyhow::Result<usize> {
        let info = inspect_safetensors(path, "diffusion_models")?;
        let meta = info
            .anima_meta
            .ok_or_else(|| anyhow::anyhow!("missing Anima metadata for {}", path.display()))?;
        let num_blocks = meta.num_blocks.max(1);
        let file_bytes = std::fs::metadata(path)?.len() as usize;
        // Reserve ~2 blocks for non-block layers + 2 blocks for streaming ping-pong buffers.
        let per_blk = file_bytes / (num_blocks + 2);
        let overhead = per_blk * 4;
        let avail = max_vram_bytes.saturating_sub(overhead);
        let keep = avail
            .checked_div(per_blk)
            .map_or(num_blocks, |q| q.max(1).min(num_blocks));
        Ok(keep)
    }

    /// Load a BF16/F16/F32/MXFP8/NVFP4 Anima DiT checkpoint directly from a `.safetensors` file.
    pub fn from_safetensors(path: &Path, device: &Device, dtype: DType) -> anyhow::Result<Self> {
        Self::from_safetensors_with_options(path, &[], device, dtype, None)
    }

    /// Load an Anima DiT checkpoint (including quantized MXFP8/NVFP4 variants) and
    /// optionally merge a lazy stack of `LoraPatch`es into linear weights.
    pub fn from_safetensors_with_patches(
        path: &Path,
        patches: &[LoraPatch],
        device: &Device,
        dtype: DType,
    ) -> anyhow::Result<Self> {
        Self::from_safetensors_with_options(path, patches, device, dtype, None)
    }

    fn load_unquantized_mmap(
        path: &Path,
        cfg: AnimaConfig,
        meta: &AnimaModelMeta,
        prefix: &str,
        device: &Device,
        dtype: DType,
        keep_opt: Option<usize>,
    ) -> anyhow::Result<Self> {
        // SAFETY: read-only memory mapping of local safetensors weights.
        let raw_vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], dtype, device)? };
        let vb = build_sub_vb(raw_vb, prefix);
        let vb_cpu = if let Some(keep) = keep_opt
            && keep < cfg.num_blocks
            && device.is_cuda()
        {
            // SAFETY: read-only memory mapping of local safetensors weights.
            let vc = unsafe { VarBuilder::from_mmaped_safetensors(&[path], dtype, &Device::Cpu)? };
            Some(build_sub_vb(vc, prefix))
        } else {
            None
        };
        Ok(Self::new_with_quant(
            cfg,
            vb,
            vb_cpu,
            None,
            &meta.prefix,
            keep_opt,
        )?)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_blackwell_quantized(
        path: &Path,
        cfg: AnimaConfig,
        meta: &AnimaModelMeta,
        prefix: &str,
        patches: &[LoraPatch],
        device: &Device,
        dtype: DType,
        keep_opt: Option<usize>,
    ) -> anyhow::Result<Self> {
        let (dense_gpu, dense_cpu, quant) = load_native_blackwell_weights_with_lora_ex(
            path,
            &meta.prefix,
            patches,
            device,
            dtype,
            keep_opt,
        )?;
        let vb = build_sub_vb(VarBuilder::from_tensors(dense_gpu, dtype, device), prefix);
        let vb_cpu = if !dense_cpu.is_empty() {
            Some(build_sub_vb(
                VarBuilder::from_tensors(dense_cpu, dtype, &Device::Cpu),
                prefix,
            ))
        } else {
            None
        };
        Ok(Self::new_with_quant(
            cfg,
            vb,
            vb_cpu,
            (!quant.layers.is_empty()).then_some(&quant),
            &meta.prefix,
            keep_opt,
        )?)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_dequantized_fallback(
        path: &Path,
        cfg: AnimaConfig,
        meta: &AnimaModelMeta,
        prefix: &str,
        patches: &[LoraPatch],
        device: &Device,
        dtype: DType,
        keep_opt: Option<usize>,
    ) -> anyhow::Result<Self> {
        let tensors =
            load_safetensors_with_quant_and_lora(path, &meta.prefix, patches, device, dtype)?;
        let vb = build_sub_vb(VarBuilder::from_tensors(tensors, dtype, device), prefix);
        let mut model = Self::new(cfg, vb)?;
        if let Some(keep) = keep_opt
            && device.is_cuda()
            && keep < model.blocks.len()
        {
            model.configure_lowvram_blocks(keep, device)?;
        }
        Ok(model)
    }

    /// Load an Anima DiT checkpoint with optional Direct-to-CPU `resident_blocks`
    /// (blocks `resident_blocks..N` go straight from mmap into pinned CPU RAM without
    /// ever touching GPU VRAM).
    pub fn from_safetensors_with_options(
        path: &Path,
        patches: &[LoraPatch],
        device: &Device,
        dtype: DType,
        resident_blocks: Option<usize>,
    ) -> anyhow::Result<Self> {
        if !path.exists() {
            bail!("Anima DiT checkpoint not found: {}", path.display());
        }
        let info = inspect_safetensors(path, "diffusion_models")?;
        if info.architecture != ModelArchitecture::AnimaDiT {
            bail!(
                "expected AnimaDiT checkpoint at {}, detected {:?}",
                path.display(),
                info.architecture
            );
        }
        let meta = info
            .anima_meta
            .ok_or_else(|| anyhow::anyhow!("missing Anima metadata for {}", path.display()))?;

        let cfg = AnimaConfig::from_anima_meta(&meta);
        let prefix = meta.prefix.trim_end_matches('.');
        let keep_opt = resident_blocks.map(|k| k.max(1).min(cfg.num_blocks));

        let model = if !meta.is_quantized && patches.is_empty() {
            anima_core::diag::stage("dit_loader: unquantized mmap start");
            Self::load_unquantized_mmap(path, cfg, &meta, prefix, device, dtype, keep_opt)?
        } else if (meta.is_quantized || !patches.is_empty())
            && anima_cuda_ops::cuda_available()
            && device.is_cuda()
            && dtype == DType::BF16
        {
            anima_core::diag::stage("dit_loader: blackwell quantized start");
            Self::load_blackwell_quantized(
                path, cfg, &meta, prefix, patches, device, dtype, keep_opt,
            )?
        } else {
            anima_core::diag::stage("dit_loader: dequantized fallback start");
            Self::load_dequantized_fallback(
                path, cfg, &meta, prefix, patches, device, dtype, keep_opt,
            )?
        };
        anima_core::diag::stage("dit_loader: done");
        Ok(model)
    }

    pub fn is_streaming_offload(&self) -> bool {
        self.compute_device.is_cuda() && self.resident_blocks < self.blocks.len()
    }

    pub fn resident_block_count(&self) -> usize {
        self.resident_blocks
    }

    pub fn total_block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Returns `true` if any attached LoRA bypass adapter has a `timestep_range` gate.
    pub fn has_timestep_gated_lora(&self) -> bool {
        self.blocks.iter().any(DiTBlock::has_timestep_gated_lora)
    }

    /// Update LoRA bypass strengths in-place without reloading base quantized weights.
    /// Returns `Ok(false)` when streaming offload slabs are active (caller should reload).
    pub fn update_lora_strengths(&mut self, strengths: &[f32]) -> anyhow::Result<bool> {
        if self.is_streaming_offload() || !self.offload_blocks.is_empty() {
            return Ok(false);
        }
        let mut ok = true;
        for blk in &mut self.blocks {
            ok &= blk.update_lora_strengths(strengths)?;
        }
        Ok(ok)
    }

    pub fn estimated_bytes(&self) -> usize {
        let mut total = self.x_embedder.weight().elem_count()
            * self.x_embedder.weight().dtype().size_in_bytes();
        total += self.t_embedder.linear_1.weight().elem_count()
            * self.t_embedder.linear_1.weight().dtype().size_in_bytes();
        total += self.t_embedder.linear_2.weight().elem_count()
            * self.t_embedder.linear_2.weight().dtype().size_in_bytes();
        total += self.t_embedding_norm.weight().elem_count()
            * self.t_embedding_norm.weight().dtype().size_in_bytes();
        for blk in &self.blocks {
            total += blk.estimated_bytes();
        }
        total += self.final_layer.estimated_bytes();
        total += self.llm_adapter.estimated_bytes();
        total
    }

    pub fn is_on_gpu(&self) -> bool {
        self.resident_blocks > 0 && self.x_embedder.weight().device().is_cuda()
    }

    pub fn move_to_device(&mut self, device: &Device) -> anyhow::Result<()> {
        let to_cpu = !device.is_cuda();
        self.offload_blocks.clear();
        self.slab_max_u8 = 0;
        self.slab_max_bf16 = 0;
        self.pinned_regs.clear();
        self.x_embedder = candle_nn::Linear::new(self.x_embedder.weight().to_device(device)?, None);
        self.t_embedder.linear_1 = candle_nn::Linear::new(
            self.t_embedder.linear_1.weight().to_device(device)?,
            self.t_embedder
                .linear_1
                .bias()
                .map(|b| b.to_device(device))
                .transpose()?,
        );
        self.t_embedder.linear_2 = candle_nn::Linear::new(
            self.t_embedder.linear_2.weight().to_device(device)?,
            self.t_embedder
                .linear_2
                .bias()
                .map(|b| b.to_device(device))
                .transpose()?,
        );
        self.t_embedding_norm =
            candle_nn::RmsNorm::new(self.t_embedding_norm.weight().to_device(device)?, 1e-6);
        for blk in &mut self.blocks {
            blk.move_to_device(device)?;
        }
        self.final_layer.move_to_device(device)?;
        self.llm_adapter.move_to_device(device)?;
        self.resident_blocks = if to_cpu { 0 } else { self.blocks.len() };
        if !to_cpu {
            self.compute_device = device.clone();
        }
        Ok(())
    }

    /// Place non-block layers + first `keep` DiT blocks on `device` (GPU),
    /// and keep remaining blocks `keep..N` in CPU RAM for async double-buffered DMA streaming.
    pub fn configure_lowvram_blocks(&mut self, keep: usize, device: &Device) -> anyhow::Result<()> {
        let keep = keep.max(1).min(self.blocks.len());
        self.offload_blocks.clear();
        self.slab_max_u8 = 0;
        self.slab_max_bf16 = 0;
        self.pinned_regs.clear();
        self.x_embedder = candle_nn::Linear::new(self.x_embedder.weight().to_device(device)?, None);
        self.t_embedder.linear_1 = candle_nn::Linear::new(
            self.t_embedder.linear_1.weight().to_device(device)?,
            self.t_embedder
                .linear_1
                .bias()
                .map(|b| b.to_device(device))
                .transpose()?,
        );
        self.t_embedder.linear_2 = candle_nn::Linear::new(
            self.t_embedder.linear_2.weight().to_device(device)?,
            self.t_embedder
                .linear_2
                .bias()
                .map(|b| b.to_device(device))
                .transpose()?,
        );
        self.t_embedding_norm =
            candle_nn::RmsNorm::new(self.t_embedding_norm.weight().to_device(device)?, 1e-6);
        self.final_layer.move_to_device(device)?;
        self.llm_adapter.move_to_device(device)?;
        for (i, blk) in self.blocks.iter_mut().enumerate() {
            if i < keep {
                blk.move_to_device(device)?;
            } else {
                blk.move_to_device(&Device::Cpu)?;
            }
        }
        self.resident_blocks = keep;
        self.compute_device = device.clone();
        if device.is_cuda() && anima_cuda_ops::cuda_available() && keep < self.blocks.len() {
            let (ob, su, sb) = build_packed_offload(&self.blocks, keep, &mut self.pinned_regs)?;
            self.offload_blocks = ob;
            self.slab_max_u8 = su;
            self.slab_max_bf16 = sb;
        }
        Ok(())
    }

    /// Compute how many blocks fit within `max_vram_bytes` (leaving headroom for
    /// activations + double-buffered streaming block slots) and configure LowVram mode.
    pub fn configure_lowvram_budget(
        &mut self,
        max_vram_bytes: usize,
        device: &Device,
    ) -> anyhow::Result<usize> {
        let non_block_bytes = self.x_embedder.weight().elem_count()
            * self.x_embedder.weight().dtype().size_in_bytes()
            + self.t_embedder.linear_1.weight().elem_count()
                * self.t_embedder.linear_1.weight().dtype().size_in_bytes()
            + self.t_embedder.linear_2.weight().elem_count()
                * self.t_embedder.linear_2.weight().dtype().size_in_bytes()
            + self.t_embedding_norm.weight().elem_count()
                * self.t_embedding_norm.weight().dtype().size_in_bytes()
            + self.final_layer.estimated_bytes()
            + self.llm_adapter.estimated_bytes();
        let max_blk = self
            .blocks
            .iter()
            .map(|b| b.estimated_bytes())
            .max()
            .unwrap_or(0);
        let mut budget = max_vram_bytes.saturating_sub(non_block_bytes + max_blk * 2);
        let mut keep = 0usize;
        for blk in &self.blocks {
            let b_bytes = blk.estimated_bytes();
            if keep == 0 || budget >= b_bytes {
                budget = budget.saturating_sub(b_bytes);
                keep += 1;
            } else {
                break;
            }
        }
        if keep < self.blocks.len() || !self.is_on_gpu() {
            self.configure_lowvram_blocks(keep, device)?;
        }
        Ok(keep)
    }

    pub fn device(&self, fallback: Device) -> Device {
        if self.x_embedder.weight().device().is_cuda() {
            self.x_embedder.weight().device().clone()
        } else {
            fallback
        }
    }
}
