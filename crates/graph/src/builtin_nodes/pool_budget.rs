use std::path::Path;

use anima_core::{Offloadable, VramStrategy};
use anima_models::anima::AnimaDiT;
use anima_weights::inspect_safetensors;
use anyhow::Result;
use candle_core::Device;

use super::pool::ModelPool;
use super::pool_handles::{LoadedDit, LoadedTe, LoadedVae};
use super::vram_budget::{
    AUTO_SMALL_MODEL_HEADROOM_BYTES, HIGHVRAM_DIT_EMERGENCY_HEADROOM_BYTES,
    HIGHVRAM_EMERGENCY_HEADROOM_BYTES, MIB, VRAM_HEADROOM_BYTES,
};

fn estimate_moss_lowvram_blocks(path: &Path, budget_bytes: usize) -> Option<usize> {
    let info = inspect_safetensors(path, "diffusion_models").ok()?;
    let meta = info.moss_meta?;
    if meta.num_layers == 0 {
        return Some(0);
    }
    let total = info.file_size_bytes as usize;
    let non_block = (total / 10).max(256 * MIB);
    let per_block = total.saturating_sub(non_block) / meta.num_layers;
    if per_block == 0 {
        return Some(meta.num_layers);
    }
    let avail = budget_bytes.saturating_sub(non_block);
    Some((avail / per_block).min(meta.num_layers))
}

fn estimate_qwen35_backbone_bytes(file_len: usize) -> usize {
    // Exclude ~1.8 GiB skipped visual/lm_head/mtp + ~1 GiB (INT8) CPU-resident embed_tokens.
    file_len.saturating_sub(2560 * MIB).max(file_len / 2)
}

fn estimate_qwen35_lowvram_blocks(path: &Path, budget_bytes: usize) -> Option<usize> {
    let file_len = std::fs::metadata(path).ok()?.len() as usize;
    let gpu_backbone = estimate_qwen35_backbone_bytes(file_len);
    let per_layer = (gpu_backbone / 32).max(1);
    Some((budget_bytes / per_layer).min(32))
}

fn compute_dit_resident_estimate(inner: &LoadedDit, need: usize) -> usize {
    match inner {
        LoadedDit::Anima(m) => {
            let g = m.read().unwrap_or_else(|e| e.into_inner());
            let total_b = g.total_block_count().max(1);
            need.saturating_mul(g.resident_block_count()) / total_b
        }
        LoadedDit::Moss(m) => {
            let g = m.read().unwrap_or_else(|e| e.into_inner());
            let total_b = g.total_block_count().max(1);
            need.saturating_mul(g.gpu_block_count()) / total_b
        }
        LoadedDit::Flux3(m) => {
            let g = m.read().unwrap_or_else(|e| e.into_inner());
            let total_b = g.total_block_count().max(1);
            need.saturating_mul(g.gpu_block_count()) / total_b
        }
        LoadedDit::ZImage(m) => {
            let g = m.read().unwrap_or_else(|e| e.into_inner());
            let total_b = g.total_block_count().max(1);
            need.saturating_mul(g.gpu_block_count()) / total_b
        }
    }
}

impl ModelPool {
    pub(super) fn ensure_te_on_gpu(&self, inner: &LoadedTe, device: &Device) -> Result<()> {
        if !device.is_cuda() {
            return Ok(());
        }
        let need = inner.estimated_bytes();
        let strategy = self.vram_strategy();
        self.prepare_idle_before_te(strategy, inner.is_on_gpu(), need);
        if let LoadedTe::Qwen35(m) = inner {
            return self.ensure_qwen35_on_gpu(m, strategy, need, device);
        }
        if !inner.is_on_gpu() {
            inner.move_to_device(device)?;
        }
        Ok(())
    }

    fn prepare_idle_before_te(&self, strategy: VramStrategy, is_on_gpu: bool, need: usize) {
        match strategy {
            VramStrategy::HighVram => {
                if !is_on_gpu
                    && let Some(free) = Self::free_vram_bytes()
                    && free < need + HIGHVRAM_EMERGENCY_HEADROOM_BYTES
                {
                    tracing::warn!(
                        free_mb = free / MIB,
                        need_mb = need / MIB,
                        "HighVram OOM guard: offloading idle VAE/DiT before moving text encoder to GPU"
                    );
                    self.offload_vae_if_gpu();
                    self.offload_dit_if_gpu();
                }
            }
            VramStrategy::AutoBudget => {
                if !is_on_gpu
                    && let Some(budget_free) = self.budget_free_vram_bytes()
                    && budget_free < need + AUTO_SMALL_MODEL_HEADROOM_BYTES
                {
                    tracing::info!(
                        budget_free_mb = budget_free / MIB,
                        need_mb = need / MIB,
                        budget_percent = self.vram_budget_percent(),
                        "AutoBudget: offloading idle VAE/DiT before moving text encoder to GPU"
                    );
                    self.offload_vae_if_gpu();
                    self.offload_dit_if_gpu();
                }
            }
            VramStrategy::NormalVram | VramStrategy::LowVram => {
                self.offload_vae_if_gpu();
                self.offload_dit_if_gpu();
            }
        }
    }

    fn ensure_qwen35_on_gpu(
        &self,
        m: &std::sync::Arc<std::sync::RwLock<anima_models::moss::Qwen35TextEncoder>>,
        strategy: VramStrategy,
        need: usize,
        device: &Device,
    ) -> Result<()> {
        let mut guard = m.write().unwrap_or_else(|e| e.into_inner());
        let total_layers = guard.total_block_count();
        let per_layer = guard.estimated_block_bytes().max(1);
        let res_bytes = if guard.is_on_gpu() {
            per_layer.saturating_mul(guard.gpu_block_count())
        } else {
            0
        };
        let (avail_opt, force_stream) = match strategy {
            VramStrategy::LowVram => (
                Self::free_vram_bytes().map(|f| {
                    res_bytes
                        .saturating_add(f)
                        .saturating_sub(VRAM_HEADROOM_BYTES)
                }),
                true,
            ),
            VramStrategy::AutoBudget => (
                self.budget_free_vram_bytes().map(|bf| {
                    res_bytes
                        .saturating_add(bf)
                        .saturating_sub(AUTO_SMALL_MODEL_HEADROOM_BYTES)
                }),
                false,
            ),
            VramStrategy::NormalVram => (
                Self::free_vram_bytes().map(|f| {
                    res_bytes
                        .saturating_add(f)
                        .saturating_sub(VRAM_HEADROOM_BYTES)
                }),
                false,
            ),
            VramStrategy::HighVram => (
                Self::free_vram_bytes().map(|f| {
                    res_bytes
                        .saturating_add(f)
                        .saturating_sub(HIGHVRAM_EMERGENCY_HEADROOM_BYTES)
                }),
                false,
            ),
        };
        if let Some(avail) = avail_opt
            && (force_stream || avail < need)
        {
            let keep = (avail / per_layer).min(total_layers);
            guard.configure_gpu_blocks(keep, device)?;
        } else if !guard.is_on_gpu() || !guard.all_blocks_on_gpu() {
            guard.configure_gpu_blocks(total_layers, device)?;
        }
        Ok(())
    }

    pub(super) fn ensure_vae_on_gpu(&self, inner: &LoadedVae, device: &Device) -> Result<()> {
        if !device.is_cuda() {
            return Ok(());
        }
        let is_on_gpu = inner.is_on_gpu();
        let need = inner.estimated_bytes();
        match self.vram_strategy() {
            VramStrategy::HighVram => {
                if !is_on_gpu
                    && let Some(free) = Self::free_vram_bytes()
                    && free < need + HIGHVRAM_EMERGENCY_HEADROOM_BYTES
                {
                    tracing::warn!(
                        free_mb = free / MIB,
                        need_mb = need / MIB,
                        "HighVram OOM guard: offloading idle TE/DiT before moving VAE to GPU"
                    );
                    self.offload_te_if_gpu();
                    self.offload_dit_if_gpu();
                }
            }
            VramStrategy::AutoBudget => {
                if !is_on_gpu
                    && let Some(budget_free) = self.budget_free_vram_bytes()
                    && budget_free < need + AUTO_SMALL_MODEL_HEADROOM_BYTES
                {
                    tracing::info!(
                        budget_free_mb = budget_free / MIB,
                        need_mb = need / MIB,
                        budget_percent = self.vram_budget_percent(),
                        "AutoBudget: offloading idle TE/DiT before moving VAE to GPU"
                    );
                    self.offload_te_if_gpu();
                    self.offload_dit_if_gpu();
                }
            }
            VramStrategy::NormalVram | VramStrategy::LowVram => {
                self.offload_te_if_gpu();
                self.offload_dit_if_gpu();
            }
        }
        if !inner.is_on_gpu() {
            inner.move_to_device(device)?;
        }
        Ok(())
    }

    pub(super) fn ensure_dit_ready(&self, inner: &LoadedDit, device: &Device) -> Result<()> {
        self.ensure_dit_ready_with_peak(inner, device, VRAM_HEADROOM_BYTES)
    }

    pub(super) fn ensure_dit_ready_with_peak(
        &self,
        inner: &LoadedDit,
        device: &Device,
        peak_bytes: usize,
    ) -> Result<()> {
        if !device.is_cuda() {
            return Ok(());
        }
        let is_on_gpu = inner.is_on_gpu();
        let is_streaming = inner.is_streaming_offload();
        let need = inner.estimated_bytes();
        match self.vram_strategy() {
            VramStrategy::AutoBudget => self.ensure_dit_ready_auto_budget(
                inner,
                device,
                is_on_gpu,
                is_streaming,
                need,
                peak_bytes,
            ),
            VramStrategy::HighVram => {
                self.ensure_dit_ready_high_vram(inner, device, is_on_gpu, is_streaming, need)
            }
            VramStrategy::LowVram => self.ensure_dit_ready_low_vram(
                inner,
                device,
                is_on_gpu,
                is_streaming,
                need,
                peak_bytes,
            ),
            VramStrategy::NormalVram => self.ensure_dit_ready_normal_vram(
                inner,
                device,
                is_on_gpu,
                is_streaming,
                need,
                peak_bytes,
            ),
        }
    }

    fn apply_dit_block_budget(inner: &LoadedDit, budget: usize, device: &Device) -> Result<()> {
        match inner {
            LoadedDit::Anima(m) => {
                let mut guard = m.write().unwrap_or_else(|e| e.into_inner());
                let _ = guard.configure_lowvram_budget(budget, device)?;
            }
            LoadedDit::Moss(m) => {
                let mut guard = m.write().unwrap_or_else(|e| e.into_inner());
                let per_block = guard.estimated_block_bytes().max(1);
                let total = guard.estimated_bytes();
                let total_blocks = guard.total_block_count();
                let non_block = total.saturating_sub(per_block * total_blocks);
                let keep = budget.saturating_sub(non_block) / per_block;
                guard.configure_gpu_blocks(keep.min(total_blocks), device)?;
            }
            LoadedDit::Flux3(_) | LoadedDit::ZImage(_) => {
                if !inner.is_on_gpu() {
                    inner.move_to_device(device)?;
                }
            }
        }
        Ok(())
    }

    fn ensure_dit_ready_auto_budget(
        &self,
        inner: &LoadedDit,
        device: &Device,
        is_on_gpu: bool,
        is_streaming: bool,
        need: usize,
        peak_bytes: usize,
    ) -> Result<()> {
        if !is_on_gpu || is_streaming {
            if let Some(budget_free) = self.budget_free_vram_bytes()
                && budget_free < need + peak_bytes
            {
                self.offload_te_if_gpu();
                self.offload_vae_if_gpu();
            }
            if let Some(budget_free) = self.budget_free_vram_bytes()
                && budget_free < need + peak_bytes
            {
                let block_budget = budget_free.saturating_sub(peak_bytes);
                Self::apply_dit_block_budget(inner, block_budget, device)?;
            } else {
                inner.move_to_device(device)?;
            }
            return Ok(());
        }
        if let Some(budget_free) = self.budget_free_vram_bytes()
            && budget_free < peak_bytes
        {
            self.offload_te_if_gpu();
            self.offload_vae_if_gpu();
            if let Some(after_free) = self.budget_free_vram_bytes()
                && after_free < peak_bytes
            {
                let dit_weight_budget = need.saturating_add(after_free).saturating_sub(peak_bytes);
                Self::apply_dit_block_budget(inner, dit_weight_budget, device)?;
            }
        }
        Ok(())
    }

    fn ensure_dit_ready_high_vram(
        &self,
        inner: &LoadedDit,
        device: &Device,
        is_on_gpu: bool,
        is_streaming: bool,
        need: usize,
    ) -> Result<()> {
        if !is_on_gpu || is_streaming {
            if let Some(free) = Self::free_vram_bytes()
                && free < need + HIGHVRAM_DIT_EMERGENCY_HEADROOM_BYTES
            {
                self.offload_te_if_gpu();
                self.offload_vae_if_gpu();
            }
            if let Some(free) = Self::free_vram_bytes()
                && free < need + HIGHVRAM_DIT_EMERGENCY_HEADROOM_BYTES
            {
                let budget = free.saturating_sub(HIGHVRAM_DIT_EMERGENCY_HEADROOM_BYTES);
                Self::apply_dit_block_budget(inner, budget, device)?;
            } else {
                inner.move_to_device(device)?;
            }
        } else if let Some(free) = Self::free_vram_bytes()
            && free < HIGHVRAM_DIT_EMERGENCY_HEADROOM_BYTES
        {
            self.offload_te_if_gpu();
            self.offload_vae_if_gpu();
        }
        Ok(())
    }

    fn ensure_dit_ready_low_vram(
        &self,
        inner: &LoadedDit,
        device: &Device,
        is_on_gpu: bool,
        is_streaming: bool,
        need: usize,
        peak_bytes: usize,
    ) -> Result<()> {
        let headroom = peak_bytes.max(512 * MIB);
        self.offload_te_if_gpu();
        self.offload_vae_if_gpu();
        let Some(free) = Self::free_vram_bytes() else {
            return Ok(());
        };
        if !is_on_gpu {
            let budget = free.saturating_sub(headroom);
            Self::apply_dit_block_budget(inner, budget, device)?;
        } else if !is_streaming {
            let budget = need.saturating_add(free).saturating_sub(headroom);
            Self::apply_dit_block_budget(inner, budget, device)?;
        } else if free < headroom {
            let resident_est = compute_dit_resident_estimate(inner, need);
            let budget = resident_est.saturating_add(free).saturating_sub(headroom);
            Self::apply_dit_block_budget(inner, budget, device)?;
        }
        Ok(())
    }

    fn ensure_dit_ready_normal_vram(
        &self,
        inner: &LoadedDit,
        device: &Device,
        is_on_gpu: bool,
        is_streaming: bool,
        need: usize,
        peak_bytes: usize,
    ) -> Result<()> {
        let headroom = peak_bytes.max(512 * MIB);
        if !is_on_gpu || is_streaming {
            if let Some(free) = Self::free_vram_bytes()
                && free < need + headroom
            {
                self.offload_te_if_gpu();
                self.offload_vae_if_gpu();
            }
            if let Some(free) = Self::free_vram_bytes()
                && free < need + headroom
            {
                let budget = free.saturating_sub(headroom);
                Self::apply_dit_block_budget(inner, budget, device)?;
            } else {
                inner.move_to_device(device)?;
            }
        } else if let Some(free) = Self::free_vram_bytes()
            && free < headroom
        {
            self.offload_te_if_gpu();
            self.offload_vae_if_gpu();
            if let Some(after_free) = Self::free_vram_bytes()
                && after_free < headroom
            {
                let budget = need.saturating_add(after_free).saturating_sub(headroom);
                Self::apply_dit_block_budget(inner, budget, device)?;
            }
        }
        Ok(())
    }

    pub(super) fn prepare_vram_before_dit_load(
        &self,
        strategy: VramStrategy,
        file_len: Option<usize>,
    ) {
        match strategy {
            VramStrategy::HighVram => {
                if let Some(free) = Self::free_vram_bytes()
                    && let Some(len) = file_len
                    && free < len + HIGHVRAM_DIT_EMERGENCY_HEADROOM_BYTES
                {
                    self.offload_te_if_gpu();
                    self.offload_vae_if_gpu();
                    let _ = anima_models::cuda_mempool_trim(0);
                }
            }
            VramStrategy::AutoBudget => {
                if let Some(budget_free) = self.budget_free_vram_bytes()
                    && let Some(len) = file_len
                    && budget_free < len + VRAM_HEADROOM_BYTES
                {
                    self.offload_te_if_gpu();
                    self.offload_vae_if_gpu();
                    let _ = anima_models::cuda_mempool_trim(0);
                }
            }
            VramStrategy::NormalVram | VramStrategy::LowVram => {
                self.offload_te_if_gpu();
                self.offload_vae_if_gpu();
                let _ = anima_models::cuda_mempool_trim(0);
            }
        }
    }

    pub(super) fn compute_qwen35_resident_blocks(
        &self,
        strategy: VramStrategy,
        path: &Path,
        file_len: Option<usize>,
    ) -> Option<usize> {
        let len = file_len?;
        let est_backbone = estimate_qwen35_backbone_bytes(len);
        match strategy {
            VramStrategy::LowVram => Self::free_vram_bytes().and_then(|free| {
                estimate_qwen35_lowvram_blocks(path, free.saturating_sub(VRAM_HEADROOM_BYTES))
            }),
            VramStrategy::AutoBudget => {
                let budget_free = self.budget_free_vram_bytes()?;
                (budget_free < est_backbone + VRAM_HEADROOM_BYTES)
                    .then(|| budget_free.saturating_sub(VRAM_HEADROOM_BYTES))
                    .and_then(|b| estimate_qwen35_lowvram_blocks(path, b))
            }
            VramStrategy::NormalVram => {
                let free = Self::free_vram_bytes()?;
                (free < est_backbone + VRAM_HEADROOM_BYTES)
                    .then(|| free.saturating_sub(VRAM_HEADROOM_BYTES))
                    .and_then(|b| estimate_qwen35_lowvram_blocks(path, b))
            }
            VramStrategy::HighVram => {
                let free = Self::free_vram_bytes()?;
                (free < est_backbone + HIGHVRAM_EMERGENCY_HEADROOM_BYTES)
                    .then(|| free.saturating_sub(HIGHVRAM_EMERGENCY_HEADROOM_BYTES))
                    .and_then(|b| estimate_qwen35_lowvram_blocks(path, b))
            }
        }
    }

    pub(super) fn compute_dit_resident_blocks(
        &self,
        strategy: VramStrategy,
        path: &Path,
        is_moss: bool,
        file_len: Option<usize>,
    ) -> Option<usize> {
        let est = |budget: usize| -> Option<usize> {
            if is_moss {
                estimate_moss_lowvram_blocks(path, budget)
            } else {
                AnimaDiT::estimate_lowvram_blocks(path, budget).ok()
            }
        };
        match strategy {
            VramStrategy::LowVram => Self::free_vram_bytes()
                .and_then(|free| est(free.saturating_sub(VRAM_HEADROOM_BYTES))),
            VramStrategy::AutoBudget => {
                let budget_free = self.budget_free_vram_bytes()?;
                let len = file_len?;
                (budget_free < len + VRAM_HEADROOM_BYTES)
                    .then(|| budget_free.saturating_sub(VRAM_HEADROOM_BYTES))
                    .and_then(est)
            }
            VramStrategy::NormalVram => {
                let free = Self::free_vram_bytes()?;
                let len = file_len?;
                (free < len + VRAM_HEADROOM_BYTES)
                    .then(|| free.saturating_sub(VRAM_HEADROOM_BYTES))
                    .and_then(est)
            }
            VramStrategy::HighVram => {
                let free = Self::free_vram_bytes()?;
                let len = file_len?;
                (free < len + HIGHVRAM_DIT_EMERGENCY_HEADROOM_BYTES)
                    .then(|| free.saturating_sub(HIGHVRAM_DIT_EMERGENCY_HEADROOM_BYTES))
                    .and_then(est)
            }
        }
    }
}
