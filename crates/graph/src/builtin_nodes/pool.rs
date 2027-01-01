use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};

use anima_core::{
    AutoEncoder, ConditioningEntry, MAX_VRAM_BUDGET_PERCENT, MIN_VRAM_BUDGET_PERCENT, Offloadable,
    ParsedPrompt, TextEncoder, TilingConfig, VramStrategy,
};
use anima_models::anima::{AnimaDiT, Qwen3TextEncoder, Wan21VaeDecoder};
use anima_weights::LoraPatch;
use anyhow::Result;
use candle_core::{DType, Device, Tensor};

use super::vram_budget::{
    AUTO_SMALL_MODEL_HEADROOM_BYTES, HIGHVRAM_DIT_EMERGENCY_HEADROOM_BYTES,
    HIGHVRAM_EMERGENCY_HEADROOM_BYTES, VRAM_HEADROOM_BYTES, compute_budget_headroom,
    default_vram_budget_percent, default_vram_strategy,
};

struct CachedDitEntry {
    base_path: PathBuf,
    lora_paths: Vec<PathBuf>,
    timestep_ranges: Vec<Option<(f32, f32)>>,
    nonzero_mask: Vec<bool>,
    model: Arc<RwLock<AnimaDiT>>,
}

/// ComfyUI-style smart model pool with 1-slot-per-family warm CPU RAM cache,
/// `cudaMemGetInfo` budget checks, automatic idle model offloading, and `LowVram`
/// block-level streaming for `AnimaDiT`.
pub struct ModelPool {
    strategy: RwLock<VramStrategy>,
    budget_percent: RwLock<u8>,
    te: Mutex<Option<(String, Arc<RwLock<Qwen3TextEncoder>>)>>,
    vae: Mutex<Option<(PathBuf, Arc<RwLock<Wan21VaeDecoder>>)>>,
    dit: Mutex<Option<CachedDitEntry>>,
}

impl Default for ModelPool {
    fn default() -> Self {
        Self {
            strategy: RwLock::new(default_vram_strategy()),
            budget_percent: RwLock::new(default_vram_budget_percent()),
            te: Mutex::new(None),
            vae: Mutex::new(None),
            dit: Mutex::new(None),
        }
    }
}

pub(super) struct ManagedTe {
    pub(super) pool: Arc<ModelPool>,
    pub(super) path: PathBuf,
    pub(super) tok_dir: PathBuf,
    pub(super) patches: Vec<LoraPatch>,
    pub(super) dtype: DType,
    pub(super) inner: Arc<RwLock<Qwen3TextEncoder>>,
    pub(super) device: Device,
}

impl TextEncoder for ManagedTe {
    fn name(&self) -> &str {
        "qwen3-0.6b-anima"
    }

    fn encode(&self, prompt: &ParsedPrompt, device: &Device) -> Result<Vec<ConditioningEntry>> {
        self.pool.ensure_te_on_gpu(&self.inner, &self.device)?;
        let te = self.inner.read().unwrap_or_else(|e| e.into_inner());
        te.encode(prompt, device)
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }
}

pub(super) struct ManagedVae {
    pub(super) pool: Arc<ModelPool>,
    pub(super) inner: Arc<RwLock<Wan21VaeDecoder>>,
    pub(super) device: Device,
}

impl AutoEncoder for ManagedVae {
    fn latent_channels(&self) -> usize {
        16
    }

    fn downscale_factor(&self) -> usize {
        8
    }

    fn encode(&self, image: &Tensor, tiling: Option<TilingConfig>) -> Result<Tensor> {
        self.pool.ensure_vae_on_gpu(&self.inner, &self.device)?;
        let vae = self.inner.read().unwrap_or_else(|e| e.into_inner());
        vae.encode(image, tiling)
    }

    fn decode(&self, latent: &Tensor, tiling: Option<TilingConfig>) -> Result<Tensor> {
        self.pool.ensure_vae_on_gpu(&self.inner, &self.device)?;
        let vae = self.inner.read().unwrap_or_else(|e| e.into_inner());
        vae.decode(latent, tiling)
    }

    fn decode_rgb_u8(
        &self,
        latent: &Tensor,
        tiling: Option<TilingConfig>,
    ) -> Result<(usize, usize, Vec<u8>)> {
        self.pool.ensure_vae_on_gpu(&self.inner, &self.device)?;
        let vae = self.inner.read().unwrap_or_else(|e| e.into_inner());
        vae.decode_rgb_u8(latent, tiling)
    }
}

impl ModelPool {
    pub fn vram_strategy(&self) -> VramStrategy {
        *self.strategy.read().unwrap_or_else(|e| e.into_inner())
    }

    pub fn set_vram_strategy(&self, strategy: VramStrategy) {
        *self.strategy.write().unwrap_or_else(|e| e.into_inner()) = strategy;
    }

    pub fn vram_budget_percent(&self) -> u8 {
        *self
            .budget_percent
            .read()
            .unwrap_or_else(|e| e.into_inner())
    }

    pub fn set_vram_budget_percent(&self, percent: u8) {
        *self
            .budget_percent
            .write()
            .unwrap_or_else(|e| e.into_inner()) =
            percent.clamp(MIN_VRAM_BUDGET_PERCENT, MAX_VRAM_BUDGET_PERCENT);
    }

    pub(super) fn budget_free_vram_bytes(&self) -> Option<usize> {
        let _ = anima_models::cuda_mempool_trim(0);
        anima_models::cuda_mem_info()
            .ok()
            .and_then(|(free, total)| {
                (total > 0)
                    .then(|| compute_budget_headroom(free, total, self.vram_budget_percent()))
            })
    }

    pub fn vram_info_mb() -> Option<(usize, usize)> {
        anima_models::cuda_mem_info()
            .ok()
            .and_then(|(free, total)| {
                if total == 0 {
                    None
                } else {
                    let used = total.saturating_sub(free);
                    Some((used / (1024 * 1024), total / (1024 * 1024)))
                }
            })
    }

    pub fn unload_all(&self) {
        self.offload_te_if_gpu();
        self.offload_vae_if_gpu();
        self.offload_dit_if_gpu();
        *self.te.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.vae.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.dit.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let _ = anima_models::cuda_mempool_trim(0);
    }

    fn free_vram_bytes() -> Option<usize> {
        let _ = anima_models::cuda_mempool_trim(0);
        anima_models::cuda_mem_info()
            .ok()
            .and_then(|(free, total)| (total > 0).then_some(free))
    }

    fn offload_te_if_gpu(&self) {
        if let Some((_, te)) = self.te.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            let mut guard = te.write().unwrap_or_else(|e| e.into_inner());
            if guard.is_on_gpu() {
                let _ = guard.move_to_device(&Device::Cpu);
                let _ = anima_models::cuda_mempool_trim(0);
            }
        }
    }

    fn offload_vae_if_gpu(&self) {
        if let Some((_, vae)) = self.vae.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            let mut guard = vae.write().unwrap_or_else(|e| e.into_inner());
            if guard.is_on_gpu() {
                let _ = guard.move_to_device(&Device::Cpu);
                let _ = anima_models::cuda_mempool_trim(0);
            }
        }
    }

    fn offload_dit_if_gpu(&self) {
        if let Some(entry) = self.dit.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            let mut guard = entry.model.write().unwrap_or_else(|e| e.into_inner());
            if guard.is_on_gpu() || guard.is_streaming_offload() {
                anima_models::clear_nvfp4_delayed_amax_cache();
                let _ = guard.move_to_device(&Device::Cpu);
                let _ = anima_models::cuda_mempool_trim(0);
            }
        }
    }

    pub(super) fn ensure_te_on_gpu(
        &self,
        inner: &Arc<RwLock<Qwen3TextEncoder>>,
        device: &Device,
    ) -> Result<()> {
        if !device.is_cuda() {
            return Ok(());
        }
        let (is_on_gpu, need) = {
            let guard = inner.read().unwrap_or_else(|e| e.into_inner());
            (guard.is_on_gpu(), guard.estimated_bytes())
        };
        let strategy = self.vram_strategy();
        match strategy {
            VramStrategy::HighVram => {
                if !is_on_gpu
                    && let Some(free) = Self::free_vram_bytes()
                    && free < need + HIGHVRAM_EMERGENCY_HEADROOM_BYTES
                {
                    tracing::warn!(
                        free_mb = free / (1024 * 1024),
                        need_mb = need / (1024 * 1024),
                        "HighVram OOM guard: insufficient free VRAM to move text encoder to GPU; offloading idle VAE/DiT"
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
                        budget_free_mb = budget_free / (1024 * 1024),
                        need_mb = need / (1024 * 1024),
                        budget_percent = self.vram_budget_percent(),
                        "AutoBudget: offloading idle VAE/DiT before moving text encoder to GPU"
                    );
                    self.offload_vae_if_gpu();
                    self.offload_dit_if_gpu();
                }
            }
            VramStrategy::NormalVram | VramStrategy::LowVram => {
                if let Some(free) = Self::free_vram_bytes()
                    && free < need + VRAM_HEADROOM_BYTES
                {
                    self.offload_vae_if_gpu();
                    self.offload_dit_if_gpu();
                }
            }
        }
        let mut guard = inner.write().unwrap_or_else(|e| e.into_inner());
        if !guard.is_on_gpu() {
            guard.move_to_device(device)?;
        }
        Ok(())
    }

    pub(super) fn ensure_vae_on_gpu(
        &self,
        inner: &Arc<RwLock<Wan21VaeDecoder>>,
        device: &Device,
    ) -> Result<()> {
        if !device.is_cuda() {
            return Ok(());
        }
        let (is_on_gpu, need) = {
            let guard = inner.read().unwrap_or_else(|e| e.into_inner());
            (guard.is_on_gpu(), guard.estimated_bytes())
        };
        let strategy = self.vram_strategy();
        match strategy {
            VramStrategy::HighVram => {
                if !is_on_gpu
                    && let Some(free) = Self::free_vram_bytes()
                    && free < need + HIGHVRAM_EMERGENCY_HEADROOM_BYTES
                {
                    tracing::warn!(
                        free_mb = free / (1024 * 1024),
                        need_mb = need / (1024 * 1024),
                        "HighVram OOM guard: insufficient free VRAM to move VAE to GPU; offloading idle TE/DiT"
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
                        budget_free_mb = budget_free / (1024 * 1024),
                        need_mb = need / (1024 * 1024),
                        budget_percent = self.vram_budget_percent(),
                        "AutoBudget: offloading idle TE/DiT before moving VAE to GPU"
                    );
                    self.offload_te_if_gpu();
                    self.offload_dit_if_gpu();
                }
            }
            VramStrategy::NormalVram | VramStrategy::LowVram => {
                if let Some(free) = Self::free_vram_bytes()
                    && free < need + VRAM_HEADROOM_BYTES
                {
                    self.offload_te_if_gpu();
                    self.offload_dit_if_gpu();
                }
            }
        }
        let mut guard = inner.write().unwrap_or_else(|e| e.into_inner());
        if !guard.is_on_gpu() {
            guard.move_to_device(device)?;
        }
        Ok(())
    }

    pub(super) fn ensure_dit_ready(
        &self,
        inner: &Arc<RwLock<AnimaDiT>>,
        device: &Device,
    ) -> Result<()> {
        self.ensure_dit_ready_with_peak(inner, device, VRAM_HEADROOM_BYTES)
    }

    pub(super) fn ensure_dit_ready_with_peak(
        &self,
        inner: &Arc<RwLock<AnimaDiT>>,
        device: &Device,
        peak_bytes: usize,
    ) -> Result<()> {
        if !device.is_cuda() {
            return Ok(());
        }
        let (is_on_gpu, is_streaming, need) = {
            let guard = inner.read().unwrap_or_else(|e| e.into_inner());
            (
                guard.is_on_gpu(),
                guard.is_streaming_offload(),
                guard.estimated_bytes(),
            )
        };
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
            strategy => self.ensure_dit_ready_standard(inner, device, strategy, need),
        }
    }

    fn ensure_dit_ready_auto_budget(
        &self,
        inner: &Arc<RwLock<AnimaDiT>>,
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
                tracing::info!(
                    budget_free_mb = budget_free / (1024 * 1024),
                    need_mb = need / (1024 * 1024),
                    peak_mb = peak_bytes / (1024 * 1024),
                    budget_percent = self.vram_budget_percent(),
                    "AutoBudget: offloading idle TE/VAE before preparing DiT"
                );
                self.offload_te_if_gpu();
                self.offload_vae_if_gpu();
            }
            let mut guard = inner.write().unwrap_or_else(|e| e.into_inner());
            if let Some(budget_free) = self.budget_free_vram_bytes()
                && budget_free < need + peak_bytes
            {
                let block_budget = budget_free.saturating_sub(peak_bytes);
                tracing::info!(
                    budget_free_mb = budget_free / (1024 * 1024),
                    need_mb = need / (1024 * 1024),
                    peak_mb = peak_bytes / (1024 * 1024),
                    block_budget_mb = block_budget / (1024 * 1024),
                    budget_percent = self.vram_budget_percent(),
                    "AutoBudget: configuring DiT streaming block budget"
                );
                let _ = guard.configure_lowvram_budget(block_budget, device)?;
            } else {
                guard.move_to_device(device)?;
            }
            return Ok(());
        }
        if let Some(budget_free) = self.budget_free_vram_bytes()
            && budget_free < peak_bytes
        {
            tracing::info!(
                budget_free_mb = budget_free / (1024 * 1024),
                peak_mb = peak_bytes / (1024 * 1024),
                budget_percent = self.vram_budget_percent(),
                "AutoBudget: offloading idle TE/VAE to free sampling headroom"
            );
            self.offload_te_if_gpu();
            self.offload_vae_if_gpu();
            if let Some(after_free) = self.budget_free_vram_bytes()
                && after_free < peak_bytes
            {
                let dit_weight_budget = need.saturating_add(after_free).saturating_sub(peak_bytes);
                tracing::info!(
                    after_free_mb = after_free / (1024 * 1024),
                    peak_mb = peak_bytes / (1024 * 1024),
                    dit_weight_budget_mb = dit_weight_budget / (1024 * 1024),
                    "AutoBudget: reducing resident DiT blocks to satisfy VRAM budget"
                );
                let mut guard = inner.write().unwrap_or_else(|e| e.into_inner());
                let _ = guard.configure_lowvram_budget(dit_weight_budget, device)?;
            }
        }
        Ok(())
    }

    fn ensure_dit_ready_high_vram(
        &self,
        inner: &Arc<RwLock<AnimaDiT>>,
        device: &Device,
        is_on_gpu: bool,
        is_streaming: bool,
        need: usize,
    ) -> Result<()> {
        if !is_on_gpu || is_streaming {
            if let Some(free) = Self::free_vram_bytes()
                && free < need + HIGHVRAM_DIT_EMERGENCY_HEADROOM_BYTES
            {
                tracing::warn!(
                    free_mb = free / (1024 * 1024),
                    need_mb = need / (1024 * 1024),
                    "HighVram OOM guard: insufficient free VRAM for full DiT; offloading idle TE/VAE"
                );
                self.offload_te_if_gpu();
                self.offload_vae_if_gpu();
            }
            let mut guard = inner.write().unwrap_or_else(|e| e.into_inner());
            if let Some(free) = Self::free_vram_bytes()
                && free < need + HIGHVRAM_DIT_EMERGENCY_HEADROOM_BYTES
            {
                let budget = free.saturating_sub(HIGHVRAM_DIT_EMERGENCY_HEADROOM_BYTES);
                tracing::warn!(
                    free_mb = free / (1024 * 1024),
                    need_mb = need / (1024 * 1024),
                    budget_mb = budget / (1024 * 1024),
                    "HighVram OOM guard: still insufficient VRAM after offloading TE/VAE; falling back to streaming offload"
                );
                let _ = guard.configure_lowvram_budget(budget, device)?;
            } else {
                guard.move_to_device(device)?;
            }
        } else if let Some(free) = Self::free_vram_bytes()
            && free < HIGHVRAM_DIT_EMERGENCY_HEADROOM_BYTES
        {
            tracing::warn!(
                free_mb = free / (1024 * 1024),
                "HighVram OOM guard: low free VRAM before sampling; offloading idle TE/VAE"
            );
            self.offload_te_if_gpu();
            self.offload_vae_if_gpu();
        }
        Ok(())
    }

    fn ensure_dit_ready_standard(
        &self,
        inner: &Arc<RwLock<AnimaDiT>>,
        device: &Device,
        strategy: VramStrategy,
        need: usize,
    ) -> Result<()> {
        if let Some(free) = Self::free_vram_bytes()
            && free < need + VRAM_HEADROOM_BYTES
        {
            self.offload_te_if_gpu();
            self.offload_vae_if_gpu();
        }
        let mut guard = inner.write().unwrap_or_else(|e| e.into_inner());
        if strategy == VramStrategy::LowVram {
            if let Some(free) = Self::free_vram_bytes() {
                let budget = free.saturating_sub(VRAM_HEADROOM_BYTES);
                let _ = guard.configure_lowvram_budget(budget, device)?;
            }
        } else if let Some(free) = Self::free_vram_bytes()
            && !guard.is_on_gpu()
            && strategy == VramStrategy::NormalVram
            && free < need + VRAM_HEADROOM_BYTES
        {
            let budget = free.saturating_sub(VRAM_HEADROOM_BYTES);
            let _ = guard.configure_lowvram_budget(budget, device)?;
        } else if !guard.is_on_gpu() || guard.is_streaming_offload() {
            guard.move_to_device(device)?;
        }
        Ok(())
    }

    pub fn get_or_load_te(
        &self,
        path: &std::path::Path,
        tok_dir: &std::path::Path,
        device: &Device,
        dtype: DType,
    ) -> Result<Arc<RwLock<Qwen3TextEncoder>>> {
        self.get_or_load_te_with_patches(path, tok_dir, &[], device, dtype)
    }

    pub fn get_or_load_te_with_patches(
        &self,
        path: &std::path::Path,
        tok_dir: &std::path::Path,
        patches: &[LoraPatch],
        device: &Device,
        dtype: DType,
    ) -> Result<Arc<RwLock<Qwen3TextEncoder>>> {
        let mut fp = path.to_string_lossy().into_owned();
        for p in patches {
            if p.strength_clip.abs() >= 1e-6 {
                fp.push('|');
                fp.push_str(&p.path.to_string_lossy());
                fp.push(':');
                fp.push_str(&format!("{:.4}", p.strength_clip));
            }
        }
        let mut slot = self.te.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((cached_fp, cached)) = slot.as_ref()
            && cached_fp == &fp
        {
            return Ok(Arc::clone(cached));
        }
        *slot = None;
        if device.is_cuda() {
            match self.vram_strategy() {
                VramStrategy::HighVram => {
                    if let Some(free) = Self::free_vram_bytes()
                        && let Ok(meta) = std::fs::metadata(path)
                        && free < (meta.len() as usize) + HIGHVRAM_EMERGENCY_HEADROOM_BYTES
                    {
                        tracing::warn!(
                            free_mb = free / (1024 * 1024),
                            file_mb = meta.len() / (1024 * 1024),
                            "HighVram OOM guard: insufficient free VRAM before loading text encoder; offloading idle VAE/DiT"
                        );
                        self.offload_vae_if_gpu();
                        self.offload_dit_if_gpu();
                        let _ = anima_models::cuda_mempool_trim(0);
                    }
                }
                VramStrategy::AutoBudget => {
                    if let Some(budget_free) = self.budget_free_vram_bytes()
                        && let Ok(meta) = std::fs::metadata(path)
                        && budget_free < (meta.len() as usize) + AUTO_SMALL_MODEL_HEADROOM_BYTES
                    {
                        tracing::info!(
                            budget_free_mb = budget_free / (1024 * 1024),
                            file_mb = meta.len() / (1024 * 1024),
                            budget_percent = self.vram_budget_percent(),
                            "AutoBudget: offloading idle VAE/DiT before loading text encoder"
                        );
                        self.offload_vae_if_gpu();
                        self.offload_dit_if_gpu();
                        let _ = anima_models::cuda_mempool_trim(0);
                    }
                }
                VramStrategy::NormalVram | VramStrategy::LowVram => {
                    self.offload_vae_if_gpu();
                    self.offload_dit_if_gpu();
                }
            }
        }
        let te = Arc::new(RwLock::new(
            Qwen3TextEncoder::from_safetensors_with_patches(path, tok_dir, patches, device, dtype)?,
        ));
        *slot = Some((fp, Arc::clone(&te)));
        Ok(te)
    }

    pub fn get_or_load_vae(
        &self,
        path: &std::path::Path,
        device: &Device,
        dtype: DType,
    ) -> Result<Arc<RwLock<Wan21VaeDecoder>>> {
        let mut slot = self.vae.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((cached_path, cached)) = slot.as_ref()
            && cached_path == path
        {
            return Ok(Arc::clone(cached));
        }
        *slot = None;
        if device.is_cuda() {
            match self.vram_strategy() {
                VramStrategy::HighVram => {
                    if let Some(free) = Self::free_vram_bytes()
                        && let Ok(meta) = std::fs::metadata(path)
                        && free < (meta.len() as usize) + HIGHVRAM_EMERGENCY_HEADROOM_BYTES
                    {
                        tracing::warn!(
                            free_mb = free / (1024 * 1024),
                            file_mb = meta.len() / (1024 * 1024),
                            "HighVram OOM guard: insufficient free VRAM before loading VAE; offloading idle TE/DiT"
                        );
                        self.offload_te_if_gpu();
                        self.offload_dit_if_gpu();
                        let _ = anima_models::cuda_mempool_trim(0);
                    }
                }
                VramStrategy::AutoBudget => {
                    if let Some(budget_free) = self.budget_free_vram_bytes()
                        && let Ok(meta) = std::fs::metadata(path)
                        && budget_free < (meta.len() as usize) + AUTO_SMALL_MODEL_HEADROOM_BYTES
                    {
                        tracing::info!(
                            budget_free_mb = budget_free / (1024 * 1024),
                            file_mb = meta.len() / (1024 * 1024),
                            budget_percent = self.vram_budget_percent(),
                            "AutoBudget: offloading idle TE/DiT before loading VAE"
                        );
                        self.offload_te_if_gpu();
                        self.offload_dit_if_gpu();
                        let _ = anima_models::cuda_mempool_trim(0);
                    }
                }
                VramStrategy::NormalVram | VramStrategy::LowVram => {
                    self.offload_te_if_gpu();
                    self.offload_dit_if_gpu();
                }
            }
        }
        let vae = Arc::new(RwLock::new(Wan21VaeDecoder::from_safetensors(
            path, device, dtype,
        )?));
        *slot = Some((path.to_path_buf(), Arc::clone(&vae)));
        Ok(vae)
    }

    fn prepare_vram_before_dit_load(&self, strategy: VramStrategy, file_len: Option<usize>) {
        match strategy {
            VramStrategy::HighVram => {
                if let Some(free) = Self::free_vram_bytes()
                    && let Some(len) = file_len
                    && free < len + HIGHVRAM_DIT_EMERGENCY_HEADROOM_BYTES
                {
                    tracing::warn!(
                        free_mb = free / (1024 * 1024),
                        file_mb = len / (1024 * 1024),
                        "HighVram OOM guard: insufficient free VRAM before loading DiT; offloading idle TE/VAE"
                    );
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
                    tracing::info!(
                        budget_free_mb = budget_free / (1024 * 1024),
                        file_mb = len / (1024 * 1024),
                        budget_percent = self.vram_budget_percent(),
                        "AutoBudget: offloading idle TE/VAE before loading DiT"
                    );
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

    fn compute_dit_resident_blocks(
        &self,
        strategy: VramStrategy,
        path: &std::path::Path,
        file_len: Option<usize>,
    ) -> Option<usize> {
        match strategy {
            VramStrategy::LowVram => Self::free_vram_bytes().and_then(|free| {
                let budget = free.saturating_sub(VRAM_HEADROOM_BYTES);
                AnimaDiT::estimate_lowvram_blocks(path, budget).ok()
            }),
            VramStrategy::AutoBudget => {
                let budget_free = self.budget_free_vram_bytes()?;
                let len = file_len?;
                if budget_free >= len + VRAM_HEADROOM_BYTES {
                    return None;
                }
                let budget = budget_free.saturating_sub(VRAM_HEADROOM_BYTES);
                tracing::info!(
                    budget_free_mb = budget_free / (1024 * 1024),
                    file_mb = len / (1024 * 1024),
                    budget_mb = budget / (1024 * 1024),
                    budget_percent = self.vram_budget_percent(),
                    "AutoBudget: loading DiT with streaming block budget"
                );
                AnimaDiT::estimate_lowvram_blocks(path, budget).ok()
            }
            VramStrategy::NormalVram => {
                let free = Self::free_vram_bytes()?;
                let len = file_len?;
                (free < len + VRAM_HEADROOM_BYTES)
                    .then(|| free.saturating_sub(VRAM_HEADROOM_BYTES))
                    .and_then(|b| AnimaDiT::estimate_lowvram_blocks(path, b).ok())
            }
            VramStrategy::HighVram => {
                let free = Self::free_vram_bytes()?;
                let len = file_len?;
                if free >= len + HIGHVRAM_DIT_EMERGENCY_HEADROOM_BYTES {
                    return None;
                }
                let budget = free.saturating_sub(HIGHVRAM_DIT_EMERGENCY_HEADROOM_BYTES);
                tracing::warn!(
                    free_mb = free / (1024 * 1024),
                    file_mb = len / (1024 * 1024),
                    budget_mb = budget / (1024 * 1024),
                    "HighVram OOM guard: still insufficient VRAM after offloading TE/VAE; enabling streaming block budget"
                );
                AnimaDiT::estimate_lowvram_blocks(path, budget).ok()
            }
        }
    }

    pub fn get_or_load_dit(
        &self,
        path: &std::path::Path,
        patches: &[LoraPatch],
        device: &Device,
        dtype: DType,
    ) -> Result<Arc<RwLock<AnimaDiT>>> {
        let lora_paths: Vec<PathBuf> = patches.iter().map(|p| p.path.clone()).collect();
        let timestep_ranges: Vec<Option<(f32, f32)>> =
            patches.iter().map(|p| p.timestep_range).collect();
        let nonzero_mask: Vec<bool> = patches
            .iter()
            .map(|p| p.strength_model.abs() >= 1e-6 || p.timestep_range.is_some())
            .collect();
        let strengths: Vec<f32> = patches.iter().map(|p| p.strength_model).collect();

        let mut slot = self.dit.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = slot.as_ref()
            && entry.base_path == path
            && entry.lora_paths == lora_paths
            && entry.timestep_ranges == timestep_ranges
            && entry.nonzero_mask == nonzero_mask
        {
            if patches.is_empty() {
                return Ok(Arc::clone(&entry.model));
            }
            let updated = entry
                .model
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .update_lora_strengths(&strengths)?;
            if updated {
                anima_models::clear_nvfp4_delayed_amax_cache();
                return Ok(Arc::clone(&entry.model));
            }
        }
        // Drop previous DiT, clear NVFP4 delayed amax cache, and offload idle TE/VAE before loading.
        *slot = None;
        anima_models::clear_nvfp4_delayed_amax_cache();
        let strategy = self.vram_strategy();
        let file_len = std::fs::metadata(path).ok().map(|m| m.len() as usize);
        if device.is_cuda() {
            self.prepare_vram_before_dit_load(strategy, file_len);
        }
        let resident_blocks = device
            .is_cuda()
            .then(|| self.compute_dit_resident_blocks(strategy, path, file_len))
            .flatten();
        let dit = Arc::new(RwLock::new(AnimaDiT::from_safetensors_with_options(
            path,
            patches,
            device,
            dtype,
            resident_blocks,
        )?));
        *slot = Some(CachedDitEntry {
            base_path: path.to_path_buf(),
            lora_paths,
            timestep_ranges,
            nonzero_mask,
            model: Arc::clone(&dit),
        });
        Ok(dit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_pool_clamps_budget_percent() {
        let pool = ModelPool::default();
        pool.set_vram_budget_percent(10);
        assert_eq!(pool.vram_budget_percent(), MIN_VRAM_BUDGET_PERCENT);
        pool.set_vram_budget_percent(99);
        assert_eq!(pool.vram_budget_percent(), MAX_VRAM_BUDGET_PERCENT);
        pool.set_vram_budget_percent(75);
        assert_eq!(pool.vram_budget_percent(), 75);
    }
}
