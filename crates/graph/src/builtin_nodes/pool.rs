use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};

use anima_core::{
    AutoEncoder, ConditioningEntry, Offloadable, ParsedPrompt, TextEncoder, TilingConfig,
    VramStrategy,
};
use anima_models::anima::{AnimaDiT, Qwen3TextEncoder, Wan21VaeDecoder};
use anima_weights::LoraPatch;
use anyhow::Result;
use candle_core::{DType, Device, Tensor};

const VRAM_HEADROOM_BYTES: usize = 1536 * 1024 * 1024;

fn default_vram_strategy() -> VramStrategy {
    match std::env::var("ANIMA_VRAM_STRATEGY")
        .unwrap_or_else(|_| "normal".to_string())
        .to_ascii_lowercase()
        .as_str()
    {
        "high" | "highvram" => VramStrategy::HighVram,
        "low" | "lowvram" => VramStrategy::LowVram,
        _ => VramStrategy::NormalVram,
    }
}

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
    te: Mutex<Option<(String, Arc<RwLock<Qwen3TextEncoder>>)>>,
    vae: Mutex<Option<(PathBuf, Arc<RwLock<Wan21VaeDecoder>>)>>,
    dit: Mutex<Option<CachedDitEntry>>,
}

impl Default for ModelPool {
    fn default() -> Self {
        Self {
            strategy: RwLock::new(default_vram_strategy()),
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
        let need = inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .estimated_bytes();
        if self.vram_strategy() != VramStrategy::HighVram
            && let Some(free) = Self::free_vram_bytes()
            && free < need + VRAM_HEADROOM_BYTES
        {
            self.offload_vae_if_gpu();
            self.offload_dit_if_gpu();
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
        let need = inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .estimated_bytes();
        if self.vram_strategy() != VramStrategy::HighVram
            && let Some(free) = Self::free_vram_bytes()
            && free < need + VRAM_HEADROOM_BYTES
        {
            self.offload_te_if_gpu();
            self.offload_dit_if_gpu();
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
        if !device.is_cuda() {
            return Ok(());
        }
        let need = inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .estimated_bytes();
        let strategy = self.vram_strategy();
        if strategy != VramStrategy::HighVram
            && let Some(free) = Self::free_vram_bytes()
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
        if self.vram_strategy() != VramStrategy::HighVram && device.is_cuda() {
            self.offload_vae_if_gpu();
            self.offload_dit_if_gpu();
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
        if self.vram_strategy() != VramStrategy::HighVram && device.is_cuda() {
            self.offload_te_if_gpu();
            self.offload_dit_if_gpu();
        }
        let vae = Arc::new(RwLock::new(Wan21VaeDecoder::from_safetensors(
            path, device, dtype,
        )?));
        *slot = Some((path.to_path_buf(), Arc::clone(&vae)));
        Ok(vae)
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
        if strategy != VramStrategy::HighVram && device.is_cuda() {
            self.offload_te_if_gpu();
            self.offload_vae_if_gpu();
            let _ = anima_models::cuda_mempool_trim(0);
        }
        let resident_blocks = if device.is_cuda() {
            if strategy == VramStrategy::LowVram {
                Self::free_vram_bytes().and_then(|free| {
                    let budget = free.saturating_sub(VRAM_HEADROOM_BYTES);
                    AnimaDiT::estimate_lowvram_blocks(path, budget).ok()
                })
            } else if strategy == VramStrategy::NormalVram
                && let Some(free) = Self::free_vram_bytes()
                && let Ok(meta) = std::fs::metadata(path)
                && free < (meta.len() as usize) + VRAM_HEADROOM_BYTES
            {
                let budget = free.saturating_sub(VRAM_HEADROOM_BYTES);
                AnimaDiT::estimate_lowvram_blocks(path, budget).ok()
            } else {
                None
            }
        } else {
            None
        };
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
