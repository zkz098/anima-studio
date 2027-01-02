#[cfg(feature = "cuda")]
use std::path::PathBuf;
use std::sync::RwLock;
#[cfg(feature = "cuda")]
use std::sync::{Arc, Mutex};

use anima_core::{MAX_VRAM_BUDGET_PERCENT, MIN_VRAM_BUDGET_PERCENT, VramStrategy};

use super::vram_budget::{
    compute_budget_headroom, default_vram_budget_percent, default_vram_strategy,
};

/// Unified zero-Candle model pool with 1-slot-per-family GPU cache and VRAM budget controls.
pub struct ModelPool {
    strategy: RwLock<VramStrategy>,
    budget_percent: RwLock<u8>,
    #[cfg(feature = "cuda")]
    pub(super) native_dit: Mutex<Option<(PathBuf, super::native_nodes::LoadedNativeDit)>>,
    #[cfg(feature = "cuda")]
    pub(super) native_vae: Mutex<Option<(PathBuf, Arc<dyn anima_core::native::NativeAutoEncoder>)>>,
    #[cfg(feature = "cuda")]
    pub(super) native_te: Mutex<Option<(PathBuf, super::native_nodes::LoadedNativeTe)>>,
}

impl Default for ModelPool {
    fn default() -> Self {
        Self {
            strategy: RwLock::new(default_vram_strategy()),
            budget_percent: RwLock::new(default_vram_budget_percent()),
            #[cfg(feature = "cuda")]
            native_dit: Mutex::new(None),
            #[cfg(feature = "cuda")]
            native_vae: Mutex::new(None),
            #[cfg(feature = "cuda")]
            native_te: Mutex::new(None),
        }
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

    pub(super) fn free_vram_bytes() -> Option<usize> {
        let _ = anima_models::cuda_mempool_trim(0);
        anima_models::cuda_mem_info()
            .ok()
            .and_then(|(free, total)| (total > 0).then_some(free))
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
        #[cfg(feature = "cuda")]
        self.clear_native_cache();
        anima_models::release_gpu_scratch();
        let _ = anima_models::cuda_mempool_trim(0);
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
