use anima_core::{
    DEFAULT_VRAM_BUDGET_PERCENT, MAX_VRAM_BUDGET_PERCENT, MIN_VRAM_BUDGET_PERCENT, TilingConfig,
    VramStrategy,
};
use anima_models::anima::SamplerOptions;
use anyhow::Result;
use candle_core::Device;

use super::pool::{LoadedDit, ModelPool};

pub(super) const MIB: usize = 1024 * 1024;
pub(super) const VRAM_HEADROOM_BYTES: usize = 1536 * MIB;
pub(super) const AUTO_SMALL_MODEL_HEADROOM_BYTES: usize = 256 * MIB;
pub(super) const HIGHVRAM_EMERGENCY_HEADROOM_BYTES: usize = 512 * MIB;
pub(super) const HIGHVRAM_DIT_EMERGENCY_HEADROOM_BYTES: usize = 1024 * MIB;

pub(super) fn default_vram_budget_percent() -> u8 {
    std::env::var("ANIMA_VRAM_BUDGET_PERCENT")
        .ok()
        .and_then(|v| v.trim().parse::<u8>().ok())
        .map(|p| p.clamp(MIN_VRAM_BUDGET_PERCENT, MAX_VRAM_BUDGET_PERCENT))
        .unwrap_or(DEFAULT_VRAM_BUDGET_PERCENT)
}

pub(super) fn default_vram_strategy() -> VramStrategy {
    match std::env::var("ANIMA_VRAM_STRATEGY")
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "high" | "highvram" => VramStrategy::HighVram,
        "low" | "lowvram" => VramStrategy::LowVram,
        "normal" | "normalvram" => VramStrategy::NormalVram,
        "auto" | "budget" | "autobudget" => VramStrategy::AutoBudget,
        _ => VramStrategy::AutoBudget,
    }
}

pub(crate) fn compute_budget_headroom(free: usize, total: usize, budget_percent: u8) -> usize {
    if total == 0 {
        return 0;
    }
    let pct = budget_percent.clamp(MIN_VRAM_BUDGET_PERCENT, MAX_VRAM_BUDGET_PERCENT) as u128;
    let target_cap = ((total as u128) * pct / 100) as usize;
    let used = total.saturating_sub(free);
    target_cap.saturating_sub(used).min(free)
}

pub(crate) fn estimate_sampler_peak_bytes(
    width: usize,
    height: usize,
    batched_cfg: bool,
    use_cuda_graph: bool,
    has_step_cache: bool,
) -> usize {
    let scale = (width.saturating_mul(height) as f64 / (1024.0 * 1024.0)).max(0.25);
    let base_runtime = 384 * MIB;
    let per_batch_act = ((448 * MIB) as f64 * scale) as usize;
    let batch_mult = if batched_cfg { 2 } else { 1 };
    let graph_overhead = if use_cuda_graph {
        ((384 * MIB) as f64 * scale.sqrt()) as usize
    } else {
        0
    };
    let cache_overhead = if has_step_cache {
        ((192 * MIB) as f64 * scale * batch_mult as f64) as usize
    } else {
        0
    };
    base_runtime + per_batch_act * batch_mult + graph_overhead + cache_overhead
}

pub(crate) fn estimate_vae_decode_peak_bytes(width: usize, height: usize) -> usize {
    let scale = (width.saturating_mul(height) as f64 / (1024.0 * 1024.0)).max(0.25);
    if anima_models::cudnn_available() {
        256 * MIB + ((1280 * MIB) as f64 * scale) as usize
    } else {
        // Candle NCHW Conv2d fallback (im2col) uses substantially more peak VRAM than cuDNN NHWC.
        512 * MIB + ((4096 * MIB) as f64 * scale) as usize
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AutoSamplerPlan {
    pub(crate) use_cuda_graph: bool,
    pub(crate) batched_cfg: bool,
    pub(crate) estimated_peak_bytes: usize,
}

pub(crate) fn plan_auto_sampler_options(
    budget_free_bytes: usize,
    width: usize,
    height: usize,
    want_cuda_graph: bool,
    want_batched_cfg: bool,
    has_step_cache: bool,
) -> AutoSamplerPlan {
    let peak_full = estimate_sampler_peak_bytes(
        width,
        height,
        want_batched_cfg,
        want_cuda_graph,
        has_step_cache,
    );
    if peak_full <= budget_free_bytes {
        return AutoSamplerPlan {
            use_cuda_graph: want_cuda_graph,
            batched_cfg: want_batched_cfg,
            estimated_peak_bytes: peak_full,
        };
    }

    if want_cuda_graph {
        let peak_no_graph =
            estimate_sampler_peak_bytes(width, height, want_batched_cfg, false, has_step_cache);
        if peak_no_graph <= budget_free_bytes {
            return AutoSamplerPlan {
                use_cuda_graph: false,
                batched_cfg: want_batched_cfg,
                estimated_peak_bytes: peak_no_graph,
            };
        }
    }

    let peak_min = estimate_sampler_peak_bytes(width, height, false, false, has_step_cache);
    AutoSamplerPlan {
        use_cuda_graph: false,
        batched_cfg: false,
        estimated_peak_bytes: peak_min,
    }
}

fn apply_sampler_plan(
    label: &str,
    avail_bytes: usize,
    width: usize,
    height: usize,
    has_step_cache: bool,
    base_opts: &mut SamplerOptions,
) {
    let plan = plan_auto_sampler_options(
        avail_bytes,
        width,
        height,
        base_opts.use_cuda_graph,
        base_opts.batched_cfg,
        has_step_cache,
    );
    if plan.use_cuda_graph != base_opts.use_cuda_graph || plan.batched_cfg != base_opts.batched_cfg
    {
        tracing::info!(
            avail_mb = avail_bytes / MIB,
            est_peak_mb = plan.estimated_peak_bytes / MIB,
            use_cuda_graph = plan.use_cuda_graph,
            batched_cfg = plan.batched_cfg,
            "{label}: adjusted KSampler options to fit VRAM budget"
        );
        base_opts.use_cuda_graph = plan.use_cuda_graph;
        base_opts.batched_cfg = plan.batched_cfg;
    }
}

pub(super) fn prepare_sampler_vram_options(
    pool: &ModelPool,
    dit_lock: &LoadedDit,
    device: &Device,
    lw: usize,
    lh: usize,
    base_opts: &mut SamplerOptions,
) -> Result<()> {
    let (width, height) = (lw * 8, lh * 8);
    if device.is_cuda() {
        let has_step_cache = base_opts.fbcache.is_some() || base_opts.teacache.is_some();
        match pool.vram_strategy() {
            VramStrategy::AutoBudget => {
                let peak = estimate_sampler_peak_bytes(
                    width,
                    height,
                    base_opts.batched_cfg,
                    base_opts.use_cuda_graph,
                    has_step_cache,
                );
                pool.ensure_dit_ready_with_peak(dit_lock, device, peak)?;
                if let Some(budget_free) = pool.budget_free_vram_bytes() {
                    apply_sampler_plan(
                        "AutoBudget",
                        budget_free,
                        width,
                        height,
                        has_step_cache,
                        base_opts,
                    );
                }
                return Ok(());
            }
            VramStrategy::LowVram => {
                base_opts.batched_cfg = false;
                let peak = estimate_sampler_peak_bytes(
                    width,
                    height,
                    false,
                    base_opts.use_cuda_graph,
                    has_step_cache,
                );
                pool.ensure_dit_ready_with_peak(dit_lock, device, peak)?;
                if let Some(free) = ModelPool::free_vram_bytes() {
                    apply_sampler_plan("LowVram", free, width, height, has_step_cache, base_opts);
                }
                return Ok(());
            }
            VramStrategy::NormalVram => {
                let peak = estimate_sampler_peak_bytes(
                    width,
                    height,
                    base_opts.batched_cfg,
                    base_opts.use_cuda_graph,
                    has_step_cache,
                );
                pool.ensure_dit_ready_with_peak(dit_lock, device, peak)?;
                if let Some(free) = ModelPool::free_vram_bytes() {
                    apply_sampler_plan(
                        "NormalVram",
                        free,
                        width,
                        height,
                        has_step_cache,
                        base_opts,
                    );
                }
                return Ok(());
            }
            VramStrategy::HighVram => {}
        }
    }
    pool.ensure_dit_ready(dit_lock, device)?;
    if base_opts.use_cuda_graph
        && device.is_cuda()
        && let Ok((free, total)) = anima_models::cuda_mem_info()
        && total > 0
        && free < 512 * MIB
    {
        tracing::warn!(
            free_mb = free / MIB,
            total_mb = total / MIB,
            "low free VRAM (< 512 MiB) before KSampler; disabling CUDA Graph for this run"
        );
        base_opts.use_cuda_graph = false;
    }
    Ok(())
}

pub(super) fn resolve_vae_tiling(
    pool: &ModelPool,
    lw: usize,
    lh: usize,
    explicit_tiled: bool,
) -> Option<TilingConfig> {
    let (width, height) = (lw * 8, lh * 8);
    if explicit_tiled || height > 1536 || width > 1536 {
        return Some(TilingConfig::default());
    }
    let peak = estimate_vae_decode_peak_bytes(width, height);
    let enable = match pool.vram_strategy() {
        VramStrategy::AutoBudget => pool.budget_free_vram_bytes().is_some_and(|avail| {
            let need = avail < peak;
            if need {
                tracing::info!(
                    budget_free_mb = avail / MIB,
                    est_peak_mb = peak / MIB,
                    width,
                    height,
                    "AutoBudget: enabling tiled VAE decode to fit VRAM budget"
                );
            }
            need
        }),
        VramStrategy::LowVram => {
            let need = height > 512 || width > 512;
            if need {
                tracing::info!(
                    width,
                    height,
                    "LowVram: enabling tiled VAE decode to bound activation VRAM"
                );
            }
            need
        }
        VramStrategy::NormalVram => ModelPool::free_vram_bytes().is_some_and(|free| {
            let need = free < peak;
            if need {
                tracing::info!(
                    free_mb = free / MIB,
                    est_peak_mb = peak / MIB,
                    width,
                    height,
                    "NormalVram: enabling tiled VAE decode to fit free VRAM"
                );
            }
            need
        }),
        VramStrategy::HighVram => false,
    };
    enable.then(TilingConfig::default)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_budget_headroom_caps_to_percent_and_free() {
        let total = 16 * 1024 * MIB;
        let free = 12 * 1024 * MIB;
        let expected = ((total as u128) * 85 / 100) as usize - 4 * 1024 * MIB;
        assert_eq!(compute_budget_headroom(free, total, 85), expected);

        let tight_free = 2 * 1024 * MIB;
        assert_eq!(compute_budget_headroom(tight_free, total, 85), 0);

        assert_eq!(
            compute_budget_headroom(total, total, 10),
            compute_budget_headroom(total, total, MIN_VRAM_BUDGET_PERCENT)
        );
        assert_eq!(
            compute_budget_headroom(total, total, 100),
            compute_budget_headroom(total, total, MAX_VRAM_BUDGET_PERCENT)
        );
        assert_eq!(compute_budget_headroom(0, 0, 85), 0);
    }

    #[test]
    fn plan_auto_sampler_options_downgrades_gracefully() {
        let full = estimate_sampler_peak_bytes(1024, 1024, true, true, false);
        let no_graph = estimate_sampler_peak_bytes(1024, 1024, true, false, false);
        let min_peak = estimate_sampler_peak_bytes(1024, 1024, false, false, false);
        assert!(full > no_graph && no_graph > min_peak);

        let p_full = plan_auto_sampler_options(full + MIB, 1024, 1024, true, true, false);
        assert!(p_full.use_cuda_graph && p_full.batched_cfg);

        let p_no_graph = plan_auto_sampler_options(no_graph, 1024, 1024, true, true, false);
        assert!(!p_no_graph.use_cuda_graph && p_no_graph.batched_cfg);

        let p_min =
            plan_auto_sampler_options(no_graph.saturating_sub(1), 1024, 1024, true, true, false);
        assert!(!p_min.use_cuda_graph && !p_min.batched_cfg);

        // LowVram path: want_batched_cfg = false stays false and only toggles use_cuda_graph.
        let b1_graph = estimate_sampler_peak_bytes(1024, 1024, false, true, false);
        let b1_no_graph = estimate_sampler_peak_bytes(1024, 1024, false, false, false);
        assert!(b1_graph > b1_no_graph);

        let p_low_full = plan_auto_sampler_options(b1_graph + MIB, 1024, 1024, true, false, false);
        assert!(p_low_full.use_cuda_graph && !p_low_full.batched_cfg);

        let p_low_downgraded =
            plan_auto_sampler_options(b1_graph.saturating_sub(1), 1024, 1024, true, false, false);
        assert!(!p_low_downgraded.use_cuda_graph && !p_low_downgraded.batched_cfg);
    }
}
