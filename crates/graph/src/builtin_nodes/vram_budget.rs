use anima_core::{
    DEFAULT_VRAM_BUDGET_PERCENT, MAX_VRAM_BUDGET_PERCENT, MIN_VRAM_BUDGET_PERCENT, VramStrategy,
};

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
    256 * MIB + ((1280 * MIB) as f64 * scale) as usize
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
    }
}
