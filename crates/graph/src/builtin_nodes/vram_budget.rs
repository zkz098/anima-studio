use anima_core::{
    DEFAULT_VRAM_BUDGET_PERCENT, MAX_VRAM_BUDGET_PERCENT, MIN_VRAM_BUDGET_PERCENT, TilingConfig,
    VramStrategy,
};

use super::pool::ModelPool;

pub(super) const MIB: usize = 1024 * 1024;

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

pub(crate) fn estimate_vae_decode_peak_bytes(width: usize, height: usize) -> usize {
    let scale = (width.saturating_mul(height) as f64 / (1024.0 * 1024.0)).max(0.25);
    if anima_models::cudnn_available() {
        256 * MIB + ((1280 * MIB) as f64 * scale) as usize
    } else {
        512 * MIB + ((4096 * MIB) as f64 * scale) as usize
    }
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
}
