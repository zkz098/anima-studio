use anyhow::Result;
use candle_core::{DType, Tensor};

use crate::anima::{AnimaDiT, DiTRunCache};

/// Default 4th-order polynomial coefficients `[c4, c3, c2, c1, c0]` (Horner order)
/// for Anima 2B DiT TeaCache distance rescaling.
/// Calibrated on `miaomiaoRealskin_anima13.safetensors` (`1024x1024`, 24 steps, R^2 = 0.923, RMSE = 0.0189)
/// via `cargo run --release -p anima-models --features cuda --example calibrate_teacache`.
pub const ANIMA_2B_TEACACHE_COEFFS: [f32; 5] = [
    -4.238_545e1,
    2.689_656e1,
    -1.153_625e0,
    -3.769_351e-1,
    5.726_523e-2,
];

/// Default 4th-order polynomial coefficients `[c4, c3, c2, c1, c0]` (Horner order)
/// for Anima 2.9B (40-block) DiT TeaCache distance rescaling.
/// Calibrated on `MiaoMiao RealSkin _Anima2.9b_v1_n.safetensors` (`1024x1024`, 24 steps, R^2 = 0.856, RMSE = 0.0278)
/// via `cargo run --release -p anima-models --features cuda --example calibrate_teacache`.
pub const ANIMA_29B_TEACACHE_COEFFS: [f32; 5] = [
    -4.104_946e1,
    1.896_175e1,
    3.954_363e0,
    -1.289_178e0,
    1.063_786e-1,
];

/// Configuration for TeaCache (Timestep Embedding Aware Cache) acceleration.
#[derive(Debug, Clone, Copy)]
pub struct TeaCacheConfig {
    /// Accumulated rescaled relative L1 distance threshold below which blocks `0..N` are skipped.
    pub threshold: f32,
    /// 4th-order polynomial coefficients `[c4, c3, c2, c1, c0]` (Horner order).
    pub coefficients: [f32; 5],
    /// First step index eligible for skipping (default `1` so step 0 always populates cache).
    pub start_step: usize,
    /// Optional exclusive end step index (defaults to `total_steps.saturating_sub(1)`).
    pub end_step: Option<usize>,
    /// Maximum consecutive skips before forcing a full refresh (`0` = unlimited, default `3`).
    pub max_consecutive_skips: usize,
}

impl TeaCacheConfig {
    pub fn new(threshold: f32) -> Self {
        Self::with_coefficients(threshold, ANIMA_2B_TEACACHE_COEFFS)
    }

    /// Select calibrated coefficients matching the DiT depth (`>= 36` blocks -> 2.9B, otherwise 2B).
    pub fn for_num_blocks(threshold: f32, num_blocks: usize) -> Self {
        let coeffs = if num_blocks >= 36 {
            ANIMA_29B_TEACACHE_COEFFS
        } else {
            ANIMA_2B_TEACACHE_COEFFS
        };
        Self::with_coefficients(threshold, coeffs)
    }

    pub fn identity(threshold: f32) -> Self {
        Self::with_coefficients(threshold, [0.0, 0.0, 0.0, 1.0, 0.0])
    }

    pub fn with_coefficients(threshold: f32, coefficients: [f32; 5]) -> Self {
        Self {
            threshold,
            coefficients,
            start_step: 1,
            end_step: None,
            max_consecutive_skips: 3,
        }
    }

    /// Evaluate the 4th-order rescaling polynomial via Horner's method, clamped to `>= 0.0`.
    pub fn eval_poly(&self, rel_l1: f32) -> f32 {
        let [c4, c3, c2, c1, c0] = self.coefficients;
        let x = rel_l1;
        ((((c4 * x + c3) * x + c2) * x + c1) * x + c0).max(0.0)
    }

    pub fn is_eligible(&self, step_idx: usize, total_steps: usize) -> bool {
        let end = self
            .end_step
            .unwrap_or_else(|| total_steps.saturating_sub(1));
        step_idx >= self.start_step && step_idx < end
    }
}

/// Stateful accumulator deciding whether to reuse the cached full-block residual.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct TeaCacheTracker {
    pub(super) has_cache: bool,
    pub(super) accumulated_dist: f32,
    pub(super) consecutive_skips: usize,
}

impl TeaCacheTracker {
    /// Returns `true` on cache hit (skip blocks `0..N`), `false` on miss (compute full body).
    pub(super) fn decide(&mut self, cfg: TeaCacheConfig, eligible: bool, raw_rel_l1: f32) -> bool {
        if !self.has_cache {
            return false;
        }
        let max_skip_ok =
            cfg.max_consecutive_skips == 0 || self.consecutive_skips < cfg.max_consecutive_skips;
        if eligible && max_skip_ok {
            self.accumulated_dist += cfg.eval_poly(raw_rel_l1);
            if self.accumulated_dist < cfg.threshold {
                self.consecutive_skips += 1;
                return true;
            }
        }
        false
    }

    pub(super) fn record_full_compute(&mut self) {
        self.has_cache = true;
        self.accumulated_dist = 0.0;
        self.consecutive_skips = 0;
    }

    pub(super) fn on_batch_switch(&mut self) {
        self.accumulated_dist = 0.0;
        self.consecutive_skips = 0;
    }
}

/// Relative L1 difference `sum(|a - b|) / sum(|b|)` using fused CUDA BF16 kernel when available.
pub(super) fn rel_l1_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    if a.device().is_cuda() && a.dtype() == DType::BF16 && b.dtype() == DType::BF16 {
        return Ok(anima_cuda_ops::rel_l1_diff_bf16(a, b)?);
    }
    let diff = (a - b)?
        .abs()?
        .to_dtype(DType::F32)?
        .sum_all()?
        .to_scalar::<f32>()?;
    let denom = b
        .abs()?
        .to_dtype(DType::F32)?
        .sum_all()?
        .to_scalar::<f32>()?;
    Ok(if denom > 1e-6 {
        diff / denom
    } else if diff > 0.0 {
        1e30
    } else {
        0.0
    })
}

pub(super) struct EagerTeaCache {
    pub(super) prev_mod_inp: Tensor,
    pub(super) cached_residual: Tensor,
    pub(super) tracker: TeaCacheTracker,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_eager_teacache(
    dit: &AnimaDiT,
    dtype: DType,
    orig_dims: (usize, usize, usize),
    eager_tea: &mut Option<EagerTeaCache>,
    teacache_hits: &mut usize,
    x_b: &Tensor,
    t_b: &Tensor,
    ctx_b: &Tensor,
    rc: &DiTRunCache,
    tc_cfg: TeaCacheConfig,
    tc_eligible: bool,
) -> Result<Tensor> {
    let (orig_t, orig_h, orig_w) = orig_dims;
    let (h_in, mod_inp_b1, temb, lora) = dit.forward_video_teacache_head_cached(x_b, t_b, rc)?;
    let mod_inp_c = mod_inp_b1.contiguous()?;

    let is_hit = match eager_tea.as_mut() {
        Some(tc) => {
            let raw_rel_l1 = rel_l1_diff(&mod_inp_c, &tc.prev_mod_inp)?;
            tc.prev_mod_inp = mod_inp_c.clone();
            tc.tracker.decide(tc_cfg, tc_eligible, raw_rel_l1)
        }
        None => false,
    };

    let h_last = if is_hit && let Some(tc) = eager_tea.as_ref() {
        *teacache_hits += 1;
        (&h_in + &tc.cached_residual)?
    } else {
        let hl = dit.forward_video_all_blocks_cached(&h_in, &temb, &lora, ctx_b, rc)?;
        let res = (&hl - &h_in)?;
        let mut tracker = TeaCacheTracker::default();
        tracker.record_full_compute();
        *eager_tea = Some(EagerTeaCache {
            prev_mod_inp: mod_inp_c,
            cached_residual: res,
            tracker,
        });
        hl
    };

    Ok(dit.forward_video_tail_cached(&h_last, &temb, &lora, dtype, orig_t, orig_h, orig_w)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn teacache_poly_horner_and_non_negative_clamp() {
        // p(x) = 2x^4 - 3x^3 + x^2 - 0.5x + 1.0
        let cfg = TeaCacheConfig::with_coefficients(0.5, [2.0, -3.0, 1.0, -0.5, 1.0]);
        let x = 0.4f32;
        let expected = 2.0 * x.powi(4) - 3.0 * x.powi(3) + x.powi(2) - 0.5 * x + 1.0;
        assert!((cfg.eval_poly(x) - expected).abs() < 1e-6);

        // Negative result must clamp to 0.0
        let neg_cfg = TeaCacheConfig::with_coefficients(0.5, [0.0, 0.0, 0.0, -2.0, 0.1]);
        assert_eq!(neg_cfg.eval_poly(1.0), 0.0);
    }

    #[test]
    fn teacache_tracker_accumulates_skips_and_resets() {
        let mut cfg = TeaCacheConfig::identity(0.25);
        cfg.max_consecutive_skips = 2;
        let mut tracker = TeaCacheTracker::default();

        // Step 0 warmup: no cache yet -> miss
        assert!(!tracker.decide(cfg, true, 0.0));
        tracker.record_full_compute();
        assert!(tracker.has_cache);

        // Accumulate 0.10 (< 0.25) -> hit #1
        assert!(tracker.decide(cfg, true, 0.10));
        assert_eq!(tracker.consecutive_skips, 1);

        // Accumulate another 0.10 (0.20 < 0.25) -> hit #2
        assert!(tracker.decide(cfg, true, 0.10));
        assert_eq!(tracker.consecutive_skips, 2);

        // Max consecutive skips reached -> forced miss
        assert!(!tracker.decide(cfg, true, 0.01));
        tracker.record_full_compute();
        assert_eq!(tracker.consecutive_skips, 0);
        assert_eq!(tracker.accumulated_dist, 0.0);

        // Ineligible step (e.g. end_step) -> miss
        assert!(!tracker.decide(cfg, false, 0.0));
        tracker.record_full_compute();

        // Exceed threshold on single step -> miss
        assert!(!tracker.decide(cfg, true, 0.30));

        // Batch switch resets accumulator & skip count, preserves has_cache
        tracker.on_batch_switch();
        assert!(tracker.has_cache);
        assert_eq!(tracker.accumulated_dist, 0.0);
        assert_eq!(tracker.consecutive_skips, 0);
    }

    #[test]
    fn teacache_for_num_blocks_selects_2b_or_29b_coeffs() {
        let c2b = TeaCacheConfig::for_num_blocks(0.08, 28);
        assert_eq!(c2b.coefficients, ANIMA_2B_TEACACHE_COEFFS);
        let c29b = TeaCacheConfig::for_num_blocks(0.08, 40);
        assert_eq!(c29b.coefficients, ANIMA_29B_TEACACHE_COEFFS);
    }
}
