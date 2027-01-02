use anyhow::Result;
use candle_core::{DType, Tensor};

use crate::anima::{FBCacheConfig, TeaCacheConfig};
use crate::moss::MossImageDiT;

/// Relative L1 difference `sum(|a - b|) / sum(|b|)`.
/// Uses the fused CUDA BF16 reduction kernel when running on GPU.
pub(crate) fn rel_l1_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
    #[cfg(feature = "cuda")]
    if a.device().is_cuda()
        && a.dtype() == DType::BF16
        && b.dtype() == DType::BF16
        && anima_cuda_ops::cuda_available()
    {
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

#[derive(Default)]
struct TeaDecision {
    has_cache: bool,
    accumulated_dist: f32,
    consecutive_skips: usize,
}

impl TeaDecision {
    fn decide(&mut self, cfg: TeaCacheConfig, eligible: bool, raw_rel_l1: f32) -> bool {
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

    fn record_compute(&mut self) {
        self.has_cache = true;
        self.accumulated_dist = 0.0;
        self.consecutive_skips = 0;
    }
}

#[derive(Default)]
struct MossTeaBranch {
    prev_mod_inp: Option<Tensor>,
    cached_residual: Option<Tensor>,
    decision: TeaDecision,
    hits: usize,
    evals: usize,
}

impl MossTeaBranch {
    #[allow(clippy::too_many_arguments)]
    fn eval(
        &mut self,
        dit: &MossImageDiT,
        x: &Tensor,
        t: &Tensor,
        ctx: &Tensor,
        skip_layers: &[usize],
        cfg: TeaCacheConfig,
        eligible: bool,
    ) -> Result<Tensor> {
        self.evals += 1;
        let prep = dit.prepare_forward(x, t, ctx)?;
        let mod_inp = dit.teacache_probe(&prep)?.contiguous()?;
        let is_hit = match self.prev_mod_inp.replace(mod_inp.clone()) {
            Some(prev) => {
                let raw = rel_l1_diff(&mod_inp, &prev)?;
                self.decision.decide(cfg, eligible, raw)
            }
            None => false,
        };
        if is_hit && let Some(res) = self.cached_residual.as_ref() {
            self.hits += 1;
            return dit.finish_forward(&(&prep.h_in + res)?, &prep);
        }
        let h_last =
            dit.run_block_range(&prep.h_in, &prep, 0..dit.total_block_count(), skip_layers)?;
        self.cached_residual = Some((&h_last - &prep.h_in)?);
        self.decision.record_compute();
        dit.finish_forward(&h_last, &prep)
    }
}

#[derive(Default)]
struct FbDecision {
    has_cache: bool,
    consecutive_skips: usize,
}

impl FbDecision {
    fn decide(&mut self, cfg: FBCacheConfig, eligible: bool, rel_l1: f32) -> bool {
        if !self.has_cache || !eligible {
            return false;
        }
        let max_skip_ok =
            cfg.max_consecutive_skips == 0 || self.consecutive_skips < cfg.max_consecutive_skips;
        if max_skip_ok && rel_l1 < cfg.threshold {
            self.consecutive_skips += 1;
            return true;
        }
        false
    }

    fn record_compute(&mut self) {
        self.has_cache = true;
        self.consecutive_skips = 0;
    }
}

#[derive(Default)]
struct MossFbBranch {
    prev_r0: Option<Tensor>,
    cached_body: Option<Tensor>,
    decision: FbDecision,
    hits: usize,
    evals: usize,
}

impl MossFbBranch {
    #[allow(clippy::too_many_arguments)]
    fn eval(
        &mut self,
        dit: &MossImageDiT,
        x: &Tensor,
        t: &Tensor,
        ctx: &Tensor,
        skip_layers: &[usize],
        cfg: FBCacheConfig,
        eligible: bool,
    ) -> Result<Tensor> {
        self.evals += 1;
        let prep = dit.prepare_forward(x, t, ctx)?;
        let h0 = dit.run_block_range(&prep.h_in, &prep, 0..1, skip_layers)?;
        let r0 = (&h0 - &prep.h_in)?.contiguous()?;
        let is_hit = match self.prev_r0.as_ref() {
            Some(prev) => {
                let diff = rel_l1_diff(&r0, prev)?;
                self.decision.decide(cfg, eligible, diff)
            }
            None => false,
        };
        if is_hit && let Some(body) = self.cached_body.as_ref() {
            self.hits += 1;
            return dit.finish_forward(&(&h0 + body)?, &prep);
        }
        let h_last = dit.run_block_range(&h0, &prep, 1..dit.total_block_count(), skip_layers)?;
        self.cached_body = Some((&h_last - &h0)?);
        self.prev_r0 = Some(r0);
        self.decision.record_compute();
        dit.finish_forward(&h_last, &prep)
    }
}

enum MossCacheMode {
    None,
    Tea {
        cfg: TeaCacheConfig,
        pos: MossTeaBranch,
        neg: MossTeaBranch,
    },
    Fb {
        cfg: FBCacheConfig,
        pos: MossFbBranch,
        neg: MossFbBranch,
    },
}

/// Independent per-branch (pos / neg) step-residual cache for `MossImageDiT`.
/// Positive and negative branches maintain separate slots because MOSS RoPE encodes
/// each prompt's exact token length and SLG skips layer 22 only on the negative branch.
pub(crate) struct MossStepCache {
    mode: MossCacheMode,
}

impl MossStepCache {
    pub(crate) fn new(fbcache: Option<FBCacheConfig>, teacache: Option<TeaCacheConfig>) -> Self {
        let mode = if let Some(cfg) = teacache
            && cfg.threshold > 0.0
        {
            MossCacheMode::Tea {
                cfg,
                pos: MossTeaBranch::default(),
                neg: MossTeaBranch::default(),
            }
        } else if let Some(cfg) = fbcache
            && cfg.threshold > 0.0
        {
            MossCacheMode::Fb {
                cfg,
                pos: MossFbBranch::default(),
                neg: MossFbBranch::default(),
            }
        } else {
            MossCacheMode::None
        };
        Self { mode }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_branch(
        &mut self,
        is_pos: bool,
        dit: &MossImageDiT,
        x: &Tensor,
        t: &Tensor,
        ctx: &Tensor,
        skip_layers: &[usize],
        step_idx: usize,
        total_steps: usize,
    ) -> Result<Tensor> {
        match &mut self.mode {
            MossCacheMode::None => dit.forward_image(x, t, ctx, skip_layers),
            MossCacheMode::Tea { cfg, pos, neg } => {
                let branch = if is_pos { pos } else { neg };
                let eligible = cfg.is_eligible(step_idx, total_steps);
                branch.eval(dit, x, t, ctx, skip_layers, *cfg, eligible)
            }
            MossCacheMode::Fb { cfg, pos, neg } => {
                let branch = if is_pos { pos } else { neg };
                let end = cfg
                    .end_step
                    .unwrap_or_else(|| total_steps.saturating_sub(1));
                let eligible = step_idx >= cfg.start_step && step_idx < end;
                branch.eval(dit, x, t, ctx, skip_layers, *cfg, eligible)
            }
        }
    }

    /// Returns `(hits, total_evals)` when caching is enabled.
    pub(crate) fn summary(&self) -> Option<(usize, usize)> {
        match &self.mode {
            MossCacheMode::None => None,
            MossCacheMode::Tea { pos, neg, .. } => {
                Some((pos.hits + neg.hits, pos.evals + neg.evals))
            }
            MossCacheMode::Fb { pos, neg, .. } => {
                Some((pos.hits + neg.hits, pos.evals + neg.evals))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn rel_l1_diff_cpu_matches_formula() -> Result<()> {
        let a = Tensor::from_slice(&[1.0f32, 3.0, -2.0], (3,), &Device::Cpu)?;
        let b = Tensor::from_slice(&[1.0f32, 1.0, -2.0], (3,), &Device::Cpu)?;
        let d = rel_l1_diff(&a, &b)?;
        // sum(|a-b|) = 2.0, sum(|b|) = 4.0
        assert!((d - 0.5).abs() < 1e-6, "got {d}");
        Ok(())
    }

    #[test]
    fn moss_tea_decision_tracks_accumulation_and_skip_limit() {
        let mut cfg = TeaCacheConfig::identity(0.25);
        cfg.max_consecutive_skips = 2;
        let mut d = TeaDecision::default();

        assert!(!d.decide(cfg, true, 0.0));
        d.record_compute();
        assert!(d.decide(cfg, true, 0.10));
        assert!(d.decide(cfg, true, 0.10));
        assert!(!d.decide(cfg, true, 0.01));
        d.record_compute();
        assert!(!d.decide(cfg, false, 0.0));
        d.record_compute();
        assert!(!d.decide(cfg, true, 0.30));
    }

    #[test]
    fn moss_fb_decision_tracks_threshold_and_skip_limit() {
        let cfg = FBCacheConfig {
            threshold: 0.1,
            start_step: 1,
            end_step: None,
            max_consecutive_skips: 2,
        };
        let mut d = FbDecision::default();

        assert!(!d.decide(cfg, true, 0.0));
        d.record_compute();
        assert!(d.decide(cfg, true, 0.05));
        assert!(d.decide(cfg, true, 0.09));
        assert!(!d.decide(cfg, true, 0.01));
        d.record_compute();
        assert!(!d.decide(cfg, true, 0.12));
        assert!(!d.decide(cfg, false, 0.01));
    }
}
