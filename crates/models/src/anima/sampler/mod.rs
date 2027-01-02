mod teacache_calib;

pub use teacache_calib::*;

use std::str::FromStr;

use anima_tensor::Tensor;
use anyhow::{Result, bail};

use crate::common::SchedulerKind;

/// Supported flow-matching ODE/SDE samplers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SamplerKind {
    Euler,
    EulerAncestral,
    Heun,
    #[default]
    DpmPlusPlus2M,
    DpmPlusPlus2MSde,
    UniPC,
}

impl FromStr for SamplerKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().replace('-', "_").as_str() {
            "euler" => Ok(Self::Euler),
            "euler_a" | "euler_ancestral" => Ok(Self::EulerAncestral),
            "heun" => Ok(Self::Heun),
            "dpmpp_2m" | "dpmpp2m" | "dpm++" | "dpm_2m" => Ok(Self::DpmPlusPlus2M),
            "dpmpp_2m_sde" | "dpmpp2m_sde" => Ok(Self::DpmPlusPlus2MSde),
            "unipc" | "uni_pc" => Ok(Self::UniPC),
            other => bail!(
                "unknown sampler `{other}` (expected euler, euler_a, heun, dpmpp_2m, dpmpp_2m_sde, or unipc)"
            ),
        }
    }
}

/// Default 4th-order polynomial coefficients `[c4, c3, c2, c1, c0]` (Horner order)
/// for Anima 2B DiT TeaCache distance rescaling.
pub const ANIMA_2B_TEACACHE_COEFFS: [f32; 5] = [
    -4.238_545e1,
    2.689_656e1,
    -1.153_625e0,
    -3.769_351e-1,
    5.726_523e-2,
];

/// Default 4th-order polynomial coefficients `[c4, c3, c2, c1, c0]` (Horner order)
/// for Anima 2.9B (40-block) DiT TeaCache distance rescaling.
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
    pub threshold: f32,
    pub coefficients: [f32; 5],
    pub start_step: usize,
    pub end_step: Option<usize>,
    pub max_consecutive_skips: usize,
}

impl TeaCacheConfig {
    pub fn new(threshold: f32) -> Self {
        Self::with_coefficients(threshold, ANIMA_2B_TEACACHE_COEFFS)
    }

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

    pub fn is_eligible(&self, step_idx: usize, total_steps: usize) -> bool {
        let end = self
            .end_step
            .unwrap_or_else(|| total_steps.saturating_sub(1));
        step_idx >= self.start_step && step_idx < end
    }
}

/// Configuration for First-Block Cache (FBCache) acceleration.
#[derive(Debug, Clone, Copy)]
pub struct FBCacheConfig {
    pub threshold: f32,
    pub start_step: usize,
    pub end_step: Option<usize>,
    pub max_consecutive_skips: usize,
}

impl FBCacheConfig {
    pub fn new(threshold: f32) -> Self {
        Self {
            threshold,
            start_step: 1,
            end_step: None,
            max_consecutive_skips: 2,
        }
    }
}

/// Options controlling flow-matching sampling for Anima.
#[derive(Clone)]
pub struct SamplerOptions {
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub cfg: f32,
    pub shift: f32,
    pub seed: u64,
    pub sampler: SamplerKind,
    pub scheduler: SchedulerKind,
    pub batched_cfg: bool,
    pub use_cuda_graph: bool,
    pub cfg_start_percent: f32,
    pub cfg_end_percent: f32,
    pub fbcache: Option<FBCacheConfig>,
    pub teacache: Option<TeaCacheConfig>,
    pub denoise: f32,
    pub init_latent: Option<Tensor>,
    pub noise_mask: Option<Tensor>,
}

impl Default for SamplerOptions {
    fn default() -> Self {
        Self {
            width: 1024,
            height: 1024,
            steps: 24,
            cfg: 4.5,
            shift: 3.0,
            seed: 42,
            sampler: SamplerKind::DpmPlusPlus2M,
            scheduler: SchedulerKind::Simple,
            batched_cfg: true,
            use_cuda_graph: true,
            cfg_start_percent: 0.0,
            cfg_end_percent: 1.0,
            fbcache: None,
            teacache: None,
            denoise: 1.0,
            init_latent: None,
            noise_mask: None,
        }
    }
}

/// Compute the active sigma schedule slice for img2img / inpainting denoising strength.
pub fn slice_sigmas_for_denoise(sigmas: &[f32], denoise: f32, has_init: bool) -> &[f32] {
    if !has_init {
        return sigmas;
    }
    let d = denoise.clamp(0.0, 1.0);
    if d >= 1.0 - 1e-6 {
        return sigmas;
    }
    let full_steps = sigmas.len().saturating_sub(1);
    if full_steps == 0 {
        return sigmas;
    }
    let start_idx = ((1.0 - d) * full_steps as f32).floor().max(0.0) as usize;
    let clamped = start_idx.min(full_steps.saturating_sub(1));
    &sigmas[clamped..]
}
