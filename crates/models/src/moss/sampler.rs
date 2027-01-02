use anima_core::ConditioningEntry;
use anyhow::{Result, bail};
use candle_core::{DType, Device, Tensor};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};

use crate::anima::sampler::{
    FBCacheConfig, MaskedBlend, SamplerKind, TeaCacheConfig, integrate_flow_matching_masked,
    integrate_flow_matching_with_seed,
};
use crate::common::{FlowMatchingSchedule, SchedulerKind};
use crate::moss::MossImageDiT;
use crate::moss::cache::MossStepCache;

/// Options controlling MOSS-Image flow-matching sampling.
#[derive(Debug, Clone)]
pub struct MossSamplerOptions {
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub cfg: f32,
    pub shift: f32,
    pub seed: u64,
    pub sampler: SamplerKind,
    pub scheduler: SchedulerKind,
    /// Optional Skip Layer Guidance layer index (e.g. `Some(22)` on the negative branch).
    pub slg_layer: Option<usize>,
    /// Optional First-Block Cache configuration (`None` disables caching).
    pub fbcache: Option<FBCacheConfig>,
    /// Optional TeaCache configuration (takes precedence over `fbcache`).
    pub teacache: Option<TeaCacheConfig>,
    /// Denoising strength in `[0.0, 1.0]`.
    pub denoise: f32,
    /// Optional clean initial latent `[1, 128, H/16, W/16]`.
    pub init_latent: Option<Tensor>,
    /// Optional noise mask `[1, 1, H/16, W/16]`.
    pub noise_mask: Option<Tensor>,
}

impl Default for MossSamplerOptions {
    fn default() -> Self {
        Self {
            width: 1024,
            height: 1024,
            steps: 28,
            cfg: 3.0,
            shift: 5.0,
            seed: 42,
            sampler: SamplerKind::Euler,
            scheduler: SchedulerKind::Simple,
            slg_layer: Some(22),
            fbcache: None,
            teacache: None,
            denoise: 1.0,
            init_latent: None,
            noise_mask: None,
        }
    }
}

/// Generate deterministic seeded Gaussian latent `[1, 128, H/16, W/16]`.
pub fn seeded_moss_latent(
    width: usize,
    height: usize,
    seed: u64,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let lh = (height / 16).max(1);
    let lw = (width / 16).max(1);
    let count = 128 * lh * lw;
    let mut rng = StdRng::seed_from_u64(seed);
    let data: Vec<f32> = (0..count)
        .map(|_| StandardNormal.sample(&mut rng))
        .collect();
    Ok(Tensor::from_vec(data, (1, 128, lh, lw), device)?.to_dtype(dtype)?)
}

/// Sample a `[1, 128, H/16, W/16]` latent using `MossImageDiT` with flow matching.
/// Positive and negative branches are evaluated separately because MOSS RoPE encodes the
/// exact sequence length of each prompt and SLG skips the specified layer only on uncond.
pub fn sample_moss_flow_matching<F>(
    dit: &MossImageDiT,
    positive: &ConditioningEntry,
    negative: Option<&ConditioningEntry>,
    opts: &MossSamplerOptions,
    device: &Device,
    dtype: DType,
    mut on_step: F,
) -> Result<Tensor>
where
    F: FnMut(usize, usize, f32, &Tensor) -> bool,
{
    let schedule = FlowMatchingSchedule::new(1.0, opts.shift);
    let full_sigmas = schedule.timesteps_with_scheduler(opts.steps, opts.scheduler);
    if full_sigmas.len() < 2 {
        bail!("MOSS sampling requires at least 1 step");
    }

    let noise = seeded_moss_latent(opts.width, opts.height, opts.seed, device, dtype)?;
    let (sigmas, x_init) = if let Some(init) = &opts.init_latent {
        let init_c = init.to_device(device)?.to_dtype(dtype)?;
        let denoise = opts.denoise.clamp(0.0, 1.0);
        if denoise <= 1e-6 {
            return Ok(init_c);
        }
        let start_idx = ((full_sigmas.len() - 1) as f32 * (1.0 - denoise)).round() as usize;
        let start_idx = start_idx.min(full_sigmas.len() - 2);
        let sigma0 = full_sigmas[start_idx] as f64;
        let blended = ((&noise * sigma0)? + (&init_c * (1.0 - sigma0))?)?;
        (full_sigmas[start_idx..].to_vec(), blended)
    } else {
        (full_sigmas, noise.clone())
    };

    let masked_blend = opts
        .noise_mask
        .as_ref()
        .zip(opts.init_latent.as_ref())
        .map(|(mask, init)| -> Result<MaskedBlend> {
            let m = mask.to_device(device)?.to_dtype(DType::F32)?;
            let inv_mask = (Tensor::ones_like(&m)? - &m)?;
            let clean = init.to_device(device)?.to_dtype(DType::F32)?;
            let noise_f32 = noise.to_dtype(DType::F32)?;
            Ok(MaskedBlend {
                clean,
                noise: noise_f32,
                mask: m,
                inv_mask,
            })
        })
        .transpose()?;

    let pos_ctx = positive.embeds.to_device(device)?.to_dtype(dtype)?;
    let neg_ctx = negative
        .map(|n| n.embeds.to_device(device)?.to_dtype(dtype))
        .transpose()?;
    let slg_vec: Vec<usize> = opts.slg_layer.into_iter().collect();
    let total_steps = sigmas.len().saturating_sub(1);
    let mut step_cache = MossStepCache::new(opts.fbcache, opts.teacache);

    let mut eval_v = |x_cur: &Tensor, sigma_val: f32, step_idx: usize| -> Result<Tensor> {
        let t = Tensor::from_slice(&[sigma_val], (1,), device)?.to_dtype(dtype)?;
        let x_m = x_cur.to_dtype(dtype)?;
        let v_pos =
            step_cache.eval_branch(true, dit, &x_m, &t, &pos_ctx, &[], step_idx, total_steps)?;
        if let Some(neg_c) = &neg_ctx
            && (opts.cfg - 1.0).abs() > 1e-4
        {
            let v_neg = step_cache.eval_branch(
                false,
                dit,
                &x_m,
                &t,
                neg_c,
                &slg_vec,
                step_idx,
                total_steps,
            )?;
            let diff = (&v_pos - &v_neg)?;
            let guided = (&v_neg + (diff * (opts.cfg as f64))?)?;
            return Ok(guided.to_dtype(DType::F32)?);
        }
        Ok(v_pos.to_dtype(DType::F32)?)
    };

    let result = if let Some(blend) = masked_blend.as_ref() {
        integrate_flow_matching_masked(
            x_init.to_dtype(DType::F32)?,
            &sigmas,
            opts.sampler,
            opts.seed,
            blend,
            &mut eval_v,
            |step, total, ips, x_cur| on_step(step, total, ips, x_cur),
        )
    } else {
        integrate_flow_matching_with_seed(
            x_init.to_dtype(DType::F32)?,
            &sigmas,
            opts.sampler,
            opts.seed,
            &mut eval_v,
            |step, total, ips, x_cur| on_step(step, total, ips, x_cur),
        )
    };
    if let Some((hits, total_evals)) = step_cache.summary()
        && hits > 0
    {
        #[cfg(feature = "cuda")]
        tracing::info!("MOSS step cache hits: {hits}/{total_evals}");
        #[cfg(not(feature = "cuda"))]
        let _ = (hits, total_evals);
    }
    result
}
