use anima_core::ConditioningEntry;
use anyhow::{Result, bail};
use candle_core::{DType, Device, Tensor};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};

use crate::anima::sampler::{
    MaskedBlend, SamplerKind, integrate_flow_matching_masked, integrate_flow_matching_with_seed,
};
use crate::common::{FlowMatchingSchedule, SchedulerKind};
use crate::zimage::ZImageDiT;

/// Options controlling Z-Image / Z-Image-Turbo flow-matching sampling.
#[derive(Debug, Clone)]
pub struct ZImageSamplerOptions {
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub cfg: f32,
    /// Reference timestep shift from ComfyUI `ZImage.sampling_settings` (`3.0`).
    pub shift: f32,
    pub seed: u64,
    pub sampler: SamplerKind,
    pub scheduler: SchedulerKind,
    pub denoise: f32,
    pub init_latent: Option<Tensor>,
    pub noise_mask: Option<Tensor>,
}

impl Default for ZImageSamplerOptions {
    fn default() -> Self {
        Self {
            width: 1024,
            height: 1024,
            steps: 8,
            cfg: 1.0,
            shift: 3.0,
            seed: 42,
            sampler: SamplerKind::Euler,
            scheduler: SchedulerKind::Simple,
            denoise: 1.0,
            init_latent: None,
            noise_mask: None,
        }
    }
}

/// Generate deterministic seeded Gaussian latent `[1, 16, H/8, W/8]`.
pub fn seeded_zimage_latent(
    width: usize,
    height: usize,
    seed: u64,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let lh = (height / 8).max(1);
    let lw = (width / 8).max(1);
    let count = 16 * lh * lw;
    let mut rng = StdRng::seed_from_u64(seed);
    let data: Vec<f32> = (0..count)
        .map(|_| StandardNormal.sample(&mut rng))
        .collect();
    Ok(Tensor::from_vec(data, (1, 16, lh, lw), device)?.to_dtype(dtype)?)
}

/// Sample a `[1, 16, H/8, W/8]` latent using `ZImageDiT` with flow matching.
pub fn sample_zimage_flow_matching<F>(
    dit: &ZImageDiT,
    positive: &ConditioningEntry,
    negative: Option<&ConditioningEntry>,
    opts: &ZImageSamplerOptions,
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
        bail!("Z-Image sampling requires at least 1 step");
    }

    let noise = seeded_zimage_latent(opts.width, opts.height, opts.seed, device, dtype)?;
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
            Ok(MaskedBlend {
                clean: init.to_device(device)?.to_dtype(DType::F32)?,
                noise: noise.to_dtype(DType::F32)?,
                mask: m,
                inv_mask,
            })
        })
        .transpose()?;

    let pos_ctx = positive.embeds.to_device(device)?.to_dtype(dtype)?;
    let neg_ctx = negative
        .map(|n| n.embeds.to_device(device)?.to_dtype(dtype))
        .transpose()?;
    let use_cfg = neg_ctx.is_some() && (opts.cfg - 1.0).abs() > 1e-4;
    let pos_prep = dit.prepare_cap(&pos_ctx)?;
    let neg_prep = if use_cfg {
        neg_ctx.as_ref().map(|c| dit.prepare_cap(c)).transpose()?
    } else {
        None
    };

    let mut eval_v = |x_cur: &Tensor, sigma_val: f32, _step_idx: usize| -> Result<Tensor> {
        let t = Tensor::from_slice(&[sigma_val], (1,), device)?.to_dtype(DType::F32)?;
        let x_m = x_cur.to_dtype(dtype)?;
        let v_pos = dit.forward_zimage_prepared(&x_m, &t, &pos_prep)?;
        if use_cfg && let Some(neg_p) = &neg_prep {
            let v_neg = dit.forward_zimage_prepared(&x_m, &t, neg_p)?;
            let diff = (&v_pos - &v_neg)?;
            let guided = (&v_neg + (diff * (opts.cfg as f64))?)?;
            return Ok(guided.to_dtype(DType::F32)?);
        }
        Ok(v_pos.to_dtype(DType::F32)?)
    };

    if let Some(blend) = masked_blend.as_ref() {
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
    }
}
