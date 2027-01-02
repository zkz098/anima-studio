use anima_core::ConditioningEntry;
use anyhow::{Result, bail};
use candle_core::{DType, Device, Tensor};

use crate::anima::sampler::{
    MaskedBlend, SamplerKind, integrate_flow_matching_masked, integrate_flow_matching_with_seed,
};
use crate::common::{FlowMatchingSchedule, SchedulerKind};
use crate::flux3::Flux3DiT;
use crate::moss::seeded_moss_latent;

/// Options controlling FLUX 3 Image Klein flow-matching sampling.
#[derive(Debug, Clone)]
pub struct Flux3SamplerOptions {
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub cfg: f32,
    /// Reference timestep shift from ComfyUI `Flux3.sampling_settings` (`1.93586 = exp(ln(6.93))` -> wait: ComfyUI sets `shift = 1.93586`).
    pub shift: f32,
    pub seed: u64,
    pub sampler: SamplerKind,
    pub scheduler: SchedulerKind,
    /// Optional FLUX.2-encoded reference latents `[1, 128, rH, rW]`.
    pub ref_latents: Vec<Tensor>,
    pub denoise: f32,
    pub init_latent: Option<Tensor>,
    pub noise_mask: Option<Tensor>,
}

impl Default for Flux3SamplerOptions {
    fn default() -> Self {
        Self {
            width: 1024,
            height: 1024,
            steps: 28,
            cfg: 4.0,
            shift: 1.93586,
            seed: 42,
            sampler: SamplerKind::Euler,
            scheduler: SchedulerKind::Simple,
            ref_latents: Vec::new(),
            denoise: 1.0,
            init_latent: None,
            noise_mask: None,
        }
    }
}

fn find_next_sigma(sigmas: &[f32], cur: f32) -> f32 {
    let mut best_i = 0usize;
    let mut best_d = f32::INFINITY;
    for (i, &s) in sigmas.iter().enumerate() {
        let d = (s - cur).abs();
        if d < best_d {
            best_d = d;
            best_i = i;
        }
    }
    sigmas[(best_i + 1).min(sigmas.len() - 1)]
}

/// Sample a `[1, 128, H/16, W/16]` latent using `Flux3DiT` with flow matching.
pub fn sample_flux3_flow_matching<F>(
    dit: &Flux3DiT,
    positive: &ConditioningEntry,
    negative: Option<&ConditioningEntry>,
    opts: &Flux3SamplerOptions,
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
        bail!("FLUX 3 sampling requires at least 1 step");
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
    let refs: Vec<Tensor> = opts
        .ref_latents
        .iter()
        .map(|r| {
            r.to_device(device)?
                .to_dtype(dtype)
                .map_err(anyhow::Error::from)
        })
        .collect::<Result<Vec<_>>>()?;

    let use_cfg = neg_ctx.is_some() && (opts.cfg - 1.0).abs() > 1e-4;
    let prep_pos = if !dit.is_flow_map() {
        Some(dit.preprocess_conds(&pos_ctx, &refs, None)?)
    } else {
        None
    };
    let prep_neg = if !dit.is_flow_map() && use_cfg {
        neg_ctx
            .as_ref()
            .map(|nc| dit.preprocess_conds(nc, &refs, None))
            .transpose()?
    } else {
        None
    };

    let sigmas_ref = sigmas.clone();
    let mut eval_v = |x_cur: &Tensor, sigma_val: f32, _step_idx: usize| -> Result<Tensor> {
        let t = Tensor::from_slice(&[sigma_val], (1,), device)?.to_dtype(DType::F32)?;
        let target_t = dit
            .is_flow_map()
            .then(|| {
                let ns = find_next_sigma(&sigmas_ref, sigma_val);
                Tensor::from_slice(&[ns], (1,), device)
            })
            .transpose()?;
        let x_m = x_cur.to_dtype(dtype)?;
        let v_pos = dit.forward_flux3(
            &x_m,
            &t,
            target_t.as_ref(),
            &pos_ctx,
            &refs,
            prep_pos.as_ref(),
        )?;
        if use_cfg && let Some(neg_c) = &neg_ctx {
            let v_neg =
                dit.forward_flux3(&x_m, &t, target_t.as_ref(), neg_c, &refs, prep_neg.as_ref())?;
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
