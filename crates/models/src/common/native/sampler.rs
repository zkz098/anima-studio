use std::time::Instant;

use anima_tensor::{DType, Device, Tensor};
use anyhow::{Result, bail};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};

use crate::common::{FlowMatchingSchedule, SchedulerKind};

/// Zero-Candle ODE solver selection (kept in `common` to preserve module DAG order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NativeSamplerKind {
    #[default]
    Euler,
    DpmPlusPlus2M,
    Heun,
}

/// Zero-Candle deterministic Gaussian latent generator `[1, channels, lh, lw]`.
pub fn native_seeded_latent(
    channels: usize,
    lh: usize,
    lw: usize,
    seed: u64,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let count = channels * lh * lw;
    let mut rng = StdRng::seed_from_u64(seed);
    let data: Vec<f32> = (0..count)
        .map(|_| StandardNormal.sample(&mut rng))
        .collect();
    let t = Tensor::from_slice(&data, (1, channels, lh, lw), device)?;
    if dtype == DType::F32 {
        Ok(t)
    } else {
        Ok(t.to_dtype(dtype)?)
    }
}

/// Optional masked inpainting blend state for flow-matching sampling.
#[derive(Clone)]
pub struct NativeMaskedBlend {
    pub clean: Tensor,
    pub noise: Tensor,
    pub mask: Tensor,
    pub inv_mask: Tensor,
}

/// Shared options for zero-Candle flow-matching samplers (Z-Image, FLUX 3, MOSS).
#[derive(Clone)]
pub struct NativeSamplerOptions {
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub cfg: f32,
    pub shift: f32,
    pub seed: u64,
    pub sampler: NativeSamplerKind,
    pub scheduler: SchedulerKind,
    pub denoise: f32,
    pub init_latent: Option<Tensor>,
    pub noise_mask: Option<Tensor>,
    pub ref_latents: Vec<Tensor>,
    pub skip_layers: Vec<usize>,
}

impl Default for NativeSamplerOptions {
    fn default() -> Self {
        Self {
            width: 1024,
            height: 1024,
            steps: 8,
            cfg: 1.0,
            shift: 3.0,
            seed: 42,
            sampler: NativeSamplerKind::Euler,
            scheduler: SchedulerKind::Simple,
            denoise: 1.0,
            init_latent: None,
            noise_mask: None,
            ref_latents: Vec::new(),
            skip_layers: Vec::new(),
        }
    }
}

fn log_snr_step(sigma: f32, sigma_next: f32) -> f64 {
    if sigma > 1e-6 && sigma_next > 1e-6 {
        ((sigma as f64) / (sigma_next as f64)).ln()
    } else {
        0.0
    }
}

/// Prepare sigma schedule, initial latent (with optional img2img denoise), and optional mask blend.
pub fn prepare_native_flow_init(
    channels: usize,
    lh: usize,
    lw: usize,
    opts: &NativeSamplerOptions,
    device: &Device,
) -> Result<(Vec<f32>, Tensor, Option<NativeMaskedBlend>, bool)> {
    let schedule = FlowMatchingSchedule::new(1.0, opts.shift);
    let full_sigmas = schedule.timesteps_with_scheduler(opts.steps, opts.scheduler);
    if full_sigmas.len() < 2 {
        bail!("flow-matching sampling requires at least 1 step");
    }
    let noise = native_seeded_latent(channels, lh, lw, opts.seed, device, DType::F32)?;
    let (sigmas, x_init) = if let Some(init) = &opts.init_latent {
        let init_c = init.to_device(device)?.to_dtype(DType::F32)?;
        let denoise = opts.denoise.clamp(0.0, 1.0);
        if denoise <= 1e-6 {
            return Ok((full_sigmas, init_c, None, true));
        }
        let start_idx = ((full_sigmas.len() - 1) as f32 * (1.0 - denoise)).round() as usize;
        let start_idx = start_idx.min(full_sigmas.len() - 2);
        let sigma0 = full_sigmas[start_idx];
        let blended = noise
            .affine(sigma0, 0.0)?
            .add(&init_c.affine(1.0 - sigma0, 0.0)?)?;
        (full_sigmas[start_idx..].to_vec(), blended)
    } else {
        (full_sigmas, noise.clone())
    };
    let masked_blend = opts
        .noise_mask
        .as_ref()
        .zip(opts.init_latent.as_ref())
        .map(|(mask, init)| -> Result<NativeMaskedBlend> {
            let m = mask.to_device(device)?.to_dtype(DType::F32)?;
            let inv_mask = m.affine(-1.0, 1.0)?;
            Ok(NativeMaskedBlend {
                clean: init.to_device(device)?.to_dtype(DType::F32)?,
                noise: noise.clone(),
                mask: m,
                inv_mask,
            })
        })
        .transpose()?;
    Ok((sigmas, x_init, masked_blend, false))
}

/// Apply classifier-free guidance in F32: `v_neg + (v_pos - v_neg) * cfg`.
pub fn native_cfg_blend(v_pos: &Tensor, v_neg: &Tensor, cfg: f32) -> Result<Tensor> {
    let vp = v_pos.to_dtype(DType::F32)?;
    let vn = v_neg.to_dtype(DType::F32)?;
    let diff = vp.sub(&vn)?;
    Ok(vn.add(&diff.affine(cfg, 0.0)?)?)
}

/// Zero-Candle flow-matching ODE integrator running in F32 on GPU.
pub fn native_integrate_flow_matching<F, C>(
    x_init: Tensor,
    sigmas: &[f32],
    sampler: NativeSamplerKind,
    masked_blend: Option<&NativeMaskedBlend>,
    mut eval_v: F,
    mut on_step: C,
) -> Result<Tensor>
where
    F: FnMut(&Tensor, f32, usize) -> Result<Tensor>,
    C: FnMut(usize, usize, f32, &Tensor) -> bool,
{
    let total = sigmas.len().saturating_sub(1);
    let mut x = x_init.contiguous()?.to_dtype(DType::F32)?;
    let mut prev_x0: Option<Tensor> = None;
    let mut prev_h = 0.0f64;

    for step_idx in 0..total {
        let t0 = Instant::now();
        let sigma = sigmas[step_idx];
        let sigma_next = sigmas[step_idx + 1];
        let dt = sigma_next - sigma;

        let v = eval_v(&x, sigma, step_idx)?
            .contiguous()?
            .to_dtype(DType::F32)?;
        x = match sampler {
            NativeSamplerKind::Euler => {
                anima_cuda_ops::native::euler_step_f32_v(&x, &v, dt)?;
                x
            }
            NativeSamplerKind::DpmPlusPlus2M => {
                let h = log_snr_step(sigma, sigma_next);
                let ratio = if sigma > 1e-6 {
                    sigma_next / sigma
                } else {
                    0.0
                };
                let has_prev = prev_x0.is_some() && prev_h.abs() > 1e-9 && sigma_next > 1e-6;
                let corr_coeff = if has_prev {
                    (0.5 * (h / prev_h)) as f32
                } else {
                    0.0
                };
                let prev_buf = match &mut prev_x0 {
                    Some(buf) => buf,
                    None => {
                        prev_x0.insert(Tensor::zeros(x.shape().clone(), DType::F32, &x.device())?)
                    }
                };
                anima_cuda_ops::native::dpmpp2m_step_f32_v(
                    &x, &v, prev_buf, has_prev, sigma, ratio, corr_coeff,
                )?;
                prev_h = h;
                x
            }
            NativeSamplerKind::Heun => {
                let x_pred = x.add(&v.affine(dt, 0.0)?)?;
                if sigma_next > 1e-6 {
                    let v2 = eval_v(&x_pred, sigma_next, step_idx)?.to_dtype(DType::F32)?;
                    let v_avg = v.add(&v2)?.affine(0.5, 0.0)?;
                    x.add(&v_avg.affine(dt, 0.0)?)?
                } else {
                    x_pred
                }
            }
        };

        if let Some(blend) = masked_blend {
            let x_clean_s = blend
                .clean
                .affine(1.0 - sigma_next, 0.0)?
                .add(&blend.noise.affine(sigma_next, 0.0)?)?;
            x = x
                .broadcast_mul(&blend.mask)?
                .add(&x_clean_s.broadcast_mul(&blend.inv_mask)?)?
                .contiguous()?;
        }

        let elapsed = t0.elapsed().as_secs_f32().max(1e-6);
        if !on_step(step_idx + 1, total, 1.0 / elapsed, &x) {
            break;
        }
    }
    Ok(x)
}
