use std::str::FromStr;
use std::time::Instant;

use anima_core::{ConditioningEntry, NoiseSchedule};
use anyhow::{Result, bail};
use candle_core::{DType, Device, Tensor};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};

use crate::anima::AnimaDiT;
use crate::common::FlowMatchingSchedule;

/// Supported flow-matching ODE/SDE-free samplers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SamplerKind {
    Euler,
    Heun,
    #[default]
    DpmPlusPlus2M,
}

impl FromStr for SamplerKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().replace('-', "_").as_str() {
            "euler" => Ok(Self::Euler),
            "heun" => Ok(Self::Heun),
            "dpmpp_2m" | "dpmpp2m" | "dpm++" | "dpm_2m" => Ok(Self::DpmPlusPlus2M),
            other => bail!("unknown sampler `{other}` (expected euler, heun, or dpmpp_2m)"),
        }
    }
}

/// Options controlling flow-matching sampling for Anima.
#[derive(Debug, Clone)]
pub struct SamplerOptions {
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub cfg: f32,
    pub shift: f32,
    pub seed: u64,
    pub sampler: SamplerKind,
    pub batched_cfg: bool,
    pub use_cuda_graph: bool,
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
            batched_cfg: true,
            use_cuda_graph: true,
        }
    }
}

/// Generate deterministic seeded Gaussian noise tensor `[1, 16, 1, H/8, W/8]`.
pub fn seeded_gaussian_latent(
    width: usize,
    height: usize,
    seed: u64,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let lh = height / 8;
    let lw = width / 8;
    let count = 16 * lh * lw;
    let mut rng = StdRng::seed_from_u64(seed);
    let data: Vec<f32> = (0..count).map(|_| StandardNormal.sample(&mut rng)).collect();
    Ok(Tensor::from_vec(data, (1, 16, 1, lh, lw), device)?.to_dtype(dtype)?)
}

/// Evaluate CFG-guided velocity `v(x, sigma)` using batched `B=2` forward when enabled.
fn eval_velocity(
    dit: &AnimaDiT,
    x: &Tensor,
    sigma: f32,
    pos_ctx: &Tensor,
    neg_ctx: Option<&Tensor>,
    cfg: f32,
    batched_cfg: bool,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    if let Some(neg_c) = neg_ctx
        && (cfg - 1.0).abs() > 1e-4
    {
        if batched_cfg && pos_ctx.dims() == neg_c.dims() {
            let x_b = Tensor::cat(&[x, x], 0)?;
            let t_b = Tensor::from_vec(vec![sigma, sigma], (2,), device)?.to_dtype(dtype)?;
            let ctx_b = Tensor::cat(&[pos_ctx, neg_c], 0)?;
            let v_b = dit.forward_video(&x_b, &t_b, &ctx_b, None, None, None)?;
            let v_cond = v_b.narrow(0, 0, 1)?;
            let v_uncond = v_b.narrow(0, 1, 1)?;
            let delta = (v_cond - &v_uncond)?;
            return Ok((&v_uncond + (delta * cfg as f64)?)?);
        }

        let t_tensor = Tensor::from_vec(vec![sigma], (1,), device)?.to_dtype(dtype)?;
        let v_cond = dit.forward_video(x, &t_tensor, pos_ctx, None, None, None)?;
        let v_uncond = dit.forward_video(x, &t_tensor, neg_c, None, None, None)?;
        let delta = (v_cond - &v_uncond)?;
        return Ok((&v_uncond + (delta * cfg as f64)?)?);
    }

    let t_tensor = Tensor::from_vec(vec![sigma], (1,), device)?.to_dtype(dtype)?;
    Ok(dit.forward_video(x, &t_tensor, pos_ctx, None, None, None)?)
}

/// Core generic flow-matching solver supporting `Euler`, `Heun`, and `DPM++ 2M`.
/// Decoupled from `AnimaDiT` so samplers can be unit-tested on analytic velocity fields.
pub fn integrate_flow_matching<V, F>(
    mut x: Tensor,
    sigmas: &[f32],
    sampler: SamplerKind,
    mut eval_v: V,
    mut on_step: F,
) -> Result<Tensor>
where
    V: FnMut(&Tensor, f32) -> Result<Tensor>,
    F: FnMut(usize, usize, f32, &Tensor) -> bool,
{
    let total_steps = sigmas.len().saturating_sub(1);
    let mut prev_x0: Option<Tensor> = None;
    let mut prev_dt: f64 = 0.0;

    for i in 0..total_steps {
        let step_start = Instant::now();
        let sigma = sigmas[i];
        let sigma_next = sigmas[i + 1];
        let dt = (sigma_next - sigma) as f64;

        let v = eval_v(&x, sigma)?;

        x = match sampler {
            SamplerKind::Euler => (&x + (&v * dt)?)?,
            SamplerKind::Heun => {
                let x_pred = (&x + (&v * dt)?)?;
                if sigma_next > 1e-6 {
                    let v2 = eval_v(&x_pred, sigma_next)?;
                    let v_avg = ((&v + &v2)? * 0.5)?;
                    (&x + (v_avg * dt)?)?
                } else {
                    x_pred
                }
            }
            SamplerKind::DpmPlusPlus2M => {
                // Flow-matching denoised estimate: x0 = x - sigma * v.
                let x0 = (&x - (&v * sigma as f64)?)?;
                let d_eff = if let Some(ref last_x0) = prev_x0
                    && prev_dt.abs() > 1e-9
                    && sigma_next > 1e-6
                {
                    let r = dt / prev_dt;
                    let x0_corr = (&x0 + (((&x0 - last_x0)? * (0.5 * r))?))?;
                    x0_corr
                } else {
                    x0.clone()
                };
                // Step along linear flow path from x toward denoised estimate d_eff.
                let ratio = if sigma > 1e-6 {
                    (sigma_next / sigma) as f64
                } else {
                    0.0
                };
                prev_x0 = Some(x0);
                prev_dt = dt;
                ((&x * ratio)? + (&d_eff * (1.0 - ratio))?)?
            }
        };

        let elapsed = step_start.elapsed().as_secs_f32().max(1e-6);
        let it_per_sec = 1.0 / elapsed;
        if !on_step(i + 1, total_steps, it_per_sec, &x) {
            break;
        }
    }

    Ok(x)
}

/// Run flow-matching CFG sampling on `AnimaDiT` with precomputed text embeddings,
/// precomputed `DiTRunCache`, batched `B=2` CFG, and optional CUDA Graph capture & replay.
pub fn sample_flow_matching<F>(
    dit: &AnimaDiT,
    positive: &ConditioningEntry,
    negative: Option<&ConditioningEntry>,
    opts: &SamplerOptions,
    device: &Device,
    dtype: DType,
    on_step: F,
) -> Result<Tensor>
where
    F: FnMut(usize, usize, f32, &Tensor) -> bool,
{
    let schedule = FlowMatchingSchedule::new(1.0, opts.shift);
    let sigmas = schedule.timesteps(opts.steps);

    let pos_ctx = dit.preprocess_conditioning(positive, device, dtype)?;
    let neg_ctx = match negative {
        Some(neg) if (opts.cfg - 1.0).abs() > 1e-4 => {
            Some(dit.preprocess_conditioning(neg, device, dtype)?)
        }
        _ => None,
    };

    let x0 = seeded_gaussian_latent(opts.width, opts.height, opts.seed, device, dtype)?;
    let (_b, _c, orig_t, orig_h, orig_w) = x0.dims5()?;

    let use_batched = neg_ctx
        .as_ref()
        .is_some_and(|neg_c| opts.batched_cfg && pos_ctx.dims() == neg_c.dims());

    let run_batch = if use_batched { 2 } else { 1 };
    let ctx_b_opt: Option<Tensor> = if use_batched {
        Some(Tensor::cat(&[&pos_ctx, neg_ctx.as_ref().unwrap()], 0)?.contiguous()?)
    } else if neg_ctx.is_none() {
        Some(pos_ctx.contiguous()?)
    } else {
        None
    };
    let run_cache = dit.prepare_run_cache(
        run_batch,
        orig_t,
        orig_h,
        orig_w,
        None,
        ctx_b_opt.as_ref(),
        device,
        dtype,
    )?;

    #[cfg(feature = "cuda")]
    let mut graph_state: Option<(
        Option<anima_cuda_ops::CudaGraphExec>,
        bool, // capture_failed_once
        Tensor, // static_x
        Tensor, // static_t
        Tensor, // static_v
        Tensor, // ctx_b
        usize,  // call_count
    )> = if opts.use_cuda_graph && device.is_cuda() && (use_batched || neg_ctx.is_none()) {
        let ctx_b = ctx_b_opt.as_ref().unwrap().clone();
        let static_x = Tensor::zeros((run_batch, 16, orig_t, orig_h, orig_w), dtype, device)?;
        let static_t = Tensor::zeros((run_batch,), dtype, device)?;
        let static_v = Tensor::zeros((run_batch, 16, orig_t, orig_h, orig_w), dtype, device)?;
        Some((None, false, static_x, static_t, static_v, ctx_b, 0))
    } else {
        None
    };

    integrate_flow_matching(
        x0,
        &sigmas,
        opts.sampler,
        |x, sigma| {
            #[cfg(feature = "cuda")]
            if let Some((ref mut graph_opt, ref mut failed, ref static_x, ref static_t, ref static_v, ref ctx_b, ref mut call_count)) =
                graph_state
                && !*failed
            {
                let x_b = if use_batched {
                    Tensor::cat(&[x, x], 0)?.contiguous()?
                } else {
                    x.contiguous()?
                };
                let t_vec = if use_batched { vec![sigma, sigma] } else { vec![sigma] };
                let t_b = Tensor::from_vec(t_vec, (run_batch,), device)?.to_dtype(dtype)?;

                anima_cuda_ops::copy_tensor_inplace(static_x, &x_b)?;
                anima_cuda_ops::copy_tensor_inplace(static_t, &t_b)?;

                if *call_count == 0 {
                    // Step 1 warmup: populates cuBLASLt plan cache, scratch buffers,
                    // and candle-core's persistent CUDA Graph HtoD metadata cache.
                    let _htod_guard = device.as_cuda_device()?.enable_cuda_graph_htod_cache();
                    let v_b = dit.forward_video_cached(static_x, static_t, ctx_b, &run_cache)?;
                    anima_cuda_ops::copy_tensor_inplace(static_v, &v_b)?;
                    *call_count += 1;
                } else {
                    if graph_opt.is_none() {
                        match anima_cuda_ops::capture_cuda_graph(device, || {
                            let v_b = dit
                                .forward_video_cached(static_x, static_t, ctx_b, &run_cache)
                                .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                            anima_cuda_ops::copy_tensor_inplace(static_v, &v_b)?;
                            Ok(())
                        }) {
                            Ok(g) => {
                                *graph_opt = Some(g);
                            }
                            Err(e) => {
                                eprintln!("warning: CUDA Graph capture failed, falling back to eager: {e}");
                                *failed = true;
                            }
                        }
                    }
                    if let Some(ref graph) = *graph_opt {
                        anima_cuda_ops::launch_cuda_graph(graph, device)?;
                    } else {
                        let v_b = dit.forward_video_cached(static_x, static_t, ctx_b, &run_cache)?;
                        anima_cuda_ops::copy_tensor_inplace(static_v, &v_b)?;
                    }
                    *call_count += 1;
                }

                if use_batched {
                    let v_cond = static_v.narrow(0, 0, 1)?;
                    let v_uncond = static_v.narrow(0, 1, 1)?;
                    let delta = (v_cond - &v_uncond)?;
                    return Ok((&v_uncond + (delta * opts.cfg as f64)?)?);
                } else {
                    return Ok(static_v.clone());
                }
            }

            if use_batched {
                let x_b = Tensor::cat(&[x, x], 0)?;
                let t_b = Tensor::from_vec(vec![sigma, sigma], (2,), device)?.to_dtype(dtype)?;
                let ctx_b = ctx_b_opt.as_ref().unwrap();
                let v_b = dit.forward_video_cached(&x_b, &t_b, ctx_b, &run_cache)?;
                let v_cond = v_b.narrow(0, 0, 1)?;
                let v_uncond = v_b.narrow(0, 1, 1)?;
                let delta = (v_cond - &v_uncond)?;
                return Ok((&v_uncond + (delta * opts.cfg as f64)?)?);
            }

            if neg_ctx.is_none() {
                let t_tensor = Tensor::from_vec(vec![sigma], (1,), device)?.to_dtype(dtype)?;
                return Ok(dit.forward_video_cached(
                    x,
                    &t_tensor,
                    ctx_b_opt.as_ref().unwrap(),
                    &run_cache,
                )?);
            }

            eval_velocity(
                dit,
                x,
                sigma,
                &pos_ctx,
                neg_ctx.as_ref(),
                opts.cfg,
                opts.batched_cfg,
                device,
                dtype,
            )
        },
        on_step,
    )
}

/// Backward-compatible wrapper calling `sample_flow_matching`.
pub fn sample_euler_flow_matching<F>(
    dit: &AnimaDiT,
    positive: &ConditioningEntry,
    negative: Option<&ConditioningEntry>,
    opts: &SamplerOptions,
    device: &Device,
    dtype: DType,
    on_step: F,
) -> Result<Tensor>
where
    F: FnMut(usize, usize, f32, &Tensor) -> bool,
{
    sample_flow_matching(dit, positive, negative, opts, device, dtype, on_step)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_samplers_converge_on_linear_flow() -> Result<()> {
        // Linear flow from x_1 = 2.0 to target x_0 = -1.0:
        // x(t) = t * x_1 + (1 - t) * x_0 => velocity v = x_1 - x_0 = 3.0
        let sigmas = FlowMatchingSchedule::new(1.0, 3.0).timesteps(10);
        for sampler in [
            SamplerKind::Euler,
            SamplerKind::Heun,
            SamplerKind::DpmPlusPlus2M,
        ] {
            let x_init = Tensor::from_vec(vec![2.0f32], (1,), &Device::Cpu)?;
            let out = integrate_flow_matching(
                x_init,
                &sigmas,
                sampler,
                |_x, _sigma| Ok(Tensor::from_vec(vec![3.0f32], (1,), &Device::Cpu)?),
                |_, _, _, _| true,
            )?;
            let val = out.to_vec1::<f32>()?[0];
            assert!(
                (val - (-1.0)).abs() < 1e-4,
                "sampler {sampler:?} expected -1.0, got {val}"
            );
        }
        Ok(())
    }
}
