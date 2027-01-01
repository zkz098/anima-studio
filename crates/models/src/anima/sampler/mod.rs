#[cfg(feature = "cuda")]
mod cuda_graph;
#[cfg(feature = "cuda")]
mod fbcache_graph;
mod solvers;
mod teacache;
mod teacache_calib;
#[cfg(feature = "cuda")]
mod teacache_graph;

pub use solvers::{
    MaskedBlend, SamplerKind, integrate_flow_matching, integrate_flow_matching_indexed,
    integrate_flow_matching_masked, integrate_flow_matching_with_seed,
};
pub use teacache::{ANIMA_2B_TEACACHE_COEFFS, ANIMA_29B_TEACACHE_COEFFS, TeaCacheConfig};
pub use teacache_calib::*;

use anima_core::ConditioningEntry;
use anyhow::{Result, bail};
use candle_core::{DType, Device, Tensor};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};

use crate::anima::{AnimaDiT, DiTRunCache};
use crate::common::{FlowMatchingSchedule, SchedulerKind, set_active_lora_sigma};

/// Configuration for First-Block Cache (FBCache) acceleration.
#[derive(Debug, Clone, Copy)]
pub struct FBCacheConfig {
    /// Relative L1 residual difference threshold below which blocks `1..N` are reused.
    pub threshold: f32,
    /// First step index eligible for skipping (default `1` so step 0 always populates cache).
    pub start_step: usize,
    /// Optional exclusive end step index (if `None`, defaults to `total_steps.saturating_sub(1)`).
    pub end_step: Option<usize>,
    /// Maximum consecutive steps allowed to skip blocks `1..N` before forcing a full refresh.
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
#[derive(Debug, Clone)]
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
    /// Normalized progress `[0.0, 1.0]` at which CFG turns on (default `0.0`).
    pub cfg_start_percent: f32,
    /// Normalized progress `[0.0, 1.0]` at which CFG turns off (default `1.0`).
    pub cfg_end_percent: f32,
    /// Optional First-Block Cache configuration (skipped if `None` or `threshold <= 0.0`).
    pub fbcache: Option<FBCacheConfig>,
    /// Optional TeaCache configuration (mutually exclusive with `fbcache`; takes precedence).
    pub teacache: Option<TeaCacheConfig>,
    /// Denoising strength in `[0.0, 1.0]`; used with `init_latent` for img2img / inpainting.
    pub denoise: f32,
    /// Optional clean initial latent `[1, 16, 1, H/8, W/8]` in model space.
    pub init_latent: Option<Tensor>,
    /// Optional noise mask `[1, 1, 1, H/8, W/8]` (`1.0` = denoise, `0.0` = keep `init_latent`).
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
    let data: Vec<f32> = (0..count)
        .map(|_| StandardNormal.sample(&mut rng))
        .collect();
    Ok(Tensor::from_vec(data, (1, 16, 1, lh, lw), device)?.to_dtype(dtype)?)
}

pub(super) fn apply_cfg(v_b: &Tensor, cfg: f32) -> Result<Tensor> {
    let v_f32 = if v_b.dtype() == DType::F32 {
        v_b.clone()
    } else {
        v_b.to_dtype(DType::F32)?
    };
    let v_cond = v_f32.narrow(0, 0, 1)?;
    let v_uncond = v_f32.narrow(0, 1, 1)?;
    let delta = (v_cond - &v_uncond)?;
    Ok((&v_uncond + (delta * cfg as f64)?)?)
}

/// Evaluate CFG-guided velocity `v(x, sigma)` in FP32 using batched `B=2` forward when enabled.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_velocity(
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
    let _sigma_guard = set_active_lora_sigma(Some(sigma));
    let x_dit = if x.dtype() == dtype {
        x.clone()
    } else {
        x.to_dtype(dtype)?
    };
    if let Some(neg_c) = neg_ctx
        && (cfg - 1.0).abs() > 1e-4
    {
        if batched_cfg && pos_ctx.dims() == neg_c.dims() {
            let x_b = Tensor::cat(&[&x_dit, &x_dit], 0)?;
            let t_b = Tensor::from_vec(vec![sigma, sigma], (2,), device)?;
            let ctx_b = Tensor::cat(&[pos_ctx, neg_c], 0)?;
            let v_b = dit.forward_video(&x_b, &t_b, &ctx_b, None, None, None)?;
            return apply_cfg(&v_b, cfg);
        }

        let t_tensor = Tensor::from_vec(vec![sigma], (1,), device)?;
        let v_cond = dit
            .forward_video(&x_dit, &t_tensor, pos_ctx, None, None, None)?
            .to_dtype(DType::F32)?;
        let v_uncond = dit
            .forward_video(&x_dit, &t_tensor, neg_c, None, None, None)?
            .to_dtype(DType::F32)?;
        let delta = (v_cond - &v_uncond)?;
        return Ok((&v_uncond + (delta * cfg as f64)?)?);
    }

    let t_tensor = Tensor::from_vec(vec![sigma], (1,), device)?;
    Ok(dit
        .forward_video(&x_dit, &t_tensor, pos_ctx, None, None, None)?
        .to_dtype(DType::F32)?)
}

struct BatchedRunState {
    ctx_b2: Tensor,
    run_cache_b2: DiTRunCache,
}

struct EagerFbCache {
    prev_r0: Tensor,
    cached_body: Tensor,
    consecutive_skips: usize,
}

struct SamplerRunState<'a> {
    pub(super) dit: &'a AnimaDiT,
    pub(super) opts: &'a SamplerOptions,
    pub(super) device: &'a Device,
    pub(super) dtype: DType,
    pub(super) orig_dims: (usize, usize, usize),
    pub(super) pos_ctx: Tensor,
    pub(super) neg_ctx: Option<Tensor>,
    pub(super) ctx_b1: Tensor,
    pub(super) use_batched: bool,
    pub(super) batched: Option<BatchedRunState>,
    pub(super) run_cache_b1: Option<DiTRunCache>,
    pub(super) fbcache_cfg: Option<FBCacheConfig>,
    pub(super) teacache_cfg: Option<TeaCacheConfig>,
    pub(super) need_fbcache: bool,
    pub(super) need_teacache: bool,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(super) need_teacache_graph: bool,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(super) streaming_offload: bool,
    pub(super) total_steps: usize,
    pub(super) fbcache_hits: usize,
    pub(super) teacache_hits: usize,
    pub(super) total_evals: usize,
    pub(super) cfg_off_steps: usize,
    last_cfg_step_counted: Option<usize>,
    last_batch: Option<usize>,
    eager_fb: Option<EagerFbCache>,
    eager_tea: Option<teacache::EagerTeaCache>,
    #[cfg(feature = "cuda")]
    pub(super) cuda_slots: cuda_graph::CudaGraphSlots,
}

impl<'a> SamplerRunState<'a> {
    fn new(
        dit: &'a AnimaDiT,
        positive: &ConditioningEntry,
        negative: Option<&ConditioningEntry>,
        opts: &'a SamplerOptions,
        device: &'a Device,
        dtype: DType,
        total_steps: usize,
    ) -> Result<(Self, Tensor)> {
        let pos_ctx = dit.preprocess_conditioning(positive, device, dtype)?;
        let cfg_active_ever = negative.is_some()
            && (opts.cfg - 1.0).abs() > 1e-4
            && opts.cfg_end_percent > opts.cfg_start_percent;
        let neg_ctx = match negative {
            Some(neg) if cfg_active_ever => Some(dit.preprocess_conditioning(neg, device, dtype)?),
            _ => None,
        };

        // Keep ODE solver latent in FP32 to prevent BF16 rounding drift across steps.
        let (x0, _blend) = prepare_initial_latent(opts, 1.0, device)?;
        let (_b, _c, orig_t, orig_h, orig_w) = x0.dims5()?;
        let orig_dims = (orig_t, orig_h, orig_w);

        let teacache_cfg = opts.teacache.filter(|c| c.threshold > 0.0);
        let fbcache_cfg = if teacache_cfg.is_some() {
            None
        } else {
            opts.fbcache.filter(|c| c.threshold > 0.0)
        };
        let need_fbcache = fbcache_cfg.is_some() && dtype == DType::BF16;
        let need_teacache = teacache_cfg.is_some();
        let need_teacache_graph = need_teacache && dtype == DType::BF16;
        let ctx_b1 = pos_ctx.contiguous()?;
        let streaming_offload = dit.is_streaming_offload();

        let (batched, run_cache_b1, use_batched) = match neg_ctx.as_ref() {
            Some(neg_c) if opts.batched_cfg && pos_ctx.dims() == neg_c.dims() => {
                let ctx_b2 = Tensor::cat(&[&pos_ctx, neg_c], 0)?.contiguous()?;
                let rc_b2 = dit.prepare_run_cache(
                    2,
                    orig_t,
                    orig_h,
                    orig_w,
                    None,
                    Some(&ctx_b2),
                    device,
                    dtype,
                )?;
                (
                    Some(BatchedRunState {
                        ctx_b2,
                        run_cache_b2: rc_b2,
                    }),
                    None,
                    true,
                )
            }
            _ => {
                let rc_b1 = dit.prepare_run_cache(
                    1,
                    orig_t,
                    orig_h,
                    orig_w,
                    None,
                    Some(&ctx_b1),
                    device,
                    dtype,
                )?;
                (None, Some(rc_b1), false)
            }
        };

        #[cfg(feature = "cuda")]
        let cuda_slots = cuda_graph::CudaGraphSlots::new(
            dit,
            opts,
            device,
            dtype,
            orig_dims,
            batched.as_ref(),
            need_fbcache,
            need_teacache_graph,
            streaming_offload,
        )?;

        Ok((
            Self {
                dit,
                opts,
                device,
                dtype,
                orig_dims,
                pos_ctx,
                neg_ctx,
                ctx_b1,
                use_batched,
                batched,
                run_cache_b1,
                fbcache_cfg,
                teacache_cfg,
                need_fbcache,
                need_teacache,
                need_teacache_graph,
                streaming_offload,
                total_steps,
                fbcache_hits: 0,
                teacache_hits: 0,
                total_evals: 0,
                cfg_off_steps: 0,
                last_cfg_step_counted: None,
                last_batch: None,
                eager_fb: None,
                eager_tea: None,
                #[cfg(feature = "cuda")]
                cuda_slots,
            },
            x0,
        ))
    }

    pub(super) fn prepare_step(&mut self, step_idx: usize) -> (bool, usize, bool, bool) {
        self.total_evals += 1;
        let progress = step_idx as f32 / self.total_steps.max(1) as f32;
        let use_cfg = self.neg_ctx.is_some()
            && (self.opts.cfg - 1.0).abs() > 1e-4
            && progress >= self.opts.cfg_start_percent
            && progress < self.opts.cfg_end_percent;

        if !use_cfg && self.neg_ctx.is_some() && self.last_cfg_step_counted != Some(step_idx) {
            self.cfg_off_steps += 1;
            self.last_cfg_step_counted = Some(step_idx);
        }

        let cur_batch = if use_cfg && self.use_batched { 2 } else { 1 };
        let switched_b2_to_b1 = self.last_batch == Some(2) && cur_batch == 1;
        self.last_batch = Some(cur_batch);
        let cache_eligible = if let Some(tc) = self.teacache_cfg {
            tc.is_eligible(step_idx, self.total_steps)
        } else {
            self.is_fb_eligible(step_idx)
        };
        (use_cfg, cur_batch, switched_b2_to_b1, cache_eligible)
    }

    fn is_fb_eligible(&self, step_idx: usize) -> bool {
        self.fbcache_cfg.is_some_and(|fb| {
            let end = fb
                .end_step
                .unwrap_or_else(|| self.total_steps.saturating_sub(1));
            step_idx >= fb.start_step && step_idx < end
        })
    }

    pub(super) fn ensure_run_cache_b1(&mut self) -> Result<DiTRunCache> {
        if let Some(ref rc) = self.run_cache_b1 {
            return Ok(rc.clone());
        }
        let Some(ref batched) = self.batched else {
            bail!("missing both B=1 and B=2 DiTRunCache");
        };
        let derived = batched.run_cache_b2.slice_batch0()?;
        self.run_cache_b1 = Some(derived.clone());
        Ok(derived)
    }

    fn eval_eager_step(
        &mut self,
        x: &Tensor,
        sigma: f32,
        cur_batch: usize,
        fb_eligible: bool,
        switched_b2_to_b1: bool,
    ) -> Result<Tensor> {
        if cur_batch == 1 && self.run_cache_b1.is_none() {
            let _ = self.ensure_run_cache_b1()?;
        }
        if switched_b2_to_b1 && let Some(ref mut fb) = self.eager_fb {
            fb.prev_r0 = fb.prev_r0.narrow(0, 0, 1)?.contiguous()?;
            fb.cached_body = fb.cached_body.narrow(0, 0, 1)?.contiguous()?;
            fb.consecutive_skips = 0;
        }
        if switched_b2_to_b1 && let Some(ref mut tc) = self.eager_tea {
            tc.cached_residual = tc.cached_residual.narrow(0, 0, 1)?.contiguous()?;
            tc.tracker.on_batch_switch();
        }

        let _sigma_guard = set_active_lora_sigma(Some(sigma));
        let x_dit = if x.dtype() == self.dtype {
            x.clone()
        } else {
            x.to_dtype(self.dtype)?
        };
        let x_b = if cur_batch == 2 {
            Tensor::cat(&[&x_dit, &x_dit], 0)?
        } else {
            x_dit
        };
        let t_vec = if cur_batch == 2 {
            vec![sigma, sigma]
        } else {
            vec![sigma]
        };
        let t_b = Tensor::from_vec(t_vec, (cur_batch,), self.device)?;

        let (ctx_b, rc) = if cur_batch == 2 {
            let Some(ref batched) = self.batched else {
                bail!("missing B=2 batched run state");
            };
            (&batched.ctx_b2, &batched.run_cache_b2)
        } else {
            let Some(ref rc) = self.run_cache_b1 else {
                bail!("missing B=1 DiTRunCache");
            };
            (&self.ctx_b1, rc)
        };

        let v_b = if let Some(tc_cfg) = self.teacache_cfg
            && self.need_teacache
        {
            teacache::eval_eager_teacache(
                self.dit,
                self.dtype,
                self.orig_dims,
                &mut self.eager_tea,
                &mut self.teacache_hits,
                &x_b,
                &t_b,
                ctx_b,
                rc,
                tc_cfg,
                fb_eligible,
            )?
        } else if let Some(fb_cfg) = self.fbcache_cfg
            && self.need_fbcache
        {
            eval_eager_fbcache(
                self.dit,
                self.dtype,
                self.orig_dims,
                &mut self.eager_fb,
                &mut self.fbcache_hits,
                &x_b,
                &t_b,
                ctx_b,
                rc,
                fb_cfg,
                fb_eligible,
            )?
        } else {
            self.dit.forward_video_cached(&x_b, &t_b, ctx_b, rc)?
        };

        if cur_batch == 2 {
            apply_cfg(&v_b, self.opts.cfg)
        } else {
            Ok(if v_b.dtype() == DType::F32 {
                v_b
            } else {
                v_b.to_dtype(DType::F32)?
            })
        }
    }

    fn eval_step(&mut self, x: &Tensor, sigma: f32, step_idx: usize) -> Result<Tensor> {
        let (use_cfg, cur_batch, switched_b2_to_b1, fb_eligible) = self.prepare_step(step_idx);

        #[cfg(feature = "cuda")]
        let use_cuda_graph_step = self.opts.use_cuda_graph
            && self.device.is_cuda()
            && (!use_cfg || self.use_batched)
            && !self.dit.has_timestep_gated_lora()
            && (!self.streaming_offload || self.need_fbcache || self.need_teacache_graph);

        #[cfg(feature = "cuda")]
        if use_cuda_graph_step
            && let Some(v) = cuda_graph::try_eval_cuda_graph_step(
                self,
                x,
                sigma,
                cur_batch,
                switched_b2_to_b1,
                fb_eligible,
            )?
        {
            return Ok(v);
        }

        if !use_cfg || self.use_batched {
            return self.eval_eager_step(x, sigma, cur_batch, fb_eligible, switched_b2_to_b1);
        }

        eval_velocity(
            self.dit,
            x,
            sigma,
            &self.pos_ctx,
            self.neg_ctx.as_ref(),
            self.opts.cfg,
            self.opts.batched_cfg,
            self.device,
            self.dtype,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_eager_fbcache(
    dit: &AnimaDiT,
    dtype: DType,
    orig_dims: (usize, usize, usize),
    eager_fb: &mut Option<EagerFbCache>,
    fbcache_hits: &mut usize,
    x_b: &Tensor,
    t_b: &Tensor,
    ctx_b: &Tensor,
    rc: &DiTRunCache,
    fb_cfg: FBCacheConfig,
    fb_eligible: bool,
) -> Result<Tensor> {
    let (orig_t, orig_h, orig_w) = orig_dims;
    let (h0, r0, temb, lora) = dit.forward_video_head_cached(x_b, t_b, ctx_b, rc)?;
    let r0_c = r0.contiguous()?;

    let can_reuse = match eager_fb.as_ref() {
        Some(fb) if fb_eligible && fb.consecutive_skips < fb_cfg.max_consecutive_skips => {
            anima_cuda_ops::rel_l1_diff_bf16(&r0_c, &fb.prev_r0)? < fb_cfg.threshold
        }
        _ => false,
    };

    let h_last = if can_reuse && let Some(fb) = eager_fb.as_mut() {
        fb.consecutive_skips += 1;
        *fbcache_hits += 1;
        (&h0 + &fb.cached_body)?
    } else {
        let hl = dit.forward_video_body_cached(&h0, &temb, &lora, ctx_b, rc)?;
        *eager_fb = Some(EagerFbCache {
            cached_body: (&hl - &h0)?,
            prev_r0: r0_c,
            consecutive_skips: 0,
        });
        hl
    };

    Ok(dit.forward_video_tail_cached(&h_last, &temb, &lora, dtype, orig_t, orig_h, orig_w)?)
}

fn prepare_initial_latent(
    opts: &SamplerOptions,
    sigma_start: f32,
    device: &Device,
) -> Result<(Tensor, Option<MaskedBlend>)> {
    let noise = seeded_gaussian_latent(opts.width, opts.height, opts.seed, device, DType::F32)?;
    let Some(z_clean) = &opts.init_latent else {
        return Ok((noise, None));
    };
    let clean = z_clean.to_device(device)?.to_dtype(DType::F32)?;
    let s = sigma_start as f64;
    let x0 = if s >= 1.0 - 1e-6 {
        noise.clone()
    } else if s <= 1e-6 {
        clean.clone()
    } else {
        ((&noise * s)? + (&clean * (1.0 - s))?)?
    };

    let blend = if let Some(mask) = &opts.noise_mask {
        let mask_f32 = mask.to_device(device)?.to_dtype(DType::F32)?;
        let inv_mask = (1.0 - &mask_f32)?;
        Some(MaskedBlend {
            clean,
            noise,
            mask: mask_f32,
            inv_mask,
        })
    } else {
        None
    };
    Ok((x0, blend))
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

/// Run flow-matching CFG sampling on `AnimaDiT` with precomputed text embeddings,
/// precomputed `DiTRunCache`, batched `B=2` CFG, selective CFG disabling (`B=2`/`B=1`
/// dual CUDA Graph), and optional First-Block Cache (3-stage CUDA Graph).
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
    anima_cuda_ops::clear_nvfp4_delayed_amax_cache();
    let denoise = opts.denoise.clamp(0.0, 1.0);
    if let Some(init) = &opts.init_latent
        && denoise <= 1e-6
    {
        return Ok(init.to_device(device)?.to_dtype(DType::F32)?);
    }

    let schedule = FlowMatchingSchedule::new(1.0, opts.shift);
    let full_sigmas = schedule.timesteps_with_scheduler(opts.steps, opts.scheduler);
    let sigmas = slice_sigmas_for_denoise(&full_sigmas, denoise, opts.init_latent.is_some());
    let total_steps = sigmas.len().saturating_sub(1);

    let (mut state, _unused_x0) =
        SamplerRunState::new(dit, positive, negative, opts, device, dtype, total_steps)?;
    let (x0, masked_blend) = prepare_initial_latent(opts, sigmas[0], device)?;

    let result = if let Some(ref blend) = masked_blend {
        integrate_flow_matching_masked(
            x0,
            sigmas,
            opts.sampler,
            opts.seed,
            blend,
            |x, sigma, step_idx| state.eval_step(x, sigma, step_idx),
            on_step,
        )?
    } else {
        #[cfg(feature = "cuda")]
        let out = match cuda_graph::try_run_fused_loop(&mut state, &x0, sigmas, on_step)? {
            cuda_graph::FusedOutcome::Completed(res) => res,
            cuda_graph::FusedOutcome::Skipped(on_step) => integrate_flow_matching_with_seed(
                x0,
                sigmas,
                opts.sampler,
                opts.seed,
                |x, sigma, step_idx| state.eval_step(x, sigma, step_idx),
                on_step,
            )?,
        };
        #[cfg(not(feature = "cuda"))]
        let out = integrate_flow_matching_with_seed(
            x0,
            sigmas,
            opts.sampler,
            opts.seed,
            |x, sigma, step_idx| state.eval_step(x, sigma, step_idx),
            on_step,
        )?;
        out
    };

    if state.teacache_cfg.is_some() || state.fbcache_cfg.is_some() || state.cfg_off_steps > 0 {
        println!(
            "sampling stats: fbcache_hits={}/{}, teacache_hits={}/{}, cfg_off_steps={}/{}",
            state.fbcache_hits,
            state.total_evals,
            state.teacache_hits,
            state.total_evals,
            state.cfg_off_steps,
            total_steps
        );
    }
    Ok(result)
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
    use anima_core::NoiseSchedule;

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

    #[test]
    fn denoise_slice_starts_from_partial_sigma_and_converges() -> Result<()> {
        let full = FlowMatchingSchedule::new(1.0, 3.0).timesteps(10);
        let active = slice_sigmas_for_denoise(&full, 0.5, true);
        assert_eq!(active.len(), 6);
        assert!(active[0] < 1.0 && active[0] > 0.0);

        let clean = Tensor::from_vec(vec![-1.0f32], (1,), &Device::Cpu)?;
        let noise = Tensor::from_vec(vec![2.0f32], (1,), &Device::Cpu)?;
        let s0 = active[0] as f64;
        let x_start = ((&noise * s0)? + (&clean * (1.0 - s0))?)?;
        let out = integrate_flow_matching(
            x_start,
            active,
            SamplerKind::DpmPlusPlus2M,
            |_x, _sigma| Ok(Tensor::from_vec(vec![3.0f32], (1,), &Device::Cpu)?),
            |_, _, _, _| true,
        )?;
        let val = out.to_vec1::<f32>()?[0];
        assert!((val - (-1.0)).abs() < 1e-3, "expected -1.0, got {val}");
        Ok(())
    }

    #[test]
    fn noise_mask_preserves_unmasked_region_exactly() -> Result<()> {
        let sigmas = FlowMatchingSchedule::new(1.0, 3.0).timesteps(8);
        let clean = Tensor::from_vec(vec![-2.0f32, 5.0f32], (1, 2), &Device::Cpu)?;
        let noise = Tensor::from_vec(vec![1.0f32, 1.0f32], (1, 2), &Device::Cpu)?;
        let mask = Tensor::from_vec(vec![1.0f32, 0.0f32], (1, 2), &Device::Cpu)?;
        let inv_mask = (1.0 - &mask)?;
        let blend = MaskedBlend {
            clean: clean.clone(),
            noise: noise.clone(),
            mask,
            inv_mask,
        };
        let out = integrate_flow_matching_masked(
            noise,
            &sigmas,
            SamplerKind::Euler,
            7,
            &blend,
            |_x, _sigma, _| {
                Ok(Tensor::from_vec(
                    vec![2.0f32, -9.0f32],
                    (1, 2),
                    &Device::Cpu,
                )?)
            },
            |_, _, _, _| true,
        )?;
        let vals = out.squeeze(0)?.to_vec1::<f32>()?;
        assert!(
            (vals[0] - (-1.0)).abs() < 1e-3,
            "masked pixel expected -1.0, got {}",
            vals[0]
        );
        assert!(
            (vals[1] - 5.0).abs() < 1e-5,
            "unmasked pixel expected 5.0, got {}",
            vals[1]
        );
        Ok(())
    }
}
