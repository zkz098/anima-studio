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
    pub batched_cfg: bool,
    pub use_cuda_graph: bool,
    /// Normalized progress `[0.0, 1.0]` at which CFG turns on (default `0.0`).
    pub cfg_start_percent: f32,
    /// Normalized progress `[0.0, 1.0]` at which CFG turns off (default `1.0`).
    pub cfg_end_percent: f32,
    /// Optional First-Block Cache configuration (skipped if `None` or `threshold <= 0.0`).
    pub fbcache: Option<FBCacheConfig>,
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
            cfg_start_percent: 0.0,
            cfg_end_percent: 1.0,
            fbcache: None,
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

/// Core generic flow-matching solver passing `step_idx` to `eval_v`.
pub fn integrate_flow_matching_indexed<V, F>(
    mut x: Tensor,
    sigmas: &[f32],
    sampler: SamplerKind,
    mut eval_v: V,
    mut on_step: F,
) -> Result<Tensor>
where
    V: FnMut(&Tensor, f32, usize) -> Result<Tensor>,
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

        let v = eval_v(&x, sigma, i)?;

        x = match sampler {
            SamplerKind::Euler => (&x + (&v * dt)?)?,
            SamplerKind::Heun => {
                let x_pred = (&x + (&v * dt)?)?;
                if sigma_next > 1e-6 {
                    let v2 = eval_v(&x_pred, sigma_next, i)?;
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

/// Core generic flow-matching solver supporting `Euler`, `Heun`, and `DPM++ 2M`.
/// Decoupled from `AnimaDiT` so samplers can be unit-tested on analytic velocity fields.
pub fn integrate_flow_matching<V, F>(
    x: Tensor,
    sigmas: &[f32],
    sampler: SamplerKind,
    mut eval_v: V,
    on_step: F,
) -> Result<Tensor>
where
    V: FnMut(&Tensor, f32) -> Result<Tensor>,
    F: FnMut(usize, usize, f32, &Tensor) -> bool,
{
    integrate_flow_matching_indexed(x, sigmas, sampler, |x, s, _| eval_v(x, s), on_step)
}

#[cfg(feature = "cuda")]
struct BatchGraphSlot {
    batch: usize,
    ctx_b: Tensor,
    run_cache: crate::anima::DiTRunCache,
    // Single-graph mode state
    single_graph: Option<anima_cuda_ops::CudaGraphExec>,
    // CUDA 12.4+/13.1 single conditional FBCache graph state (zero host sync!)
    cond_graph: Option<anima_cuda_ops::FbCacheCondGraph>,
    cond_graph_failed: bool,
    cond_graph_needs_reset: bool,
    // 3-stage FBCache graph mode state (fallback)
    graph_head: Option<anima_cuda_ops::CudaGraphExec>,
    graph_body: Option<anima_cuda_ops::CudaGraphExec>,
    graph_tail: Option<anima_cuda_ops::CudaGraphExec>,
    failed: bool,
    call_count: usize,
    static_x: Tensor,
    static_t: Tensor,
    static_v: Tensor,
    // FBCache static buffers (allocated only when FBCache is active)
    static_h0: Option<Tensor>,
    static_r0: Option<Tensor>,
    static_t_emb_silu: Option<Tensor>,
    static_adaln_lora: Option<Tensor>,
    static_h_last: Option<Tensor>,
    prev_r0: Option<Tensor>,
    cached_body_res: Option<Tensor>,
    has_cache: bool,
    consecutive_skips: usize,
}

#[cfg(feature = "cuda")]
impl BatchGraphSlot {
    #[allow(clippy::too_many_arguments)]
    fn new(
        batch: usize,
        orig_t: usize,
        orig_h: usize,
        orig_w: usize,
        model_channels: usize,
        patch_temporal: usize,
        patch_spatial: usize,
        ctx_b: Tensor,
        run_cache: crate::anima::DiTRunCache,
        need_fbcache: bool,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let static_x = Tensor::zeros((batch, 16, orig_t, orig_h, orig_w), dtype, device)?;
        let static_t = Tensor::zeros((batch,), dtype, device)?;
        let static_v = Tensor::zeros((batch, 16, orig_t, orig_h, orig_w), dtype, device)?;

        let (
            static_h0,
            static_r0,
            static_t_emb_silu,
            static_adaln_lora,
            static_h_last,
            prev_r0,
            cached_body_res,
        ) = if need_fbcache {
            let tp = orig_t / patch_temporal;
            let hp = orig_h / patch_spatial;
            let wp = orig_w / patch_spatial;
            let h_shape = (batch, tp, hp, wp, model_channels);
            (
                Some(Tensor::zeros(h_shape, dtype, device)?),
                Some(Tensor::zeros(h_shape, dtype, device)?),
                Some(Tensor::zeros((batch, 1, model_channels), dtype, device)?),
                Some(Tensor::zeros(
                    (batch, 1, 3 * model_channels),
                    dtype,
                    device,
                )?),
                Some(Tensor::zeros(h_shape, dtype, device)?),
                Some(Tensor::zeros(h_shape, dtype, device)?),
                Some(Tensor::zeros(h_shape, dtype, device)?),
            )
        } else {
            (None, None, None, None, None, None, None)
        };

        Ok(Self {
            batch,
            ctx_b,
            run_cache,
            single_graph: None,
            cond_graph: None,
            cond_graph_failed: false,
            cond_graph_needs_reset: true,
            graph_head: None,
            graph_body: None,
            graph_tail: None,
            failed: false,
            call_count: 0,
            static_x,
            static_t,
            static_v,
            static_h0,
            static_r0,
            static_t_emb_silu,
            static_adaln_lora,
            static_h_last,
            prev_r0,
            cached_body_res,
            has_cache: false,
            consecutive_skips: 0,
        })
    }

    fn seed_cache_from_batch0(&mut self, other: &BatchGraphSlot) -> Result<()> {
        if !other.has_cache {
            return Ok(());
        }
        if let (Some(src_r0), Some(dst_r0), Some(src_body), Some(dst_body)) = (
            other.prev_r0.as_ref(),
            self.prev_r0.as_ref(),
            other.cached_body_res.as_ref(),
            self.cached_body_res.as_ref(),
        ) {
            let r0_b0 = src_r0.narrow(0, 0, 1)?.contiguous()?;
            let body_b0 = src_body.narrow(0, 0, 1)?.contiguous()?;
            anima_cuda_ops::copy_tensor_inplace(dst_r0, &r0_b0)?;
            anima_cuda_ops::copy_tensor_inplace(dst_body, &body_b0)?;
            self.has_cache = true;
            self.consecutive_skips = 0;
            self.cond_graph_needs_reset = true;
        }
        Ok(())
    }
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
    mut on_step: F,
) -> Result<Tensor>
where
    F: FnMut(usize, usize, f32, &Tensor) -> bool,
{
    let schedule = FlowMatchingSchedule::new(1.0, opts.shift);
    let sigmas = schedule.timesteps(opts.steps);
    let total_steps = sigmas.len().saturating_sub(1);

    let pos_ctx = dit.preprocess_conditioning(positive, device, dtype)?;
    let cfg_active_ever = negative.is_some()
        && (opts.cfg - 1.0).abs() > 1e-4
        && opts.cfg_end_percent > opts.cfg_start_percent;
    let neg_ctx = match negative {
        Some(neg) if cfg_active_ever => Some(dit.preprocess_conditioning(neg, device, dtype)?),
        _ => None,
    };

    let x0 = seeded_gaussian_latent(opts.width, opts.height, opts.seed, device, dtype)?;
    let (_b, _c, orig_t, orig_h, orig_w) = x0.dims5()?;

    let use_batched = neg_ctx
        .as_ref()
        .is_some_and(|neg_c| opts.batched_cfg && pos_ctx.dims() == neg_c.dims());

    let fbcache_cfg = opts.fbcache.filter(|c| c.threshold > 0.0);
    let need_fbcache = fbcache_cfg.is_some() && dtype == DType::BF16;

    let ctx_b1 = pos_ctx.contiguous()?;
    let (ctx_b2_opt, run_cache_b2_opt, mut run_cache_b1_opt) = if use_batched {
        let ctx_b2 = Tensor::cat(&[&pos_ctx, neg_ctx.as_ref().unwrap()], 0)?.contiguous()?;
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
        (Some(ctx_b2), Some(rc_b2), None)
    } else {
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
        (None, None, Some(rc_b1))
    };

    let _dit_cfg = dit.config();
    let mut fbcache_hits = 0usize;
    let mut total_evals = 0usize;
    let mut cfg_off_steps = 0usize;
    let mut last_cfg_step_counted: Option<usize> = None;
    let mut last_batch: Option<usize> = None;

    // Eager FBCache fallback state (used when CUDA Graph is disabled or on CPU).
    let mut eager_prev_r0: Option<Tensor> = None;
    let mut eager_cached_body: Option<Tensor> = None;
    let mut eager_has_cache = false;
    let mut eager_consecutive_skips = 0usize;

    let _streaming_offload = dit.is_streaming_offload();

    #[cfg(feature = "cuda")]
    let mut slot_b2: Option<BatchGraphSlot> = if opts.use_cuda_graph
        && device.is_cuda()
        && use_batched
        && (!_streaming_offload || need_fbcache)
    {
        Some(BatchGraphSlot::new(
            2,
            orig_t,
            orig_h,
            orig_w,
            _dit_cfg.model_channels,
            _dit_cfg.patch_temporal,
            _dit_cfg.patch_spatial,
            ctx_b2_opt.as_ref().unwrap().clone(),
            run_cache_b2_opt.as_ref().unwrap().clone(),
            need_fbcache,
            device,
            dtype,
        )?)
    } else {
        None
    };

    #[cfg(feature = "cuda")]
    let mut slot_b1: Option<BatchGraphSlot> = None;

    // Static prev_x0 buffer for fused in-place DPM++ 2M step on CUDA BF16.
    #[cfg(feature = "cuda")]
    let fused_prev_x0: Option<Tensor> = if device.is_cuda()
        && dtype == DType::BF16
        && opts.sampler == SamplerKind::DpmPlusPlus2M
    {
        Some(Tensor::zeros_like(&x0)?)
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    let use_fused_step = device.is_cuda()
        && dtype == DType::BF16
        && opts.use_cuda_graph
        && (!_streaming_offload || need_fbcache)
        && matches!(opts.sampler, SamplerKind::Euler | SamplerKind::DpmPlusPlus2M);

    let mut run_cuda_fused_result: Option<Tensor> = None;

    #[cfg(feature = "cuda")]
    if use_fused_step {
        let x = x0.contiguous()?;
        let mut prev_dt: f64 = 0.0;
        let mut has_prev_x0 = false;
        let mut cond_stats_b2_counted = false;
        let mut cond_stats_b1_counted = false;
        let _ = (&mut cond_stats_b2_counted, &mut cond_stats_b1_counted);

        for i in 0..total_steps {
            let step_start = Instant::now();
            let sigma = sigmas[i];
            let sigma_next = sigmas[i + 1];
            let dt = (sigma_next - sigma) as f64;
            total_evals += 1;

            let progress = i as f32 / total_steps.max(1) as f32;
            let use_cfg_this_step = neg_ctx.is_some()
                && (opts.cfg - 1.0).abs() > 1e-4
                && progress >= opts.cfg_start_percent
                && progress < opts.cfg_end_percent;

            if !use_cfg_this_step && neg_ctx.is_some() && last_cfg_step_counted != Some(i) {
                cfg_off_steps += 1;
                last_cfg_step_counted = Some(i);
            }

            let cur_batch = if use_cfg_this_step && use_batched {
                2
            } else {
                1
            };
            let switched_b2_to_b1 = last_batch == Some(2) && cur_batch == 1;
            last_batch = Some(cur_batch);

            if !use_cfg_this_step || use_batched {
                let fb_eligible = if let Some(fb) = fbcache_cfg {
                    let end = fb.end_step.unwrap_or_else(|| total_steps.saturating_sub(1));
                    i >= fb.start_step && i < end
                } else {
                    false
                };

                if cur_batch == 1 && slot_b1.is_none() {
                    let rc_b1 = if let Some(ref rc) = run_cache_b1_opt {
                        rc.clone()
                    } else {
                        let derived = run_cache_b2_opt.as_ref().unwrap().slice_batch0()?;
                        run_cache_b1_opt = Some(derived.clone());
                        derived
                    };
                    let mut new_slot = BatchGraphSlot::new(
                        1,
                        orig_t,
                        orig_h,
                        orig_w,
                        _dit_cfg.model_channels,
                        _dit_cfg.patch_temporal,
                        _dit_cfg.patch_spatial,
                        ctx_b1.clone(),
                        rc_b1,
                        need_fbcache,
                        device,
                        dtype,
                    )?;
                    if need_fbcache
                        && let Some(ref b2) = slot_b2
                    {
                        new_slot.seed_cache_from_batch0(b2)?;
                    }
                    slot_b1 = Some(new_slot);
                } else if cur_batch == 1
                    && switched_b2_to_b1
                    && need_fbcache
                    && let (Some(b2), Some(b1)) = (slot_b2.as_ref(), slot_b1.as_mut())
                {
                    b1.seed_cache_from_batch0(b2)?;
                }

                let slot = if cur_batch == 2 {
                    slot_b2.as_mut().unwrap()
                } else {
                    slot_b1.as_mut().unwrap()
                };

                if !slot.failed {
                    // Zero-alloc step I/O directly into static graph buffers!
                    if cur_batch == 2 {
                        anima_cuda_ops::copy_broadcast_b2_bf16(&slot.static_x, &x)?;
                    } else {
                        anima_cuda_ops::copy_tensor_inplace(&slot.static_x, &x)?;
                    }
                    anima_cuda_ops::fill_scalar_bf16(&slot.static_t, sigma)?;

                    if let Some(fb) = fbcache_cfg
                        && need_fbcache
                    {
                        let s_h0 = slot.static_h0.as_ref().unwrap();
                        let s_r0 = slot.static_r0.as_ref().unwrap();
                        let s_temb = slot.static_t_emb_silu.as_ref().unwrap();
                        let s_lora = slot.static_adaln_lora.as_ref().unwrap();
                        let s_hlast = slot.static_h_last.as_ref().unwrap();
                        let prev_r0 = slot.prev_r0.as_ref().unwrap();
                        let cached_body = slot.cached_body_res.as_ref().unwrap();

                        if slot.call_count == 0 {
                            let _htod_guard =
                                device.as_cuda_device()?.enable_cuda_graph_htod_cache();
                            let (h0, r0, temb, lora) = dit.forward_video_head_cached(
                                &slot.static_x,
                                &slot.static_t,
                                &slot.ctx_b,
                                &slot.run_cache,
                            )?;
                            anima_cuda_ops::copy_tensor_inplace(s_h0, &h0)?;
                            anima_cuda_ops::copy_tensor_inplace(s_r0, &r0)?;
                            anima_cuda_ops::copy_tensor_inplace(s_temb, &temb)?;
                            anima_cuda_ops::copy_tensor_inplace(s_lora, &lora)?;
                            let h_last = dit.forward_video_body_cached(
                                s_h0,
                                s_temb,
                                s_lora,
                                &slot.ctx_b,
                                &slot.run_cache,
                            )?;
                            anima_cuda_ops::copy_tensor_inplace(s_hlast, &h_last)?;
                            let v_b = dit.forward_video_tail_cached(
                                s_hlast, s_temb, s_lora, dtype, orig_t, orig_h, orig_w,
                            )?;
                            anima_cuda_ops::copy_tensor_inplace(&slot.static_v, &v_b)?;
                            anima_cuda_ops::sub_into_bf16(s_hlast, s_h0, cached_body)?;
                            anima_cuda_ops::copy_tensor_inplace(prev_r0, s_r0)?;
                            slot.has_cache = true;
                            slot.consecutive_skips = 0;
                            slot.cond_graph_needs_reset = true;
                            slot.call_count += 1;
                        } else {
                            // Opt-in CUDA 12.4+/13.1 single conditional graph (disabled by default
                            // because Candle's `cudaMallocAsync` emits MemAlloc/MemFree nodes
                            // disallowed inside conditional nodes on current CUDA).
                            if !_streaming_offload
                                && !slot.cond_graph_failed
                                && slot.cond_graph.is_none()
                                && std::env::var_os("ANIMA_FBCACHE_COND_GRAPH").is_some()
                            {
                                match anima_cuda_ops::FbCacheCondGraph::build(
                                    device,
                                    s_r0,
                                    prev_r0,
                                    || {
                                        let (h0, r0, temb, lora) = dit
                                            .forward_video_head_cached(
                                                &slot.static_x,
                                                &slot.static_t,
                                                &slot.ctx_b,
                                                &slot.run_cache,
                                            )
                                            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                                        anima_cuda_ops::copy_tensor_inplace(s_h0, &h0)?;
                                        anima_cuda_ops::copy_tensor_inplace(s_r0, &r0)?;
                                        anima_cuda_ops::copy_tensor_inplace(s_temb, &temb)?;
                                        anima_cuda_ops::copy_tensor_inplace(s_lora, &lora)?;
                                        Ok(())
                                    },
                                    || {
                                        let h_last = dit
                                            .forward_video_body_cached(
                                                s_h0,
                                                s_temb,
                                                s_lora,
                                                &slot.ctx_b,
                                                &slot.run_cache,
                                            )
                                            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                                        anima_cuda_ops::copy_tensor_inplace(s_hlast, &h_last)?;
                                        anima_cuda_ops::sub_into_bf16(s_hlast, s_h0, cached_body)?;
                                        anima_cuda_ops::copy_tensor_inplace(prev_r0, s_r0)?;
                                        Ok(())
                                    },
                                    || anima_cuda_ops::add_into_bf16(s_h0, cached_body, s_hlast),
                                    || {
                                        let v_b = dit
                                            .forward_video_tail_cached(
                                                s_hlast, s_temb, s_lora, dtype, orig_t, orig_h,
                                                orig_w,
                                            )
                                            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                                        anima_cuda_ops::copy_tensor_inplace(&slot.static_v, &v_b)?;
                                        Ok(())
                                    },
                                ) {
                                    Ok(cg) => {
                                        slot.cond_graph = Some(cg);
                                        slot.cond_graph_needs_reset = true;
                                    }
                                    Err(e) => {
                                        eprintln!(
                                            "warning: Conditional FBCache graph failed, falling back to 3-stage graph: {e}"
                                        );
                                        slot.cond_graph_failed = true;
                                    }
                                }
                            }

                            if let Some(ref cg) = slot.cond_graph {
                                cg.set_params(
                                    device,
                                    fb_eligible,
                                    fb.max_consecutive_skips,
                                    fb.threshold,
                                    slot.cond_graph_needs_reset,
                                    slot.has_cache,
                                )?;
                                slot.cond_graph_needs_reset = false;
                                cg.launch(device)?;
                                slot.call_count += 1;
                            } else {
                                // Fallback: 3-stage FBCache graph (host sync decision).
                                if slot.graph_head.is_none() {
                                    match anima_cuda_ops::capture_cuda_graph(device, || {
                                        let (h0, r0, temb, lora) = dit
                                            .forward_video_head_cached(
                                                &slot.static_x,
                                                &slot.static_t,
                                                &slot.ctx_b,
                                                &slot.run_cache,
                                            )
                                            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                                        anima_cuda_ops::copy_tensor_inplace(s_h0, &h0)?;
                                        anima_cuda_ops::copy_tensor_inplace(s_r0, &r0)?;
                                        anima_cuda_ops::copy_tensor_inplace(s_temb, &temb)?;
                                        anima_cuda_ops::copy_tensor_inplace(s_lora, &lora)?;
                                        Ok(())
                                    }) {
                                        Ok(g) => slot.graph_head = Some(g),
                                        Err(e) => {
                                            eprintln!(
                                                "warning: FBCache Head CUDA Graph capture failed, falling back to eager: {e}"
                                            );
                                            slot.failed = true;
                                        }
                                    }
                                }
                                if let Some(ref gh) = slot.graph_head {
                                    anima_cuda_ops::launch_cuda_graph(gh, device)?;
                                } else {
                                    let (h0, r0, temb, lora) = dit.forward_video_head_cached(
                                        &slot.static_x,
                                        &slot.static_t,
                                        &slot.ctx_b,
                                        &slot.run_cache,
                                    )?;
                                    anima_cuda_ops::copy_tensor_inplace(s_h0, &h0)?;
                                    anima_cuda_ops::copy_tensor_inplace(s_r0, &r0)?;
                                    anima_cuda_ops::copy_tensor_inplace(s_temb, &temb)?;
                                    anima_cuda_ops::copy_tensor_inplace(s_lora, &lora)?;
                                }

                                let can_skip = !slot.failed
                                    && fb_eligible
                                    && slot.has_cache
                                    && slot.consecutive_skips < fb.max_consecutive_skips;
                                let is_hit = if can_skip {
                                    anima_cuda_ops::rel_l1_diff_bf16(s_r0, prev_r0)? < fb.threshold
                                } else {
                                    false
                                };

                                if is_hit {
                                    anima_cuda_ops::add_into_bf16(s_h0, cached_body, s_hlast)?;
                                    slot.consecutive_skips += 1;
                                    fbcache_hits += 1;
                                } else {
                                    if !_streaming_offload
                                        && !slot.failed
                                        && slot.graph_body.is_none()
                                    {
                                        match anima_cuda_ops::capture_cuda_graph(device, || {
                                            let h_last = dit
                                                .forward_video_body_cached(
                                                    s_h0,
                                                    s_temb,
                                                    s_lora,
                                                    &slot.ctx_b,
                                                    &slot.run_cache,
                                                )
                                                .map_err(|e| {
                                                    candle_core::Error::Msg(e.to_string())
                                                })?;
                                            anima_cuda_ops::copy_tensor_inplace(s_hlast, &h_last)?;
                                            Ok(())
                                        }) {
                                            Ok(g) => slot.graph_body = Some(g),
                                            Err(e) => {
                                                eprintln!(
                                                    "warning: FBCache Body CUDA Graph capture failed, falling back to eager: {e}"
                                                );
                                                slot.failed = true;
                                            }
                                        }
                                    }
                                    if !_streaming_offload
                                        && let Some(ref gb) = slot.graph_body
                                    {
                                        anima_cuda_ops::launch_cuda_graph(gb, device)?;
                                    } else {
                                        let h_last = dit.forward_video_body_cached(
                                            s_h0,
                                            s_temb,
                                            s_lora,
                                            &slot.ctx_b,
                                            &slot.run_cache,
                                        )?;
                                        anima_cuda_ops::copy_tensor_inplace(s_hlast, &h_last)?;
                                    }
                                    anima_cuda_ops::sub_into_bf16(s_hlast, s_h0, cached_body)?;
                                    anima_cuda_ops::copy_tensor_inplace(prev_r0, s_r0)?;
                                    slot.has_cache = true;
                                    slot.consecutive_skips = 0;
                                }

                                if !slot.failed && slot.graph_tail.is_none() {
                                    match anima_cuda_ops::capture_cuda_graph(device, || {
                                        let v_b = dit
                                            .forward_video_tail_cached(
                                                s_hlast, s_temb, s_lora, dtype, orig_t, orig_h,
                                                orig_w,
                                            )
                                            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                                        anima_cuda_ops::copy_tensor_inplace(&slot.static_v, &v_b)?;
                                        Ok(())
                                    }) {
                                        Ok(g) => slot.graph_tail = Some(g),
                                        Err(e) => {
                                            eprintln!(
                                                "warning: FBCache Tail CUDA Graph capture failed, falling back to eager: {e}"
                                            );
                                            slot.failed = true;
                                        }
                                    }
                                }
                                if let Some(ref gt) = slot.graph_tail {
                                    anima_cuda_ops::launch_cuda_graph(gt, device)?;
                                } else {
                                    let v_b = dit.forward_video_tail_cached(
                                        s_hlast, s_temb, s_lora, dtype, orig_t, orig_h, orig_w,
                                    )?;
                                    anima_cuda_ops::copy_tensor_inplace(&slot.static_v, &v_b)?;
                                }
                                slot.call_count += 1;
                            }
                        }
                    } else {
                        // Standard single-graph capture/replay mode.
                        if slot.call_count == 0 {
                            let _htod_guard =
                                device.as_cuda_device()?.enable_cuda_graph_htod_cache();
                            let v_b = dit.forward_video_cached(
                                &slot.static_x,
                                &slot.static_t,
                                &slot.ctx_b,
                                &slot.run_cache,
                            )?;
                            anima_cuda_ops::copy_tensor_inplace(&slot.static_v, &v_b)?;
                            slot.call_count += 1;
                        } else {
                            if slot.single_graph.is_none() {
                                match anima_cuda_ops::capture_cuda_graph(device, || {
                                    let v_b = dit
                                        .forward_video_cached(
                                            &slot.static_x,
                                            &slot.static_t,
                                            &slot.ctx_b,
                                            &slot.run_cache,
                                        )
                                        .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                                    anima_cuda_ops::copy_tensor_inplace(&slot.static_v, &v_b)?;
                                    Ok(())
                                }) {
                                    Ok(g) => slot.single_graph = Some(g),
                                    Err(e) => {
                                        eprintln!(
                                            "warning: CUDA Graph capture failed (B={}), falling back to eager: {e}",
                                            slot.batch
                                        );
                                        slot.failed = true;
                                    }
                                }
                            }
                            if let Some(ref graph) = slot.single_graph {
                                anima_cuda_ops::launch_cuda_graph(graph, device)?;
                            } else {
                                let v_b = dit.forward_video_cached(
                                    &slot.static_x,
                                    &slot.static_t,
                                    &slot.ctx_b,
                                    &slot.run_cache,
                                )?;
                                anima_cuda_ops::copy_tensor_inplace(&slot.static_v, &v_b)?;
                            }
                            slot.call_count += 1;
                        }
                    }

                    // Fused in-place CFG + Euler / DPM++ 2M step (1 kernel instead of 8!).
                    match opts.sampler {
                        SamplerKind::Euler => {
                            anima_cuda_ops::cfg_euler_step_bf16(
                                &x,
                                &slot.static_v,
                                cur_batch,
                                opts.cfg,
                                dt as f32,
                            )?;
                        }
                        SamplerKind::DpmPlusPlus2M => {
                            let corr = if has_prev_x0 && prev_dt.abs() > 1e-9 && sigma_next > 1e-6 {
                                (0.5 * (dt / prev_dt)) as f32
                            } else {
                                0.0
                            };
                            let ratio = if sigma > 1e-6 {
                                (sigma_next / sigma) as f32
                            } else {
                                0.0
                            };
                            anima_cuda_ops::cfg_dpmpp2m_step_bf16(
                                &x,
                                &slot.static_v,
                                fused_prev_x0.as_ref().unwrap(),
                                has_prev_x0 && prev_dt.abs() > 1e-9 && sigma_next > 1e-6,
                                cur_batch,
                                opts.cfg,
                                sigma,
                                ratio,
                                corr,
                            )?;
                            has_prev_x0 = true;
                            prev_dt = dt;
                        }
                        SamplerKind::Heun => unreachable!(),
                    }

                    let elapsed = step_start.elapsed().as_secs_f32().max(1e-6);
                    if !on_step(i + 1, total_steps, 1.0 / elapsed, &x) {
                        break;
                    }
                    continue;
                }
            }

            // Fallback within fused loop (e.g. non-batched CFG or capture failure).
            let v = eval_velocity(
                dit,
                &x,
                sigma,
                &pos_ctx,
                if use_cfg_this_step { neg_ctx.as_ref() } else { None },
                opts.cfg,
                opts.batched_cfg,
                device,
                dtype,
            )?;
            match opts.sampler {
                SamplerKind::Euler => {
                    anima_cuda_ops::cfg_euler_step_bf16(&x, &v, 1, 1.0, dt as f32)?;
                }
                SamplerKind::DpmPlusPlus2M => {
                    let corr = if has_prev_x0 && prev_dt.abs() > 1e-9 && sigma_next > 1e-6 {
                        (0.5 * (dt / prev_dt)) as f32
                    } else {
                        0.0
                    };
                    let ratio = if sigma > 1e-6 {
                        (sigma_next / sigma) as f32
                    } else {
                        0.0
                    };
                    anima_cuda_ops::cfg_dpmpp2m_step_bf16(
                        &x,
                        &v,
                        fused_prev_x0.as_ref().unwrap(),
                        has_prev_x0 && prev_dt.abs() > 1e-9 && sigma_next > 1e-6,
                        1,
                        1.0,
                        sigma,
                        ratio,
                        corr,
                    )?;
                    has_prev_x0 = true;
                    prev_dt = dt;
                }
                SamplerKind::Heun => unreachable!(),
            }
            let elapsed = step_start.elapsed().as_secs_f32().max(1e-6);
            if !on_step(i + 1, total_steps, 1.0 / elapsed, &x) {
                break;
            }
        }

        if let Some(ref s2) = slot_b2
            && let Some(ref cg) = s2.cond_graph
            && let Ok((h, _e)) = cg.read_stats(device)
        {
            fbcache_hits += h;
        }
        if let Some(ref s1) = slot_b1
            && let Some(ref cg) = s1.cond_graph
            && let Ok((h, _e)) = cg.read_stats(device)
        {
            fbcache_hits += h;
        }
        run_cuda_fused_result = Some(x);
    }

    let result = if let Some(res) = run_cuda_fused_result {
        res
    } else {
    integrate_flow_matching_indexed(
        x0,
        &sigmas,
        opts.sampler,
        |x, sigma, step_idx| {
            total_evals += 1;
            let progress = step_idx as f32 / total_steps.max(1) as f32;
            let use_cfg_this_step = neg_ctx.is_some()
                && (opts.cfg - 1.0).abs() > 1e-4
                && progress >= opts.cfg_start_percent
                && progress < opts.cfg_end_percent;

            if !use_cfg_this_step && neg_ctx.is_some() && last_cfg_step_counted != Some(step_idx) {
                cfg_off_steps += 1;
                last_cfg_step_counted = Some(step_idx);
            }

            let cur_batch = if use_cfg_this_step && use_batched {
                2
            } else {
                1
            };
            let switched_b2_to_b1 = last_batch == Some(2) && cur_batch == 1;
            last_batch = Some(cur_batch);

            let fb_eligible = if let Some(fb) = fbcache_cfg {
                let end = fb.end_step.unwrap_or_else(|| total_steps.saturating_sub(1));
                step_idx >= fb.start_step && step_idx < end
            } else {
                false
            };

            // Fast CUDA Graph path (supports both standard single-graph and 3-stage FBCache;
            // in LowVram streaming mode Head/Tail graphs still run while Body streams eagerly).
            #[cfg(feature = "cuda")]
            if opts.use_cuda_graph
                && device.is_cuda()
                && (!use_cfg_this_step || use_batched)
                && (!_streaming_offload || need_fbcache)
            {
                if cur_batch == 1 && slot_b1.is_none() {
                    let rc_b1 = if let Some(ref rc) = run_cache_b1_opt {
                        rc.clone()
                    } else {
                        let derived = run_cache_b2_opt.as_ref().unwrap().slice_batch0()?;
                        run_cache_b1_opt = Some(derived.clone());
                        derived
                    };
                    let mut new_slot = BatchGraphSlot::new(
                        1,
                        orig_t,
                        orig_h,
                        orig_w,
                        _dit_cfg.model_channels,
                        _dit_cfg.patch_temporal,
                        _dit_cfg.patch_spatial,
                        ctx_b1.clone(),
                        rc_b1,
                        need_fbcache,
                        device,
                        dtype,
                    )?;
                    if need_fbcache
                        && let Some(ref b2) = slot_b2
                    {
                        new_slot.seed_cache_from_batch0(b2)?;
                    }
                    slot_b1 = Some(new_slot);
                } else if cur_batch == 1
                    && switched_b2_to_b1
                    && need_fbcache
                    && let (Some(b2), Some(b1)) = (slot_b2.as_ref(), slot_b1.as_mut())
                {
                    b1.seed_cache_from_batch0(b2)?;
                }

                let slot = if cur_batch == 2 {
                    slot_b2.as_mut().unwrap()
                } else {
                    slot_b1.as_mut().unwrap()
                };

                if !slot.failed {
                    let x_b = if cur_batch == 2 {
                        Tensor::cat(&[x, x], 0)?.contiguous()?
                    } else {
                        x.contiguous()?
                    };
                    let t_vec = if cur_batch == 2 {
                        vec![sigma, sigma]
                    } else {
                        vec![sigma]
                    };
                    let t_b = Tensor::from_vec(t_vec, (cur_batch,), device)?.to_dtype(dtype)?;
                    anima_cuda_ops::copy_tensor_inplace(&slot.static_x, &x_b)?;
                    anima_cuda_ops::copy_tensor_inplace(&slot.static_t, &t_b)?;

                    if let Some(fb) = fbcache_cfg
                        && need_fbcache
                    {
                        let s_h0 = slot.static_h0.as_ref().unwrap();
                        let s_r0 = slot.static_r0.as_ref().unwrap();
                        let s_temb = slot.static_t_emb_silu.as_ref().unwrap();
                        let s_lora = slot.static_adaln_lora.as_ref().unwrap();
                        let s_hlast = slot.static_h_last.as_ref().unwrap();
                        let prev_r0 = slot.prev_r0.as_ref().unwrap();
                        let cached_body = slot.cached_body_res.as_ref().unwrap();

                        if slot.call_count == 0 {
                            let _htod_guard =
                                device.as_cuda_device()?.enable_cuda_graph_htod_cache();
                            let (h0, r0, temb, lora) = dit.forward_video_head_cached(
                                &slot.static_x,
                                &slot.static_t,
                                &slot.ctx_b,
                                &slot.run_cache,
                            )?;
                            anima_cuda_ops::copy_tensor_inplace(s_h0, &h0)?;
                            anima_cuda_ops::copy_tensor_inplace(s_r0, &r0)?;
                            anima_cuda_ops::copy_tensor_inplace(s_temb, &temb)?;
                            anima_cuda_ops::copy_tensor_inplace(s_lora, &lora)?;
                            let h_last = dit.forward_video_body_cached(
                                s_h0,
                                s_temb,
                                s_lora,
                                &slot.ctx_b,
                                &slot.run_cache,
                            )?;
                            anima_cuda_ops::copy_tensor_inplace(s_hlast, &h_last)?;
                            let v_b = dit.forward_video_tail_cached(
                                s_hlast, s_temb, s_lora, dtype, orig_t, orig_h, orig_w,
                            )?;
                            anima_cuda_ops::copy_tensor_inplace(&slot.static_v, &v_b)?;
                            anima_cuda_ops::sub_into_bf16(s_hlast, s_h0, cached_body)?;
                            anima_cuda_ops::copy_tensor_inplace(prev_r0, s_r0)?;
                            slot.has_cache = true;
                            slot.consecutive_skips = 0;
                            slot.call_count += 1;
                        } else {
                            // Stage 1: Head (blocks[0])
                            if slot.graph_head.is_none() {
                                match anima_cuda_ops::capture_cuda_graph(device, || {
                                    let (h0, r0, temb, lora) = dit
                                        .forward_video_head_cached(
                                            &slot.static_x,
                                            &slot.static_t,
                                            &slot.ctx_b,
                                            &slot.run_cache,
                                        )
                                        .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                                    anima_cuda_ops::copy_tensor_inplace(s_h0, &h0)?;
                                    anima_cuda_ops::copy_tensor_inplace(s_r0, &r0)?;
                                    anima_cuda_ops::copy_tensor_inplace(s_temb, &temb)?;
                                    anima_cuda_ops::copy_tensor_inplace(s_lora, &lora)?;
                                    Ok(())
                                }) {
                                    Ok(g) => slot.graph_head = Some(g),
                                    Err(e) => {
                                        eprintln!(
                                            "warning: FBCache Head CUDA Graph capture failed, falling back to eager: {e}"
                                        );
                                        slot.failed = true;
                                    }
                                }
                            }
                            if let Some(ref gh) = slot.graph_head {
                                anima_cuda_ops::launch_cuda_graph(gh, device)?;
                            } else {
                                let (h0, r0, temb, lora) = dit.forward_video_head_cached(
                                    &slot.static_x,
                                    &slot.static_t,
                                    &slot.ctx_b,
                                    &slot.run_cache,
                                )?;
                                anima_cuda_ops::copy_tensor_inplace(s_h0, &h0)?;
                                anima_cuda_ops::copy_tensor_inplace(s_r0, &r0)?;
                                anima_cuda_ops::copy_tensor_inplace(s_temb, &temb)?;
                                anima_cuda_ops::copy_tensor_inplace(s_lora, &lora)?;
                            }

                            // Cache decision
                            let can_skip = !slot.failed
                                && fb_eligible
                                && slot.has_cache
                                && slot.consecutive_skips < fb.max_consecutive_skips;
                            let is_hit = if can_skip {
                                let rel_l1 = anima_cuda_ops::rel_l1_diff_bf16(s_r0, prev_r0)?;
                                rel_l1 < fb.threshold
                            } else {
                                false
                            };

                            if is_hit {
                                anima_cuda_ops::add_into_bf16(s_h0, cached_body, s_hlast)?;
                                slot.consecutive_skips += 1;
                                fbcache_hits += 1;
                            } else {
                                // Stage 2: Body (blocks[1..N]) — eager when LowVram streaming is active.
                                if !_streaming_offload && !slot.failed && slot.graph_body.is_none() {
                                    match anima_cuda_ops::capture_cuda_graph(device, || {
                                        let h_last = dit
                                            .forward_video_body_cached(
                                                s_h0,
                                                s_temb,
                                                s_lora,
                                                &slot.ctx_b,
                                                &slot.run_cache,
                                            )
                                            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                                        anima_cuda_ops::copy_tensor_inplace(s_hlast, &h_last)?;
                                        Ok(())
                                    }) {
                                        Ok(g) => slot.graph_body = Some(g),
                                        Err(e) => {
                                            eprintln!(
                                                "warning: FBCache Body CUDA Graph capture failed, falling back to eager: {e}"
                                            );
                                            slot.failed = true;
                                        }
                                    }
                                }
                                if !_streaming_offload
                                    && let Some(ref gb) = slot.graph_body
                                {
                                    anima_cuda_ops::launch_cuda_graph(gb, device)?;
                                } else {
                                    let h_last = dit.forward_video_body_cached(
                                        s_h0,
                                        s_temb,
                                        s_lora,
                                        &slot.ctx_b,
                                        &slot.run_cache,
                                    )?;
                                    anima_cuda_ops::copy_tensor_inplace(s_hlast, &h_last)?;
                                }
                                anima_cuda_ops::sub_into_bf16(s_hlast, s_h0, cached_body)?;
                                anima_cuda_ops::copy_tensor_inplace(prev_r0, s_r0)?;
                                slot.has_cache = true;
                                slot.consecutive_skips = 0;
                            }

                            // Stage 3: Tail (final_layer + unpatchify)
                            if !slot.failed && slot.graph_tail.is_none() {
                                match anima_cuda_ops::capture_cuda_graph(device, || {
                                    let v_b = dit
                                        .forward_video_tail_cached(
                                            s_hlast, s_temb, s_lora, dtype, orig_t, orig_h, orig_w,
                                        )
                                        .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                                    anima_cuda_ops::copy_tensor_inplace(&slot.static_v, &v_b)?;
                                    Ok(())
                                }) {
                                    Ok(g) => slot.graph_tail = Some(g),
                                    Err(e) => {
                                        eprintln!(
                                            "warning: FBCache Tail CUDA Graph capture failed, falling back to eager: {e}"
                                        );
                                        slot.failed = true;
                                    }
                                }
                            }
                            if let Some(ref gt) = slot.graph_tail {
                                anima_cuda_ops::launch_cuda_graph(gt, device)?;
                            } else {
                                let v_b = dit.forward_video_tail_cached(
                                    s_hlast, s_temb, s_lora, dtype, orig_t, orig_h, orig_w,
                                )?;
                                anima_cuda_ops::copy_tensor_inplace(&slot.static_v, &v_b)?;
                            }
                            slot.call_count += 1;
                        }
                    } else {
                        // Standard single-graph capture/replay mode.
                        if slot.call_count == 0 {
                            let _htod_guard =
                                device.as_cuda_device()?.enable_cuda_graph_htod_cache();
                            let v_b = dit.forward_video_cached(
                                &slot.static_x,
                                &slot.static_t,
                                &slot.ctx_b,
                                &slot.run_cache,
                            )?;
                            anima_cuda_ops::copy_tensor_inplace(&slot.static_v, &v_b)?;
                            slot.call_count += 1;
                        } else {
                            if slot.single_graph.is_none() {
                                match anima_cuda_ops::capture_cuda_graph(device, || {
                                    let v_b = dit
                                        .forward_video_cached(
                                            &slot.static_x,
                                            &slot.static_t,
                                            &slot.ctx_b,
                                            &slot.run_cache,
                                        )
                                        .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                                    anima_cuda_ops::copy_tensor_inplace(&slot.static_v, &v_b)?;
                                    Ok(())
                                }) {
                                    Ok(g) => slot.single_graph = Some(g),
                                    Err(e) => {
                                        eprintln!(
                                            "warning: CUDA Graph capture failed (B={}), falling back to eager: {e}",
                                            slot.batch
                                        );
                                        slot.failed = true;
                                    }
                                }
                            }
                            if let Some(ref graph) = slot.single_graph {
                                anima_cuda_ops::launch_cuda_graph(graph, device)?;
                            } else {
                                let v_b = dit.forward_video_cached(
                                    &slot.static_x,
                                    &slot.static_t,
                                    &slot.ctx_b,
                                    &slot.run_cache,
                                )?;
                                anima_cuda_ops::copy_tensor_inplace(&slot.static_v, &v_b)?;
                            }
                            slot.call_count += 1;
                        }
                    }

                    if cur_batch == 2 {
                        let v_cond = slot.static_v.narrow(0, 0, 1)?;
                        let v_uncond = slot.static_v.narrow(0, 1, 1)?;
                        let delta = (v_cond - &v_uncond)?;
                        return Ok((&v_uncond + (delta * opts.cfg as f64)?)?);
                    }
                    return Ok(slot.static_v.clone());
                }
            }

            // Eager path (CPU, --no-cuda-graph, or fallback after capture failure).
            if cur_batch == 1 && run_cache_b1_opt.is_none() {
                run_cache_b1_opt = Some(run_cache_b2_opt.as_ref().unwrap().slice_batch0()?);
            }
            if switched_b2_to_b1 && eager_has_cache {
                if let (Some(pr), Some(br)) = (eager_prev_r0.take(), eager_cached_body.take()) {
                    eager_prev_r0 = Some(pr.narrow(0, 0, 1)?.contiguous()?);
                    eager_cached_body = Some(br.narrow(0, 0, 1)?.contiguous()?);
                    eager_consecutive_skips = 0;
                }
            }

            if !use_cfg_this_step || use_batched {
                let x_b = if cur_batch == 2 {
                    Tensor::cat(&[x, x], 0)?
                } else {
                    x.clone()
                };
                let t_vec = if cur_batch == 2 {
                    vec![sigma, sigma]
                } else {
                    vec![sigma]
                };
                let t_b = Tensor::from_vec(t_vec, (cur_batch,), device)?.to_dtype(dtype)?;
                let ctx_b = if cur_batch == 2 {
                    ctx_b2_opt.as_ref().unwrap()
                } else {
                    &ctx_b1
                };
                let rc = if cur_batch == 2 {
                    run_cache_b2_opt.as_ref().unwrap()
                } else {
                    run_cache_b1_opt.as_ref().unwrap()
                };

                let v_b = if let Some(fb) = fbcache_cfg
                    && need_fbcache
                {
                    let (h0, r0, temb, lora) =
                        dit.forward_video_head_cached(&x_b, &t_b, ctx_b, rc)?;
                    let r0_c = r0.contiguous()?;
                    let is_hit = if fb_eligible
                        && eager_has_cache
                        && eager_consecutive_skips < fb.max_consecutive_skips
                        && let Some(ref prev) = eager_prev_r0
                    {
                        anima_cuda_ops::rel_l1_diff_bf16(&r0_c, prev)? < fb.threshold
                    } else {
                        false
                    };
                    let h_last = if is_hit {
                        eager_consecutive_skips += 1;
                        fbcache_hits += 1;
                        (&h0 + eager_cached_body.as_ref().unwrap())?
                    } else {
                        let hl = dit.forward_video_body_cached(&h0, &temb, &lora, ctx_b, rc)?;
                        eager_cached_body = Some((&hl - &h0)?);
                        eager_prev_r0 = Some(r0_c);
                        eager_has_cache = true;
                        eager_consecutive_skips = 0;
                        hl
                    };
                    dit.forward_video_tail_cached(
                        &h_last, &temb, &lora, dtype, orig_t, orig_h, orig_w,
                    )?
                } else {
                    dit.forward_video_cached(&x_b, &t_b, ctx_b, rc)?
                };

                if cur_batch == 2 {
                    let v_cond = v_b.narrow(0, 0, 1)?;
                    let v_uncond = v_b.narrow(0, 1, 1)?;
                    let delta = (v_cond - &v_uncond)?;
                    return Ok((&v_uncond + (delta * opts.cfg as f64)?)?);
                }
                return Ok(v_b);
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
    )?
    };

    if fbcache_cfg.is_some() || cfg_off_steps > 0 {
        println!(
            "sampling stats: fbcache_hits={fbcache_hits}/{total_evals}, cfg_off_steps={cfg_off_steps}/{total_steps}"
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
