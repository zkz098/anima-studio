use std::time::Instant;

use anyhow::Result;
use candle_core::{DType, Device, Tensor};

use super::{
    BatchedRunState, FBCacheConfig, SamplerKind, SamplerOptions, SamplerRunState, apply_cfg,
    eval_velocity,
};
use crate::anima::{AnimaDiT, DiTRunCache};

struct FbCacheBuffers {
    static_h0: Tensor,
    static_r0: Tensor,
    static_t_emb_silu: Tensor,
    static_adaln_lora: Tensor,
    static_h_last: Tensor,
    prev_r0: Tensor,
    cached_body_res: Tensor,
}

impl FbCacheBuffers {
    fn new(
        batch: usize,
        orig_dims: (usize, usize, usize),
        model_channels: usize,
        patch_temporal: usize,
        patch_spatial: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let (orig_t, orig_h, orig_w) = orig_dims;
        let h_shape = (
            batch,
            orig_t / patch_temporal,
            orig_h / patch_spatial,
            orig_w / patch_spatial,
            model_channels,
        );
        Ok(Self {
            static_h0: Tensor::zeros(h_shape, dtype, device)?,
            static_r0: Tensor::zeros(h_shape, dtype, device)?,
            static_t_emb_silu: Tensor::zeros((batch, 1, model_channels), dtype, device)?,
            static_adaln_lora: Tensor::zeros((batch, 1, 3 * model_channels), dtype, device)?,
            static_h_last: Tensor::zeros(h_shape, dtype, device)?,
            prev_r0: Tensor::zeros(h_shape, dtype, device)?,
            cached_body_res: Tensor::zeros(h_shape, dtype, device)?,
        })
    }
}

struct SlotExecCtx<'a> {
    dit: &'a AnimaDiT,
    device: &'a Device,
    dtype: DType,
    orig_dims: (usize, usize, usize),
    streaming_offload: bool,
    fbcache_cfg: Option<FBCacheConfig>,
    fb_eligible: bool,
    allow_cond_graph: bool,
}

struct BatchGraphSlot {
    batch: usize,
    ctx_b: Tensor,
    run_cache: DiTRunCache,
    single_graph: Option<anima_cuda_ops::CudaGraphExec>,
    cond_graph: Option<anima_cuda_ops::FbCacheCondGraph>,
    cond_graph_failed: bool,
    cond_graph_needs_reset: bool,
    graph_head: Option<anima_cuda_ops::CudaGraphExec>,
    graph_body: Option<anima_cuda_ops::CudaGraphExec>,
    graph_tail: Option<anima_cuda_ops::CudaGraphExec>,
    failed: bool,
    call_count: usize,
    static_x: Tensor,
    static_t: Tensor,
    static_v: Tensor,
    fbcache: Option<FbCacheBuffers>,
    has_cache: bool,
    consecutive_skips: usize,
}

impl BatchGraphSlot {
    #[allow(clippy::too_many_arguments)]
    fn new(
        batch: usize,
        orig_dims: (usize, usize, usize),
        model_channels: usize,
        patch_temporal: usize,
        patch_spatial: usize,
        ctx_b: Tensor,
        run_cache: DiTRunCache,
        need_fbcache: bool,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let (orig_t, orig_h, orig_w) = orig_dims;
        let static_x = Tensor::zeros((batch, 16, orig_t, orig_h, orig_w), dtype, device)?;
        let static_t = Tensor::zeros((batch,), dtype, device)?;
        let static_v = Tensor::zeros((batch, 16, orig_t, orig_h, orig_w), dtype, device)?;
        let fbcache = if need_fbcache {
            Some(FbCacheBuffers::new(
                batch,
                orig_dims,
                model_channels,
                patch_temporal,
                patch_spatial,
                device,
                dtype,
            )?)
        } else {
            None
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
            fbcache,
            has_cache: false,
            consecutive_skips: 0,
        })
    }

    fn seed_cache_from_batch0(&mut self, other: &BatchGraphSlot) -> Result<()> {
        if !other.has_cache {
            return Ok(());
        }
        if let (Some(src), Some(dst)) = (other.fbcache.as_ref(), self.fbcache.as_ref()) {
            let r0_b0 = src.prev_r0.narrow(0, 0, 1)?.contiguous()?;
            let body_b0 = src.cached_body_res.narrow(0, 0, 1)?.contiguous()?;
            anima_cuda_ops::copy_tensor_inplace(&dst.prev_r0, &r0_b0)?;
            anima_cuda_ops::copy_tensor_inplace(&dst.cached_body_res, &body_b0)?;
            self.has_cache = true;
            self.consecutive_skips = 0;
            self.cond_graph_needs_reset = true;
        }
        Ok(())
    }

    fn execute_step(&mut self, ctx: &SlotExecCtx<'_>, fbcache_hits: &mut usize) -> Result<()> {
        if let Some(fb_cfg) = ctx.fbcache_cfg
            && self.fbcache.is_some()
        {
            self.execute_fbcache_step(ctx, fb_cfg, fbcache_hits)
        } else {
            self.execute_single_graph_step(ctx)
        }
    }

    fn execute_fbcache_step(
        &mut self,
        ctx: &SlotExecCtx<'_>,
        fb_cfg: FBCacheConfig,
        fbcache_hits: &mut usize,
    ) -> Result<()> {
        if self.call_count == 0 {
            return self.run_fbcache_warmup(ctx);
        }

        if ctx.allow_cond_graph && !ctx.streaming_offload {
            self.try_build_cond_graph(ctx);
            if let Some(ref cg) = self.cond_graph {
                cg.set_params(
                    ctx.device,
                    ctx.fb_eligible,
                    fb_cfg.max_consecutive_skips,
                    fb_cfg.threshold,
                    self.cond_graph_needs_reset,
                    self.has_cache,
                )?;
                self.cond_graph_needs_reset = false;
                cg.launch(ctx.device)?;
                self.call_count += 1;
                return Ok(());
            }
        }

        self.run_fbcache_3stage(ctx, fb_cfg, fbcache_hits)
    }

    fn run_head_eager(&self, ctx: &SlotExecCtx<'_>, fb: &FbCacheBuffers) -> Result<()> {
        let (h0, r0, temb, lora) = ctx.dit.forward_video_head_cached(
            &self.static_x,
            &self.static_t,
            &self.ctx_b,
            &self.run_cache,
        )?;
        anima_cuda_ops::copy_tensor_inplace(&fb.static_h0, &h0)?;
        anima_cuda_ops::copy_tensor_inplace(&fb.static_r0, &r0)?;
        anima_cuda_ops::copy_tensor_inplace(&fb.static_t_emb_silu, &temb)?;
        anima_cuda_ops::copy_tensor_inplace(&fb.static_adaln_lora, &lora)?;
        Ok(())
    }

    fn run_body_eager(&self, ctx: &SlotExecCtx<'_>, fb: &FbCacheBuffers) -> Result<()> {
        let h_last = ctx.dit.forward_video_body_cached(
            &fb.static_h0,
            &fb.static_t_emb_silu,
            &fb.static_adaln_lora,
            &self.ctx_b,
            &self.run_cache,
        )?;
        anima_cuda_ops::copy_tensor_inplace(&fb.static_h_last, &h_last)?;
        Ok(())
    }

    fn run_tail_eager(&self, ctx: &SlotExecCtx<'_>, fb: &FbCacheBuffers) -> Result<()> {
        let (orig_t, orig_h, orig_w) = ctx.orig_dims;
        let v_b = ctx.dit.forward_video_tail_cached(
            &fb.static_h_last,
            &fb.static_t_emb_silu,
            &fb.static_adaln_lora,
            ctx.dtype,
            orig_t,
            orig_h,
            orig_w,
        )?;
        anima_cuda_ops::copy_tensor_inplace(&self.static_v, &v_b)?;
        Ok(())
    }

    fn run_fbcache_warmup(&mut self, ctx: &SlotExecCtx<'_>) -> Result<()> {
        let Some(ref fb) = self.fbcache else {
            return Ok(());
        };
        let _htod_guard = ctx.device.as_cuda_device()?.enable_cuda_graph_htod_cache();
        self.run_head_eager(ctx, fb)?;
        self.run_body_eager(ctx, fb)?;
        self.run_tail_eager(ctx, fb)?;
        anima_cuda_ops::sub_into_bf16(&fb.static_h_last, &fb.static_h0, &fb.cached_body_res)?;
        anima_cuda_ops::copy_tensor_inplace(&fb.prev_r0, &fb.static_r0)?;
        self.has_cache = true;
        self.consecutive_skips = 0;
        self.cond_graph_needs_reset = true;
        self.call_count += 1;
        Ok(())
    }

    fn try_build_cond_graph(&mut self, ctx: &SlotExecCtx<'_>) {
        if self.cond_graph_failed
            || self.cond_graph.is_some()
            || std::env::var_os("ANIMA_FBCACHE_COND_GRAPH").is_none()
        {
            return;
        }
        let Some(ref fb) = self.fbcache else {
            return;
        };
        // Opt-in CUDA 12.4+/13.1 single conditional graph (disabled by default
        // because Candle's `cudaMallocAsync` emits MemAlloc/MemFree nodes
        // disallowed inside conditional nodes on current CUDA).
        match anima_cuda_ops::FbCacheCondGraph::build(
            ctx.device,
            &fb.static_r0,
            &fb.prev_r0,
            || {
                self.run_head_eager(ctx, fb)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))
            },
            || {
                self.run_body_eager(ctx, fb)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                anima_cuda_ops::sub_into_bf16(
                    &fb.static_h_last,
                    &fb.static_h0,
                    &fb.cached_body_res,
                )?;
                anima_cuda_ops::copy_tensor_inplace(&fb.prev_r0, &fb.static_r0)?;
                Ok(())
            },
            || anima_cuda_ops::add_into_bf16(&fb.static_h0, &fb.cached_body_res, &fb.static_h_last),
            || {
                self.run_tail_eager(ctx, fb)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))
            },
        ) {
            Ok(cg) => {
                self.cond_graph = Some(cg);
                self.cond_graph_needs_reset = true;
            }
            Err(e) => {
                eprintln!(
                    "warning: Conditional FBCache graph failed, falling back to 3-stage graph: {e}"
                );
                self.cond_graph_failed = true;
            }
        }
    }

    fn run_fbcache_3stage(
        &mut self,
        ctx: &SlotExecCtx<'_>,
        fb_cfg: FBCacheConfig,
        fbcache_hits: &mut usize,
    ) -> Result<()> {
        let Some(ref fb) = self.fbcache else {
            return Ok(());
        };
        if self.graph_head.is_none() {
            match anima_cuda_ops::capture_cuda_graph(ctx.device, || {
                self.run_head_eager(ctx, fb)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))
            }) {
                Ok(g) => self.graph_head = Some(g),
                Err(e) => {
                    eprintln!(
                        "warning: FBCache Head CUDA Graph capture failed, falling back to eager: {e}"
                    );
                    self.failed = true;
                }
            }
        }
        if let Some(ref gh) = self.graph_head {
            anima_cuda_ops::launch_cuda_graph(gh, ctx.device)?;
        } else {
            self.run_head_eager(ctx, fb)?;
        }

        let is_hit = !self.failed
            && ctx.fb_eligible
            && self.has_cache
            && self.consecutive_skips < fb_cfg.max_consecutive_skips
            && anima_cuda_ops::rel_l1_diff_bf16(&fb.static_r0, &fb.prev_r0)? < fb_cfg.threshold;

        if is_hit {
            anima_cuda_ops::add_into_bf16(&fb.static_h0, &fb.cached_body_res, &fb.static_h_last)?;
            self.consecutive_skips += 1;
            *fbcache_hits += 1;
        } else {
            self.run_body_stage(ctx)?;
        }

        self.run_tail_stage(ctx)?;
        self.call_count += 1;
        Ok(())
    }

    fn run_body_stage(&mut self, ctx: &SlotExecCtx<'_>) -> Result<()> {
        let Some(ref fb) = self.fbcache else {
            return Ok(());
        };
        if !ctx.streaming_offload && !self.failed && self.graph_body.is_none() {
            match anima_cuda_ops::capture_cuda_graph(ctx.device, || {
                self.run_body_eager(ctx, fb)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))
            }) {
                Ok(g) => self.graph_body = Some(g),
                Err(e) => {
                    eprintln!(
                        "warning: FBCache Body CUDA Graph capture failed, falling back to eager: {e}"
                    );
                    self.failed = true;
                }
            }
        }
        if !ctx.streaming_offload
            && let Some(ref gb) = self.graph_body
        {
            anima_cuda_ops::launch_cuda_graph(gb, ctx.device)?;
        } else {
            self.run_body_eager(ctx, fb)?;
        }
        anima_cuda_ops::sub_into_bf16(&fb.static_h_last, &fb.static_h0, &fb.cached_body_res)?;
        anima_cuda_ops::copy_tensor_inplace(&fb.prev_r0, &fb.static_r0)?;
        self.has_cache = true;
        self.consecutive_skips = 0;
        Ok(())
    }

    fn run_tail_stage(&mut self, ctx: &SlotExecCtx<'_>) -> Result<()> {
        let Some(ref fb) = self.fbcache else {
            return Ok(());
        };
        if !self.failed && self.graph_tail.is_none() {
            match anima_cuda_ops::capture_cuda_graph(ctx.device, || {
                self.run_tail_eager(ctx, fb)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))
            }) {
                Ok(g) => self.graph_tail = Some(g),
                Err(e) => {
                    eprintln!(
                        "warning: FBCache Tail CUDA Graph capture failed, falling back to eager: {e}"
                    );
                    self.failed = true;
                }
            }
        }
        if let Some(ref gt) = self.graph_tail {
            anima_cuda_ops::launch_cuda_graph(gt, ctx.device)?;
        } else {
            self.run_tail_eager(ctx, fb)?;
        }
        Ok(())
    }

    fn execute_single_graph_step(&mut self, ctx: &SlotExecCtx<'_>) -> Result<()> {
        if self.call_count == 0 {
            let _htod_guard = ctx.device.as_cuda_device()?.enable_cuda_graph_htod_cache();
            self.run_single_eager(ctx)?;
            self.call_count += 1;
            return Ok(());
        }
        if self.single_graph.is_none() {
            match anima_cuda_ops::capture_cuda_graph(ctx.device, || {
                self.run_single_eager(ctx)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))
            }) {
                Ok(g) => self.single_graph = Some(g),
                Err(e) => {
                    eprintln!(
                        "warning: CUDA Graph capture failed (B={}), falling back to eager: {e}",
                        self.batch
                    );
                    self.failed = true;
                }
            }
        }
        if let Some(ref graph) = self.single_graph {
            anima_cuda_ops::launch_cuda_graph(graph, ctx.device)?;
        } else {
            self.run_single_eager(ctx)?;
        }
        self.call_count += 1;
        Ok(())
    }

    fn run_single_eager(&self, ctx: &SlotExecCtx<'_>) -> Result<()> {
        let v_b = ctx.dit.forward_video_cached(
            &self.static_x,
            &self.static_t,
            &self.ctx_b,
            &self.run_cache,
        )?;
        anima_cuda_ops::copy_tensor_inplace(&self.static_v, &v_b)?;
        Ok(())
    }
}

pub(super) struct CudaGraphSlots {
    slot_b2: Option<BatchGraphSlot>,
    slot_b1: Option<BatchGraphSlot>,
}

impl CudaGraphSlots {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        dit: &AnimaDiT,
        opts: &SamplerOptions,
        device: &Device,
        dtype: DType,
        orig_dims: (usize, usize, usize),
        batched: Option<&BatchedRunState>,
        need_fbcache: bool,
        streaming_offload: bool,
    ) -> Result<Self> {
        let slot_b2 = match batched {
            Some(b)
                if opts.use_cuda_graph
                    && device.is_cuda()
                    && (!streaming_offload || need_fbcache) =>
            {
                let cfg = dit.config();
                Some(BatchGraphSlot::new(
                    2,
                    orig_dims,
                    cfg.model_channels,
                    cfg.patch_temporal,
                    cfg.patch_spatial,
                    b.ctx_b2.clone(),
                    b.run_cache_b2.clone(),
                    need_fbcache,
                    device,
                    dtype,
                )?)
            }
            _ => None,
        };
        Ok(Self {
            slot_b2,
            slot_b1: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_b1_slot(
        &mut self,
        dit: &AnimaDiT,
        orig_dims: (usize, usize, usize),
        ctx_b1: &Tensor,
        rc_b1: DiTRunCache,
        need_fbcache: bool,
        switched_b2_to_b1: bool,
        device: &Device,
        dtype: DType,
    ) -> Result<()> {
        if self.slot_b1.is_none() {
            let cfg = dit.config();
            let mut new_slot = BatchGraphSlot::new(
                1,
                orig_dims,
                cfg.model_channels,
                cfg.patch_temporal,
                cfg.patch_spatial,
                ctx_b1.clone(),
                rc_b1,
                need_fbcache,
                device,
                dtype,
            )?;
            if need_fbcache && let Some(ref b2) = self.slot_b2 {
                new_slot.seed_cache_from_batch0(b2)?;
            }
            self.slot_b1 = Some(new_slot);
        } else if switched_b2_to_b1
            && need_fbcache
            && let (Some(b2), Some(b1)) = (self.slot_b2.as_ref(), self.slot_b1.as_mut())
        {
            b1.seed_cache_from_batch0(b2)?;
        }
        Ok(())
    }

    fn slot_mut(&mut self, cur_batch: usize) -> Option<&mut BatchGraphSlot> {
        if cur_batch == 2 {
            self.slot_b2.as_mut()
        } else {
            self.slot_b1.as_mut()
        }
    }

    fn collect_cond_stats(&self, device: &Device) -> usize {
        let mut hits = 0usize;
        for slot in [self.slot_b2.as_ref(), self.slot_b1.as_ref()]
            .into_iter()
            .flatten()
        {
            if let Some(ref cg) = slot.cond_graph
                && let Ok((h, _e)) = cg.read_stats(device)
            {
                hits += h;
            }
        }
        hits
    }
}

enum FusedStepState {
    Euler,
    DpmPlusPlus2M {
        prev_x0: Tensor,
        has_prev: bool,
        prev_dt: f64,
    },
}

impl FusedStepState {
    fn new(sampler: SamplerKind, x0: &Tensor) -> Result<Self> {
        match sampler {
            SamplerKind::DpmPlusPlus2M => Ok(Self::DpmPlusPlus2M {
                prev_x0: Tensor::zeros_like(x0)?,
                has_prev: false,
                prev_dt: 0.0,
            }),
            _ => Ok(Self::Euler),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        x: &Tensor,
        v: &Tensor,
        batch: usize,
        cfg: f32,
        sigma: f32,
        sigma_next: f32,
        dt: f64,
    ) -> Result<()> {
        match self {
            Self::Euler => {
                anima_cuda_ops::cfg_euler_step_bf16(x, v, batch, cfg, dt as f32)?;
            }
            Self::DpmPlusPlus2M {
                prev_x0,
                has_prev,
                prev_dt,
            } => {
                let use_corr = *has_prev && prev_dt.abs() > 1e-9 && sigma_next > 1e-6;
                let corr = if use_corr {
                    (0.5 * (dt / *prev_dt)) as f32
                } else {
                    0.0
                };
                let ratio = if sigma > 1e-6 {
                    sigma_next / sigma
                } else {
                    0.0
                };
                anima_cuda_ops::cfg_dpmpp2m_step_bf16(
                    x, v, prev_x0, use_corr, batch, cfg, sigma, ratio, corr,
                )?;
                *has_prev = true;
                *prev_dt = dt;
            }
        }
        Ok(())
    }
}

pub(super) enum FusedOutcome<F> {
    Completed(Tensor),
    Skipped(F),
}

pub(super) fn try_run_fused_loop<F>(
    state: &mut SamplerRunState<'_>,
    x0: &Tensor,
    sigmas: &[f32],
    mut on_step: F,
) -> Result<FusedOutcome<F>>
where
    F: FnMut(usize, usize, f32, &Tensor) -> bool,
{
    let use_fused = state.device.is_cuda()
        && state.dtype == DType::BF16
        && state.opts.use_cuda_graph
        && (!state.streaming_offload || state.need_fbcache)
        && matches!(
            state.opts.sampler,
            SamplerKind::Euler | SamplerKind::DpmPlusPlus2M
        );
    if !use_fused {
        return Ok(FusedOutcome::Skipped(on_step));
    }

    let x = x0.contiguous()?;
    let mut step_state = FusedStepState::new(state.opts.sampler, &x)?;

    for i in 0..state.total_steps {
        let step_start = Instant::now();
        let sigma = sigmas[i];
        let sigma_next = sigmas[i + 1];
        let dt = (sigma_next - sigma) as f64;
        let (use_cfg, cur_batch, switched_b2_to_b1, fb_eligible) = state.prepare_step(i);

        let ran_fused = (!use_cfg || state.use_batched)
            && run_fused_graph_step(
                state,
                &x,
                sigma,
                sigma_next,
                dt,
                cur_batch,
                switched_b2_to_b1,
                fb_eligible,
                &mut step_state,
            )?;

        if !ran_fused {
            let v = eval_velocity(
                state.dit,
                &x,
                sigma,
                &state.pos_ctx,
                if use_cfg {
                    state.neg_ctx.as_ref()
                } else {
                    None
                },
                state.opts.cfg,
                state.opts.batched_cfg,
                state.device,
                state.dtype,
            )?;
            step_state.step(&x, &v, 1, 1.0, sigma, sigma_next, dt)?;
        }

        let elapsed = step_start.elapsed().as_secs_f32().max(1e-6);
        if !on_step(i + 1, state.total_steps, 1.0 / elapsed, &x) {
            break;
        }
    }

    state.fbcache_hits += state.cuda_slots.collect_cond_stats(state.device);
    Ok(FusedOutcome::Completed(x))
}

#[allow(clippy::too_many_arguments)]
fn run_fused_graph_step(
    state: &mut SamplerRunState<'_>,
    x: &Tensor,
    sigma: f32,
    sigma_next: f32,
    dt: f64,
    cur_batch: usize,
    switched_b2_to_b1: bool,
    fb_eligible: bool,
    step_state: &mut FusedStepState,
) -> Result<bool> {
    if cur_batch == 1 {
        let rc_b1 = state.ensure_run_cache_b1()?;
        state.cuda_slots.ensure_b1_slot(
            state.dit,
            state.orig_dims,
            &state.ctx_b1,
            rc_b1,
            state.need_fbcache,
            switched_b2_to_b1,
            state.device,
            state.dtype,
        )?;
    }
    let Some(slot) = state.cuda_slots.slot_mut(cur_batch) else {
        return Ok(false);
    };
    if slot.failed {
        return Ok(false);
    }

    if cur_batch == 2 {
        anima_cuda_ops::copy_broadcast_b2_bf16(&slot.static_x, x)?;
    } else {
        anima_cuda_ops::copy_tensor_inplace(&slot.static_x, x)?;
    }
    anima_cuda_ops::fill_scalar_bf16(&slot.static_t, sigma)?;

    let ctx = SlotExecCtx {
        dit: state.dit,
        device: state.device,
        dtype: state.dtype,
        orig_dims: state.orig_dims,
        streaming_offload: state.streaming_offload,
        fbcache_cfg: state.fbcache_cfg.filter(|_| state.need_fbcache),
        fb_eligible,
        allow_cond_graph: true,
    };
    slot.execute_step(&ctx, &mut state.fbcache_hits)?;
    step_state.step(
        x,
        &slot.static_v,
        cur_batch,
        state.opts.cfg,
        sigma,
        sigma_next,
        dt,
    )?;
    Ok(true)
}

pub(super) fn try_eval_cuda_graph_step(
    state: &mut SamplerRunState<'_>,
    x: &Tensor,
    sigma: f32,
    cur_batch: usize,
    switched_b2_to_b1: bool,
    fb_eligible: bool,
) -> Result<Option<Tensor>> {
    if cur_batch == 1 {
        let rc_b1 = state.ensure_run_cache_b1()?;
        state.cuda_slots.ensure_b1_slot(
            state.dit,
            state.orig_dims,
            &state.ctx_b1,
            rc_b1,
            state.need_fbcache,
            switched_b2_to_b1,
            state.device,
            state.dtype,
        )?;
    }
    let Some(slot) = state.cuda_slots.slot_mut(cur_batch) else {
        return Ok(None);
    };
    if slot.failed {
        return Ok(None);
    }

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
    let t_b = Tensor::from_vec(t_vec, (cur_batch,), state.device)?.to_dtype(state.dtype)?;
    anima_cuda_ops::copy_tensor_inplace(&slot.static_x, &x_b)?;
    anima_cuda_ops::copy_tensor_inplace(&slot.static_t, &t_b)?;

    let ctx = SlotExecCtx {
        dit: state.dit,
        device: state.device,
        dtype: state.dtype,
        orig_dims: state.orig_dims,
        streaming_offload: state.streaming_offload,
        fbcache_cfg: state.fbcache_cfg.filter(|_| state.need_fbcache),
        fb_eligible,
        allow_cond_graph: false,
    };
    slot.execute_step(&ctx, &mut state.fbcache_hits)?;

    if cur_batch == 2 {
        Ok(Some(apply_cfg(&slot.static_v, state.opts.cfg)?))
    } else {
        Ok(Some(slot.static_v.clone()))
    }
}
