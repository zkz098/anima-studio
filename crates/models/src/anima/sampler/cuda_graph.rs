use std::time::Instant;

use anyhow::Result;
use candle_core::{DType, Device, Tensor};

use super::fbcache_graph::{FbCacheExecArgs, FbCacheGraphState};
use super::teacache::TeaCacheConfig;
use super::teacache_graph::{TeaCacheExecArgs, TeaCacheGraphState};
use super::{
    BatchedRunState, FBCacheConfig, SamplerKind, SamplerOptions, SamplerRunState, apply_cfg,
    eval_velocity,
};
use crate::anima::{AnimaDiT, DiTRunCache};

struct SlotExecCtx<'a> {
    dit: &'a AnimaDiT,
    device: &'a Device,
    dtype: DType,
    orig_dims: (usize, usize, usize),
    streaming_offload: bool,
    fbcache_cfg: Option<FBCacheConfig>,
    teacache_cfg: Option<TeaCacheConfig>,
    fb_eligible: bool,
    allow_cond_graph: bool,
}

struct BatchGraphSlot {
    batch: usize,
    ctx_b: Tensor,
    run_cache: DiTRunCache,
    single_graph: Option<anima_cuda_ops::CudaGraphExec>,
    failed: bool,
    call_count: usize,
    static_x: Tensor,
    static_t: Tensor,
    static_v: Tensor,
    fbcache: Option<FbCacheGraphState>,
    teacache: Option<TeaCacheGraphState>,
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
        need_teacache_graph: bool,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let (orig_t, orig_h, orig_w) = orig_dims;
        let static_x = Tensor::zeros((batch, 16, orig_t, orig_h, orig_w), dtype, device)?;
        let static_t = Tensor::zeros((1,), DType::F32, device)?;
        let static_v = Tensor::zeros((batch, 16, orig_t, orig_h, orig_w), dtype, device)?;
        let fbcache = if need_fbcache {
            Some(FbCacheGraphState::new(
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

        let teacache = if need_teacache_graph {
            Some(TeaCacheGraphState::new(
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
            failed: false,
            call_count: 0,
            static_x,
            static_t,
            static_v,
            fbcache,
            teacache,
        })
    }

    fn seed_cache_from_batch0(&mut self, other: &BatchGraphSlot) -> Result<()> {
        if let (Some(src), Some(dst)) = (other.teacache.as_ref(), self.teacache.as_mut()) {
            dst.seed_from_batch0(src)?;
        }
        if let (Some(src), Some(dst)) = (other.fbcache.as_ref(), self.fbcache.as_mut()) {
            dst.seed_from_batch0(src)?;
        }
        Ok(())
    }

    fn execute_step(
        &mut self,
        ctx: &SlotExecCtx<'_>,
        fbcache_hits: &mut usize,
        teacache_hits: &mut usize,
    ) -> Result<()> {
        if let Some(tc_cfg) = ctx.teacache_cfg
            && let Some(ref mut tc) = self.teacache
        {
            let args = TeaCacheExecArgs {
                dit: ctx.dit,
                device: ctx.device,
                dtype: ctx.dtype,
                orig_dims: ctx.orig_dims,
                streaming_offload: ctx.streaming_offload,
                tc_cfg,
                tc_eligible: ctx.fb_eligible,
                static_x: &self.static_x,
                static_t: &self.static_t,
                static_v: &self.static_v,
                ctx_b: &self.ctx_b,
                run_cache: &self.run_cache,
            };
            tc.execute_step(&args, teacache_hits)
        } else if let Some(fb_cfg) = ctx.fbcache_cfg
            && let Some(ref mut fb) = self.fbcache
        {
            let args = FbCacheExecArgs {
                dit: ctx.dit,
                device: ctx.device,
                dtype: ctx.dtype,
                orig_dims: ctx.orig_dims,
                streaming_offload: ctx.streaming_offload,
                fb_cfg,
                fb_eligible: ctx.fb_eligible,
                allow_cond_graph: ctx.allow_cond_graph,
                static_x: &self.static_x,
                static_t: &self.static_t,
                static_v: &self.static_v,
                ctx_b: &self.ctx_b,
                run_cache: &self.run_cache,
            };
            fb.execute_step(&args, fbcache_hits)
        } else {
            self.execute_single_graph_step(ctx)
        }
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
                    tracing::warn!(
                        batch = self.batch,
                        error = %e,
                        "CUDA Graph capture failed, falling back to eager"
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
        need_teacache_graph: bool,
        streaming_offload: bool,
    ) -> Result<Self> {
        let slot_b2 = match batched {
            Some(b)
                if opts.use_cuda_graph
                    && device.is_cuda()
                    && (!streaming_offload || need_fbcache || need_teacache_graph) =>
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
                    need_teacache_graph,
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
        need_teacache_graph: bool,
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
                need_teacache_graph,
                device,
                dtype,
            )?;
            if (need_fbcache || need_teacache_graph)
                && let Some(ref b2) = self.slot_b2
            {
                new_slot.seed_cache_from_batch0(b2)?;
            }
            self.slot_b1 = Some(new_slot);
        } else if switched_b2_to_b1
            && (need_fbcache || need_teacache_graph)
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

    pub(super) fn drop_b2(&mut self, device: &Device) -> usize {
        let mut hits = 0usize;
        if let Some(b2) = self.slot_b2.take() {
            if let Some(ref fb) = b2.fbcache {
                hits += fb.collect_cond_hits(device);
            }
            drop(b2);
            let _ = anima_cuda_ops::cuda_mempool_trim(0);
        }
        hits
    }

    fn collect_cond_stats(&self, device: &Device) -> usize {
        let mut hits = 0usize;
        for slot in [self.slot_b2.as_ref(), self.slot_b1.as_ref()]
            .into_iter()
            .flatten()
        {
            if let Some(ref fb) = slot.fbcache {
                hits += fb.collect_cond_hits(device);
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
        prev_h: f64,
    },
}

impl FusedStepState {
    fn new(sampler: SamplerKind, x0: &Tensor) -> Result<Self> {
        match sampler {
            SamplerKind::DpmPlusPlus2M => Ok(Self::DpmPlusPlus2M {
                prev_x0: Tensor::zeros_like(x0)?,
                has_prev: false,
                prev_h: 0.0,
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
                anima_cuda_ops::cfg_euler_step_f32(x, v, batch, cfg, dt as f32)?;
            }
            Self::DpmPlusPlus2M {
                prev_x0,
                has_prev,
                prev_h,
            } => {
                let h = super::solvers::log_snr_step(sigma, sigma_next);
                let use_corr = *has_prev && prev_h.abs() > 1e-9 && sigma_next > 1e-6;
                let corr = if use_corr {
                    (0.5 * (h / *prev_h)) as f32
                } else {
                    0.0
                };
                let ratio = if sigma > 1e-6 {
                    sigma_next / sigma
                } else {
                    0.0
                };
                anima_cuda_ops::cfg_dpmpp2m_step_f32(
                    x, v, prev_x0, use_corr, batch, cfg, sigma, ratio, corr,
                )?;
                *has_prev = true;
                *prev_h = h;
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
        && !state.dit.has_timestep_gated_lora()
        && (!state.streaming_offload || state.need_fbcache || state.need_teacache_graph)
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
            let v_bf16 = v.to_dtype(state.dtype)?.contiguous()?;
            step_state.step(&x, &v_bf16, 1, 1.0, sigma, sigma_next, dt)?;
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
            state.need_teacache_graph,
            switched_b2_to_b1,
            state.device,
            state.dtype,
        )?;
        if switched_b2_to_b1 {
            state.fbcache_hits += state.cuda_slots.drop_b2(state.device);
            state.batched = None;
        }
    }
    let Some(slot) = state.cuda_slots.slot_mut(cur_batch) else {
        return Ok(false);
    };
    if slot.failed {
        return Ok(false);
    }

    if cur_batch == 2 {
        anima_cuda_ops::copy_f32_to_b2_bf16(&slot.static_x, x)?;
    } else {
        anima_cuda_ops::copy_f32_to_bf16(&slot.static_x, x)?;
    }
    anima_cuda_ops::fill_scalar_f32(&slot.static_t, sigma)?;

    let ctx = SlotExecCtx {
        dit: state.dit,
        device: state.device,
        dtype: state.dtype,
        orig_dims: state.orig_dims,
        streaming_offload: state.streaming_offload,
        fbcache_cfg: state.fbcache_cfg.filter(|_| state.need_fbcache),
        teacache_cfg: state.teacache_cfg.filter(|_| state.need_teacache_graph),
        fb_eligible,
        allow_cond_graph: true,
    };
    slot.execute_step(&ctx, &mut state.fbcache_hits, &mut state.teacache_hits)?;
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
            state.need_teacache_graph,
            switched_b2_to_b1,
            state.device,
            state.dtype,
        )?;
        if switched_b2_to_b1 {
            state.fbcache_hits += state.cuda_slots.drop_b2(state.device);
            state.batched = None;
        }
    }
    let Some(slot) = state.cuda_slots.slot_mut(cur_batch) else {
        return Ok(None);
    };
    if slot.failed {
        return Ok(None);
    }

    let x_dit = if x.dtype() == state.dtype {
        x.clone()
    } else {
        x.to_dtype(state.dtype)?
    };
    let x_b = if cur_batch == 2 {
        Tensor::cat(&[&x_dit, &x_dit], 0)?.contiguous()?
    } else {
        x_dit.contiguous()?
    };
    let t_b = Tensor::from_vec(vec![sigma], (1,), state.device)?;
    anima_cuda_ops::copy_tensor_inplace(&slot.static_x, &x_b)?;
    anima_cuda_ops::copy_tensor_inplace(&slot.static_t, &t_b)?;

    let ctx = SlotExecCtx {
        dit: state.dit,
        device: state.device,
        dtype: state.dtype,
        orig_dims: state.orig_dims,
        streaming_offload: state.streaming_offload,
        fbcache_cfg: state.fbcache_cfg.filter(|_| state.need_fbcache),
        teacache_cfg: state.teacache_cfg.filter(|_| state.need_teacache_graph),
        fb_eligible,
        allow_cond_graph: false,
    };
    slot.execute_step(&ctx, &mut state.fbcache_hits, &mut state.teacache_hits)?;

    if cur_batch == 2 {
        Ok(Some(apply_cfg(&slot.static_v, state.opts.cfg)?))
    } else {
        Ok(Some(slot.static_v.to_dtype(DType::F32)?))
    }
}
