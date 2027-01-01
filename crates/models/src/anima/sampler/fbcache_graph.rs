use anyhow::Result;
use candle_core::{DType, Device, Tensor};

use super::FBCacheConfig;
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
            static_t_emb_silu: Tensor::zeros((1, 1, model_channels), dtype, device)?,
            static_adaln_lora: Tensor::zeros((1, 1, 3 * model_channels), dtype, device)?,
            static_h_last: Tensor::zeros(h_shape, dtype, device)?,
            prev_r0: Tensor::zeros(h_shape, dtype, device)?,
            cached_body_res: Tensor::zeros(h_shape, dtype, device)?,
        })
    }
}

pub(super) struct FbCacheExecArgs<'a> {
    pub(super) dit: &'a AnimaDiT,
    pub(super) device: &'a Device,
    pub(super) dtype: DType,
    pub(super) orig_dims: (usize, usize, usize),
    pub(super) streaming_offload: bool,
    pub(super) fb_cfg: FBCacheConfig,
    pub(super) fb_eligible: bool,
    pub(super) allow_cond_graph: bool,
    pub(super) static_x: &'a Tensor,
    pub(super) static_t: &'a Tensor,
    pub(super) static_v: &'a Tensor,
    pub(super) ctx_b: &'a Tensor,
    pub(super) run_cache: &'a DiTRunCache,
}

pub(super) struct FbCacheGraphState {
    buffers: FbCacheBuffers,
    cond_graph: Option<anima_cuda_ops::FbCacheCondGraph>,
    cond_graph_failed: bool,
    cond_graph_needs_reset: bool,
    graph_head: Option<anima_cuda_ops::CudaGraphExec>,
    graph_body: Option<anima_cuda_ops::CudaGraphExec>,
    graph_tail: Option<anima_cuda_ops::CudaGraphExec>,
    failed: bool,
    call_count: usize,
    has_cache: bool,
    consecutive_skips: usize,
}

impl FbCacheGraphState {
    pub(super) fn new(
        batch: usize,
        orig_dims: (usize, usize, usize),
        model_channels: usize,
        patch_temporal: usize,
        patch_spatial: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        Ok(Self {
            buffers: FbCacheBuffers::new(
                batch,
                orig_dims,
                model_channels,
                patch_temporal,
                patch_spatial,
                device,
                dtype,
            )?,
            cond_graph: None,
            cond_graph_failed: false,
            cond_graph_needs_reset: true,
            graph_head: None,
            graph_body: None,
            graph_tail: None,
            failed: false,
            call_count: 0,
            has_cache: false,
            consecutive_skips: 0,
        })
    }

    pub(super) fn seed_from_batch0(&mut self, other: &FbCacheGraphState) -> Result<()> {
        if !other.has_cache {
            return Ok(());
        }
        let r0_b0 = other.buffers.prev_r0.narrow(0, 0, 1)?.contiguous()?;
        let body_b0 = other
            .buffers
            .cached_body_res
            .narrow(0, 0, 1)?
            .contiguous()?;
        anima_cuda_ops::copy_tensor_inplace(&self.buffers.prev_r0, &r0_b0)?;
        anima_cuda_ops::copy_tensor_inplace(&self.buffers.cached_body_res, &body_b0)?;
        self.has_cache = true;
        self.consecutive_skips = 0;
        self.cond_graph_needs_reset = true;
        Ok(())
    }

    pub(super) fn collect_cond_hits(&self, device: &Device) -> usize {
        if let Some(ref cg) = self.cond_graph
            && let Ok((h, _e)) = cg.read_stats(device)
        {
            h
        } else {
            0
        }
    }

    pub(super) fn execute_step(
        &mut self,
        args: &FbCacheExecArgs<'_>,
        fbcache_hits: &mut usize,
    ) -> Result<()> {
        if self.call_count == 0 {
            return self.run_warmup(args);
        }

        if args.allow_cond_graph && !args.streaming_offload {
            self.try_build_cond_graph(args);
            if let Some(ref cg) = self.cond_graph {
                cg.set_params(
                    args.device,
                    args.fb_eligible,
                    args.fb_cfg.max_consecutive_skips,
                    args.fb_cfg.threshold,
                    self.cond_graph_needs_reset,
                    self.has_cache,
                )?;
                self.cond_graph_needs_reset = false;
                cg.launch(args.device)?;
                self.call_count += 1;
                return Ok(());
            }
        }

        self.run_3stage(args, fbcache_hits)
    }

    fn run_head_eager(&self, args: &FbCacheExecArgs<'_>) -> Result<()> {
        let fb = &self.buffers;
        let (h0, r0, temb, lora) = args.dit.forward_video_head_cached(
            args.static_x,
            args.static_t,
            args.ctx_b,
            args.run_cache,
        )?;
        anima_cuda_ops::copy_tensor_inplace(&fb.static_h0, &h0)?;
        anima_cuda_ops::copy_tensor_inplace(&fb.static_r0, &r0)?;
        anima_cuda_ops::copy_tensor_inplace(&fb.static_t_emb_silu, &temb)?;
        anima_cuda_ops::copy_tensor_inplace(&fb.static_adaln_lora, &lora)?;
        Ok(())
    }

    fn run_body_eager(&self, args: &FbCacheExecArgs<'_>) -> Result<()> {
        let fb = &self.buffers;
        let h_last = args.dit.forward_video_body_cached(
            &fb.static_h0,
            &fb.static_t_emb_silu,
            &fb.static_adaln_lora,
            args.ctx_b,
            args.run_cache,
        )?;
        anima_cuda_ops::copy_tensor_inplace(&fb.static_h_last, &h_last)?;
        Ok(())
    }

    fn run_tail_eager(&self, args: &FbCacheExecArgs<'_>) -> Result<()> {
        let fb = &self.buffers;
        let (orig_t, orig_h, orig_w) = args.orig_dims;
        let v_b = args.dit.forward_video_tail_cached(
            &fb.static_h_last,
            &fb.static_t_emb_silu,
            &fb.static_adaln_lora,
            args.dtype,
            orig_t,
            orig_h,
            orig_w,
        )?;
        anima_cuda_ops::copy_tensor_inplace(args.static_v, &v_b)?;
        Ok(())
    }

    fn run_warmup(&mut self, args: &FbCacheExecArgs<'_>) -> Result<()> {
        let _htod_guard = args.device.as_cuda_device()?.enable_cuda_graph_htod_cache();
        self.run_head_eager(args)?;
        self.run_body_eager(args)?;
        self.run_tail_eager(args)?;
        let fb = &self.buffers;
        anima_cuda_ops::sub_into_bf16(&fb.static_h_last, &fb.static_h0, &fb.cached_body_res)?;
        anima_cuda_ops::copy_tensor_inplace(&fb.prev_r0, &fb.static_r0)?;
        self.has_cache = true;
        self.consecutive_skips = 0;
        self.cond_graph_needs_reset = true;
        self.call_count += 1;
        Ok(())
    }

    fn try_build_cond_graph(&mut self, args: &FbCacheExecArgs<'_>) {
        if self.cond_graph_failed
            || self.cond_graph.is_some()
            || !crate::anima::use_fbcache_cond_graph()
        {
            return;
        }
        let fb = &self.buffers;
        // Opt-in CUDA 12.4+/13.1 single conditional graph (disabled by default
        // because Candle's `cudaMallocAsync` emits MemAlloc/MemFree nodes
        // disallowed inside conditional nodes on current CUDA).
        match anima_cuda_ops::FbCacheCondGraph::build(
            args.device,
            &fb.static_r0,
            &fb.prev_r0,
            || {
                self.run_head_eager(args)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))
            },
            || {
                self.run_body_eager(args)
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
                self.run_tail_eager(args)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))
            },
        ) {
            Ok(cg) => {
                self.cond_graph = Some(cg);
                self.cond_graph_needs_reset = true;
            }
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "Conditional FBCache graph failed, falling back to 3-stage graph"
                );
                self.cond_graph_failed = true;
            }
        }
    }

    fn run_3stage(&mut self, args: &FbCacheExecArgs<'_>, fbcache_hits: &mut usize) -> Result<()> {
        if !self.failed && self.graph_head.is_none() {
            match anima_cuda_ops::capture_cuda_graph(args.device, || {
                self.run_head_eager(args)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))
            }) {
                Ok(g) => self.graph_head = Some(g),
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "FBCache Head CUDA Graph capture failed, falling back to eager"
                    );
                    self.failed = true;
                }
            }
        }
        if let Some(ref gh) = self.graph_head {
            anima_cuda_ops::launch_cuda_graph(gh, args.device)?;
        } else {
            self.run_head_eager(args)?;
        }

        let fb = &self.buffers;
        let is_hit = !self.failed
            && args.fb_eligible
            && self.has_cache
            && self.consecutive_skips < args.fb_cfg.max_consecutive_skips
            && anima_cuda_ops::rel_l1_diff_bf16(&fb.static_r0, &fb.prev_r0)?
                < args.fb_cfg.threshold;

        if is_hit {
            anima_cuda_ops::add_into_bf16(&fb.static_h0, &fb.cached_body_res, &fb.static_h_last)?;
            self.consecutive_skips += 1;
            *fbcache_hits += 1;
        } else {
            self.run_body_stage(args)?;
        }

        self.run_tail_stage(args)?;
        self.call_count += 1;
        Ok(())
    }

    fn run_body_stage(&mut self, args: &FbCacheExecArgs<'_>) -> Result<()> {
        if !args.streaming_offload && !self.failed && self.graph_body.is_none() {
            match anima_cuda_ops::capture_cuda_graph(args.device, || {
                self.run_body_eager(args)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))
            }) {
                Ok(g) => self.graph_body = Some(g),
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "FBCache Body CUDA Graph capture failed, falling back to eager"
                    );
                    self.failed = true;
                }
            }
        }
        if !args.streaming_offload
            && let Some(ref gb) = self.graph_body
        {
            anima_cuda_ops::launch_cuda_graph(gb, args.device)?;
        } else {
            self.run_body_eager(args)?;
        }
        let fb = &self.buffers;
        anima_cuda_ops::sub_into_bf16(&fb.static_h_last, &fb.static_h0, &fb.cached_body_res)?;
        anima_cuda_ops::copy_tensor_inplace(&fb.prev_r0, &fb.static_r0)?;
        self.has_cache = true;
        self.consecutive_skips = 0;
        Ok(())
    }

    fn run_tail_stage(&mut self, args: &FbCacheExecArgs<'_>) -> Result<()> {
        if !self.failed && self.graph_tail.is_none() {
            match anima_cuda_ops::capture_cuda_graph(args.device, || {
                self.run_tail_eager(args)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))
            }) {
                Ok(g) => self.graph_tail = Some(g),
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "FBCache Tail CUDA Graph capture failed, falling back to eager"
                    );
                    self.failed = true;
                }
            }
        }
        if let Some(ref gt) = self.graph_tail {
            anima_cuda_ops::launch_cuda_graph(gt, args.device)?;
        } else {
            self.run_tail_eager(args)?;
        }
        Ok(())
    }
}
