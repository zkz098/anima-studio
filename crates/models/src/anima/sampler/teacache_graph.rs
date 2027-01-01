use anyhow::Result;
use candle_core::{DType, Device, Tensor};

use super::teacache::{TeaCacheConfig, TeaCacheTracker};
use crate::anima::{AnimaDiT, DiTRunCache};

pub(super) struct TeaCacheBuffers {
    static_h_in: Tensor,
    static_mod_inp: Tensor,
    static_t_emb_silu: Tensor,
    static_adaln_lora: Tensor,
    static_h_last: Tensor,
    prev_mod_inp: Tensor,
    cached_body_res: Tensor,
    tracker: TeaCacheTracker,
}

impl TeaCacheBuffers {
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
        let tp = orig_t / patch_temporal;
        let hp = orig_h / patch_spatial;
        let wp = orig_w / patch_spatial;
        let h_shape = (batch, tp, hp, wp, model_channels);
        let mod_shape = (1, tp, hp, wp, model_channels);
        Ok(Self {
            static_h_in: Tensor::zeros(h_shape, dtype, device)?,
            static_mod_inp: Tensor::zeros(mod_shape, dtype, device)?,
            static_t_emb_silu: Tensor::zeros((1, 1, model_channels), dtype, device)?,
            static_adaln_lora: Tensor::zeros((1, 1, 3 * model_channels), dtype, device)?,
            static_h_last: Tensor::zeros(h_shape, dtype, device)?,
            prev_mod_inp: Tensor::zeros(mod_shape, dtype, device)?,
            cached_body_res: Tensor::zeros(h_shape, dtype, device)?,
            tracker: TeaCacheTracker::default(),
        })
    }
}

pub(super) struct TeaCacheGraphState {
    buffers: TeaCacheBuffers,
    probe: anima_cuda_ops::RelL1Probe,
    graph_head: Option<anima_cuda_ops::CudaGraphExec>,
    graph_body: Option<anima_cuda_ops::CudaGraphExec>,
    graph_tail: Option<anima_cuda_ops::CudaGraphExec>,
    graph_hit_tail: Option<anima_cuda_ops::CudaGraphExec>,
    failed: bool,
    call_count: usize,
}

pub(super) struct TeaCacheExecArgs<'a> {
    pub(super) dit: &'a AnimaDiT,
    pub(super) device: &'a Device,
    pub(super) dtype: DType,
    pub(super) orig_dims: (usize, usize, usize),
    pub(super) streaming_offload: bool,
    pub(super) tc_cfg: TeaCacheConfig,
    pub(super) tc_eligible: bool,
    pub(super) static_x: &'a Tensor,
    pub(super) static_t: &'a Tensor,
    pub(super) static_v: &'a Tensor,
    pub(super) ctx_b: &'a Tensor,
    pub(super) run_cache: &'a DiTRunCache,
}

impl TeaCacheGraphState {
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
            buffers: TeaCacheBuffers::new(
                batch,
                orig_dims,
                model_channels,
                patch_temporal,
                patch_spatial,
                device,
                dtype,
            )?,
            probe: anima_cuda_ops::RelL1Probe::new()?,
            graph_head: None,
            graph_body: None,
            graph_tail: None,
            graph_hit_tail: None,
            failed: false,
            call_count: 0,
        })
    }

    pub(super) fn seed_from_batch0(&mut self, other: &TeaCacheGraphState) -> Result<()> {
        if !other.buffers.tracker.has_cache {
            return Ok(());
        }
        anima_cuda_ops::copy_tensor_inplace(
            &self.buffers.prev_mod_inp,
            &other.buffers.prev_mod_inp,
        )?;
        let res_b0 = other
            .buffers
            .cached_body_res
            .narrow(0, 0, 1)?
            .contiguous()?;
        anima_cuda_ops::copy_tensor_inplace(&self.buffers.cached_body_res, &res_b0)?;
        self.buffers.tracker.has_cache = other.buffers.tracker.has_cache;
        self.buffers.tracker.on_batch_switch();
        Ok(())
    }

    fn run_head_eager(&self, args: &TeaCacheExecArgs<'_>) -> Result<()> {
        let tc = &self.buffers;
        let (h_in, mod_inp_b1, temb, lora) = args.dit.forward_video_teacache_head_cached(
            args.static_x,
            args.static_t,
            args.run_cache,
        )?;
        anima_cuda_ops::copy_tensor_inplace(&tc.static_h_in, &h_in)?;
        anima_cuda_ops::copy_tensor_inplace(&tc.static_mod_inp, &mod_inp_b1)?;
        anima_cuda_ops::copy_tensor_inplace(&tc.static_t_emb_silu, &temb)?;
        anima_cuda_ops::copy_tensor_inplace(&tc.static_adaln_lora, &lora)?;
        Ok(())
    }

    fn run_head_with_probe(&self, args: &TeaCacheExecArgs<'_>) -> Result<()> {
        self.run_head_eager(args)?;
        let tc = &self.buffers;
        self.probe.record(&tc.static_mod_inp, &tc.prev_mod_inp)?;
        anima_cuda_ops::copy_tensor_inplace(&tc.prev_mod_inp, &tc.static_mod_inp)?;
        Ok(())
    }

    fn run_body_eager(&self, args: &TeaCacheExecArgs<'_>) -> Result<()> {
        let tc = &self.buffers;
        let h_last = args.dit.forward_video_all_blocks_cached(
            &tc.static_h_in,
            &tc.static_t_emb_silu,
            &tc.static_adaln_lora,
            args.ctx_b,
            args.run_cache,
        )?;
        anima_cuda_ops::copy_tensor_inplace(&tc.static_h_last, &h_last)?;
        anima_cuda_ops::sub_into_bf16(&tc.static_h_last, &tc.static_h_in, &tc.cached_body_res)?;
        Ok(())
    }

    fn run_tail_eager(&self, args: &TeaCacheExecArgs<'_>) -> Result<()> {
        let tc = &self.buffers;
        let (orig_t, orig_h, orig_w) = args.orig_dims;
        let v_b = args.dit.forward_video_tail_cached(
            &tc.static_h_last,
            &tc.static_t_emb_silu,
            &tc.static_adaln_lora,
            args.dtype,
            orig_t,
            orig_h,
            orig_w,
        )?;
        anima_cuda_ops::copy_tensor_inplace(args.static_v, &v_b)?;
        Ok(())
    }

    fn run_hit_tail_eager(&self, args: &TeaCacheExecArgs<'_>) -> Result<()> {
        let tc = &self.buffers;
        anima_cuda_ops::add_into_bf16(&tc.static_h_in, &tc.cached_body_res, &tc.static_h_last)?;
        self.run_tail_eager(args)
    }

    fn run_warmup(&mut self, args: &TeaCacheExecArgs<'_>) -> Result<()> {
        let _htod_guard = args.device.as_cuda_device()?.enable_cuda_graph_htod_cache();
        self.run_head_eager(args)?;
        self.run_body_eager(args)?;
        self.run_tail_eager(args)?;
        let tc = &mut self.buffers;
        anima_cuda_ops::copy_tensor_inplace(&tc.prev_mod_inp, &tc.static_mod_inp)?;
        tc.tracker.record_full_compute();
        self.call_count += 1;
        Ok(())
    }

    fn run_body_stage(&mut self, args: &TeaCacheExecArgs<'_>) -> Result<()> {
        if !args.streaming_offload && !self.failed && self.graph_body.is_none() {
            match anima_cuda_ops::capture_cuda_graph(args.device, || {
                self.run_body_eager(args)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))
            }) {
                Ok(g) => self.graph_body = Some(g),
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "TeaCache Body CUDA Graph capture failed, falling back to eager"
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
        self.buffers.tracker.record_full_compute();
        Ok(())
    }

    fn run_hit_tail_stage(&mut self, args: &TeaCacheExecArgs<'_>) -> Result<()> {
        if !self.failed && self.graph_hit_tail.is_none() {
            match anima_cuda_ops::capture_cuda_graph(args.device, || {
                self.run_hit_tail_eager(args)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))
            }) {
                Ok(g) => self.graph_hit_tail = Some(g),
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "TeaCache HitTail CUDA Graph capture failed, falling back to eager"
                    );
                    self.failed = true;
                }
            }
        }
        if let Some(ref ght) = self.graph_hit_tail {
            anima_cuda_ops::launch_cuda_graph(ght, args.device)?;
        } else {
            self.run_hit_tail_eager(args)?;
        }
        Ok(())
    }

    fn run_tail_stage(&mut self, args: &TeaCacheExecArgs<'_>) -> Result<()> {
        if !self.failed && self.graph_tail.is_none() {
            match anima_cuda_ops::capture_cuda_graph(args.device, || {
                self.run_tail_eager(args)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))
            }) {
                Ok(g) => self.graph_tail = Some(g),
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "TeaCache Tail CUDA Graph capture failed, falling back to eager"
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

    pub(super) fn execute_step(
        &mut self,
        args: &TeaCacheExecArgs<'_>,
        teacache_hits: &mut usize,
    ) -> Result<()> {
        if self.call_count == 0 {
            return self.run_warmup(args);
        }
        if !self.failed && self.graph_head.is_none() {
            match anima_cuda_ops::capture_cuda_graph(args.device, || {
                self.run_head_with_probe(args)
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))
            }) {
                Ok(g) => self.graph_head = Some(g),
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "TeaCache Head CUDA Graph capture failed, falling back to eager"
                    );
                    self.failed = true;
                }
            }
        }
        let raw_rel_l1 = if let Some(ref gh) = self.graph_head {
            anima_cuda_ops::launch_cuda_graph(gh, args.device)?;
            self.probe.read_after_sync(args.device)?
        } else {
            self.run_head_eager(args)?;
            let val = anima_cuda_ops::rel_l1_diff_bf16(
                &self.buffers.static_mod_inp,
                &self.buffers.prev_mod_inp,
            )?;
            anima_cuda_ops::copy_tensor_inplace(
                &self.buffers.prev_mod_inp,
                &self.buffers.static_mod_inp,
            )?;
            val
        };

        let is_hit = !self.failed
            && self
                .buffers
                .tracker
                .decide(args.tc_cfg, args.tc_eligible, raw_rel_l1);
        if is_hit {
            self.run_hit_tail_stage(args)?;
            *teacache_hits += 1;
        } else {
            self.run_body_stage(args)?;
            self.run_tail_stage(args)?;
        }

        self.call_count += 1;
        Ok(())
    }
}
