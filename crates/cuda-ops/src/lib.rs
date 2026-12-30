use candle_core::{DType, Result, Tensor};

#[cfg(feature = "cuda")]
mod cuda_impl {
    use std::ffi::c_void;

    use candle_core::cuda_backend::CudaStorageSlice;
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;
    use candle_core::{
        CpuStorage, CudaStorage, CustomOp1, CustomOp2, CustomOp3, DType, Device, Layout, Result,
        Shape, Storage, Tensor, bail,
    };
    use half::bf16;

    unsafe extern "C" {
        fn anima_mxfp8_linear_bf16(
            x_bf16: *const c_void,
            w_fp8: *const c_void,
            w_scale_blocked: *const c_void,
            y_bf16: *mut c_void,
            m: i32,
            n: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_nvfp4_linear_bf16(
            x_bf16: *const c_void,
            w_fp4: *const c_void,
            w_scale_blocked: *const c_void,
            w_scale_2: f32,
            y_bf16: *mut c_void,
            m: i32,
            n: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_flash_attn_bf16(
            q: *const c_void,
            k: *const c_void,
            v: *const c_void,
            out: *mut c_void,
            b: i32,
            h: i32,
            sq: i32,
            sk: i32,
            d: i32,
            scale: f32,
            is_causal: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_fa2_bf16(
            q: *const c_void,
            k: *const c_void,
            v: *const c_void,
            out: *mut c_void,
            b: i32,
            h: i32,
            h_k: i32,
            seqlen_q: i32,
            seqlen_k: i32,
            d: i32,
            q_batch_stride: u32,
            k_batch_stride: u32,
            v_batch_stride: u32,
            o_batch_stride: u32,
            q_row_stride: u32,
            k_row_stride: u32,
            v_row_stride: u32,
            o_row_stride: u32,
            q_head_stride: u32,
            k_head_stride: u32,
            v_head_stride: u32,
            o_head_stride: u32,
            scale: f32,
            is_causal: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_cuda_graph_begin_capture(stream: *mut c_void) -> i32;
        fn anima_cuda_graph_end_capture(stream: *mut c_void, out_exec: *mut *mut c_void) -> i32;
        fn anima_cuda_graph_abort_capture(stream: *mut c_void) -> i32;
        fn anima_cuda_graph_launch(exec: *mut c_void, stream: *mut c_void) -> i32;
        fn anima_cuda_graph_destroy(exec: *mut c_void) -> i32;
        fn anima_cuda_memcpy_dtod_async(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        fn anima_cuda_stream_sync(stream: *mut c_void) -> i32;

        fn anima_fused_rmsnorm_bf16(
            x: *const c_void,
            w: *const c_void,
            out: *mut c_void,
            rows: i32,
            d: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_fused_adaln_layernorm_bf16(
            x: *const c_void,
            scale: *const c_void,
            shift: *const c_void,
            out: *mut c_void,
            g: i32,
            s: i32,
            d: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_fused_adaln_layernorm_packed_bf16(
            x: *const c_void,
            mod_sum: *const c_void,
            out: *mut c_void,
            g: i32,
            s: i32,
            d: i32,
            mod_stride: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_fused_rope_3d_bshd_bf16(
            x: *const c_void,
            cos_ptr: *const c_void,
            sin_ptr: *const c_void,
            out: *mut c_void,
            b: i32,
            s: i32,
            h: i32,
            d: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_fused_residual_gate_bf16(
            x: *const c_void,
            y: *const c_void,
            gate: *const c_void,
            out: *mut c_void,
            g: i32,
            s: i32,
            d: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_fused_residual_gate_packed_bf16(
            x: *const c_void,
            y: *const c_void,
            mod_sum: *const c_void,
            out: *mut c_void,
            g: i32,
            s: i32,
            d: i32,
            mod_stride: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_adaln_quantize_nvfp4_bf16(
            x: *const c_void,
            scale: *const c_void,
            shift: *const c_void,
            out_q: *mut c_void,
            out_scale: *mut c_void,
            out_amax: *mut c_void,
            g: i32,
            s: i32,
            d: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_nvfp4_linear_prequant_bf16(
            x_q: *const c_void,
            x_scale: *const c_void,
            x_amax: *const c_void,
            w_fp4: *const c_void,
            w_scale_blocked: *const c_void,
            w_scale_2: f32,
            y_bf16: *mut c_void,
            m: i32,
            n: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_fused_rmsnorm_rope_3d_bshd_bf16(
            x: *const c_void,
            w: *const c_void,
            cos_ptr: *const c_void,
            sin_ptr: *const c_void,
            out: *mut c_void,
            b: i32,
            s: i32,
            h: i32,
            d: i32,
            x_row_stride: i32,
            x_col_offset: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_gelu_nvfp4_linear_bf16(
            x_bf16: *const c_void,
            w_fp4: *const c_void,
            w_scale_blocked: *const c_void,
            w_scale_2: f32,
            y_bf16: *mut c_void,
            m: i32,
            n: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_adaln_nvfp4_linear_bf16(
            x: *const c_void,
            scale: *const c_void,
            shift: *const c_void,
            w_fp4: *const c_void,
            w_scale_blocked: *const c_void,
            w_scale_2: f32,
            y_bf16: *mut c_void,
            g: i32,
            s: i32,
            n: i32,
            k: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_adaln_nvfp4_linear_packed_bf16(
            x: *const c_void,
            mod_sum: *const c_void,
            w_fp4: *const c_void,
            w_scale_blocked: *const c_void,
            w_scale_2: f32,
            y_bf16: *mut c_void,
            g: i32,
            s: i32,
            n: i32,
            k: i32,
            mod_stride: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_adaln_nvfp4_qkv_bf16(
            x: *const c_void,
            scale: *const c_void,
            shift: *const c_void,
            wq: *const c_void,
            wqs: *const c_void,
            s2q: f32,
            wk: *const c_void,
            wks: *const c_void,
            s2k: f32,
            wv: *const c_void,
            wvs: *const c_void,
            s2v: f32,
            out_q: *mut c_void,
            out_k: *mut c_void,
            out_v: *mut c_void,
            g: i32,
            s: i32,
            n: i32,
            k: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_adaln_nvfp4_qkv_packed_bf16(
            x: *const c_void,
            mod_sum: *const c_void,
            wq: *const c_void,
            wqs: *const c_void,
            s2q: f32,
            wk: *const c_void,
            wks: *const c_void,
            s2k: f32,
            wv: *const c_void,
            wvs: *const c_void,
            s2v: f32,
            out_q: *mut c_void,
            out_k: *mut c_void,
            out_v: *mut c_void,
            g: i32,
            s: i32,
            n: i32,
            k: i32,
            mod_stride: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_sage2pp_bshd_bf16(
            q: *const c_void,
            k: *const c_void,
            v: *const c_void,
            out: *mut c_void,
            b: i32,
            sq: i32,
            sk: i32,
            h: i32,
            h_k: i32,
            d: i32,
            v_row_stride: i32,
            v_col_offset: i32,
            sm_scale: f32,
            is_causal: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_fused_channel_rmsnorm_bf16(
            x: *const c_void,
            gamma: *const c_void,
            out: *mut c_void,
            b: i32,
            c: i32,
            hw: i32,
            apply_silu: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_residual_gate_adaln_layernorm_packed_bf16(
            x: *const c_void,
            y: *const c_void,
            mod_prev: *const c_void,
            mod_next: *const c_void,
            out_x: *mut c_void,
            out_norm: *mut c_void,
            g: i32,
            s: i32,
            d: i32,
            mod_prev_stride: i32,
            mod_next_stride: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_residual_gate_adaln_nvfp4_linear_packed_bf16(
            x: *const c_void,
            y: *const c_void,
            mod_prev: *const c_void,
            mod_next: *const c_void,
            w_fp4: *const c_void,
            w_scale_blocked: *const c_void,
            w_scale_2: f32,
            out_x: *mut c_void,
            out_lin: *mut c_void,
            g: i32,
            s: i32,
            n: i32,
            k: i32,
            mod_prev_stride: i32,
            mod_next_stride: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_vae_nchw_to_rgb_u8(
            in_nchw_bf16: *const c_void,
            out_nhwc_u8: *mut c_void,
            b: i32,
            h: i32,
            w: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_rescale_fp8_e4m3_u8(
            in_u8: *const c_void,
            out_u8: *mut c_void,
            ratio: f32,
            n: usize,
            stream: *mut c_void,
        ) -> i32;

        fn anima_rel_l1_diff_bf16(
            a: *const c_void,
            b: *const c_void,
            out_pair_host: *mut f32,
            n: usize,
            stream: *mut c_void,
        ) -> i32;

        fn anima_sub_into_bf16(
            a: *const c_void,
            b: *const c_void,
            out: *mut c_void,
            n: usize,
            stream: *mut c_void,
        ) -> i32;

        fn anima_add_into_bf16(
            a: *const c_void,
            b: *const c_void,
            out: *mut c_void,
            n: usize,
            stream: *mut c_void,
        ) -> i32;

        fn anima_cudnn_available() -> i32;

        fn anima_cudnn_conv2d_nhwc_bf16(
            x: *const c_void,
            w_nhwc: *const c_void,
            bias: *const c_void,
            skip_or_null: *const c_void,
            out: *mut c_void,
            b: i32,
            h: i32,
            w: i32,
            c_in: i32,
            c_out: i32,
            kh: i32,
            pad: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_fused_nhwc_rmsnorm_bf16(
            x: *const c_void,
            gamma: *const c_void,
            out: *mut c_void,
            b_hw: i32,
            c: i32,
            apply_silu: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_upsample_nearest2d_nhwc_bf16(
            x: *const c_void,
            out: *mut c_void,
            b: i32,
            h: i32,
            w: i32,
            c: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_vae_nhwc_to_rgb_u8(
            in_nhwc_bf16: *const c_void,
            out_nhwc_u8: *mut c_void,
            b: i32,
            h: i32,
            w: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_gelu_mxfp8_linear_bf16(
            x_bf16: *const c_void,
            w_fp8: *const c_void,
            w_scale_blocked: *const c_void,
            y_bf16: *mut c_void,
            m: i32,
            n: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_adaln_mxfp8_linear_packed_bf16(
            x: *const c_void,
            mod_sum: *const c_void,
            w_fp8: *const c_void,
            w_scale_blocked: *const c_void,
            y_bf16: *mut c_void,
            g: i32,
            s: i32,
            n: i32,
            k: i32,
            mod_stride: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_residual_gate_adaln_mxfp8_linear_packed_bf16(
            x: *const c_void,
            y: *const c_void,
            mod_prev: *const c_void,
            mod_next: *const c_void,
            w_fp8: *const c_void,
            w_scale_blocked: *const c_void,
            out_x: *mut c_void,
            out_lin: *mut c_void,
            g: i32,
            s: i32,
            n: i32,
            k: i32,
            mod_prev_stride: i32,
            mod_next_stride: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_mxfp8_linear_add_bf16(
            x_bf16: *const c_void,
            w_fp8: *const c_void,
            w_scale_blocked: *const c_void,
            y_inout_bf16: *mut c_void,
            m: i32,
            n: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_nvfp4_linear_add_bf16(
            x_bf16: *const c_void,
            w_fp4: *const c_void,
            w_scale_blocked: *const c_void,
            w_scale_2: f32,
            y_inout_bf16: *mut c_void,
            m: i32,
            n: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_cuda_host_register(ptr: *mut c_void, bytes: usize) -> i32;
        fn anima_cuda_host_unregister(ptr: *mut c_void) -> i32;
        fn anima_cuda_copy_h2d_async(
            dst_dev: *mut c_void,
            src_host: *const c_void,
            bytes: usize,
            compute_stream: *mut c_void,
        ) -> i32;
        fn anima_cuda_copy_stream_commit() -> i32;
        fn anima_cuda_copy_stream_wait(compute_stream: *mut c_void) -> i32;

        fn anima_cuda_mem_info(free_bytes: *mut usize, total_bytes: *mut usize) -> i32;
        fn anima_cuda_mempool_set_threshold(threshold: u64) -> i32;
        fn anima_cuda_mempool_trim(min_bytes_to_keep: usize) -> i32;
        fn anima_madvise_willneed(ptr: *const c_void, len: usize) -> i32;
        fn anima_upload_pool_create(n_workers: i32, stage_bytes: usize) -> *mut c_void;
        fn anima_upload_pool_mark_allocs(pool: *mut c_void, compute_stream: *mut c_void) -> i32;
        fn anima_upload_pool_copy_h2d(
            pool: *mut c_void,
            worker_id: i32,
            dst_dev: *mut c_void,
            src_host: *const c_void,
            bytes: usize,
        ) -> i32;
        fn anima_upload_pool_sync(pool: *mut c_void) -> i32;
        fn anima_upload_pool_destroy(pool: *mut c_void);

        fn anima_cuda_slot_mark_done(slot: i32, compute_stream: *mut c_void) -> i32;
        fn anima_cuda_copy_h2d_slot_async(
            slot: i32,
            wait_slot_event: i32,
            dst_dev: *mut c_void,
            src_host: *const c_void,
            bytes: usize,
        ) -> i32;

        fn anima_sage2pp_qkv_rope_bshd_bf16(
            qkv_ptr: *const c_void,
            q_norm_w: *const c_void,
            k_norm_w: *const c_void,
            cos_ptr: *const c_void,
            sin_ptr: *const c_void,
            o_ptr: *mut c_void,
            b: i32,
            s: i32,
            h: i32,
            d: i32,
            eps: f32,
            sm_scale: f32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_copy_broadcast_b2_bf16(
            dst_b2: *mut c_void,
            src_b1: *const c_void,
            n_elems: usize,
            stream: *mut c_void,
        ) -> i32;
        fn anima_fill_scalar_bf16(
            dst: *mut c_void,
            val: f32,
            count: i32,
            stream: *mut c_void,
        ) -> i32;
        fn anima_cfg_euler_step_bf16(
            x_inout: *mut c_void,
            v_b: *const c_void,
            batch: i32,
            cfg: f32,
            dt: f32,
            n_elems: usize,
            stream: *mut c_void,
        ) -> i32;
        fn anima_cfg_dpmpp2m_step_bf16(
            x_inout: *mut c_void,
            v_b: *const c_void,
            prev_x0_inout: *mut c_void,
            has_prev: i32,
            batch: i32,
            cfg: f32,
            sigma: f32,
            ratio: f32,
            corr_coeff: f32,
            n_elems: usize,
            stream: *mut c_void,
        ) -> i32;

        fn anima_fbcache_cond_graph_create_root(
            out_ctx: *mut *mut c_void,
            out_head_graph: *mut *mut c_void,
            out_tail_graph: *mut *mut c_void,
        ) -> i32;
        fn anima_fbcache_cond_graph_add_topology(
            ctx: *mut c_void,
            head_graph: *mut c_void,
            tail_graph: *mut c_void,
            out_body_graph: *mut *mut c_void,
            out_skip_graph: *mut *mut c_void,
            s_r0: *const c_void,
            prev_r0: *const c_void,
            r0_elems: usize,
        ) -> i32;
        fn anima_fbcache_cond_graph_begin_child(
            stream: *mut c_void,
            child_graph: *mut c_void,
        ) -> i32;
        fn anima_fbcache_cond_graph_end_child(stream: *mut c_void) -> i32;
        fn anima_fbcache_cond_graph_instantiate(ctx: *mut c_void) -> i32;
        fn anima_fbcache_cond_graph_set_params(
            ctx: *mut c_void,
            eligible: i32,
            max_skips: i32,
            threshold: f32,
            reset_state: i32,
            seed_has_cache: i32,
            stream: *mut c_void,
        ) -> i32;
        fn anima_fbcache_cond_graph_launch(ctx: *mut c_void, stream: *mut c_void) -> i32;
        fn anima_fbcache_cond_graph_read_stats(
            ctx: *mut c_void,
            out_hits: *mut i32,
            out_evals: *mut i32,
            stream: *mut c_void,
        ) -> i32;
        fn anima_fbcache_cond_graph_destroy(ctx: *mut c_void);
        #[cfg(test)]
        fn anima_nvfp4_clear_delayed_amax_cache();

        fn anima_vae_tile_scatter_add_nhwc_bf16(
            tile_nhwc: *const c_void,
            accum_nhwc: *mut c_void,
            weight_sum: *mut c_void,
            b: i32,
            oh: i32,
            ow: i32,
            out_h: i32,
            out_w: i32,
            gy: i32,
            gx: i32,
            feather: i32,
            has_top: i32,
            has_bottom: i32,
            has_left: i32,
            has_right: i32,
            stream: *mut c_void,
        ) -> i32;
        fn anima_vae_accum_nhwc_f32_to_rgb_u8(
            accum_nhwc: *const c_void,
            weight_sum: *const c_void,
            out_u8: *mut c_void,
            h: i32,
            w: i32,
            stream: *mut c_void,
        ) -> i32;
        fn anima_vae_accum_nhwc_f32_to_image_f32(
            accum_nhwc: *mut c_void,
            weight_sum: *const c_void,
            b: i32,
            h: i32,
            w: i32,
            stream: *mut c_void,
        ) -> i32;
        fn anima_vae_attn_d384_qkv_bf16(
            qkv_ptr: *const c_void,
            out_ptr: *mut c_void,
            b: i32,
            hw: i32,
            scale: f32,
            stream: *mut c_void,
        ) -> i32;
    }

    #[cfg(test)]
    pub(crate) fn clear_nvfp4_delayed_amax_cache() {
        unsafe { anima_nvfp4_clear_delayed_amax_cache() };
    }

    pub struct FbCacheCondGraph {
        raw: *mut c_void,
    }

    // SAFETY: owns CUDA graph handles + device pointers, only used from owning thread.
    unsafe impl Send for FbCacheCondGraph {}

    impl Drop for FbCacheCondGraph {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe { anima_fbcache_cond_graph_destroy(self.raw) };
                self.raw = std::ptr::null_mut();
            }
        }
    }

    impl FbCacheCondGraph {
        pub fn build<FHead, FBody, FSkip, FTail>(
            device: &Device,
            s_r0: &Tensor,
            prev_r0: &Tensor,
            f_head: FHead,
            f_body: FBody,
            f_skip: FSkip,
            f_tail: FTail,
        ) -> Result<Self>
        where
            FHead: FnOnce() -> Result<()>,
            FBody: FnOnce() -> Result<()>,
            FSkip: FnOnce() -> Result<()>,
            FTail: FnOnce() -> Result<()>,
        {
            let cuda_dev = device.as_cuda_device()?;
            let _htod_guard = cuda_dev.enable_cuda_graph_htod_cache();
            let stream = cuda_dev.cuda_stream();
            let raw_stream = stream.cu_stream() as *mut c_void;

            let rc = unsafe { anima_cuda_stream_sync(raw_stream) };
            if rc != 0 {
                bail!("anima_cuda_stream_sync failed before cond graph capture: {rc}");
            }

            let mut raw_ctx: *mut c_void = std::ptr::null_mut();
            let mut head_g: *mut c_void = std::ptr::null_mut();
            let mut tail_g: *mut c_void = std::ptr::null_mut();
            let rc = unsafe {
                anima_fbcache_cond_graph_create_root(&mut raw_ctx, &mut head_g, &mut tail_g)
            };
            if rc != 0 || raw_ctx.is_null() {
                bail!("anima_fbcache_cond_graph_create_root failed: {rc}");
            }
            let guard = Self { raw: raw_ctx };

            let capture_into = |child: *mut c_void, f: Box<dyn FnOnce() -> Result<()>>| -> Result<()> {
                let rc = unsafe { anima_fbcache_cond_graph_begin_child(raw_stream, child) };
                if rc != 0 {
                    bail!("anima_fbcache_cond_graph_begin_child failed: {rc}");
                }
                let res = f();
                let end_rc = unsafe { anima_fbcache_cond_graph_end_child(raw_stream) };
                res?;
                if end_rc != 0 {
                    bail!("anima_fbcache_cond_graph_end_child failed: {end_rc}");
                }
                Ok(())
            };

            capture_into(head_g, Box::new(f_head))?;
            capture_into(tail_g, Box::new(f_tail))?;

            let (r0_s, r0_l) = s_r0.storage_and_layout();
            let Storage::Cuda(r0_cs) = &*r0_s else { bail!("s_r0 must be CUDA") };
            let (r0_ptr, _g0) = bf16_ptr(r0_cs, r0_l, &stream)?;
            let (pr0_s, pr0_l) = prev_r0.storage_and_layout();
            let Storage::Cuda(pr0_cs) = &*pr0_s else { bail!("prev_r0 must be CUDA") };
            let (pr0_ptr, _g1) = bf16_ptr(pr0_cs, pr0_l, &stream)?;
            let r0_elems = s_r0.elem_count();

            let mut body_g: *mut c_void = std::ptr::null_mut();
            let mut skip_g: *mut c_void = std::ptr::null_mut();
            let rc = unsafe {
                anima_fbcache_cond_graph_add_topology(
                    guard.raw,
                    head_g,
                    tail_g,
                    &mut body_g,
                    &mut skip_g,
                    r0_ptr as *const c_void,
                    pr0_ptr as *const c_void,
                    r0_elems,
                )
            };
            if rc != 0 {
                bail!("anima_fbcache_cond_graph_add_topology failed: {rc}");
            }

            capture_into(body_g, Box::new(f_body))?;
            capture_into(skip_g, Box::new(f_skip))?;

            let rc = unsafe { anima_fbcache_cond_graph_instantiate(guard.raw) };
            if rc != 0 {
                bail!("anima_fbcache_cond_graph_instantiate failed: {rc}");
            }
            Ok(guard)
        }

        pub fn set_params(
            &self,
            device: &Device,
            eligible: bool,
            max_skips: usize,
            threshold: f32,
            reset_state: bool,
            seed_has_cache: bool,
        ) -> Result<()> {
            let cuda_dev = device.as_cuda_device()?;
            let stream = cuda_dev.cuda_stream();
            let rc = unsafe {
                anima_fbcache_cond_graph_set_params(
                    self.raw,
                    i32::from(eligible),
                    max_skips as i32,
                    threshold,
                    i32::from(reset_state),
                    i32::from(seed_has_cache),
                    stream.cu_stream() as *mut c_void,
                )
            };
            if rc != 0 {
                bail!("anima_fbcache_cond_graph_set_params failed: {rc}");
            }
            Ok(())
        }

        pub fn launch(&self, device: &Device) -> Result<()> {
            let cuda_dev = device.as_cuda_device()?;
            let stream = cuda_dev.cuda_stream();
            let rc = unsafe {
                anima_fbcache_cond_graph_launch(self.raw, stream.cu_stream() as *mut c_void)
            };
            if rc != 0 {
                bail!("anima_fbcache_cond_graph_launch failed: {rc}");
            }
            Ok(())
        }

        pub fn read_stats(&self, device: &Device) -> Result<(usize, usize)> {
            let cuda_dev = device.as_cuda_device()?;
            let stream = cuda_dev.cuda_stream();
            let mut hits: i32 = 0;
            let mut evals: i32 = 0;
            let rc = unsafe {
                anima_fbcache_cond_graph_read_stats(
                    self.raw,
                    &mut hits,
                    &mut evals,
                    stream.cu_stream() as *mut c_void,
                )
            };
            if rc != 0 {
                bail!("anima_fbcache_cond_graph_read_stats failed: {rc}");
            }
            Ok((hits.max(0) as usize, evals.max(0) as usize))
        }
    }

    pub struct CudaGraphExec {
        raw: *mut c_void,
    }

    // SAFETY: `cudaGraphExec_t` handles are safe to transfer across threads.
    unsafe impl Send for CudaGraphExec {}

    impl Drop for CudaGraphExec {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe {
                    let _ = anima_cuda_graph_destroy(self.raw);
                }
                self.raw = std::ptr::null_mut();
            }
        }
    }

    pub fn capture_cuda_graph<F: FnOnce() -> Result<()>>(
        device: &Device,
        f: F,
    ) -> Result<CudaGraphExec> {
        let cuda_dev = device.as_cuda_device()?;
        let _htod_guard = cuda_dev.enable_cuda_graph_htod_cache();
        let stream = cuda_dev.cuda_stream();
        let raw_stream = stream.cu_stream() as *mut c_void;

        let rc = unsafe { anima_cuda_stream_sync(raw_stream) };
        if rc != 0 {
            bail!("anima_cuda_stream_sync failed before capture: {rc}");
        }
        let rc = unsafe { anima_cuda_graph_begin_capture(raw_stream) };
        if rc != 0 {
            bail!("anima_cuda_graph_begin_capture failed: {rc}");
        }

        if let Err(err) = f() {
            unsafe {
                let _ = anima_cuda_graph_abort_capture(raw_stream);
            }
            return Err(err);
        }

        let mut exec: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { anima_cuda_graph_end_capture(raw_stream, &mut exec) };
        if rc != 0 || exec.is_null() {
            bail!("anima_cuda_graph_end_capture failed: {rc}");
        }
        Ok(CudaGraphExec { raw: exec })
    }

    pub fn launch_cuda_graph(graph: &CudaGraphExec, device: &Device) -> Result<()> {
        let cuda_dev = device.as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        let rc = unsafe { anima_cuda_graph_launch(graph.raw, stream.cu_stream() as *mut c_void) };
        if rc != 0 {
            bail!("anima_cuda_graph_launch failed: {rc}");
        }
        Ok(())
    }

    pub fn cuda_mem_info() -> Result<(usize, usize)> {
        let mut free: usize = 0;
        let mut total: usize = 0;
        let rc = unsafe { anima_cuda_mem_info(&mut free, &mut total) };
        if rc != 0 {
            bail!("anima_cuda_mem_info failed with error code {rc}");
        }
        Ok((free, total))
    }

    pub fn cuda_mempool_set_threshold(threshold: u64) -> Result<()> {
        let rc = unsafe { anima_cuda_mempool_set_threshold(threshold) };
        if rc != 0 {
            bail!("anima_cuda_mempool_set_threshold failed with error code {rc}");
        }
        Ok(())
    }

    pub fn cuda_mempool_trim(min_bytes_to_keep: usize) -> Result<()> {
        let rc = unsafe { anima_cuda_mempool_trim(min_bytes_to_keep) };
        if rc != 0 {
            bail!("anima_cuda_mempool_trim failed with error code {rc}");
        }
        Ok(())
    }

    pub fn madvise_willneed(bytes: &[u8]) {
        if !bytes.is_empty() {
            unsafe {
                let _ = anima_madvise_willneed(bytes.as_ptr() as *const c_void, bytes.len());
            }
        }
    }

    pub struct ParallelUploadPool {
        raw: *mut c_void,
        n_workers: usize,
    }

    // SAFETY: Each worker thread accesses only its own `worker_id` pinned buffer and stream.
    unsafe impl Send for ParallelUploadPool {}
    unsafe impl Sync for ParallelUploadPool {}

    impl Drop for ParallelUploadPool {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe { anima_upload_pool_destroy(self.raw) };
                self.raw = std::ptr::null_mut();
            }
        }
    }

    impl ParallelUploadPool {
        pub fn new(n_workers: usize, stage_bytes: usize) -> Result<Self> {
            let n = n_workers.max(1);
            let raw = unsafe { anima_upload_pool_create(n as i32, stage_bytes) };
            if raw.is_null() {
                bail!("anima_upload_pool_create failed (workers={n}, stage={stage_bytes})");
            }
            Ok(Self { raw, n_workers: n })
        }

        pub fn worker_count(&self) -> usize {
            self.n_workers
        }

        pub fn alloc_uninit_tensor(dtype: DType, shape: &[usize], gpu: &Device) -> Result<(Tensor, u64)> {
            let cuda_dev = gpu.as_cuda_device()?;
            let stream = cuda_dev.cuda_stream();
            let elems: usize = shape.iter().product();
            let (slice, ptr) = match dtype {
                DType::U8 => {
                    let s = unsafe { cuda_dev.alloc::<u8>(elems) }?;
                    let p = {
                        let (p, _g) = s.device_ptr(&stream);
                        p
                    };
                    (CudaStorageSlice::U8(s), p)
                }
                DType::BF16 => {
                    let s = unsafe { cuda_dev.alloc::<bf16>(elems) }?;
                    let p = {
                        let (p, _g) = s.device_ptr(&stream);
                        p
                    };
                    (CudaStorageSlice::BF16(s), p)
                }
                DType::F16 => {
                    let s = unsafe { cuda_dev.alloc::<half::f16>(elems) }?;
                    let p = {
                        let (p, _g) = s.device_ptr(&stream);
                        p
                    };
                    (CudaStorageSlice::F16(s), p)
                }
                DType::F32 => {
                    let s = unsafe { cuda_dev.alloc::<f32>(elems) }?;
                    let p = {
                        let (p, _g) = s.device_ptr(&stream);
                        p
                    };
                    (CudaStorageSlice::F32(s), p)
                }
                other => bail!("alloc_uninit_tensor unsupported dtype {other:?}"),
            };
            let storage = CudaStorage {
                slice,
                device: cuda_dev.clone(),
            };
            let tensor = Tensor::from_storage(
                Storage::Cuda(storage),
                Shape::from_dims(shape),
                candle_core::op::BackpropOp::none(),
                false,
            );
            Ok((tensor, ptr))
        }

        pub fn mark_allocs(&self, gpu: &Device) -> Result<()> {
            let cuda_dev = gpu.as_cuda_device()?;
            let stream = cuda_dev.cuda_stream();
            let rc = unsafe {
                anima_upload_pool_mark_allocs(self.raw, stream.cu_stream() as *mut c_void)
            };
            if rc != 0 {
                bail!("anima_upload_pool_mark_allocs failed with error code {rc}");
            }
            Ok(())
        }

        pub fn upload_raw(&self, worker_id: usize, dst_dev_ptr: u64, src: &[u8]) -> Result<()> {
            let rc = unsafe {
                anima_upload_pool_copy_h2d(
                    self.raw,
                    worker_id as i32,
                    dst_dev_ptr as *mut c_void,
                    src.as_ptr() as *const c_void,
                    src.len(),
                )
            };
            if rc != 0 {
                bail!("anima_upload_pool_copy_h2d failed with error code {rc}");
            }
            Ok(())
        }

        pub fn finish(&self) -> Result<()> {
            let rc = unsafe { anima_upload_pool_sync(self.raw) };
            if rc != 0 {
                bail!("anima_upload_pool_sync failed with error code {rc}");
            }
            Ok(())
        }
    }

    #[derive(Debug)]
    pub struct PinnedHostGuard {
        ptr: usize,
    }

    // SAFETY: `cudaHostUnregister` is thread-safe for a registered host address.
    unsafe impl Send for PinnedHostGuard {}
    unsafe impl Sync for PinnedHostGuard {}

    impl Drop for PinnedHostGuard {
        fn drop(&mut self) {
            if self.ptr != 0 {
                unsafe {
                    let _ = anima_cuda_host_unregister(self.ptr as *mut c_void);
                }
                self.ptr = 0;
            }
        }
    }

    fn cpu_tensor_host_range(t: &Tensor) -> Option<(*const u8, usize)> {
        if !t.device().is_cpu() || !t.is_contiguous() {
            return None;
        }
        let (storage, layout) = t.storage_and_layout();
        let Storage::Cpu(cs) = &*storage else {
            return None;
        };
        let off = layout.start_offset();
        let n = layout.shape().elem_count();
        if n == 0 {
            return None;
        }
        match cs {
            CpuStorage::U8(v) => v.get(off..off + n).map(|s| (s.as_ptr(), s.len())),
            CpuStorage::BF16(v) => v
                .get(off..off + n)
                .map(|s| (s.as_ptr() as *const u8, s.len() * 2)),
            CpuStorage::F16(v) => v
                .get(off..off + n)
                .map(|s| (s.as_ptr() as *const u8, s.len() * 2)),
            CpuStorage::F32(v) => v
                .get(off..off + n)
                .map(|s| (s.as_ptr() as *const u8, s.len() * 4)),
            _ => None,
        }
    }

    pub fn pin_cpu_tensor(t: &Tensor) -> Option<PinnedHostGuard> {
        let (ptr, bytes) = cpu_tensor_host_range(t)?;
        // Only pin meaningfully sized tensors (>= 64 KiB) to avoid driver overhead on tiny norm weights.
        if bytes < 64 * 1024 {
            return None;
        }
        let rc = unsafe { anima_cuda_host_register(ptr as *mut c_void, bytes) };
        if rc == 0 {
            Some(PinnedHostGuard { ptr: ptr as usize })
        } else {
            None
        }
    }

    pub fn copy_h2d_async_tensor(t: &Tensor, gpu: &Device) -> Result<Tensor> {
        if !t.device().is_cpu() || !gpu.is_cuda() || !t.is_contiguous() {
            return t.to_device(gpu);
        }
        let Some((src_ptr, bytes)) = cpu_tensor_host_range(t) else {
            return t.to_device(gpu);
        };
        let cuda_dev = gpu.as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        let elem_count = t.elem_count();
        let slice = match t.dtype() {
            DType::U8 => {
                let s = unsafe { cuda_dev.alloc::<u8>(elem_count) }?;
                let rc = {
                    let (dst, _gd) = s.device_ptr(&stream);
                    unsafe {
                        anima_cuda_copy_h2d_async(
                            dst as *mut c_void,
                            src_ptr as *const c_void,
                            bytes,
                            stream.cu_stream() as *mut c_void,
                        )
                    }
                };
                if rc != 0 {
                    bail!("anima_cuda_copy_h2d_async (u8) failed: {rc}");
                }
                CudaStorageSlice::U8(s)
            }
            DType::BF16 => {
                let s = unsafe { cuda_dev.alloc::<bf16>(elem_count) }?;
                let rc = {
                    let (dst, _gd) = s.device_ptr(&stream);
                    unsafe {
                        anima_cuda_copy_h2d_async(
                            dst as *mut c_void,
                            src_ptr as *const c_void,
                            bytes,
                            stream.cu_stream() as *mut c_void,
                        )
                    }
                };
                if rc != 0 {
                    bail!("anima_cuda_copy_h2d_async (bf16) failed: {rc}");
                }
                CudaStorageSlice::BF16(s)
            }
            DType::F16 => {
                let s = unsafe { cuda_dev.alloc::<half::f16>(elem_count) }?;
                let rc = {
                    let (dst, _gd) = s.device_ptr(&stream);
                    unsafe {
                        anima_cuda_copy_h2d_async(
                            dst as *mut c_void,
                            src_ptr as *const c_void,
                            bytes,
                            stream.cu_stream() as *mut c_void,
                        )
                    }
                };
                if rc != 0 {
                    bail!("anima_cuda_copy_h2d_async (f16) failed: {rc}");
                }
                CudaStorageSlice::F16(s)
            }
            DType::F32 => {
                let s = unsafe { cuda_dev.alloc::<f32>(elem_count) }?;
                let rc = {
                    let (dst, _gd) = s.device_ptr(&stream);
                    unsafe {
                        anima_cuda_copy_h2d_async(
                            dst as *mut c_void,
                            src_ptr as *const c_void,
                            bytes,
                            stream.cu_stream() as *mut c_void,
                        )
                    }
                };
                if rc != 0 {
                    bail!("anima_cuda_copy_h2d_async (f32) failed: {rc}");
                }
                CudaStorageSlice::F32(s)
            }
            _ => return t.to_device(gpu),
        };
        let storage = CudaStorage {
            slice,
            device: cuda_dev.clone(),
        };
        Ok(Tensor::from_storage(
            Storage::Cuda(storage),
            t.shape().clone(),
            candle_core::op::BackpropOp::none(),
            false,
        ))
    }

    pub fn copy_stream_commit() -> Result<()> {
        let rc = unsafe { anima_cuda_copy_stream_commit() };
        if rc != 0 {
            bail!("anima_cuda_copy_stream_commit failed with error code {rc}");
        }
        Ok(())
    }

    pub fn copy_stream_wait(gpu: &Device) -> Result<()> {
        let cuda_dev = gpu.as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        let rc = unsafe { anima_cuda_copy_stream_wait(stream.cu_stream() as *mut c_void) };
        if rc != 0 {
            bail!("anima_cuda_copy_stream_wait failed with error code {rc}");
        }
        Ok(())
    }

    pub fn slot_mark_done(slot: usize, gpu: &Device) -> Result<()> {
        let cuda_dev = gpu.as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        let rc = unsafe {
            anima_cuda_slot_mark_done(slot as i32, stream.cu_stream() as *mut c_void)
        };
        if rc != 0 {
            bail!("anima_cuda_slot_mark_done failed with error code {rc}");
        }
        Ok(())
    }

    pub fn copy_h2d_slot_async_into(
        slot: usize,
        wait_slot_event: bool,
        dst_gpu: &Tensor,
        src_cpu: &Tensor,
    ) -> Result<()> {
        if src_cpu.elem_count() == 0 {
            return Ok(());
        }
        let Some((src_ptr, bytes)) = cpu_tensor_host_range(src_cpu) else {
            bail!("copy_h2d_slot_async_into: src_cpu must be contiguous CPU tensor");
        };
        let (dst_s, dst_l) = dst_gpu.storage_and_layout();
        let Storage::Cuda(dst_cs) = &*dst_s else {
            bail!("copy_h2d_slot_async_into: dst_gpu must be CUDA tensor");
        };
        let stream = dst_cs.device.cuda_stream();
        let (dst_ptr, _gd) = match dst_gpu.dtype() {
            DType::U8 => u8_ptr(dst_cs, dst_l, &stream)?,
            DType::BF16 => bf16_ptr(dst_cs, dst_l, &stream)?,
            other => bail!("copy_h2d_slot_async_into: unsupported dtype {other:?}"),
        };
        let rc = unsafe {
            anima_cuda_copy_h2d_slot_async(
                slot as i32,
                i32::from(wait_slot_event),
                dst_ptr as *mut c_void,
                src_ptr as *const c_void,
                bytes,
            )
        };
        if rc != 0 {
            bail!("anima_cuda_copy_h2d_slot_async failed with error code {rc}");
        }
        Ok(())
    }

    pub fn copy_broadcast_b2_bf16(dst_b2: &Tensor, src_b1: &Tensor) -> Result<()> {
        let n_elems = src_b1.elem_count();
        if dst_b2.elem_count() != 2 * n_elems || dst_b2.dtype() != DType::BF16 || src_b1.dtype() != DType::BF16 {
            bail!("copy_broadcast_b2_bf16 shape/dtype mismatch");
        }
        let src = src_b1.contiguous()?;
        let (sd, ld) = dst_b2.storage_and_layout();
        let (ss, ls) = src.storage_and_layout();
        let (Storage::Cuda(sd), Storage::Cuda(ss)) = (&*sd, &*ss) else {
            bail!("copy_broadcast_b2_bf16 requires CUDA tensors");
        };
        let stream = sd.device.cuda_stream();
        let (dp, _gd) = bf16_ptr(sd, ld, &stream)?;
        let (sp, _gs) = bf16_ptr(ss, ls, &stream)?;
        let rc = unsafe {
            anima_copy_broadcast_b2_bf16(
                dp as *mut c_void,
                sp as *const c_void,
                n_elems,
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_copy_broadcast_b2_bf16 failed: {rc}");
        }
        Ok(())
    }

    pub fn fill_scalar_bf16(dst: &Tensor, val: f32) -> Result<()> {
        let count = dst.elem_count();
        if dst.dtype() != DType::BF16 || !dst.is_contiguous() {
            bail!("fill_scalar_bf16 requires contiguous BF16 tensor");
        }
        let (sd, ld) = dst.storage_and_layout();
        let Storage::Cuda(sd) = &*sd else {
            bail!("fill_scalar_bf16 requires CUDA tensor");
        };
        let stream = sd.device.cuda_stream();
        let (dp, _gd) = bf16_ptr(sd, ld, &stream)?;
        let rc = unsafe {
            anima_fill_scalar_bf16(
                dp as *mut c_void,
                val,
                count as i32,
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_fill_scalar_bf16 failed: {rc}");
        }
        Ok(())
    }

    pub fn cfg_euler_step_bf16(
        x_inout: &Tensor,
        v_b: &Tensor,
        batch: usize,
        cfg: f32,
        dt: f32,
    ) -> Result<()> {
        let n_elems = x_inout.elem_count();
        let (sx, lx) = x_inout.storage_and_layout();
        let (sv, lv) = v_b.storage_and_layout();
        let (Storage::Cuda(sx), Storage::Cuda(sv)) = (&*sx, &*sv) else {
            bail!("cfg_euler_step_bf16 requires CUDA tensors");
        };
        let stream = sx.device.cuda_stream();
        let (xp, _gx) = bf16_ptr(sx, lx, &stream)?;
        let (vp, _gv) = bf16_ptr(sv, lv, &stream)?;
        let rc = unsafe {
            anima_cfg_euler_step_bf16(
                xp as *mut c_void,
                vp as *const c_void,
                batch as i32,
                cfg,
                dt,
                n_elems,
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_cfg_euler_step_bf16 failed: {rc}");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cfg_dpmpp2m_step_bf16(
        x_inout: &Tensor,
        v_b: &Tensor,
        prev_x0_inout: &Tensor,
        has_prev: bool,
        batch: usize,
        cfg: f32,
        sigma: f32,
        ratio: f32,
        corr_coeff: f32,
    ) -> Result<()> {
        let n_elems = x_inout.elem_count();
        let (sx, lx) = x_inout.storage_and_layout();
        let (sv, lv) = v_b.storage_and_layout();
        let (sp, lp) = prev_x0_inout.storage_and_layout();
        let (Storage::Cuda(sx), Storage::Cuda(sv), Storage::Cuda(sp)) = (&*sx, &*sv, &*sp) else {
            bail!("cfg_dpmpp2m_step_bf16 requires CUDA tensors");
        };
        let stream = sx.device.cuda_stream();
        let (xp, _gx) = bf16_ptr(sx, lx, &stream)?;
        let (vp, _gv) = bf16_ptr(sv, lv, &stream)?;
        let (pp, _gp) = bf16_ptr(sp, lp, &stream)?;
        let rc = unsafe {
            anima_cfg_dpmpp2m_step_bf16(
                xp as *mut c_void,
                vp as *const c_void,
                pp as *mut c_void,
                i32::from(has_prev),
                batch as i32,
                cfg,
                sigma,
                ratio,
                corr_coeff,
                n_elems,
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_cfg_dpmpp2m_step_bf16 failed: {rc}");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sage2pp_qkv_rope_bshd_bf16(
        qkv: &Tensor,
        q_norm_w: &Tensor,
        k_norm_w: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        b: usize,
        s: usize,
        h: usize,
        d: usize,
        eps: f32,
        sm_scale: f32,
    ) -> Result<Tensor> {
        let qkv = qkv.contiguous()?;
        let q_norm_w = q_norm_w.contiguous()?;
        let k_norm_w = k_norm_w.contiguous()?;
        let cos = cos.contiguous()?;
        let sin = sin.contiguous()?;
        let out_shape = Shape::from_dims(&[b, s, h, d]);
        let (sq, lq) = qkv.storage_and_layout();
        let (sqn, lqn) = q_norm_w.storage_and_layout();
        let (skn, lkn) = k_norm_w.storage_and_layout();
        let (sc, lc) = cos.storage_and_layout();
        let (ss, ls) = sin.storage_and_layout();
        let (
            Storage::Cuda(sq),
            Storage::Cuda(sqn),
            Storage::Cuda(skn),
            Storage::Cuda(sc),
            Storage::Cuda(ss),
        ) = (&*sq, &*sqn, &*skn, &*sc, &*ss)
        else {
            bail!("sage2pp_qkv_rope_bshd_bf16 requires CUDA tensors");
        };
        let cuda_dev = &sq.device;
        let stream = cuda_dev.cuda_stream();
        let out_slice = unsafe { cuda_dev.alloc::<bf16>(b * s * h * d) }?;
        let rc = {
            let (qkvp, _g0) = bf16_ptr(sq, lq, &stream)?;
            let (qnwp, _g1) = bf16_ptr(sqn, lqn, &stream)?;
            let (knwp, _g2) = bf16_ptr(skn, lkn, &stream)?;
            let (cp, _g3) = bf16_ptr(sc, lc, &stream)?;
            let (sp, _g4) = bf16_ptr(ss, ls, &stream)?;
            let (op, _g5) = out_slice.device_ptr(&stream);
            unsafe {
                anima_sage2pp_qkv_rope_bshd_bf16(
                    qkvp as *const c_void,
                    qnwp as *const c_void,
                    knwp as *const c_void,
                    cp as *const c_void,
                    sp as *const c_void,
                    op as *mut c_void,
                    b as i32,
                    s as i32,
                    h as i32,
                    d as i32,
                    eps,
                    sm_scale,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_sage2pp_qkv_rope_bshd_bf16 failed with error code {rc}");
        }
        let storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: cuda_dev.clone(),
        };
        Ok(Tensor::from_storage(
            Storage::Cuda(storage),
            out_shape,
            candle_core::op::BackpropOp::none(),
            false,
        ))
    }

    pub fn mxfp8_linear_add_inplace(
        x: &Tensor,
        w_fp8: &Tensor,
        w_scale_blocked: &Tensor,
        y_inout: &Tensor,
    ) -> Result<()> {
        let dims = x.dims();
        let k = dims[dims.len() - 1];
        let m: usize = dims[..dims.len() - 1].iter().product();
        let x2 = x.to_dtype(DType::BF16)?.contiguous()?.reshape((m, k))?;
        let (n, kw) = w_fp8.dims2()?;
        if k != kw {
            bail!("mxfp8_linear_add_inplace shape mismatch: x has K={k}, w has K={kw}");
        }
        if !y_inout.is_contiguous() || y_inout.dtype() != DType::BF16 || y_inout.elem_count() != m * n {
            bail!("mxfp8_linear_add_inplace invalid y_inout");
        }
        let (sx, lx) = x2.storage_and_layout();
        let (sw, lw) = w_fp8.storage_and_layout();
        let (ss, ls) = w_scale_blocked.storage_and_layout();
        let (sy, ly) = y_inout.storage_and_layout();
        let (Storage::Cuda(sx), Storage::Cuda(sw), Storage::Cuda(ss), Storage::Cuda(sy)) =
            (&*sx, &*sw, &*ss, &*sy)
        else {
            bail!("mxfp8_linear_add_inplace requires CUDA tensors");
        };
        let stream = sx.device.cuda_stream();
        let (xp, _gx) = bf16_ptr(sx, lx, &stream)?;
        let (wp, _gw) = u8_ptr(sw, lw, &stream)?;
        let (sp, _gs) = u8_ptr(ss, ls, &stream)?;
        let (yp, _gy) = bf16_ptr(sy, ly, &stream)?;
        let rc = unsafe {
            anima_mxfp8_linear_add_bf16(
                xp as *const c_void,
                wp as *const c_void,
                sp as *const c_void,
                yp as *mut c_void,
                m as i32,
                n as i32,
                k as i32,
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_mxfp8_linear_add_bf16 failed with error code {rc}");
        }
        Ok(())
    }

    pub fn nvfp4_linear_add_inplace(
        x: &Tensor,
        w_fp4: &Tensor,
        w_scale_blocked: &Tensor,
        w_scale_2: f32,
        y_inout: &Tensor,
    ) -> Result<()> {
        let dims = x.dims();
        let k = dims[dims.len() - 1];
        let m: usize = dims[..dims.len() - 1].iter().product();
        let x2 = x.to_dtype(DType::BF16)?.contiguous()?.reshape((m, k))?;
        let (n, kw_packed) = w_fp4.dims2()?;
        if k != kw_packed * 2 {
            bail!("nvfp4_linear_add_inplace shape mismatch: x has K={k}, w has {kw_packed}");
        }
        if !y_inout.is_contiguous() || y_inout.dtype() != DType::BF16 || y_inout.elem_count() != m * n {
            bail!("nvfp4_linear_add_inplace invalid y_inout");
        }
        let (sx, lx) = x2.storage_and_layout();
        let (sw, lw) = w_fp4.storage_and_layout();
        let (ss, ls) = w_scale_blocked.storage_and_layout();
        let (sy, ly) = y_inout.storage_and_layout();
        let (Storage::Cuda(sx), Storage::Cuda(sw), Storage::Cuda(ss), Storage::Cuda(sy)) =
            (&*sx, &*sw, &*ss, &*sy)
        else {
            bail!("nvfp4_linear_add_inplace requires CUDA tensors");
        };
        let stream = sx.device.cuda_stream();
        let (xp, _gx) = bf16_ptr(sx, lx, &stream)?;
        let (wp, _gw) = u8_ptr(sw, lw, &stream)?;
        let (sp, _gs) = u8_ptr(ss, ls, &stream)?;
        let (yp, _gy) = bf16_ptr(sy, ly, &stream)?;
        let rc = unsafe {
            anima_nvfp4_linear_add_bf16(
                xp as *const c_void,
                wp as *const c_void,
                sp as *const c_void,
                w_scale_2,
                yp as *mut c_void,
                m as i32,
                n as i32,
                k as i32,
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_nvfp4_linear_add_bf16 failed with error code {rc}");
        }
        Ok(())
    }

    fn bf16_ptr<'a>(
        s: &'a CudaStorage,
        l: &Layout,
        stream: &'a candle_core::cuda_backend::cudarc::driver::CudaStream,
    ) -> Result<(u64, candle_core::cuda_backend::cudarc::driver::SyncOnDrop<'a>)> {
        let slice = s.as_cuda_slice::<bf16>()?;
        let offset = l.start_offset();
        let (_, guard) = slice.device_ptr(stream);
        let (ptr, _) = slice.slice(offset..).device_ptr(stream);
        Ok((ptr, guard))
    }

    fn u8_ptr<'a>(
        s: &'a CudaStorage,
        l: &Layout,
        stream: &'a candle_core::cuda_backend::cudarc::driver::CudaStream,
    ) -> Result<(u64, candle_core::cuda_backend::cudarc::driver::SyncOnDrop<'a>)> {
        let slice = s.as_cuda_slice::<u8>()?;
        let offset = l.start_offset();
        let (_, guard) = slice.device_ptr(stream);
        let (ptr, _) = slice.slice(offset..).device_ptr(stream);
        Ok((ptr, guard))
    }

    fn f32_ptr<'a>(
        s: &'a CudaStorage,
        l: &Layout,
        stream: &'a candle_core::cuda_backend::cudarc::driver::CudaStream,
    ) -> Result<(u64, candle_core::cuda_backend::cudarc::driver::SyncOnDrop<'a>)> {
        let slice = s.as_cuda_slice::<f32>()?;
        let offset = l.start_offset();
        let (_, guard) = slice.device_ptr(stream);
        let (ptr, _) = slice.slice(offset..).device_ptr(stream);
        Ok((ptr, guard))
    }

    pub fn copy_tensor_inplace(dst: &Tensor, src: &Tensor) -> Result<()> {
        if dst.shape() != src.shape() || dst.dtype() != src.dtype() {
            bail!(
                "copy_tensor_inplace mismatch: dst {:?}/{:?} vs src {:?}/{:?}",
                dst.shape(),
                dst.dtype(),
                src.shape(),
                src.dtype()
            );
        }
        let byte_len = src.elem_count() * src.dtype().size_in_bytes();
        let (dst_s, dst_l) = dst.storage_and_layout();
        let (src_s, src_l) = src.storage_and_layout();
        if !dst_l.is_contiguous() || !src_l.is_contiguous() {
            bail!("copy_tensor_inplace requires contiguous tensors");
        }
        let (Storage::Cuda(dst_cs), Storage::Cuda(src_cs)) = (&*dst_s, &*src_s) else {
            bail!("copy_tensor_inplace requires CUDA tensors");
        };
        let stream = dst_cs.device.cuda_stream();

        let (dst_ptr, _gd) = match dst.dtype() {
            DType::BF16 => bf16_ptr(dst_cs, dst_l, &stream)?,
            DType::U8 => u8_ptr(dst_cs, dst_l, &stream)?,
            DType::F32 => {
                let s = dst_cs.as_cuda_slice::<f32>()?;
                let (_, g) = s.device_ptr(&stream);
                let (p, _) = s.slice(dst_l.start_offset()..).device_ptr(&stream);
                (p, g)
            }
            dt => bail!("copy_tensor_inplace unsupported dtype {dt:?}"),
        };
        let (src_ptr, _gs) = match src.dtype() {
            DType::BF16 => bf16_ptr(src_cs, src_l, &stream)?,
            DType::U8 => u8_ptr(src_cs, src_l, &stream)?,
            DType::F32 => {
                let s = src_cs.as_cuda_slice::<f32>()?;
                let (_, g) = s.device_ptr(&stream);
                let (p, _) = s.slice(src_l.start_offset()..).device_ptr(&stream);
                (p, g)
            }
            dt => bail!("copy_tensor_inplace unsupported dtype {dt:?}"),
        };

        let rc = unsafe {
            anima_cuda_memcpy_dtod_async(
                dst_ptr as *mut c_void,
                src_ptr as *const c_void,
                byte_len,
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_cuda_memcpy_dtod_async failed: {rc}");
        }
        Ok(())
    }

    struct Mxfp8LinearOp;

    impl CustomOp3 for Mxfp8LinearOp {
        fn name(&self) -> &'static str {
            "anima_mxfp8_linear"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_mxfp8_linear is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_w: &CudaStorage,
            l_w: &Layout,
            s_s: &CudaStorage,
            l_s: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (m, k) = l_x.shape().dims2()?;
            let (n, kw) = l_w.shape().dims2()?;
            if k != kw {
                bail!("mxfp8_linear shape mismatch: x has K={k}, w has K={kw}");
            }
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;

            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (wp, _gw) = u8_ptr(s_w, l_w, &stream)?;
            let (sp, _gs) = u8_ptr(s_s, l_s, &stream)?;
            let rc = {
                let (yp, _gy) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_mxfp8_linear_bf16(
                        xp as *const c_void,
                        wp as *const c_void,
                        sp as *const c_void,
                        yp as *mut c_void,
                        m as i32,
                        n as i32,
                        k as i32,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_mxfp8_linear_bf16 failed with error code {rc}");
            }

            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[m, n])))
        }
    }

    struct Nvfp4LinearOp {
        scale_2: f32,
    }

    impl CustomOp3 for Nvfp4LinearOp {
        fn name(&self) -> &'static str {
            "anima_nvfp4_linear"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_nvfp4_linear is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_w: &CudaStorage,
            l_w: &Layout,
            s_s: &CudaStorage,
            l_s: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (m, k) = l_x.shape().dims2()?;
            let (n, kw_packed) = l_w.shape().dims2()?;
            if k != kw_packed * 2 {
                bail!("nvfp4_linear shape mismatch: x has K={k}, w_packed has {kw_packed}");
            }
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;

            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (wp, _gw) = u8_ptr(s_w, l_w, &stream)?;
            let (sp, _gs) = u8_ptr(s_s, l_s, &stream)?;
            let rc = {
                let (yp, _gy) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_nvfp4_linear_bf16(
                        xp as *const c_void,
                        wp as *const c_void,
                        sp as *const c_void,
                        self.scale_2,
                        yp as *mut c_void,
                        m as i32,
                        n as i32,
                        k as i32,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_nvfp4_linear_bf16 failed with error code {rc}");
            }

            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[m, n])))
        }
    }

    struct FlashAttnOp {
        scale: f32,
        is_causal: bool,
    }

    impl CustomOp3 for FlashAttnOp {
        fn name(&self) -> &'static str {
            "anima_flash_attn_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_flash_attn_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_q: &CudaStorage,
            l_q: &Layout,
            s_k: &CudaStorage,
            l_k: &Layout,
            s_v: &CudaStorage,
            l_v: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (b, h, sq, d) = l_q.shape().dims4()?;
            let (_bk, _hk, sk, _dk) = l_k.shape().dims4()?;
            let dev = s_q.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(b * h * sq * d) }?;

            let (qp, _gq) = bf16_ptr(s_q, l_q, &stream)?;
            let (kp, _gk) = bf16_ptr(s_k, l_k, &stream)?;
            let (vp, _gv) = bf16_ptr(s_v, l_v, &stream)?;
            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_flash_attn_bf16(
                        qp as *const c_void,
                        kp as *const c_void,
                        vp as *const c_void,
                        op as *mut c_void,
                        b as i32,
                        h as i32,
                        sq as i32,
                        sk as i32,
                        d as i32,
                        self.scale,
                        i32::from(self.is_causal),
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_flash_attn_bf16 failed with error code {rc} (D={d})");
            }

            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[b, h, sq, d])))
        }
    }

    struct Fa2AttnOp {
        scale: f32,
        is_causal: bool,
    }

    impl CustomOp3 for Fa2AttnOp {
        fn name(&self) -> &'static str {
            "anima_fa2_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_fa2_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_q: &CudaStorage,
            l_q: &Layout,
            s_k: &CudaStorage,
            l_k: &Layout,
            s_v: &CudaStorage,
            l_v: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (b, h, sq, d) = l_q.shape().dims4()?;
            let (bk, h_k, sk, dk) = l_k.shape().dims4()?;
            let (bv, h_v, sv, dv) = l_v.shape().dims4()?;
            if bk != b || bv != b || sv != sk || h_v != h_k || dk != d || dv != d {
                bail!(
                    "anima_fa2_bf16 shape mismatch: q={:?}, k={:?}, v={:?}",
                    l_q.shape(),
                    l_k.shape(),
                    l_v.shape()
                );
            }
            if h_k == 0 || h % h_k != 0 {
                bail!("anima_fa2_bf16 invalid head counts: h={h}, h_k={h_k}");
            }
            if d != 64 && d != 128 {
                bail!("anima_fa2_bf16 supports only D=64 or D=128, got D={d}");
            }

            let dev = s_q.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(b * h * sq * d) }?;

            let (qp, _gq) = bf16_ptr(s_q, l_q, &stream)?;
            let (kp, _gk) = bf16_ptr(s_k, l_k, &stream)?;
            let (vp, _gv) = bf16_ptr(s_v, l_v, &stream)?;

            let q_batch_stride = (h * sq * d) as u32;
            let k_batch_stride = (h_k * sk * d) as u32;
            let v_batch_stride = (h_k * sk * d) as u32;
            let o_batch_stride = (h * sq * d) as u32;

            let q_row_stride = d as u32;
            let k_row_stride = d as u32;
            let v_row_stride = d as u32;
            let o_row_stride = d as u32;

            let q_head_stride = (sq * d) as u32;
            let k_head_stride = (sk * d) as u32;
            let v_head_stride = (sk * d) as u32;
            let o_head_stride = (sq * d) as u32;

            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_fa2_bf16(
                        qp as *const c_void,
                        kp as *const c_void,
                        vp as *const c_void,
                        op as *mut c_void,
                        b as i32,
                        h as i32,
                        h_k as i32,
                        sq as i32,
                        sk as i32,
                        d as i32,
                        q_batch_stride,
                        k_batch_stride,
                        v_batch_stride,
                        o_batch_stride,
                        q_row_stride,
                        k_row_stride,
                        v_row_stride,
                        o_row_stride,
                        q_head_stride,
                        k_head_stride,
                        v_head_stride,
                        o_head_stride,
                        self.scale,
                        i32::from(self.is_causal),
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_fa2_bf16 failed with error code {rc} (D={d}, causal={})", self.is_causal);
            }

            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[b, h, sq, d])))
        }
    }

    pub fn flash_attn_fa2_bf16(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
        is_causal: bool,
    ) -> Result<Tensor> {
        let q = q.contiguous()?;
        let k = k.contiguous()?;
        let v = v.contiguous()?;
        q.apply_op3_no_bwd(&k, &v, &Fa2AttnOp { scale, is_causal })
    }

    pub fn mxfp8_linear(x: &Tensor, w_fp8: &Tensor, w_scale_blocked: &Tensor) -> Result<Tensor> {
        let dims = x.dims();
        let k = dims[dims.len() - 1];
        let m: usize = dims[..dims.len() - 1].iter().product();
        let x2 = x.to_dtype(DType::BF16)?.contiguous()?.reshape((m, k))?;
        let y2 = x2.apply_op3_no_bwd(w_fp8, w_scale_blocked, &Mxfp8LinearOp)?;
        let n = y2.dims()[1];
        let mut out_dims = dims[..dims.len() - 1].to_vec();
        out_dims.push(n);
        let out = y2.reshape(out_dims)?;
        if out.dtype() != x.dtype() {
            out.to_dtype(x.dtype())
        } else {
            Ok(out)
        }
    }

    pub fn nvfp4_linear(
        x: &Tensor,
        w_fp4: &Tensor,
        w_scale_blocked: &Tensor,
        w_scale_2: f32,
    ) -> Result<Tensor> {
        let dims = x.dims();
        let k = dims[dims.len() - 1];
        let m: usize = dims[..dims.len() - 1].iter().product();
        let x2 = x.to_dtype(DType::BF16)?.contiguous()?.reshape((m, k))?;
        let y2 =
            x2.apply_op3_no_bwd(w_fp4, w_scale_blocked, &Nvfp4LinearOp { scale_2: w_scale_2 })?;
        let n = y2.dims()[1];
        let mut out_dims = dims[..dims.len() - 1].to_vec();
        out_dims.push(n);
        let out = y2.reshape(out_dims)?;
        if out.dtype() != x.dtype() {
            out.to_dtype(x.dtype())
        } else {
            Ok(out)
        }
    }

    pub fn flash_attn_bf16(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
        is_causal: bool,
    ) -> Result<Tensor> {
        let q = q.contiguous()?;
        let k = k.contiguous()?;
        let v = v.contiguous()?;
        q.apply_op3_no_bwd(&k, &v, &FlashAttnOp { scale, is_causal })
    }

    struct Fa2BshdAttnOp {
        scale: f32,
        is_causal: bool,
    }

    impl CustomOp3 for Fa2BshdAttnOp {
        fn name(&self) -> &'static str {
            "anima_fa2_bshd_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_fa2_bshd_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_q: &CudaStorage,
            l_q: &Layout,
            s_k: &CudaStorage,
            l_k: &Layout,
            s_v: &CudaStorage,
            l_v: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (b, sq, h, d) = l_q.shape().dims4()?;
            let (bk, sk, h_k, dk) = l_k.shape().dims4()?;
            let (bv, sv, h_v, dv) = l_v.shape().dims4()?;
            if bk != b || bv != b || sv != sk || h_v != h_k || dk != d || dv != d {
                bail!(
                    "anima_fa2_bshd_bf16 shape mismatch: q={:?}, k={:?}, v={:?}",
                    l_q.shape(),
                    l_k.shape(),
                    l_v.shape()
                );
            }
            if h_k == 0 || h % h_k != 0 {
                bail!("anima_fa2_bshd_bf16 invalid head counts: h={h}, h_k={h_k}");
            }
            if d != 64 && d != 128 {
                bail!("anima_fa2_bshd_bf16 supports only D=64 or D=128, got D={d}");
            }

            let dev = s_q.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(b * sq * h * d) }?;

            let (qp, _gq) = bf16_ptr(s_q, l_q, &stream)?;
            let (kp, _gk) = bf16_ptr(s_k, l_k, &stream)?;
            let (vp, _gv) = bf16_ptr(s_v, l_v, &stream)?;

            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_fa2_bf16(
                        qp as *const c_void,
                        kp as *const c_void,
                        vp as *const c_void,
                        op as *mut c_void,
                        b as i32,
                        h as i32,
                        h_k as i32,
                        sq as i32,
                        sk as i32,
                        d as i32,
                        (sq * h * d) as u32,
                        (sk * h_k * d) as u32,
                        (sk * h_k * d) as u32,
                        (sq * h * d) as u32,
                        (h * d) as u32,
                        (h_k * d) as u32,
                        (h_k * d) as u32,
                        (h * d) as u32,
                        d as u32,
                        d as u32,
                        d as u32,
                        d as u32,
                        self.scale,
                        i32::from(self.is_causal),
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_fa2_bshd_bf16 failed with error code {rc}");
            }

            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[b, sq, h, d])))
        }
    }

    pub fn flash_attn_fa2_bshd(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
        is_causal: bool,
    ) -> Result<Tensor> {
        let q = q.contiguous()?;
        let k = k.contiguous()?;
        let v = v.contiguous()?;
        q.apply_op3_no_bwd(&k, &v, &Fa2BshdAttnOp { scale, is_causal })
    }

    struct FusedRmsNormOp {
        eps: f32,
    }

    impl CustomOp2 for FusedRmsNormOp {
        fn name(&self) -> &'static str {
            "anima_fused_rmsnorm_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_fused_rmsnorm_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_w: &CudaStorage,
            l_w: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let dims = l_x.dims();
            let d = dims[dims.len() - 1];
            let rows: usize = dims[..dims.len() - 1].iter().product();
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(rows * d) }?;
            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (wp, _gw) = bf16_ptr(s_w, l_w, &stream)?;
            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_fused_rmsnorm_bf16(
                        xp as *const c_void,
                        wp as *const c_void,
                        op as *mut c_void,
                        rows as i32,
                        d as i32,
                        self.eps,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_fused_rmsnorm_bf16 failed with error code {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, l_x.shape().clone()))
        }
    }

    pub fn fused_rmsnorm_bf16(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
        let x = x.contiguous()?;
        let w = weight.contiguous()?;
        x.apply_op2_no_bwd(&w, &FusedRmsNormOp { eps })
    }

    struct FusedAdalnLayerNormOp {
        g: usize,
        s: usize,
        d: usize,
        eps: f32,
    }

    impl CustomOp3 for FusedAdalnLayerNormOp {
        fn name(&self) -> &'static str {
            "anima_fused_adaln_layernorm_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_fused_adaln_layernorm_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_scale: &CudaStorage,
            l_scale: &Layout,
            s_shift: &CudaStorage,
            l_shift: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(self.g * self.s * self.d) }?;
            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (scp, _gsc) = bf16_ptr(s_scale, l_scale, &stream)?;
            let (shp, _gsh) = bf16_ptr(s_shift, l_shift, &stream)?;
            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_fused_adaln_layernorm_bf16(
                        xp as *const c_void,
                        scp as *const c_void,
                        shp as *const c_void,
                        op as *mut c_void,
                        self.g as i32,
                        self.s as i32,
                        self.d as i32,
                        self.eps,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_fused_adaln_layernorm_bf16 failed with error code {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, l_x.shape().clone()))
        }
    }

    pub fn fused_adaln_layernorm_bf16(
        x: &Tensor,
        scale: &Tensor,
        shift: &Tensor,
        eps: f32,
    ) -> Result<Tensor> {
        let orig_shape = x.shape().clone();
        let (g, d) = scale.dims2()?;
        let total = x.elem_count();
        if g == 0 || d == 0 || total % (g * d) != 0 {
            bail!(
                "fused_adaln_layernorm_bf16 shape mismatch: x={:?}, scale={:?}",
                x.shape(),
                scale.shape()
            );
        }
        let s = total / (g * d);
        let x = x.contiguous()?;
        let scale = scale.contiguous()?;
        let shift = shift.contiguous()?;
        let out = x.apply_op3_no_bwd(&scale, &shift, &FusedAdalnLayerNormOp { g, s, d, eps })?;
        if out.shape() != &orig_shape {
            out.reshape(orig_shape)
        } else {
            Ok(out)
        }
    }

    struct FusedAdalnLayerNormPackedOp {
        g: usize,
        s: usize,
        d: usize,
        mod_stride: usize,
        eps: f32,
    }

    impl CustomOp2 for FusedAdalnLayerNormPackedOp {
        fn name(&self) -> &'static str {
            "anima_fused_adaln_layernorm_packed_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_fused_adaln_layernorm_packed_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_mod: &CudaStorage,
            l_mod: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(self.g * self.s * self.d) }?;
            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (mp, _gm) = bf16_ptr(s_mod, l_mod, &stream)?;
            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_fused_adaln_layernorm_packed_bf16(
                        xp as *const c_void,
                        mp as *const c_void,
                        op as *mut c_void,
                        self.g as i32,
                        self.s as i32,
                        self.d as i32,
                        self.mod_stride as i32,
                        self.eps,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_fused_adaln_layernorm_packed_bf16 failed with error code {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, l_x.shape().clone()))
        }
    }

    pub fn fused_adaln_layernorm_packed_bf16(
        x: &Tensor,
        mod_sum: &Tensor,
        eps: f32,
    ) -> Result<Tensor> {
        let orig_shape = x.shape().clone();
        let x_dims = x.dims();
        let d = x_dims[x_dims.len() - 1];
        let (g, mod_stride) = mod_sum.dims2()?;
        let total = x.elem_count();
        if g == 0 || d == 0 || mod_stride < 2 * d || total % (g * d) != 0 {
            bail!(
                "fused_adaln_layernorm_packed_bf16 shape mismatch: x={:?}, mod_sum={:?}",
                x.shape(),
                mod_sum.shape()
            );
        }
        let s = total / (g * d);
        let x = x.contiguous()?;
        let mod_sum = mod_sum.contiguous()?;
        let out = x.apply_op2_no_bwd(
            &mod_sum,
            &FusedAdalnLayerNormPackedOp {
                g,
                s,
                d,
                mod_stride,
                eps,
            },
        )?;
        if out.shape() != &orig_shape {
            out.reshape(orig_shape)
        } else {
            Ok(out)
        }
    }

    struct FusedRope3dBshdOp;

    impl CustomOp3 for FusedRope3dBshdOp {
        fn name(&self) -> &'static str {
            "anima_fused_rope_3d_bshd_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_fused_rope_3d_bshd_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_cos: &CudaStorage,
            l_cos: &Layout,
            s_sin: &CudaStorage,
            l_sin: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (b, s, h, d) = l_x.shape().dims4()?;
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(b * s * h * d) }?;
            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (cp, _gc) = bf16_ptr(s_cos, l_cos, &stream)?;
            let (sp, _gs) = bf16_ptr(s_sin, l_sin, &stream)?;
            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_fused_rope_3d_bshd_bf16(
                        xp as *const c_void,
                        cp as *const c_void,
                        sp as *const c_void,
                        op as *mut c_void,
                        b as i32,
                        s as i32,
                        h as i32,
                        d as i32,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_fused_rope_3d_bshd_bf16 failed with error code {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[b, s, h, d])))
        }
    }

    pub fn fused_rope_3d_bshd_bf16(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let (_b, s, _h, d) = x.dims4()?;
        let x = x.contiguous()?;
        let cos = cos.reshape((s, d))?.contiguous()?;
        let sin = sin.reshape((s, d))?.contiguous()?;
        x.apply_op3_no_bwd(&cos, &sin, &FusedRope3dBshdOp)
    }

    struct FusedResidualGateOp {
        g: usize,
        s: usize,
        d: usize,
    }

    impl CustomOp3 for FusedResidualGateOp {
        fn name(&self) -> &'static str {
            "anima_fused_residual_gate_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_fused_residual_gate_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_y: &CudaStorage,
            l_y: &Layout,
            s_g: &CudaStorage,
            l_g: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(self.g * self.s * self.d) }?;
            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (yp, _gy) = bf16_ptr(s_y, l_y, &stream)?;
            let (gp, _gg) = bf16_ptr(s_g, l_g, &stream)?;
            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_fused_residual_gate_bf16(
                        xp as *const c_void,
                        yp as *const c_void,
                        gp as *const c_void,
                        op as *mut c_void,
                        self.g as i32,
                        self.s as i32,
                        self.d as i32,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_fused_residual_gate_bf16 failed with error code {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, l_x.shape().clone()))
        }
    }

    pub fn fused_residual_gate_bf16(x: &Tensor, y: &Tensor, gate: &Tensor) -> Result<Tensor> {
        let (g, d) = gate.dims2()?;
        let total = x.elem_count();
        if g == 0 || d == 0 || total % (g * d) != 0 || y.shape() != x.shape() {
            bail!(
                "fused_residual_gate_bf16 shape mismatch: x={:?}, y={:?}, gate={:?}",
                x.shape(),
                y.shape(),
                gate.shape()
            );
        }
        let s = total / (g * d);
        let x = x.contiguous()?;
        let y = y.contiguous()?;
        let gate = gate.contiguous()?;
        x.apply_op3_no_bwd(&y, &gate, &FusedResidualGateOp { g, s, d })
    }

    struct FusedResidualGatePackedOp {
        g: usize,
        s: usize,
        d: usize,
        mod_stride: usize,
    }

    impl CustomOp3 for FusedResidualGatePackedOp {
        fn name(&self) -> &'static str {
            "anima_fused_residual_gate_packed_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_fused_residual_gate_packed_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_y: &CudaStorage,
            l_y: &Layout,
            s_m: &CudaStorage,
            l_m: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(self.g * self.s * self.d) }?;
            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (yp, _gy) = bf16_ptr(s_y, l_y, &stream)?;
            let (mp, _gm) = bf16_ptr(s_m, l_m, &stream)?;
            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_fused_residual_gate_packed_bf16(
                        xp as *const c_void,
                        yp as *const c_void,
                        mp as *const c_void,
                        op as *mut c_void,
                        self.g as i32,
                        self.s as i32,
                        self.d as i32,
                        self.mod_stride as i32,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_fused_residual_gate_packed_bf16 failed with error code {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, l_x.shape().clone()))
        }
    }

    pub fn fused_residual_gate_packed_bf16(
        x: &Tensor,
        y: &Tensor,
        mod_sum: &Tensor,
    ) -> Result<Tensor> {
        let x_dims = x.dims();
        let d = x_dims[x_dims.len() - 1];
        let (g, mod_stride) = mod_sum.dims2()?;
        let total = x.elem_count();
        if g == 0 || d == 0 || mod_stride < 3 * d || total % (g * d) != 0 || y.shape() != x.shape()
        {
            bail!(
                "fused_residual_gate_packed_bf16 shape mismatch: x={:?}, y={:?}, mod_sum={:?}",
                x.shape(),
                y.shape(),
                mod_sum.shape()
            );
        }
        let s = total / (g * d);
        let x = x.contiguous()?;
        let y = y.contiguous()?;
        let mod_sum = mod_sum.contiguous()?;
        x.apply_op3_no_bwd(
            &y,
            &mod_sum,
            &FusedResidualGatePackedOp {
                g,
                s,
                d,
                mod_stride,
            },
        )
    }

    pub fn adaln_quantize_nvfp4_bf16(
        x: &Tensor,
        scale: &Tensor,
        shift: &Tensor,
        eps: f32,
    ) -> Result<super::Nvfp4Quantized> {
        let (g, d) = scale.dims2()?;
        let total = x.elem_count();
        if g == 0 || d == 0 || (d % 16) != 0 || total % (g * d) != 0 {
            bail!(
                "adaln_quantize_nvfp4_bf16 shape mismatch: x={:?}, scale={:?}",
                x.shape(),
                scale.shape()
            );
        }
        let s = total / (g * d);
        let m = g * s;
        let m_pad = m.div_ceil(128) * 128;
        let scale_cols = d / 16;
        let n_cb = scale_cols.div_ceil(4);
        let scale_cols_pad = n_cb * 4;
        let packed_cols = d / 2;

        let x = x.contiguous()?;
        let scale = scale.contiguous()?;
        let shift = shift.contiguous()?;
        let dev = x.device();

        let q = Tensor::zeros((m_pad, packed_cols), DType::U8, dev)?;
        let q_scale = Tensor::zeros((m_pad, scale_cols_pad), DType::U8, dev)?;
        let amax = Tensor::zeros((1,), DType::F32, dev)?;

        {
            let (xs, xl) = x.storage_and_layout();
            let (scs, scl) = scale.storage_and_layout();
            let (shs, shl) = shift.storage_and_layout();
            let (qs, ql) = q.storage_and_layout();
            let (qss, qsl) = q_scale.storage_and_layout();
            let (ams, aml) = amax.storage_and_layout();
            let (
                Storage::Cuda(xc),
                Storage::Cuda(scc),
                Storage::Cuda(shc),
                Storage::Cuda(qc),
                Storage::Cuda(qsc),
                Storage::Cuda(amc),
            ) = (&*xs, &*scs, &*shs, &*qs, &*qss, &*ams)
            else {
                bail!("adaln_quantize_nvfp4_bf16 requires CUDA tensors");
            };
            let stream = xc.device.cuda_stream();
            let (xp, _gx) = bf16_ptr(xc, xl, &stream)?;
            let (scp, _gsc) = bf16_ptr(scc, scl, &stream)?;
            let (shp, _gsh) = bf16_ptr(shc, shl, &stream)?;
            let (qp, _gq) = u8_ptr(qc, ql, &stream)?;
            let (qsp, _gqs) = u8_ptr(qsc, qsl, &stream)?;
            let (amp, _gam) = f32_ptr(amc, aml, &stream)?;
            let rc = unsafe {
                anima_adaln_quantize_nvfp4_bf16(
                    xp as *const c_void,
                    scp as *const c_void,
                    shp as *const c_void,
                    qp as *mut c_void,
                    qsp as *mut c_void,
                    amp as *mut c_void,
                    g as i32,
                    s as i32,
                    d as i32,
                    eps,
                    stream.cu_stream() as *mut c_void,
                )
            };
            if rc != 0 {
                bail!("anima_adaln_quantize_nvfp4_bf16 failed with error code {rc}");
            }
        }

        Ok(super::Nvfp4Quantized {
            q,
            scale: q_scale,
            amax,
            m,
            k: d,
        })
    }

    struct Nvfp4LinearPrequantOp<'a> {
        x_scale: &'a Tensor,
        x_amax: &'a Tensor,
        m: usize,
        k: usize,
        scale_2: f32,
    }

    impl CustomOp3 for Nvfp4LinearPrequantOp<'_> {
        fn name(&self) -> &'static str {
            "anima_nvfp4_linear_prequant_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_nvfp4_linear_prequant_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_xq: &CudaStorage,
            l_xq: &Layout,
            s_w: &CudaStorage,
            l_w: &Layout,
            s_ws: &CudaStorage,
            l_ws: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (n, _packed_k) = l_w.shape().dims2()?;
            let dev = s_xq.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(self.m * n) }?;

            let (xss, xsl) = self.x_scale.storage_and_layout();
            let (ams, aml) = self.x_amax.storage_and_layout();
            let (Storage::Cuda(xsc), Storage::Cuda(amc)) = (&*xss, &*ams) else {
                bail!("nvfp4_linear_prequant requires CUDA scale/amax tensors");
            };

            let (xqp, _gxq) = u8_ptr(s_xq, l_xq, &stream)?;
            let (xsp, _gxs) = u8_ptr(xsc, xsl, &stream)?;
            let (amp, _gam) = f32_ptr(amc, aml, &stream)?;
            let (wp, _gw) = u8_ptr(s_w, l_w, &stream)?;
            let (wsp, _gws) = u8_ptr(s_ws, l_ws, &stream)?;

            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_nvfp4_linear_prequant_bf16(
                        xqp as *const c_void,
                        xsp as *const c_void,
                        amp as *const c_void,
                        wp as *const c_void,
                        wsp as *const c_void,
                        self.scale_2,
                        op as *mut c_void,
                        self.m as i32,
                        n as i32,
                        self.k as i32,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_nvfp4_linear_prequant_bf16 failed with error code {rc}");
            }

            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[self.m, n])))
        }
    }

    pub fn nvfp4_linear_prequant(
        xq: &super::Nvfp4Quantized,
        w_fp4: &Tensor,
        w_scale_blocked: &Tensor,
        w_scale_2: f32,
        leading_dims: &[usize],
    ) -> Result<Tensor> {
        let y2 = xq.q.apply_op3_no_bwd(
            w_fp4,
            w_scale_blocked,
            &Nvfp4LinearPrequantOp {
                x_scale: &xq.scale,
                x_amax: &xq.amax,
                m: xq.m,
                k: xq.k,
                scale_2: w_scale_2,
            },
        )?;
        let n = y2.dims()[1];
        let mut out_dims = leading_dims.to_vec();
        out_dims.push(n);
        y2.reshape(out_dims)
    }

    struct Fa2BshdStridedVAttnOp {
        v_row_stride: usize,
        v_col_offset: usize,
        scale: f32,
        is_causal: bool,
    }

    impl CustomOp3 for Fa2BshdStridedVAttnOp {
        fn name(&self) -> &'static str {
            "anima_fa2_bshd_strided_v_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_fa2_bshd_strided_v_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_q: &CudaStorage,
            l_q: &Layout,
            s_k: &CudaStorage,
            l_k: &Layout,
            s_v: &CudaStorage,
            l_v: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (b, sq, h, d) = l_q.shape().dims4()?;
            let (bk, sk, h_k, dk) = l_k.shape().dims4()?;
            if bk != b || dk != d || h_k == 0 || h % h_k != 0 || (d != 64 && d != 128) {
                bail!(
                    "anima_fa2_bshd_strided_v_bf16 invalid shapes: q={:?}, k={:?}, v={:?}",
                    l_q.shape(),
                    l_k.shape(),
                    l_v.shape()
                );
            }
            if self.v_col_offset % 8 != 0 || self.v_row_stride % 8 != 0 {
                bail!(
                    "anima_fa2_bshd_strided_v_bf16 requires 16-byte aligned V offset/stride (offset={}, stride={})",
                    self.v_col_offset,
                    self.v_row_stride
                );
            }

            let dev = s_q.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(b * sq * h * d) }?;

            let (qp, _gq) = bf16_ptr(s_q, l_q, &stream)?;
            let (kp, _gk) = bf16_ptr(s_k, l_k, &stream)?;
            let (vp_base, _gv) = bf16_ptr(s_v, l_v, &stream)?;
            let vp = vp_base + (self.v_col_offset * 2) as u64;

            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_fa2_bf16(
                        qp as *const c_void,
                        kp as *const c_void,
                        vp as *const c_void,
                        op as *mut c_void,
                        b as i32,
                        h as i32,
                        h_k as i32,
                        sq as i32,
                        sk as i32,
                        d as i32,
                        (sq * h * d) as u32,
                        (sk * h_k * d) as u32,
                        (sk * self.v_row_stride) as u32,
                        (sq * h * d) as u32,
                        (h * d) as u32,
                        (h_k * d) as u32,
                        self.v_row_stride as u32,
                        (h * d) as u32,
                        d as u32,
                        d as u32,
                        d as u32,
                        d as u32,
                        self.scale,
                        i32::from(self.is_causal),
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_fa2_bshd_strided_v_bf16 failed with error code {rc}");
            }

            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[b, sq, h, d])))
        }
    }

    pub fn flash_attn_fa2_bshd_strided_v(
        q: &Tensor,
        k: &Tensor,
        v_packed: &Tensor,
        v_row_stride: usize,
        v_col_offset: usize,
        scale: f32,
        is_causal: bool,
    ) -> Result<Tensor> {
        let q = q.contiguous()?;
        let k = k.contiguous()?;
        let v_packed = v_packed.contiguous()?;
        q.apply_op3_no_bwd(
            &k,
            &v_packed,
            &Fa2BshdStridedVAttnOp {
                v_row_stride,
                v_col_offset,
                scale,
                is_causal,
            },
        )
    }

    struct FusedRmsNormRope3dOp<'a> {
        weight: &'a Tensor,
        b: usize,
        s: usize,
        h: usize,
        d: usize,
        x_row_stride: usize,
        x_col_offset: usize,
        eps: f32,
    }

    impl CustomOp3 for FusedRmsNormRope3dOp<'_> {
        fn name(&self) -> &'static str {
            "anima_fused_rmsnorm_rope_3d_bshd_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_fused_rmsnorm_rope_3d_bshd_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_cos: &CudaStorage,
            l_cos: &Layout,
            s_sin: &CudaStorage,
            l_sin: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(self.b * self.s * self.h * self.d) }?;
            let (ws, wl) = self.weight.storage_and_layout();
            let Storage::Cuda(wc) = &*ws else {
                bail!("fused_rmsnorm_rope_3d_bshd_bf16 requires CUDA weight");
            };
            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (wp, _gw) = bf16_ptr(wc, wl, &stream)?;
            let (cp, _gc) = bf16_ptr(s_cos, l_cos, &stream)?;
            let (sp, _gs) = bf16_ptr(s_sin, l_sin, &stream)?;
            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_fused_rmsnorm_rope_3d_bshd_bf16(
                        xp as *const c_void,
                        wp as *const c_void,
                        cp as *const c_void,
                        sp as *const c_void,
                        op as *mut c_void,
                        self.b as i32,
                        self.s as i32,
                        self.h as i32,
                        self.d as i32,
                        self.x_row_stride as i32,
                        self.x_col_offset as i32,
                        self.eps,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_fused_rmsnorm_rope_3d_bshd_bf16 failed with error code {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[self.b, self.s, self.h, self.d])))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_rmsnorm_rope_3d_bshd_bf16(
        x: &Tensor,
        weight: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        h: usize,
        d: usize,
        x_row_stride: usize,
        x_col_offset: usize,
        eps: f32,
    ) -> Result<Tensor> {
        let dims = x.dims();
        let (b, s) = (dims[0], dims[1]);
        let x = x.contiguous()?;
        let w = weight.contiguous()?;
        let cos = cos.reshape((s, d))?.contiguous()?;
        let sin = sin.reshape((s, d))?.contiguous()?;
        x.apply_op3_no_bwd(
            &cos,
            &sin,
            &FusedRmsNormRope3dOp {
                weight: &w,
                b,
                s,
                h,
                d,
                x_row_stride,
                x_col_offset,
                eps,
            },
        )
    }

    struct GeluNvfp4LinearOp {
        scale_2: f32,
    }

    impl CustomOp3 for GeluNvfp4LinearOp {
        fn name(&self) -> &'static str {
            "anima_gelu_nvfp4_linear_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_gelu_nvfp4_linear_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_w: &CudaStorage,
            l_w: &Layout,
            s_ws: &CudaStorage,
            l_ws: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (m, k) = l_x.shape().dims2()?;
            let (n, _packed_k) = l_w.shape().dims2()?;
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;

            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (wp, _gw) = u8_ptr(s_w, l_w, &stream)?;
            let (wsp, _gws) = u8_ptr(s_ws, l_ws, &stream)?;

            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_gelu_nvfp4_linear_bf16(
                        xp as *const c_void,
                        wp as *const c_void,
                        wsp as *const c_void,
                        self.scale_2,
                        op as *mut c_void,
                        m as i32,
                        n as i32,
                        k as i32,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_gelu_nvfp4_linear_bf16 failed with error code {rc}");
            }

            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[m, n])))
        }
    }

    pub fn gelu_nvfp4_linear(
        x: &Tensor,
        w_fp4: &Tensor,
        w_scale_blocked: &Tensor,
        w_scale_2: f32,
    ) -> Result<Tensor> {
        let dims = x.dims();
        let k = dims[dims.len() - 1];
        let m: usize = dims[..dims.len() - 1].iter().product();
        let x2 = x.to_dtype(DType::BF16)?.contiguous()?.reshape((m, k))?;
        let y2 = x2.apply_op3_no_bwd(
            w_fp4,
            w_scale_blocked,
            &GeluNvfp4LinearOp { scale_2: w_scale_2 },
        )?;
        let n = y2.dims()[1];
        let mut out_dims = dims[..dims.len() - 1].to_vec();
        out_dims.push(n);
        let out = y2.reshape(out_dims)?;
        if out.dtype() != x.dtype() {
            out.to_dtype(x.dtype())
        } else {
            Ok(out)
        }
    }

    struct AdalnNvfp4LinearOp<'a> {
        w_fp4: &'a Tensor,
        w_scale: &'a Tensor,
        scale_2: f32,
        g: usize,
        s: usize,
        k: usize,
        eps: f32,
    }

    impl CustomOp3 for AdalnNvfp4LinearOp<'_> {
        fn name(&self) -> &'static str {
            "anima_adaln_nvfp4_linear_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_adaln_nvfp4_linear_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_sc: &CudaStorage,
            l_sc: &Layout,
            s_sh: &CudaStorage,
            l_sh: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let m = self.g * self.s;
            let (ws_s, ws_l) = self.w_fp4.storage_and_layout();
            let (wss_s, wss_l) = self.w_scale.storage_and_layout();
            let (Storage::Cuda(wc), Storage::Cuda(wsc)) = (&*ws_s, &*wss_s) else {
                bail!("adaln_nvfp4_linear requires CUDA weights");
            };
            let n = ws_l.dims()[0];
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;

            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (scp, _gsc) = bf16_ptr(s_sc, l_sc, &stream)?;
            let (shp, _gsh) = bf16_ptr(s_sh, l_sh, &stream)?;
            let (wp, _gw) = u8_ptr(wc, ws_l, &stream)?;
            let (wsp, _gws) = u8_ptr(wsc, wss_l, &stream)?;

            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_adaln_nvfp4_linear_bf16(
                        xp as *const c_void,
                        scp as *const c_void,
                        shp as *const c_void,
                        wp as *const c_void,
                        wsp as *const c_void,
                        self.scale_2,
                        op as *mut c_void,
                        self.g as i32,
                        self.s as i32,
                        n as i32,
                        self.k as i32,
                        self.eps,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_adaln_nvfp4_linear_bf16 failed with error code {rc}");
            }

            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[m, n])))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn adaln_nvfp4_linear(
        x: &Tensor,
        scale: &Tensor,
        shift: &Tensor,
        w_fp4: &Tensor,
        w_scale_blocked: &Tensor,
        w_scale_2: f32,
        eps: f32,
        leading_dims: &[usize],
    ) -> Result<Tensor> {
        let (g, k) = scale.dims2()?;
        let s = x.elem_count() / (g * k);
        let x = x.contiguous()?;
        let scale = scale.contiguous()?;
        let shift = shift.contiguous()?;
        let y2 = x.apply_op3_no_bwd(
            &scale,
            &shift,
            &AdalnNvfp4LinearOp {
                w_fp4,
                w_scale: w_scale_blocked,
                scale_2: w_scale_2,
                g,
                s,
                k,
                eps,
            },
        )?;
        let n = y2.dims()[1];
        let mut out_dims = leading_dims.to_vec();
        out_dims.push(n);
        y2.reshape(out_dims)
    }

    struct AdalnNvfp4LinearPackedOp<'a> {
        w_fp4: &'a Tensor,
        w_scale: &'a Tensor,
        scale_2: f32,
        g: usize,
        s: usize,
        k: usize,
        mod_stride: usize,
        eps: f32,
    }

    impl CustomOp2 for AdalnNvfp4LinearPackedOp<'_> {
        fn name(&self) -> &'static str {
            "anima_adaln_nvfp4_linear_packed_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_adaln_nvfp4_linear_packed_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_m: &CudaStorage,
            l_m: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let m = self.g * self.s;
            let (ws_s, ws_l) = self.w_fp4.storage_and_layout();
            let (wss_s, wss_l) = self.w_scale.storage_and_layout();
            let (Storage::Cuda(wc), Storage::Cuda(wsc)) = (&*ws_s, &*wss_s) else {
                bail!("adaln_nvfp4_linear_packed requires CUDA weights");
            };
            let n = ws_l.dims()[0];
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;

            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (mp, _gm) = bf16_ptr(s_m, l_m, &stream)?;
            let (wp, _gw) = u8_ptr(wc, ws_l, &stream)?;
            let (wsp, _gws) = u8_ptr(wsc, wss_l, &stream)?;

            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_adaln_nvfp4_linear_packed_bf16(
                        xp as *const c_void,
                        mp as *const c_void,
                        wp as *const c_void,
                        wsp as *const c_void,
                        self.scale_2,
                        op as *mut c_void,
                        self.g as i32,
                        self.s as i32,
                        n as i32,
                        self.k as i32,
                        self.mod_stride as i32,
                        self.eps,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_adaln_nvfp4_linear_packed_bf16 failed with error code {rc}");
            }

            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[m, n])))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn adaln_nvfp4_linear_packed(
        x: &Tensor,
        mod_sum: &Tensor,
        w_fp4: &Tensor,
        w_scale_blocked: &Tensor,
        w_scale_2: f32,
        eps: f32,
        leading_dims: &[usize],
    ) -> Result<Tensor> {
        let x_dims = x.dims();
        let k = x_dims[x_dims.len() - 1];
        let (g, mod_stride) = mod_sum.dims2()?;
        if g == 0 || k == 0 || mod_stride < 2 * k {
            bail!(
                "adaln_nvfp4_linear_packed shape mismatch: x={:?}, mod_sum={:?}",
                x.shape(),
                mod_sum.shape()
            );
        }
        let s = x.elem_count() / (g * k);
        let x = x.contiguous()?;
        let mod_sum = mod_sum.contiguous()?;
        let y2 = x.apply_op2_no_bwd(
            &mod_sum,
            &AdalnNvfp4LinearPackedOp {
                w_fp4,
                w_scale: w_scale_blocked,
                scale_2: w_scale_2,
                g,
                s,
                k,
                mod_stride,
                eps,
            },
        )?;
        let n = y2.dims()[1];
        let mut out_dims = leading_dims.to_vec();
        out_dims.push(n);
        y2.reshape(out_dims)
    }

    struct AdalnNvfp4QkvOp<'a> {
        wq: &'a Tensor,
        wqs: &'a Tensor,
        s2q: f32,
        wk: &'a Tensor,
        wks: &'a Tensor,
        s2k: f32,
        wv: &'a Tensor,
        wvs: &'a Tensor,
        s2v: f32,
        g: usize,
        s: usize,
        k: usize,
        eps: f32,
    }

    impl CustomOp3 for AdalnNvfp4QkvOp<'_> {
        fn name(&self) -> &'static str {
            "anima_adaln_nvfp4_qkv_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_adaln_nvfp4_qkv_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_sc: &CudaStorage,
            l_sc: &Layout,
            s_sh: &CudaStorage,
            l_sh: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let m = self.g * self.s;
            let (wq_s, wq_l) = self.wq.storage_and_layout();
            let (wqs_s, wqs_l) = self.wqs.storage_and_layout();
            let (wk_s, wk_l) = self.wk.storage_and_layout();
            let (wks_s, wks_l) = self.wks.storage_and_layout();
            let (wv_s, wv_l) = self.wv.storage_and_layout();
            let (wvs_s, wvs_l) = self.wvs.storage_and_layout();
            let (
                Storage::Cuda(wqc),
                Storage::Cuda(wqsc),
                Storage::Cuda(wkc),
                Storage::Cuda(wksc),
                Storage::Cuda(wvc),
                Storage::Cuda(wvsc),
            ) = (&*wq_s, &*wqs_s, &*wk_s, &*wks_s, &*wv_s, &*wvs_s)
            else {
                bail!("adaln_nvfp4_qkv requires CUDA weights");
            };
            let n = wq_l.dims()[0];
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(3 * m * n) }?;

            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (scp, _gsc) = bf16_ptr(s_sc, l_sc, &stream)?;
            let (shp, _gsh) = bf16_ptr(s_sh, l_sh, &stream)?;
            let (wqp, _gwq) = u8_ptr(wqc, wq_l, &stream)?;
            let (wqsp, _gwqs) = u8_ptr(wqsc, wqs_l, &stream)?;
            let (wkp, _gwk) = u8_ptr(wkc, wk_l, &stream)?;
            let (wksp, _gwks) = u8_ptr(wksc, wks_l, &stream)?;
            let (wvp, _gwv) = u8_ptr(wvc, wv_l, &stream)?;
            let (wvsp, _gwvs) = u8_ptr(wvsc, wvs_l, &stream)?;

            let rc = {
                let (op_base, _go) = out_slice.device_ptr(&stream);
                let plane_bytes = (m * n * 2) as u64;
                unsafe {
                    anima_adaln_nvfp4_qkv_bf16(
                        xp as *const c_void,
                        scp as *const c_void,
                        shp as *const c_void,
                        wqp as *const c_void,
                        wqsp as *const c_void,
                        self.s2q,
                        wkp as *const c_void,
                        wksp as *const c_void,
                        self.s2k,
                        wvp as *const c_void,
                        wvsp as *const c_void,
                        self.s2v,
                        op_base as *mut c_void,
                        (op_base + plane_bytes) as *mut c_void,
                        (op_base + 2 * plane_bytes) as *mut c_void,
                        self.g as i32,
                        self.s as i32,
                        n as i32,
                        self.k as i32,
                        self.eps,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_adaln_nvfp4_qkv_bf16 failed with error code {rc}");
            }

            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[3, m, n])))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn adaln_nvfp4_qkv(
        x: &Tensor,
        scale: &Tensor,
        shift: &Tensor,
        wq: &Tensor,
        wqs: &Tensor,
        s2q: f32,
        wk: &Tensor,
        wks: &Tensor,
        s2k: f32,
        wv: &Tensor,
        wvs: &Tensor,
        s2v: f32,
        eps: f32,
        b: usize,
        sq: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (g, k) = scale.dims2()?;
        let s = x.elem_count() / (g * k);
        let x = x.contiguous()?;
        let scale = scale.contiguous()?;
        let shift = shift.contiguous()?;
        let packed = x.apply_op3_no_bwd(
            &scale,
            &shift,
            &AdalnNvfp4QkvOp {
                wq,
                wqs,
                s2q,
                wk,
                wks,
                s2k,
                wv,
                wvs,
                s2v,
                g,
                s,
                k,
                eps,
            },
        )?;
        let n = packed.dims()[2];
        let q = packed.narrow(0, 0, 1)?.reshape((b, sq, n))?;
        let k_t = packed.narrow(0, 1, 1)?.reshape((b, sq, n))?;
        let v = packed.narrow(0, 2, 1)?.reshape((b, sq, n))?;
        Ok((q, k_t, v))
    }

    struct AdalnNvfp4QkvPackedOp<'a> {
        wq: &'a Tensor,
        wqs: &'a Tensor,
        s2q: f32,
        wk: &'a Tensor,
        wks: &'a Tensor,
        s2k: f32,
        wv: &'a Tensor,
        wvs: &'a Tensor,
        s2v: f32,
        g: usize,
        s: usize,
        k: usize,
        mod_stride: usize,
        eps: f32,
    }

    impl CustomOp2 for AdalnNvfp4QkvPackedOp<'_> {
        fn name(&self) -> &'static str {
            "anima_adaln_nvfp4_qkv_packed_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_adaln_nvfp4_qkv_packed_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_m: &CudaStorage,
            l_m: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let m = self.g * self.s;
            let (wq_s, wq_l) = self.wq.storage_and_layout();
            let (wqs_s, wqs_l) = self.wqs.storage_and_layout();
            let (wk_s, wk_l) = self.wk.storage_and_layout();
            let (wks_s, wks_l) = self.wks.storage_and_layout();
            let (wv_s, wv_l) = self.wv.storage_and_layout();
            let (wvs_s, wvs_l) = self.wvs.storage_and_layout();
            let (
                Storage::Cuda(wqc),
                Storage::Cuda(wqsc),
                Storage::Cuda(wkc),
                Storage::Cuda(wksc),
                Storage::Cuda(wvc),
                Storage::Cuda(wvsc),
            ) = (&*wq_s, &*wqs_s, &*wk_s, &*wks_s, &*wv_s, &*wvs_s)
            else {
                bail!("adaln_nvfp4_qkv_packed requires CUDA weights");
            };
            let n = wq_l.dims()[0];
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(3 * m * n) }?;

            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (mp, _gm) = bf16_ptr(s_m, l_m, &stream)?;
            let (wqp, _gwq) = u8_ptr(wqc, wq_l, &stream)?;
            let (wqsp, _gwqs) = u8_ptr(wqsc, wqs_l, &stream)?;
            let (wkp, _gwk) = u8_ptr(wkc, wk_l, &stream)?;
            let (wksp, _gwks) = u8_ptr(wksc, wks_l, &stream)?;
            let (wvp, _gwv) = u8_ptr(wvc, wv_l, &stream)?;
            let (wvsp, _gwvs) = u8_ptr(wvsc, wvs_l, &stream)?;

            let rc = {
                let (op_base, _go) = out_slice.device_ptr(&stream);
                let plane_bytes = (m * n * 2) as u64;
                unsafe {
                    anima_adaln_nvfp4_qkv_packed_bf16(
                        xp as *const c_void,
                        mp as *const c_void,
                        wqp as *const c_void,
                        wqsp as *const c_void,
                        self.s2q,
                        wkp as *const c_void,
                        wksp as *const c_void,
                        self.s2k,
                        wvp as *const c_void,
                        wvsp as *const c_void,
                        self.s2v,
                        op_base as *mut c_void,
                        (op_base + plane_bytes) as *mut c_void,
                        (op_base + 2 * plane_bytes) as *mut c_void,
                        self.g as i32,
                        self.s as i32,
                        n as i32,
                        self.k as i32,
                        self.mod_stride as i32,
                        self.eps,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_adaln_nvfp4_qkv_packed_bf16 failed with error code {rc}");
            }

            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[3, m, n])))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn adaln_nvfp4_qkv_packed(
        x: &Tensor,
        mod_sum: &Tensor,
        wq: &Tensor,
        wqs: &Tensor,
        s2q: f32,
        wk: &Tensor,
        wks: &Tensor,
        s2k: f32,
        wv: &Tensor,
        wvs: &Tensor,
        s2v: f32,
        eps: f32,
        b: usize,
        sq: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let x_dims = x.dims();
        let k = x_dims[x_dims.len() - 1];
        let (g, mod_stride) = mod_sum.dims2()?;
        if g == 0 || k == 0 || mod_stride < 2 * k {
            bail!(
                "adaln_nvfp4_qkv_packed shape mismatch: x={:?}, mod_sum={:?}",
                x.shape(),
                mod_sum.shape()
            );
        }
        let s = x.elem_count() / (g * k);
        let x = x.contiguous()?;
        let mod_sum = mod_sum.contiguous()?;
        let packed = x.apply_op2_no_bwd(
            &mod_sum,
            &AdalnNvfp4QkvPackedOp {
                wq,
                wqs,
                s2q,
                wk,
                wks,
                s2k,
                wv,
                wvs,
                s2v,
                g,
                s,
                k,
                mod_stride,
                eps,
            },
        )?;
        let n = packed.dims()[2];
        let q = packed.narrow(0, 0, 1)?.reshape((b, sq, n))?;
        let k_t = packed.narrow(0, 1, 1)?.reshape((b, sq, n))?;
        let v = packed.narrow(0, 2, 1)?.reshape((b, sq, n))?;
        Ok((q, k_t, v))
    }

    struct Sage2ppBshdAttnOp {
        v_row_stride: usize,
        v_col_offset: usize,
        scale: f32,
        is_causal: bool,
    }

    impl CustomOp3 for Sage2ppBshdAttnOp {
        fn name(&self) -> &'static str {
            "anima_sage2pp_bshd_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_sage2pp_bshd_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_q: &CudaStorage,
            l_q: &Layout,
            s_k: &CudaStorage,
            l_k: &Layout,
            s_v: &CudaStorage,
            l_v: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (b, sq, h, d) = l_q.shape().dims4()?;
            let (bk, sk, h_k, dk) = l_k.shape().dims4()?;
            if bk != b || dk != d || h_k == 0 || h % h_k != 0 || (d != 64 && d != 128) {
                bail!(
                    "anima_sage2pp_bshd_bf16 invalid shapes: q={:?}, k={:?}, v={:?}",
                    l_q.shape(),
                    l_k.shape(),
                    l_v.shape()
                );
            }
            let dev = s_q.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(b * sq * h * d) }?;
            let (qp, _gq) = bf16_ptr(s_q, l_q, &stream)?;
            let (kp, _gk) = bf16_ptr(s_k, l_k, &stream)?;
            let (vp, _gv) = bf16_ptr(s_v, l_v, &stream)?;
            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_sage2pp_bshd_bf16(
                        qp as *const c_void,
                        kp as *const c_void,
                        vp as *const c_void,
                        op as *mut c_void,
                        b as i32,
                        sq as i32,
                        sk as i32,
                        h as i32,
                        h_k as i32,
                        d as i32,
                        self.v_row_stride as i32,
                        self.v_col_offset as i32,
                        self.scale,
                        i32::from(self.is_causal),
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_sage2pp_bshd_bf16 failed with error code {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[b, sq, h, d])))
        }
    }

    pub fn sage2pp_bshd_bf16(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
        is_causal: bool,
    ) -> Result<Tensor> {
        let (_b, _sk, h_k, d) = k.dims4()?;
        let q = q.contiguous()?;
        let k = k.contiguous()?;
        let v = v.contiguous()?;
        q.apply_op3_no_bwd(
            &k,
            &v,
            &Sage2ppBshdAttnOp {
                v_row_stride: h_k * d,
                v_col_offset: 0,
                scale,
                is_causal,
            },
        )
    }

    struct FusedChannelRmsNormOp {
        b: usize,
        c: usize,
        hw: usize,
        apply_silu: bool,
    }

    impl CustomOp2 for FusedChannelRmsNormOp {
        fn name(&self) -> &'static str {
            "anima_fused_channel_rmsnorm_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_fused_channel_rmsnorm_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_g: &CudaStorage,
            l_g: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(self.b * self.c * self.hw) }?;
            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (gp, _gg) = bf16_ptr(s_g, l_g, &stream)?;
            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_fused_channel_rmsnorm_bf16(
                        xp as *const c_void,
                        gp as *const c_void,
                        op as *mut c_void,
                        self.b as i32,
                        self.c as i32,
                        self.hw as i32,
                        i32::from(self.apply_silu),
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_fused_channel_rmsnorm_bf16 failed with error code {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, l_x.shape().clone()))
        }
    }

    pub fn fused_channel_rmsnorm_bf16(
        x: &Tensor,
        gamma: &Tensor,
        apply_silu: bool,
    ) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let hw = h * w;
        if gamma.elem_count() != c {
            bail!(
                "fused_channel_rmsnorm_bf16 gamma mismatch: x={:?}, gamma={:?}",
                x.shape(),
                gamma.shape()
            );
        }
        let x = x.contiguous()?;
        let g = gamma.reshape((c,))?.contiguous()?;
        x.apply_op2_no_bwd(&g, &FusedChannelRmsNormOp { b, c, hw, apply_silu })
    }

    struct ResidualGateAdalnPackedOp<'a> {
        mod_next: &'a Tensor,
        g: usize,
        s: usize,
        d: usize,
        mod_prev_stride: usize,
        mod_next_stride: usize,
        eps: f32,
    }

    impl CustomOp3 for ResidualGateAdalnPackedOp<'_> {
        fn name(&self) -> &'static str {
            "anima_residual_gate_adaln_layernorm_packed_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_residual_gate_adaln_layernorm_packed_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_y: &CudaStorage,
            l_y: &Layout,
            s_mp: &CudaStorage,
            l_mp: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let m = self.g * self.s;
            let (mn_s, mn_l) = self.mod_next.storage_and_layout();
            let Storage::Cuda(mnc) = &*mn_s else {
                bail!("residual_gate_adaln_layernorm_packed requires CUDA mod_next");
            };
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(2 * m * self.d) }?;
            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (yp, _gy) = bf16_ptr(s_y, l_y, &stream)?;
            let (mpp, _gmp) = bf16_ptr(s_mp, l_mp, &stream)?;
            let (mnp, _gmn) = bf16_ptr(mnc, mn_l, &stream)?;
            let rc = {
                let (op_base, _go) = out_slice.device_ptr(&stream);
                let plane_bytes = (m * self.d * 2) as u64;
                unsafe {
                    anima_residual_gate_adaln_layernorm_packed_bf16(
                        xp as *const c_void,
                        yp as *const c_void,
                        mpp as *const c_void,
                        mnp as *const c_void,
                        op_base as *mut c_void,
                        (op_base + plane_bytes) as *mut c_void,
                        self.g as i32,
                        self.s as i32,
                        self.d as i32,
                        self.mod_prev_stride as i32,
                        self.mod_next_stride as i32,
                        self.eps,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_residual_gate_adaln_layernorm_packed_bf16 failed with error code {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[2, m, self.d])))
        }
    }

    pub fn residual_gate_adaln_layernorm_packed_bf16(
        x: &Tensor,
        y: &Tensor,
        mod_prev: &Tensor,
        mod_next: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor)> {
        let orig_shape = x.shape().clone();
        let x_dims = x.dims();
        let d = x_dims[x_dims.len() - 1];
        let (g, mod_prev_stride) = mod_prev.dims2()?;
        let (g2, mod_next_stride) = mod_next.dims2()?;
        let total = x.elem_count();
        if g == 0
            || g != g2
            || d == 0
            || mod_prev_stride < 3 * d
            || mod_next_stride < 2 * d
            || total % (g * d) != 0
            || y.shape() != x.shape()
        {
            bail!(
                "residual_gate_adaln_layernorm_packed_bf16 shape mismatch: x={:?}, y={:?}, mp={:?}, mn={:?}",
                x.shape(),
                y.shape(),
                mod_prev.shape(),
                mod_next.shape()
            );
        }
        let s = total / (g * d);
        let x = x.contiguous()?;
        let y = y.contiguous()?;
        let mod_prev = mod_prev.contiguous()?;
        let mod_next = mod_next.contiguous()?;
        let packed = x.apply_op3_no_bwd(
            &y,
            &mod_prev,
            &ResidualGateAdalnPackedOp {
                mod_next: &mod_next,
                g,
                s,
                d,
                mod_prev_stride,
                mod_next_stride,
                eps,
            },
        )?;
        let out_x = packed.narrow(0, 0, 1)?.reshape(orig_shape.clone())?;
        let out_norm = packed.narrow(0, 1, 1)?.reshape(orig_shape)?;
        Ok((out_x, out_norm))
    }

    struct ResidualGateAdalnNvfp4LinearPackedOp<'a> {
        mod_next: &'a Tensor,
        w_fp4: &'a Tensor,
        w_scale: &'a Tensor,
        scale_2: f32,
        g: usize,
        s: usize,
        k: usize,
        mod_prev_stride: usize,
        mod_next_stride: usize,
        eps: f32,
    }

    impl CustomOp3 for ResidualGateAdalnNvfp4LinearPackedOp<'_> {
        fn name(&self) -> &'static str {
            "anima_residual_gate_adaln_nvfp4_linear_packed_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_residual_gate_adaln_nvfp4_linear_packed_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_y: &CudaStorage,
            l_y: &Layout,
            s_mp: &CudaStorage,
            l_mp: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let m = self.g * self.s;
            let (mn_s, mn_l) = self.mod_next.storage_and_layout();
            let (ws_s, ws_l) = self.w_fp4.storage_and_layout();
            let (wss_s, wss_l) = self.w_scale.storage_and_layout();
            let (Storage::Cuda(mnc), Storage::Cuda(wc), Storage::Cuda(wsc)) =
                (&*mn_s, &*ws_s, &*wss_s)
            else {
                bail!("residual_gate_adaln_nvfp4_linear_packed requires CUDA tensors");
            };
            let n = ws_l.dims()[0];
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(m * (self.k + n)) }?;
            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (yp, _gy) = bf16_ptr(s_y, l_y, &stream)?;
            let (mpp, _gmp) = bf16_ptr(s_mp, l_mp, &stream)?;
            let (mnp, _gmn) = bf16_ptr(mnc, mn_l, &stream)?;
            let (wp, _gw) = u8_ptr(wc, ws_l, &stream)?;
            let (wsp, _gws) = u8_ptr(wsc, wss_l, &stream)?;

            let rc = {
                let (op_base, _go) = out_slice.device_ptr(&stream);
                let x_bytes = (m * self.k * 2) as u64;
                unsafe {
                    anima_residual_gate_adaln_nvfp4_linear_packed_bf16(
                        xp as *const c_void,
                        yp as *const c_void,
                        mpp as *const c_void,
                        mnp as *const c_void,
                        wp as *const c_void,
                        wsp as *const c_void,
                        self.scale_2,
                        op_base as *mut c_void,
                        (op_base + x_bytes) as *mut c_void,
                        self.g as i32,
                        self.s as i32,
                        n as i32,
                        self.k as i32,
                        self.mod_prev_stride as i32,
                        self.mod_next_stride as i32,
                        self.eps,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!(
                    "anima_residual_gate_adaln_nvfp4_linear_packed_bf16 failed with error code {rc}"
                );
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[m * (self.k + n)])))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn residual_gate_adaln_nvfp4_linear_packed(
        x: &Tensor,
        y: &Tensor,
        mod_prev: &Tensor,
        mod_next: &Tensor,
        w_fp4: &Tensor,
        w_scale_blocked: &Tensor,
        w_scale_2: f32,
        eps: f32,
        leading_dims: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        let orig_shape = x.shape().clone();
        let x_dims = x.dims();
        let k = x_dims[x_dims.len() - 1];
        let (g, mod_prev_stride) = mod_prev.dims2()?;
        let (g2, mod_next_stride) = mod_next.dims2()?;
        let total = x.elem_count();
        if g == 0
            || g != g2
            || k == 0
            || mod_prev_stride < 3 * k
            || mod_next_stride < 2 * k
            || total % (g * k) != 0
            || y.shape() != x.shape()
        {
            bail!(
                "residual_gate_adaln_nvfp4_linear_packed shape mismatch: x={:?}, y={:?}, mp={:?}, mn={:?}",
                x.shape(),
                y.shape(),
                mod_prev.shape(),
                mod_next.shape()
            );
        }
        let s = total / (g * k);
        let m = g * s;
        let n = w_fp4.dims()[0];
        let x = x.contiguous()?;
        let y = y.contiguous()?;
        let mod_prev = mod_prev.contiguous()?;
        let mod_next = mod_next.contiguous()?;
        let packed = x.apply_op3_no_bwd(
            &y,
            &mod_prev,
            &ResidualGateAdalnNvfp4LinearPackedOp {
                mod_next: &mod_next,
                w_fp4,
                w_scale: w_scale_blocked,
                scale_2: w_scale_2,
                g,
                s,
                k,
                mod_prev_stride,
                mod_next_stride,
                eps,
            },
        )?;
        let out_x = packed.narrow(0, 0, m * k)?.reshape(orig_shape)?;
        let mut out_dims = leading_dims.to_vec();
        out_dims.push(n);
        let out_lin = packed.narrow(0, m * k, m * n)?.reshape(out_dims)?;
        Ok((out_x, out_lin))
    }

    pub fn vae_nchw_to_rgb_u8(x_nchw_bf16: &Tensor) -> Result<(usize, usize, Vec<u8>)> {
        let (b, c, h, w) = x_nchw_bf16.dims4()?;
        if c != 3 {
            bail!("vae_nchw_to_rgb_u8 expected 3 channels, got {c}");
        }
        let x = x_nchw_bf16.to_dtype(DType::BF16)?.contiguous()?;
        let (xs, xl) = x.storage_and_layout();
        let Storage::Cuda(xc) = &*xs else {
            bail!("vae_nchw_to_rgb_u8 requires CUDA tensor");
        };
        let dev = xc.device.clone();
        let stream = dev.cuda_stream();
        let out_len = b * h * w * 3;
        let out_slice = unsafe { dev.alloc::<u8>(out_len) }?;
        let (xp, _gx) = bf16_ptr(xc, xl, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            unsafe {
                anima_vae_nchw_to_rgb_u8(
                    xp as *const c_void,
                    op as *mut c_void,
                    b as i32,
                    h as i32,
                    w as i32,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_vae_nchw_to_rgb_u8 failed with error code {rc}");
        }
        let bytes = stream
            .clone_dtoh(&out_slice)
            .map_err(|e| candle_core::Error::Msg(format!("clone_dtoh failed: {e}")))?;
        Ok((w, h, bytes))
    }

    struct RescaleFp8E4m3Op {
        ratio: f32,
    }

    impl CustomOp1 for RescaleFp8E4m3Op {
        fn name(&self) -> &'static str {
            "anima_rescale_fp8_e4m3_u8"
        }

        fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
            bail!("anima_rescale_fp8_e4m3_u8 is CUDA-only")
        }

        fn cuda_fwd(&self, s_in: &CudaStorage, l_in: &Layout) -> Result<(CudaStorage, Shape)> {
            let n = l_in.shape().elem_count();
            let dev = s_in.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<u8>(n) }?;
            let (ip, _gi) = u8_ptr(s_in, l_in, &stream)?;
            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_rescale_fp8_e4m3_u8(
                        ip as *const c_void,
                        op as *mut c_void,
                        self.ratio,
                        n,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_rescale_fp8_e4m3_u8 failed with error code {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::U8(out_slice),
                device: dev,
            };
            Ok((out_storage, l_in.shape().clone()))
        }
    }

    pub fn rescale_fp8_e4m3_u8(x: &Tensor, ratio: f32) -> Result<Tensor> {
        if x.dtype() != DType::U8 {
            bail!("rescale_fp8_e4m3_u8 expected U8 tensor, got {:?}", x.dtype());
        }
        let x = x.contiguous()?;
        x.apply_op1_no_bwd(&RescaleFp8E4m3Op { ratio })
    }

    pub fn rel_l1_diff_bf16(a: &Tensor, b: &Tensor) -> Result<f32> {
        if a.shape() != b.shape() || a.dtype() != DType::BF16 || b.dtype() != DType::BF16 {
            bail!(
                "rel_l1_diff_bf16 requires matching BF16 shapes, got {:?}/{:?} vs {:?}/{:?}",
                a.shape(),
                a.dtype(),
                b.shape(),
                b.dtype()
            );
        }
        let n = a.elem_count();
        let (a_s, a_l) = a.storage_and_layout();
        let (b_s, b_l) = b.storage_and_layout();
        if !a_l.is_contiguous() || !b_l.is_contiguous() {
            bail!("rel_l1_diff_bf16 requires contiguous tensors");
        }
        let (Storage::Cuda(a_cs), Storage::Cuda(b_cs)) = (&*a_s, &*b_s) else {
            bail!("rel_l1_diff_bf16 CUDA path requires CUDA tensors");
        };
        let stream = a_cs.device.cuda_stream();
        let (ap, _ga) = bf16_ptr(a_cs, a_l, &stream)?;
        let (bp, _gb) = bf16_ptr(b_cs, b_l, &stream)?;
        let mut pair = [0.0f32; 2];
        let rc = unsafe {
            anima_rel_l1_diff_bf16(
                ap as *const c_void,
                bp as *const c_void,
                pair.as_mut_ptr(),
                n,
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_rel_l1_diff_bf16 failed with error code {rc}");
        }
        Ok(pair[0] / pair[1].max(1e-6))
    }

    fn elemwise_into_bf16(a: &Tensor, b: &Tensor, out: &Tensor, is_add: bool) -> Result<()> {
        if a.shape() != b.shape()
            || a.shape() != out.shape()
            || a.dtype() != DType::BF16
            || b.dtype() != DType::BF16
            || out.dtype() != DType::BF16
        {
            bail!(
                "elemwise_into_bf16 shape/dtype mismatch: a={:?}/{:?} b={:?}/{:?} out={:?}/{:?}",
                a.shape(),
                a.dtype(),
                b.shape(),
                b.dtype(),
                out.shape(),
                out.dtype()
            );
        }
        let n = a.elem_count();
        let (a_s, a_l) = a.storage_and_layout();
        let (b_s, b_l) = b.storage_and_layout();
        let (o_s, o_l) = out.storage_and_layout();
        if !a_l.is_contiguous() || !b_l.is_contiguous() || !o_l.is_contiguous() {
            bail!("elemwise_into_bf16 requires contiguous tensors");
        }
        let (Storage::Cuda(a_cs), Storage::Cuda(b_cs), Storage::Cuda(o_cs)) =
            (&*a_s, &*b_s, &*o_s)
        else {
            bail!("elemwise_into_bf16 CUDA path requires CUDA tensors");
        };
        let stream = a_cs.device.cuda_stream();
        let (ap, _ga) = bf16_ptr(a_cs, a_l, &stream)?;
        let (bp, _gb) = bf16_ptr(b_cs, b_l, &stream)?;
        let (op, _go) = bf16_ptr(o_cs, o_l, &stream)?;
        let rc = unsafe {
            if is_add {
                anima_add_into_bf16(
                    ap as *const c_void,
                    bp as *const c_void,
                    op as *mut c_void,
                    n,
                    stream.cu_stream() as *mut c_void,
                )
            } else {
                anima_sub_into_bf16(
                    ap as *const c_void,
                    bp as *const c_void,
                    op as *mut c_void,
                    n,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_{}_into_bf16 failed with error code {rc}", if is_add { "add" } else { "sub" });
        }
        Ok(())
    }

    pub fn sub_into_bf16(a: &Tensor, b: &Tensor, out: &Tensor) -> Result<()> {
        elemwise_into_bf16(a, b, out, false)
    }

    pub fn add_into_bf16(a: &Tensor, b: &Tensor, out: &Tensor) -> Result<()> {
        elemwise_into_bf16(a, b, out, true)
    }

    pub fn cudnn_available() -> bool {
        unsafe { anima_cudnn_available() != 0 }
    }

    struct CudnnConv2dNhwcOp {
        pad: usize,
    }

    impl CustomOp3 for CudnnConv2dNhwcOp {
        fn name(&self) -> &'static str {
            "anima_cudnn_conv2d_nhwc_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_cudnn_conv2d_nhwc_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_w: &CudaStorage,
            l_w: &Layout,
            s_b: &CudaStorage,
            l_b: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (b, h, w, c_in) = l_x.shape().dims4()?;
            let (c_out, kh, kw, w_cin) = l_w.shape().dims4()?;
            if kh != kw || w_cin != c_in || l_b.shape().dims1()? != c_out {
                bail!(
                    "cudnn_conv2d_nhwc_bf16 shape mismatch: x={:?} w={:?} bias={:?}",
                    l_x.shape(),
                    l_w.shape(),
                    l_b.shape()
                );
            }
            let h_out = h + 2 * self.pad - kh + 1;
            let w_out = w + 2 * self.pad - kh + 1;
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(b * h_out * w_out * c_out) }?;
            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (wp, _gw) = bf16_ptr(s_w, l_w, &stream)?;
            let (bp, _gb) = bf16_ptr(s_b, l_b, &stream)?;
            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_cudnn_conv2d_nhwc_bf16(
                        xp as *const c_void,
                        wp as *const c_void,
                        bp as *const c_void,
                        std::ptr::null(),
                        op as *mut c_void,
                        b as i32,
                        h as i32,
                        w as i32,
                        c_in as i32,
                        c_out as i32,
                        kh as i32,
                        self.pad as i32,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_cudnn_conv2d_nhwc_bf16 failed with status {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[b, h_out, w_out, c_out])))
        }
    }

    pub fn cudnn_conv2d_nhwc_bf16(
        x: &Tensor,
        w_nhwc: &Tensor,
        bias: &Tensor,
        skip: Option<&Tensor>,
        pad: usize,
    ) -> Result<Tensor> {
        let x = x.contiguous()?;
        let w_nhwc = w_nhwc.contiguous()?;
        let bias = bias.contiguous()?;
        let Some(skip_t) = skip else {
            return x.apply_op3_no_bwd(&w_nhwc, &bias, &CudnnConv2dNhwcOp { pad });
        };
        let skip_t = skip_t.contiguous()?;
        let (b, h, w, c_in) = x.dims4()?;
        let (c_out, kh, kw, w_cin) = w_nhwc.dims4()?;
        if kh != kw || w_cin != c_in || bias.dims1()? != c_out {
            bail!(
                "cudnn_conv2d_nhwc_bf16 shape mismatch: x={:?} w={:?} bias={:?}",
                x.shape(),
                w_nhwc.shape(),
                bias.shape()
            );
        }
        let h_out = h + 2 * pad - kh + 1;
        let w_out = w + 2 * pad - kh + 1;
        if skip_t.dims4()? != (b, h_out, w_out, c_out) {
            bail!(
                "cudnn_conv2d_nhwc_bf16 skip mismatch: expected ({b},{h_out},{w_out},{c_out}), got {:?}",
                skip_t.shape()
            );
        }
        let (xs, xl) = x.storage_and_layout();
        let (ws, wl) = w_nhwc.storage_and_layout();
        let (bs, bl) = bias.storage_and_layout();
        let (ss, sl) = skip_t.storage_and_layout();
        let (Storage::Cuda(xc), Storage::Cuda(wc), Storage::Cuda(bc), Storage::Cuda(sc)) =
            (&*xs, &*ws, &*bs, &*ss)
        else {
            bail!("cudnn_conv2d_nhwc_bf16 requires CUDA tensors");
        };
        let dev = xc.device.clone();
        let stream = dev.cuda_stream();
        let out_slice = unsafe { dev.alloc::<bf16>(b * h_out * w_out * c_out) }?;
        let (xp, _gx) = bf16_ptr(xc, xl, &stream)?;
        let (wp, _gw) = bf16_ptr(wc, wl, &stream)?;
        let (bp, _gb) = bf16_ptr(bc, bl, &stream)?;
        let (sp, _gs) = bf16_ptr(sc, sl, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            unsafe {
                anima_cudnn_conv2d_nhwc_bf16(
                    xp as *const c_void,
                    wp as *const c_void,
                    bp as *const c_void,
                    sp as *const c_void,
                    op as *mut c_void,
                    b as i32,
                    h as i32,
                    w as i32,
                    c_in as i32,
                    c_out as i32,
                    kh as i32,
                    pad as i32,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_cudnn_conv2d_nhwc_bf16 (with skip) failed with status {rc}");
        }
        let out_storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: dev,
        };
        Ok(Tensor::from_storage(
            Storage::Cuda(out_storage),
            Shape::from_dims(&[b, h_out, w_out, c_out]),
            candle_core::op::BackpropOp::none(),
            false,
        ))
    }

    struct FusedNhwcRmsNormOp {
        apply_silu: bool,
    }

    impl CustomOp2 for FusedNhwcRmsNormOp {
        fn name(&self) -> &'static str {
            "anima_fused_nhwc_rmsnorm_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_fused_nhwc_rmsnorm_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_g: &CudaStorage,
            l_g: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (b, h, w, c) = l_x.shape().dims4()?;
            if l_g.shape().elem_count() != c {
                bail!("fused_nhwc_rmsnorm_bf16 gamma size mismatch: expected {c}, got {:?}", l_g.shape());
            }
            let b_hw = b * h * w;
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(b_hw * c) }?;
            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (gp, _gg) = bf16_ptr(s_g, l_g, &stream)?;
            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_fused_nhwc_rmsnorm_bf16(
                        xp as *const c_void,
                        gp as *const c_void,
                        op as *mut c_void,
                        b_hw as i32,
                        c as i32,
                        i32::from(self.apply_silu),
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_fused_nhwc_rmsnorm_bf16 failed with error code {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, l_x.shape().clone()))
        }
    }

    pub fn fused_nhwc_rmsnorm_bf16(x: &Tensor, gamma: &Tensor, apply_silu: bool) -> Result<Tensor> {
        let x = x.contiguous()?;
        let gamma = gamma.contiguous()?;
        x.apply_op2_no_bwd(&gamma, &FusedNhwcRmsNormOp { apply_silu })
    }

    struct UpsampleNearest2dNhwcOp;

    impl CustomOp1 for UpsampleNearest2dNhwcOp {
        fn name(&self) -> &'static str {
            "anima_upsample_nearest2d_nhwc_bf16"
        }

        fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
            bail!("anima_upsample_nearest2d_nhwc_bf16 is CUDA-only")
        }

        fn cuda_fwd(&self, s_x: &CudaStorage, l_x: &Layout) -> Result<(CudaStorage, Shape)> {
            let (b, h, w, c) = l_x.shape().dims4()?;
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(b * h * 2 * w * 2 * c) }?;
            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_upsample_nearest2d_nhwc_bf16(
                        xp as *const c_void,
                        op as *mut c_void,
                        b as i32,
                        h as i32,
                        w as i32,
                        c as i32,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_upsample_nearest2d_nhwc_bf16 failed with error code {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[b, h * 2, w * 2, c])))
        }
    }

    pub fn upsample_nearest2d_nhwc_bf16(x: &Tensor) -> Result<Tensor> {
        let x = x.contiguous()?;
        x.apply_op1_no_bwd(&UpsampleNearest2dNhwcOp)
    }

    pub fn vae_nhwc_to_rgb_u8(x_nhwc_bf16: &Tensor) -> Result<(usize, usize, Vec<u8>)> {
        let (b, h, w, c) = x_nhwc_bf16.dims4()?;
        if c != 3 {
            bail!("vae_nhwc_to_rgb_u8 expected 3 channels, got {c}");
        }
        let x = x_nhwc_bf16.to_dtype(DType::BF16)?.contiguous()?;
        let (xs, xl) = x.storage_and_layout();
        let Storage::Cuda(xc) = &*xs else {
            bail!("vae_nhwc_to_rgb_u8 requires CUDA tensor");
        };
        let dev = xc.device.clone();
        let stream = dev.cuda_stream();
        let out_len = b * h * w * 3;
        let out_slice = unsafe { dev.alloc::<u8>(out_len) }?;
        let (xp, _gx) = bf16_ptr(xc, xl, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            unsafe {
                anima_vae_nhwc_to_rgb_u8(
                    xp as *const c_void,
                    op as *mut c_void,
                    b as i32,
                    h as i32,
                    w as i32,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_vae_nhwc_to_rgb_u8 failed with error code {rc}");
        }
        let bytes = stream
            .clone_dtoh(&out_slice)
            .map_err(|e| candle_core::Error::Msg(format!("clone_dtoh failed: {e}")))?;
        Ok((w, h, bytes))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vae_tile_scatter_add_nhwc_bf16(
        tile_nhwc: &Tensor,
        accum_nhwc: &Tensor,
        weight_sum: &Tensor,
        gy: usize,
        gx: usize,
        feather: usize,
        has_top: bool,
        has_bottom: bool,
        has_left: bool,
        has_right: bool,
    ) -> Result<()> {
        let (b, oh, ow, c) = tile_nhwc.dims4()?;
        let (ab, out_h, out_w, ac) = accum_nhwc.dims4()?;
        if c != 3 || ac != 3 || ab != b {
            bail!("vae_tile_scatter_add_nhwc_bf16 shape mismatch");
        }
        let tile = tile_nhwc.to_dtype(DType::BF16)?.contiguous()?;
        let (ts, tl) = tile.storage_and_layout();
        let (acs, acl) = accum_nhwc.storage_and_layout();
        let (ws, wl) = weight_sum.storage_and_layout();
        let (Storage::Cuda(tc), Storage::Cuda(acc), Storage::Cuda(wc)) = (&*ts, &*acs, &*ws) else {
            bail!("vae_tile_scatter_add_nhwc_bf16 requires CUDA tensors");
        };
        let stream = tc.device.cuda_stream();
        let (tp, _gt) = bf16_ptr(tc, tl, &stream)?;
        let (ap, _ga) = f32_ptr(acc, acl, &stream)?;
        let (wp, _gw) = f32_ptr(wc, wl, &stream)?;
        let rc = unsafe {
            anima_vae_tile_scatter_add_nhwc_bf16(
                tp as *const c_void,
                ap as *mut c_void,
                wp as *mut c_void,
                b as i32,
                oh as i32,
                ow as i32,
                out_h as i32,
                out_w as i32,
                gy as i32,
                gx as i32,
                feather as i32,
                i32::from(has_top),
                i32::from(has_bottom),
                i32::from(has_left),
                i32::from(has_right),
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_vae_tile_scatter_add_nhwc_bf16 failed with error code {rc}");
        }
        Ok(())
    }

    pub fn vae_accum_nhwc_f32_to_rgb_u8(
        accum_nhwc: &Tensor,
        weight_sum: &Tensor,
    ) -> Result<(usize, usize, Vec<u8>)> {
        let (b, h, w, c) = accum_nhwc.dims4()?;
        if b != 1 || c != 3 {
            bail!("vae_accum_nhwc_f32_to_rgb_u8 expected [1, H, W, 3], got {:?}", accum_nhwc.shape());
        }
        let (acs, acl) = accum_nhwc.storage_and_layout();
        let (ws, wl) = weight_sum.storage_and_layout();
        let (Storage::Cuda(acc), Storage::Cuda(wc)) = (&*acs, &*ws) else {
            bail!("vae_accum_nhwc_f32_to_rgb_u8 requires CUDA tensors");
        };
        let dev = acc.device.clone();
        let stream = dev.cuda_stream();
        let out_slice = unsafe { dev.alloc::<u8>(h * w * 3) }?;
        let (ap, _ga) = f32_ptr(acc, acl, &stream)?;
        let (wp, _gw) = f32_ptr(wc, wl, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            unsafe {
                anima_vae_accum_nhwc_f32_to_rgb_u8(
                    ap as *const c_void,
                    wp as *const c_void,
                    op as *mut c_void,
                    h as i32,
                    w as i32,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_vae_accum_nhwc_f32_to_rgb_u8 failed with error code {rc}");
        }
        let bytes = stream
            .clone_dtoh(&out_slice)
            .map_err(|e| candle_core::Error::Msg(format!("clone_dtoh failed: {e}")))?;
        Ok((w, h, bytes))
    }

    pub fn vae_accum_nhwc_f32_to_image_f32_inplace(
        accum_nhwc: &Tensor,
        weight_sum: &Tensor,
    ) -> Result<()> {
        let (b, h, w, c) = accum_nhwc.dims4()?;
        if c != 3 {
            bail!("vae_accum_nhwc_f32_to_image_f32_inplace expected 3 channels, got {c}");
        }
        let (acs, acl) = accum_nhwc.storage_and_layout();
        let (ws, wl) = weight_sum.storage_and_layout();
        let (Storage::Cuda(acc), Storage::Cuda(wc)) = (&*acs, &*ws) else {
            bail!("vae_accum_nhwc_f32_to_image_f32_inplace requires CUDA tensors");
        };
        let stream = acc.device.cuda_stream();
        let (ap, _ga) = f32_ptr(acc, acl, &stream)?;
        let (wp, _gw) = f32_ptr(wc, wl, &stream)?;
        let rc = unsafe {
            anima_vae_accum_nhwc_f32_to_image_f32(
                ap as *mut c_void,
                wp as *const c_void,
                b as i32,
                h as i32,
                w as i32,
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_vae_accum_nhwc_f32_to_image_f32 failed with error code {rc}");
        }
        Ok(())
    }

    struct VaeAttnD384QkvOp {
        scale: f32,
    }

    impl CustomOp1 for VaeAttnD384QkvOp {
        fn name(&self) -> &'static str {
            "anima_vae_attn_d384_qkv_bf16"
        }

        fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
            bail!("anima_vae_attn_d384_qkv_bf16 is CUDA-only")
        }

        fn cuda_fwd(&self, s: &CudaStorage, l: &Layout) -> Result<(CudaStorage, Shape)> {
            let (b, hw, c3) = l.shape().dims3()?;
            if c3 != 3 * 384 {
                bail!("vae_attn_d384_qkv_bf16 expected last dim 1152, got {c3}");
            }
            let dev = s.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(b * hw * 384) }?;
            let (qp, _gq) = bf16_ptr(s, l, &stream)?;
            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_vae_attn_d384_qkv_bf16(
                        qp as *const c_void,
                        op as *mut c_void,
                        b as i32,
                        hw as i32,
                        self.scale,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_vae_attn_d384_qkv_bf16 failed with error code {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[b, hw, 384])))
        }
    }

    pub fn vae_attn_d384_qkv_bf16(qkv: &Tensor, scale: f32) -> Result<Tensor> {
        let qkv = qkv.contiguous()?;
        qkv.apply_op1_no_bwd(&VaeAttnD384QkvOp { scale })
    }

    struct GeluMxfp8LinearOp;

    impl CustomOp3 for GeluMxfp8LinearOp {
        fn name(&self) -> &'static str {
            "anima_gelu_mxfp8_linear_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_gelu_mxfp8_linear_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_w: &CudaStorage,
            l_w: &Layout,
            s_s: &CudaStorage,
            l_s: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (m, k) = l_x.shape().dims2()?;
            let (n, kw) = l_w.shape().dims2()?;
            if k != kw {
                bail!("gelu_mxfp8_linear shape mismatch: x has K={k}, w has K={kw}");
            }
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;
            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (wp, _gw) = u8_ptr(s_w, l_w, &stream)?;
            let (sp, _gs) = u8_ptr(s_s, l_s, &stream)?;
            let rc = {
                let (yp, _gy) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_gelu_mxfp8_linear_bf16(
                        xp as *const c_void,
                        wp as *const c_void,
                        sp as *const c_void,
                        yp as *mut c_void,
                        m as i32,
                        n as i32,
                        k as i32,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_gelu_mxfp8_linear_bf16 failed with error code {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[m, n])))
        }
    }

    pub fn gelu_mxfp8_linear(
        x: &Tensor,
        w_fp8: &Tensor,
        w_scale_blocked: &Tensor,
    ) -> Result<Tensor> {
        let orig_dims = x.dims();
        let k = orig_dims[orig_dims.len() - 1];
        let m: usize = orig_dims[..orig_dims.len() - 1].iter().product();
        let x2 = x.reshape((m, k))?.contiguous()?;
        let y2 = x2.apply_op3_no_bwd(w_fp8, w_scale_blocked, &GeluMxfp8LinearOp)?;
        let n = y2.dims()[1];
        let mut out_dims = orig_dims[..orig_dims.len() - 1].to_vec();
        out_dims.push(n);
        y2.reshape(out_dims)
    }

    struct AdalnMxfp8LinearPackedOp<'a> {
        w_fp8: &'a Tensor,
        w_scale: &'a Tensor,
        g: usize,
        s: usize,
        k: usize,
        mod_stride: usize,
        eps: f32,
    }

    impl CustomOp2 for AdalnMxfp8LinearPackedOp<'_> {
        fn name(&self) -> &'static str {
            "anima_adaln_mxfp8_linear_packed_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_adaln_mxfp8_linear_packed_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_m: &CudaStorage,
            l_m: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let m = self.g * self.s;
            let (ws_s, ws_l) = self.w_fp8.storage_and_layout();
            let (wss_s, wss_l) = self.w_scale.storage_and_layout();
            let (Storage::Cuda(wc), Storage::Cuda(wsc)) = (&*ws_s, &*wss_s) else {
                bail!("adaln_mxfp8_linear_packed requires CUDA weight tensors");
            };
            let n = ws_l.dims()[0];
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;
            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (mp, _gm) = bf16_ptr(s_m, l_m, &stream)?;
            let (wp, _gw) = u8_ptr(wc, ws_l, &stream)?;
            let (wsp, _gws) = u8_ptr(wsc, wss_l, &stream)?;
            let rc = {
                let (yp, _gy) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_adaln_mxfp8_linear_packed_bf16(
                        xp as *const c_void,
                        mp as *const c_void,
                        wp as *const c_void,
                        wsp as *const c_void,
                        yp as *mut c_void,
                        self.g as i32,
                        self.s as i32,
                        n as i32,
                        self.k as i32,
                        self.mod_stride as i32,
                        self.eps,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_adaln_mxfp8_linear_packed_bf16 failed with error code {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[m, n])))
        }
    }

    pub fn adaln_mxfp8_linear_packed(
        x: &Tensor,
        mod_sum: &Tensor,
        w_fp8: &Tensor,
        w_scale_blocked: &Tensor,
        eps: f32,
        leading_dims: &[usize],
    ) -> Result<Tensor> {
        let x_dims = x.dims();
        let k = x_dims[x_dims.len() - 1];
        let (g, mod_stride) = mod_sum.dims2()?;
        let total = x.elem_count();
        if g == 0 || k == 0 || mod_stride < 2 * k || total % (g * k) != 0 {
            bail!(
                "adaln_mxfp8_linear_packed shape mismatch: x={:?}, mod_sum={:?}",
                x.shape(),
                mod_sum.shape()
            );
        }
        let s = total / (g * k);
        let x = x.contiguous()?;
        let mod_sum = mod_sum.contiguous()?;
        let y2 = x.apply_op2_no_bwd(
            &mod_sum,
            &AdalnMxfp8LinearPackedOp {
                w_fp8,
                w_scale: w_scale_blocked,
                g,
                s,
                k,
                mod_stride,
                eps,
            },
        )?;
        let n = y2.dims()[1];
        let mut out_dims = leading_dims.to_vec();
        out_dims.push(n);
        y2.reshape(out_dims)
    }

    struct ResidualGateAdalnMxfp8LinearPackedOp<'a> {
        mod_next: &'a Tensor,
        w_fp8: &'a Tensor,
        w_scale: &'a Tensor,
        g: usize,
        s: usize,
        k: usize,
        mod_prev_stride: usize,
        mod_next_stride: usize,
        eps: f32,
    }

    impl CustomOp3 for ResidualGateAdalnMxfp8LinearPackedOp<'_> {
        fn name(&self) -> &'static str {
            "anima_residual_gate_adaln_mxfp8_linear_packed_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
            _s3: &CpuStorage,
            _l3: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_residual_gate_adaln_mxfp8_linear_packed_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_y: &CudaStorage,
            l_y: &Layout,
            s_mp: &CudaStorage,
            l_mp: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let m = self.g * self.s;
            let (mn_s, mn_l) = self.mod_next.storage_and_layout();
            let (ws_s, ws_l) = self.w_fp8.storage_and_layout();
            let (wss_s, wss_l) = self.w_scale.storage_and_layout();
            let (Storage::Cuda(mnc), Storage::Cuda(wc), Storage::Cuda(wsc)) =
                (&*mn_s, &*ws_s, &*wss_s)
            else {
                bail!("residual_gate_adaln_mxfp8_linear_packed requires CUDA tensors");
            };
            let n = ws_l.dims()[0];
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(m * (self.k + n)) }?;
            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (yp, _gy) = bf16_ptr(s_y, l_y, &stream)?;
            let (mpp, _gmp) = bf16_ptr(s_mp, l_mp, &stream)?;
            let (mnp, _gmn) = bf16_ptr(mnc, mn_l, &stream)?;
            let (wp, _gw) = u8_ptr(wc, ws_l, &stream)?;
            let (wsp, _gws) = u8_ptr(wsc, wss_l, &stream)?;

            let rc = {
                let (op_base, _go) = out_slice.device_ptr(&stream);
                let x_bytes = (m * self.k * 2) as u64;
                unsafe {
                    anima_residual_gate_adaln_mxfp8_linear_packed_bf16(
                        xp as *const c_void,
                        yp as *const c_void,
                        mpp as *const c_void,
                        mnp as *const c_void,
                        wp as *const c_void,
                        wsp as *const c_void,
                        op_base as *mut c_void,
                        (op_base + x_bytes) as *mut c_void,
                        self.g as i32,
                        self.s as i32,
                        n as i32,
                        self.k as i32,
                        self.mod_prev_stride as i32,
                        self.mod_next_stride as i32,
                        self.eps,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!(
                    "anima_residual_gate_adaln_mxfp8_linear_packed_bf16 failed with error code {rc}"
                );
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[m * (self.k + n)])))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn residual_gate_adaln_mxfp8_linear_packed(
        x: &Tensor,
        y: &Tensor,
        mod_prev: &Tensor,
        mod_next: &Tensor,
        w_fp8: &Tensor,
        w_scale_blocked: &Tensor,
        eps: f32,
        leading_dims: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        let orig_shape = x.shape().clone();
        let x_dims = x.dims();
        let k = x_dims[x_dims.len() - 1];
        let (g, mod_prev_stride) = mod_prev.dims2()?;
        let (g2, mod_next_stride) = mod_next.dims2()?;
        let total = x.elem_count();
        if g == 0
            || g != g2
            || k == 0
            || mod_prev_stride < 3 * k
            || mod_next_stride < 2 * k
            || total % (g * k) != 0
            || y.shape() != x.shape()
        {
            bail!(
                "residual_gate_adaln_mxfp8_linear_packed shape mismatch: x={:?}, y={:?}, mp={:?}, mn={:?}",
                x.shape(),
                y.shape(),
                mod_prev.shape(),
                mod_next.shape()
            );
        }
        let s = total / (g * k);
        let m = g * s;
        let n = w_fp8.dims()[0];
        let x = x.contiguous()?;
        let y = y.contiguous()?;
        let mod_prev = mod_prev.contiguous()?;
        let mod_next = mod_next.contiguous()?;
        let packed = x.apply_op3_no_bwd(
            &y,
            &mod_prev,
            &ResidualGateAdalnMxfp8LinearPackedOp {
                mod_next: &mod_next,
                w_fp8,
                w_scale: w_scale_blocked,
                g,
                s,
                k,
                mod_prev_stride,
                mod_next_stride,
                eps,
            },
        )?;
        let out_x = packed.narrow(0, 0, m * k)?.reshape(orig_shape)?;
        let mut out_dims = leading_dims.to_vec();
        out_dims.push(n);
        let out_lin = packed.narrow(0, m * k, m * n)?.reshape(out_dims)?;
        Ok((out_x, out_lin))
    }

    pub fn sage2pp_bshd_strided_v_bf16(
        q: &Tensor,
        k: &Tensor,
        v_packed: &Tensor,
        v_row_stride: usize,
        v_col_offset: usize,
        scale: f32,
        is_causal: bool,
    ) -> Result<Tensor> {
        let q = q.contiguous()?;
        let k = k.contiguous()?;
        let v_packed = v_packed.contiguous()?;
        q.apply_op3_no_bwd(
            &k,
            &v_packed,
            &Sage2ppBshdAttnOp {
                v_row_stride,
                v_col_offset,
                scale,
                is_causal,
            },
        )
    }
}

#[cfg(feature = "cuda")]
pub use cuda_impl::{
    CudaGraphExec, FbCacheCondGraph, ParallelUploadPool, PinnedHostGuard, capture_cuda_graph,
    copy_tensor_inplace, launch_cuda_graph,
};

pub fn cuda_mempool_set_threshold(threshold: u64) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::cuda_mempool_set_threshold(threshold);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = threshold;
        Ok(())
    }
}

pub fn cuda_mempool_trim(min_bytes_to_keep: usize) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::cuda_mempool_trim(min_bytes_to_keep);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = min_bytes_to_keep;
        Ok(())
    }
}

pub fn madvise_willneed(bytes: &[u8]) {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::madvise_willneed(bytes);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = bytes;
    }
}

#[cfg(not(feature = "cuda"))]
#[derive(Debug)]
pub struct PinnedHostGuard;

pub fn pin_cpu_tensor(t: &Tensor) -> Option<PinnedHostGuard> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::pin_cpu_tensor(t);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = t;
        None
    }
}

pub fn copy_h2d_async_tensor(t: &Tensor, gpu: &candle_core::Device) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::copy_h2d_async_tensor(t, gpu);
    }
    #[cfg(not(feature = "cuda"))]
    {
        t.to_device(gpu)
    }
}

pub fn copy_stream_commit() -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::copy_stream_commit();
    }
    #[cfg(not(feature = "cuda"))]
    {
        Ok(())
    }
}

pub fn copy_stream_wait(gpu: &candle_core::Device) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::copy_stream_wait(gpu);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = gpu;
        Ok(())
    }
}

pub fn slot_mark_done(slot: usize, gpu: &candle_core::Device) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::slot_mark_done(slot, gpu);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (slot, gpu);
        Ok(())
    }
}

pub fn copy_h2d_slot_async_into(
    slot: usize,
    wait_slot_event: bool,
    dst_gpu: &Tensor,
    src_cpu: &Tensor,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::copy_h2d_slot_async_into(slot, wait_slot_event, dst_gpu, src_cpu);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (slot, wait_slot_event, dst_gpu, src_cpu);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn copy_broadcast_b2_bf16(dst_b2: &Tensor, src_b1: &Tensor) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::copy_broadcast_b2_bf16(dst_b2, src_b1);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dst_b2, src_b1);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fill_scalar_bf16(dst: &Tensor, val: f32) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::fill_scalar_bf16(dst, val);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dst, val);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn cfg_euler_step_bf16(
    x_inout: &Tensor,
    v_b: &Tensor,
    batch: usize,
    cfg: f32,
    dt: f32,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::cfg_euler_step_bf16(x_inout, v_b, batch, cfg, dt);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x_inout, v_b, batch, cfg, dt);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cfg_dpmpp2m_step_bf16(
    x_inout: &Tensor,
    v_b: &Tensor,
    prev_x0_inout: &Tensor,
    has_prev: bool,
    batch: usize,
    cfg: f32,
    sigma: f32,
    ratio: f32,
    corr_coeff: f32,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::cfg_dpmpp2m_step_bf16(
            x_inout, v_b, prev_x0_inout, has_prev, batch, cfg, sigma, ratio, corr_coeff,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x_inout, v_b, prev_x0_inout, has_prev, batch, cfg, sigma, ratio, corr_coeff);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn sage2pp_qkv_rope_bshd_bf16(
    qkv: &Tensor,
    q_norm_w: &Tensor,
    k_norm_w: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    b: usize,
    s: usize,
    h: usize,
    d: usize,
    eps: f32,
    sm_scale: f32,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::sage2pp_qkv_rope_bshd_bf16(
            qkv, q_norm_w, k_norm_w, cos, sin, b, s, h, d, eps, sm_scale,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (qkv, q_norm_w, k_norm_w, cos, sin, b, s, h, d, eps, sm_scale);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn mxfp8_linear_add_inplace(
    x: &Tensor,
    w_fp8: &Tensor,
    w_scale_blocked: &Tensor,
    y_inout: &Tensor,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::mxfp8_linear_add_inplace(x, w_fp8, w_scale_blocked, y_inout);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, w_fp8, w_scale_blocked, y_inout);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn nvfp4_linear_add_inplace(
    x: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
    y_inout: &Tensor,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::nvfp4_linear_add_inplace(x, w_fp4, w_scale_blocked, w_scale_2, y_inout);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, w_fp4, w_scale_blocked, w_scale_2, y_inout);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn cuda_available() -> bool {
    cfg!(feature = "cuda")
}

pub fn cuda_mem_info() -> Result<(usize, usize)> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::cuda_mem_info();
    }
    #[cfg(not(feature = "cuda"))]
    {
        Ok((0, 0))
    }
}

pub fn mxfp8_linear(x: &Tensor, w_fp8: &Tensor, w_scale_blocked: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::mxfp8_linear(x, w_fp8, w_scale_blocked);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, w_fp8, w_scale_blocked);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn nvfp4_linear(
    x: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::nvfp4_linear(x, w_fp4, w_scale_blocked, w_scale_2);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, w_fp4, w_scale_blocked, w_scale_2);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

/// Selectable BF16 attention backend controlled via `ANIMA_ATTN=sage|fa2|wmma|sdpa`
/// (or legacy `ANIMA_DISABLE_FLASH_ATTN=1` -> `Sdpa`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnBackend {
    Sage,
    Fa2,
    Wmma,
    Sdpa,
}

pub fn selected_attn_backend() -> AttnBackend {
    if std::env::var_os("ANIMA_DISABLE_FLASH_ATTN").is_some() {
        return AttnBackend::Sdpa;
    }
    match std::env::var("ANIMA_ATTN")
        .unwrap_or_else(|_| "sage".to_string())
        .to_ascii_lowercase()
        .as_str()
    {
        "sage" | "sage2" | "sage2pp" | "sageattn" => AttnBackend::Sage,
        "fa2" | "flash" | "flash2" => AttnBackend::Fa2,
        "wmma" => AttnBackend::Wmma,
        "sdpa" | "cublas" | "off" => AttnBackend::Sdpa,
        _ => AttnBackend::Sage,
    }
}

pub fn flash_attn_wmma_bf16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::flash_attn_bf16(q, k, v, scale, is_causal);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, scale, is_causal);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

/// Official Dao-AILab FlashAttention-2 (4 vendored BF16 kernels: D=64/128, causal/non-causal)
/// accepting contiguous `[B, H, S, D]` tensors directly with zero transpose copies.
pub fn flash_attn_fa2(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::flash_attn_fa2_bf16(q, k, v, scale, is_causal);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, scale, is_causal);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn flash_attn_bf16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    match selected_attn_backend() {
        AttnBackend::Sage | AttnBackend::Fa2 => flash_attn_fa2(q, k, v, scale, is_causal),
        AttnBackend::Wmma => flash_attn_wmma_bf16(q, k, v, scale, is_causal),
        AttnBackend::Sdpa => {
            candle_core::bail!("flash_attn_bf16 called while ANIMA_ATTN=sdpa")
        }
    }
}

/// Returns true when a fused FlashAttention backend (`sage`, `fa2`, or `wmma`) should be dispatched.
pub fn supports_flash_attn(q: &Tensor) -> bool {
    cfg!(feature = "cuda")
        && selected_attn_backend() != AttnBackend::Sdpa
        && q.device().is_cuda()
        && q.dtype() == DType::BF16
        && q.rank() == 4
        && matches!(q.dims()[3], 64 | 128)
}

/// Returns true when a `[B, S, H, D]` tensor should dispatch to BSHD Sage2++ / FA2.
pub fn supports_flash_attn_bshd(q: &Tensor) -> bool {
    cfg!(feature = "cuda")
        && matches!(selected_attn_backend(), AttnBackend::Sage | AttnBackend::Fa2)
        && q.device().is_cuda()
        && q.dtype() == DType::BF16
        && q.rank() == 4
        && matches!(q.dims()[3], 64 | 128)
}

pub fn sage2pp_bshd_bf16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::sage2pp_bshd_bf16(q, k, v, scale, is_causal);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, scale, is_causal);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn sage2pp_bshd_strided_v_bf16(
    q: &Tensor,
    k: &Tensor,
    v_packed: &Tensor,
    v_row_stride: usize,
    v_col_offset: usize,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::sage2pp_bshd_strided_v_bf16(
            q,
            k,
            v_packed,
            v_row_stride,
            v_col_offset,
            scale,
            is_causal,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v_packed, v_row_stride, v_col_offset, scale, is_causal);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

/// Auto-routed `[B, S, H, D]` attention: uses SageAttention 2++ for long sequences
/// (`Sq >= 2048 && Sk >= 2048`) when `ANIMA_ATTN=sage`, otherwise lossless FA2.
pub fn attn_bshd_auto(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    let sq = q.dims()[1];
    let sk = k.dims()[1];
    if selected_attn_backend() == AttnBackend::Sage && sq >= 2048 && sk >= 2048 {
        sage2pp_bshd_bf16(q, k, v, scale, is_causal)
    } else {
        flash_attn_fa2_bshd(q, k, v, scale, is_causal)
    }
}

/// Auto-routed `[B, S, H, D]` attention with strided packed V (for fused QKV).
pub fn attn_bshd_strided_v_auto(
    q: &Tensor,
    k: &Tensor,
    v_packed: &Tensor,
    v_row_stride: usize,
    v_col_offset: usize,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    let sq = q.dims()[1];
    let sk = k.dims()[1];
    if selected_attn_backend() == AttnBackend::Sage && sq >= 2048 && sk >= 2048 {
        sage2pp_bshd_strided_v_bf16(q, k, v_packed, v_row_stride, v_col_offset, scale, is_causal)
    } else {
        flash_attn_fa2_bshd_strided_v(q, k, v_packed, v_row_stride, v_col_offset, scale, is_causal)
    }
}

/// Pre-quantized NVFP4 activation produced by `adaln_quantize_nvfp4_bf16`
/// and shared across Q/K/V (or fed directly into MLP layer1) without BF16 roundtrip.
#[derive(Debug, Clone)]
pub struct Nvfp4Quantized {
    pub q: Tensor,
    pub scale: Tensor,
    pub amax: Tensor,
    pub m: usize,
    pub k: usize,
}

/// Zero-transpose Official FlashAttention-2 operating directly on `[B, S, H, D]` BF16 tensors.
pub fn flash_attn_fa2_bshd(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::flash_attn_fa2_bshd(q, k, v, scale, is_causal);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, scale, is_causal);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fused_rmsnorm_bf16(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::fused_rmsnorm_bf16(x, weight, eps);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, weight, eps);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fused_channel_rmsnorm_bf16(
    x: &Tensor,
    gamma: &Tensor,
    apply_silu: bool,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::fused_channel_rmsnorm_bf16(x, gamma, apply_silu);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, gamma, apply_silu);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn residual_gate_adaln_layernorm_packed_bf16(
    x: &Tensor,
    y: &Tensor,
    mod_prev: &Tensor,
    mod_next: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::residual_gate_adaln_layernorm_packed_bf16(
            x, y, mod_prev, mod_next, eps,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, y, mod_prev, mod_next, eps);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn residual_gate_adaln_nvfp4_linear_packed(
    x: &Tensor,
    y: &Tensor,
    mod_prev: &Tensor,
    mod_next: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
    eps: f32,
    leading_dims: &[usize],
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::residual_gate_adaln_nvfp4_linear_packed(
            x,
            y,
            mod_prev,
            mod_next,
            w_fp4,
            w_scale_blocked,
            w_scale_2,
            eps,
            leading_dims,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x,
            y,
            mod_prev,
            mod_next,
            w_fp4,
            w_scale_blocked,
            w_scale_2,
            eps,
            leading_dims,
        );
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn vae_nchw_to_rgb_u8(x_nchw_bf16: &Tensor) -> Result<(usize, usize, Vec<u8>)> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::vae_nchw_to_rgb_u8(x_nchw_bf16);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = x_nchw_bf16;
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn rescale_fp8_e4m3_u8(x: &Tensor, ratio: f32) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::rescale_fp8_e4m3_u8(x, ratio);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, ratio);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn rel_l1_diff_bf16(a: &Tensor, b: &Tensor) -> Result<f32> {
    #[cfg(feature = "cuda")]
    if a.device().is_cuda() && b.device().is_cuda() {
        return cuda_impl::rel_l1_diff_bf16(a, b);
    }
    let af = a.to_dtype(DType::F32)?;
    let bf = b.to_dtype(DType::F32)?;
    let diff = (&af - &bf)?.abs()?.sum_all()?.to_scalar::<f32>()?;
    let denom = bf.abs()?.sum_all()?.to_scalar::<f32>()?;
    Ok(diff / denom.max(1e-6))
}

pub fn sub_into_bf16(a: &Tensor, b: &Tensor, out: &Tensor) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::sub_into_bf16(a, b, out);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (a, b, out);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn add_into_bf16(a: &Tensor, b: &Tensor, out: &Tensor) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::add_into_bf16(a, b, out);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (a, b, out);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn cudnn_available() -> bool {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::cudnn_available();
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

pub fn cudnn_conv2d_nhwc_bf16(
    x: &Tensor,
    w_nhwc: &Tensor,
    bias: &Tensor,
    skip: Option<&Tensor>,
    pad: usize,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::cudnn_conv2d_nhwc_bf16(x, w_nhwc, bias, skip, pad);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, w_nhwc, bias, skip, pad);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fused_nhwc_rmsnorm_bf16(x: &Tensor, gamma: &Tensor, apply_silu: bool) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::fused_nhwc_rmsnorm_bf16(x, gamma, apply_silu);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, gamma, apply_silu);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn upsample_nearest2d_nhwc_bf16(x: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::upsample_nearest2d_nhwc_bf16(x);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = x;
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn vae_nhwc_to_rgb_u8(x_nhwc_bf16: &Tensor) -> Result<(usize, usize, Vec<u8>)> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::vae_nhwc_to_rgb_u8(x_nhwc_bf16);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = x_nhwc_bf16;
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn vae_tile_scatter_add_nhwc_bf16(
    tile_nhwc: &Tensor,
    accum_nhwc: &Tensor,
    weight_sum: &Tensor,
    gy: usize,
    gx: usize,
    feather: usize,
    has_top: bool,
    has_bottom: bool,
    has_left: bool,
    has_right: bool,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::vae_tile_scatter_add_nhwc_bf16(
            tile_nhwc, accum_nhwc, weight_sum, gy, gx, feather, has_top, has_bottom, has_left,
            has_right,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            tile_nhwc, accum_nhwc, weight_sum, gy, gx, feather, has_top, has_bottom, has_left,
            has_right,
        );
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn vae_accum_nhwc_f32_to_rgb_u8(
    accum_nhwc: &Tensor,
    weight_sum: &Tensor,
) -> Result<(usize, usize, Vec<u8>)> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::vae_accum_nhwc_f32_to_rgb_u8(accum_nhwc, weight_sum);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (accum_nhwc, weight_sum);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn vae_accum_nhwc_f32_to_image_f32_inplace(
    accum_nhwc: &Tensor,
    weight_sum: &Tensor,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::vae_accum_nhwc_f32_to_image_f32_inplace(accum_nhwc, weight_sum);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (accum_nhwc, weight_sum);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn vae_attn_d384_qkv_bf16(qkv: &Tensor, scale: f32) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::vae_attn_d384_qkv_bf16(qkv, scale);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (qkv, scale);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn gelu_mxfp8_linear(
    x: &Tensor,
    w_fp8: &Tensor,
    w_scale_blocked: &Tensor,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::gelu_mxfp8_linear(x, w_fp8, w_scale_blocked);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, w_fp8, w_scale_blocked);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn adaln_mxfp8_linear_packed(
    x: &Tensor,
    mod_sum: &Tensor,
    w_fp8: &Tensor,
    w_scale_blocked: &Tensor,
    eps: f32,
    leading_dims: &[usize],
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::adaln_mxfp8_linear_packed(
            x,
            mod_sum,
            w_fp8,
            w_scale_blocked,
            eps,
            leading_dims,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, mod_sum, w_fp8, w_scale_blocked, eps, leading_dims);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn residual_gate_adaln_mxfp8_linear_packed(
    x: &Tensor,
    y: &Tensor,
    mod_prev: &Tensor,
    mod_next: &Tensor,
    w_fp8: &Tensor,
    w_scale_blocked: &Tensor,
    eps: f32,
    leading_dims: &[usize],
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::residual_gate_adaln_mxfp8_linear_packed(
            x,
            y,
            mod_prev,
            mod_next,
            w_fp8,
            w_scale_blocked,
            eps,
            leading_dims,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x,
            y,
            mod_prev,
            mod_next,
            w_fp8,
            w_scale_blocked,
            eps,
            leading_dims,
        );
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fused_adaln_layernorm_bf16(
    x: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::fused_adaln_layernorm_bf16(x, scale, shift, eps);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, scale, shift, eps);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fused_adaln_layernorm_packed_bf16(
    x: &Tensor,
    mod_sum: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::fused_adaln_layernorm_packed_bf16(x, mod_sum, eps);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, mod_sum, eps);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fused_rope_3d_bshd_bf16(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::fused_rope_3d_bshd_bf16(x, cos, sin);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, cos, sin);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fused_residual_gate_bf16(x: &Tensor, y: &Tensor, gate: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::fused_residual_gate_bf16(x, y, gate);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, y, gate);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fused_residual_gate_packed_bf16(
    x: &Tensor,
    y: &Tensor,
    mod_sum: &Tensor,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::fused_residual_gate_packed_bf16(x, y, mod_sum);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, y, mod_sum);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn adaln_quantize_nvfp4_bf16(
    x: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    eps: f32,
) -> Result<Nvfp4Quantized> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::adaln_quantize_nvfp4_bf16(x, scale, shift, eps);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, scale, shift, eps);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn nvfp4_linear_prequant(
    xq: &Nvfp4Quantized,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
    leading_dims: &[usize],
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::nvfp4_linear_prequant(xq, w_fp4, w_scale_blocked, w_scale_2, leading_dims);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (xq, w_fp4, w_scale_blocked, w_scale_2, leading_dims);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn flash_attn_fa2_bshd_strided_v(
    q: &Tensor,
    k: &Tensor,
    v_packed: &Tensor,
    v_row_stride: usize,
    v_col_offset: usize,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::flash_attn_fa2_bshd_strided_v(
            q,
            k,
            v_packed,
            v_row_stride,
            v_col_offset,
            scale,
            is_causal,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v_packed, v_row_stride, v_col_offset, scale, is_causal);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn fused_rmsnorm_rope_3d_bshd_bf16(
    x: &Tensor,
    weight: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    h: usize,
    d: usize,
    x_row_stride: usize,
    x_col_offset: usize,
    eps: f32,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::fused_rmsnorm_rope_3d_bshd_bf16(
            x,
            weight,
            cos,
            sin,
            h,
            d,
            x_row_stride,
            x_col_offset,
            eps,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, weight, cos, sin, h, d, x_row_stride, x_col_offset, eps);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn gelu_nvfp4_linear(
    x: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::gelu_nvfp4_linear(x, w_fp4, w_scale_blocked, w_scale_2);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, w_fp4, w_scale_blocked, w_scale_2);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn adaln_nvfp4_linear(
    x: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
    eps: f32,
    leading_dims: &[usize],
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::adaln_nvfp4_linear(
            x,
            scale,
            shift,
            w_fp4,
            w_scale_blocked,
            w_scale_2,
            eps,
            leading_dims,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, scale, shift, w_fp4, w_scale_blocked, w_scale_2, eps, leading_dims);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn adaln_nvfp4_linear_packed(
    x: &Tensor,
    mod_sum: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
    eps: f32,
    leading_dims: &[usize],
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::adaln_nvfp4_linear_packed(
            x,
            mod_sum,
            w_fp4,
            w_scale_blocked,
            w_scale_2,
            eps,
            leading_dims,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, mod_sum, w_fp4, w_scale_blocked, w_scale_2, eps, leading_dims);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn adaln_nvfp4_qkv(
    x: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    wq: &Tensor,
    wqs: &Tensor,
    s2q: f32,
    wk: &Tensor,
    wks: &Tensor,
    s2k: f32,
    wv: &Tensor,
    wvs: &Tensor,
    s2v: f32,
    eps: f32,
    b: usize,
    sq: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::adaln_nvfp4_qkv(
            x, scale, shift, wq, wqs, s2q, wk, wks, s2k, wv, wvs, s2v, eps, b, sq,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, scale, shift, wq, wqs, s2q, wk, wks, s2k, wv, wvs, s2v, eps, b, sq);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn adaln_nvfp4_qkv_packed(
    x: &Tensor,
    mod_sum: &Tensor,
    wq: &Tensor,
    wqs: &Tensor,
    s2q: f32,
    wk: &Tensor,
    wks: &Tensor,
    s2k: f32,
    wv: &Tensor,
    wvs: &Tensor,
    s2v: f32,
    eps: f32,
    b: usize,
    sq: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::adaln_nvfp4_qkv_packed(
            x, mod_sum, wq, wqs, s2q, wk, wks, s2k, wv, wvs, s2v, eps, b, sq,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, mod_sum, wq, wqs, s2q, wk, wks, s2k, wv, wvs, s2v, eps, b, sq);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use memmap2::MmapOptions;
    use safetensors::SafeTensors;
    use std::fs::File;
    use std::path::Path;
    use std::sync::{Mutex, MutexGuard};
    use std::time::Instant;

    static NVFP4_TEST_MU: Mutex<()> = Mutex::new(());

    fn lock_nvfp4_test() -> MutexGuard<'static, ()> {
        let g = NVFP4_TEST_MU.lock().unwrap_or_else(|e| e.into_inner());
        cuda_impl::clear_nvfp4_delayed_amax_cache();
        g
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    fn candle_softmax_last_dim(x: &Tensor) -> Result<Tensor> {
        let xf = x.to_dtype(DType::F32)?;
        let max = xf.max_keepdim(xf.rank() - 1)?;
        let exp = xf.broadcast_sub(&max)?.exp()?;
        let sum = exp.sum_keepdim(xf.rank() - 1)?;
        exp.broadcast_div(&sum)?.to_dtype(x.dtype())
    }

    #[test]
    fn wmma_flash_attn_matches_sdpa_and_bench_4096() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        for &(d, is_causal) in &[(128usize, false), (128, true), (64, false), (64, true)] {
            let (b, h, sq, sk) = (2usize, 4usize, 137usize, if is_causal { 137 } else { 193 });
            let q = Tensor::randn(0.0f32, 0.5, (b, h, sq, d), &dev)?.to_dtype(DType::BF16)?;
            let k = Tensor::randn(0.0f32, 0.5, (b, h, sk, d), &dev)?.to_dtype(DType::BF16)?;
            let v = Tensor::randn(0.0f32, 0.5, (b, h, sk, d), &dev)?.to_dtype(DType::BF16)?;
            let scale = (d as f64).powf(-0.5) as f32;

            let fa = flash_attn_bf16(&q, &k, &v, scale, is_causal)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let mut scores = (q.matmul(&k.transpose(2, 3)?)? * scale as f64)?;
            if is_causal {
                let mut mask = vec![0.0f32; sq * sk];
                for i in 0..sq {
                    for j in (i + 1)..sk {
                        mask[i * sk + j] = f32::NEG_INFINITY;
                    }
                }
                let mt = Tensor::from_vec(mask, (1, 1, sq, sk), &dev)?.to_dtype(DType::BF16)?;
                scores = scores.broadcast_add(&mt)?;
            }
            let attn = candle_softmax_last_dim(&scores)?;
            let ref_out = attn
                .matmul(&v)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let cos = cosine_sim(&fa, &ref_out);
            let max_err = fa
                .iter()
                .zip(ref_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("WMMA FlashAttn D={d} causal={is_causal}: cos={cos:.6} max_err={max_err:.5}");
            assert!(cos > 0.9995, "D={d} causal={is_causal} cos={cos}");
            assert!(max_err < 0.05, "D={d} causal={is_causal} max_err={max_err}");
        }

        // Micro-benchmark at 1024x1024 self-attention shape: [B=2, H=16, S=4096, D=128]
        let (b, h, s, d) = (2usize, 16usize, 4096usize, 128usize);
        let q = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let k = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let v = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let scale = (d as f64).powf(-0.5) as f32;

        // Verify official candle-flash-attn FA2 accuracy against WMMA & SDPA
        let fa2_out = flash_attn_fa2(&q, &k, &v, scale, false)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let wmma_out = flash_attn_wmma_bf16(&q, &k, &v, scale, false)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos_fa2_wmma = cosine_sim(&fa2_out, &wmma_out);
        println!("Official FA2 vs WMMA [2, 16, 4096, 128]: cos={cos_fa2_wmma:.6}");
        assert!(cos_fa2_wmma > 0.9999, "FA2 vs WMMA mismatch: {cos_fa2_wmma}");

        // Warmup Official FA2
        let _ = flash_attn_fa2(&q, &k, &v, scale, false)?;
        dev.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..10 {
            let _ = flash_attn_fa2(&q, &k, &v, scale, false)?;
        }
        dev.synchronize()?;
        let fa2_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;

        // Warmup WMMA
        let _ = flash_attn_wmma_bf16(&q, &k, &v, scale, false)?;
        dev.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..5 {
            let _ = flash_attn_wmma_bf16(&q, &k, &v, scale, false)?;
        }
        dev.synchronize()?;
        let wmma_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;

        // Warmup real candle_nn-style SDPA (BF16 matmul + native softmax)
        let ref_fn = |q: &Tensor, k: &Tensor, v: &Tensor| -> Result<Tensor> {
            let scores = (q.matmul(&k.transpose(2, 3)?)? * scale as f64)?;
            let max = scores.max_keepdim(3)?;
            let exp = scores.broadcast_sub(&max)?.exp()?;
            let sum = exp.sum_keepdim(3)?;
            exp.broadcast_div(&sum)?.matmul(v)
        };
        let _ = ref_fn(&q, &k, &v)?;
        dev.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..5 {
            let _ = ref_fn(&q, &k, &v)?;
        }
        dev.synchronize()?;
        let sdpa_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
        // Verify SageAttention 2++ accuracy & speed vs Official FA2 in [B, S, H, D] layout
        let q_bshd = q.transpose(1, 2)?.contiguous()?;
        let k_bshd = k.transpose(1, 2)?.contiguous()?;
        let v_bshd = v.transpose(1, 2)?.contiguous()?;
        let sage_out = sage2pp_bshd_bf16(&q_bshd, &k_bshd, &v_bshd, scale, false)?
            .transpose(1, 2)?
            .contiguous()?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos_sage_fa2 = cosine_sim(&sage_out, &fa2_out);
        println!("Sage2++ vs Official FA2 [2, 16, 4096, 128]: cos={cos_sage_fa2:.6}");
        assert!(cos_sage_fa2 > 0.99, "Sage2++ vs FA2 mismatch: {cos_sage_fa2}");

        // Warmup SageAttention 2++
        let _ = sage2pp_bshd_bf16(&q_bshd, &k_bshd, &v_bshd, scale, false)?;
        dev.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..10 {
            let _ = sage2pp_bshd_bf16(&q_bshd, &k_bshd, &v_bshd, scale, false)?;
        }
        dev.synchronize()?;
        let sage_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;

        println!(
            "Attn bench [2, 16, 4096, 128]: Sage2++ = {sage_ms:.2} ms | FA2 = {fa2_ms:.2} ms | WMMA (reg-O) = {wmma_ms:.2} ms | BF16 SDPA = {sdpa_ms:.2} ms | Sage2++ speedup = {:.2}x vs FA2, {:.2}x vs SDPA",
            fa2_ms / sage_ms,
            sdpa_ms / sage_ms
        );
        Ok(())
    }

    #[test]
    fn cuda_graph_capture_and_replay() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let x_in = Tensor::zeros((2, 64), DType::BF16, &dev)?;
        let w = Tensor::randn(0.0f32, 0.5, (64, 64), &dev)?.to_dtype(DType::BF16)?;
        let y_out = Tensor::zeros((2, 64), DType::BF16, &dev)?;

        // Warmup
        let tmp = x_in.matmul(&w)?;
        copy_tensor_inplace(&y_out, &tmp)?;
        dev.synchronize()?;

        let graph = capture_cuda_graph(&dev, || {
            let y = x_in.matmul(&w)?;
            copy_tensor_inplace(&y_out, &y)?;
            Ok(())
        })?;

        let new_x = Tensor::randn(0.0f32, 1.0, (2, 64), &dev)?.to_dtype(DType::BF16)?;
        copy_tensor_inplace(&x_in, &new_x)?;
        launch_cuda_graph(&graph, &dev)?;
        dev.synchronize()?;

        let got = y_out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let expected = new_x
            .matmul(&w)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos = cosine_sim(&got, &expected);
        println!("CUDA Graph capture+replay test: cos={cos:.6}");
        assert!(cos > 0.99999);
        Ok(())
    }

    #[test]
    fn real_blackwell_mxfp8_and_nvfp4_linear_accuracy() -> Result<()> {
        let _nvfp4_guard = lock_nvfp4_test();
        let bf_path = Path::new("/home/zkz098/ComfyUI/models/diffusion_models/MiaoMiao RealSkin _Anima2.9b_v1_n.safetensors");
        let mx_path = Path::new("/home/zkz098/ComfyUI/models/diffusion_models/MiaoMiao_RealSkin_Anima_mxfp8.safetensors");
        let fp4_path = Path::new("/home/zkz098/ComfyUI/models/diffusion_models/MiaoMiao RealSkin _Anima2.9b_v1_n_nvfp4.safetensors");
        if !bf_path.exists() || !mx_path.exists() || !fp4_path.exists() {
            return Ok(());
        }

        let dev = Device::new_cuda(0)?;
        let key = "net.blocks.2.self_attn.q_proj.weight";

        let bf_file = File::open(bf_path)?;
        let bf_mmap = unsafe { MmapOptions::new().map(&bf_file)? };
        let bf_st = SafeTensors::deserialize(&bf_mmap).unwrap();
        let w_bf_v = bf_st.tensor(key).unwrap();
        let w_bf = Tensor::from_raw_buffer(w_bf_v.data(), DType::BF16, w_bf_v.shape(), &dev)?;

        let x = Tensor::randn(0.0f32, 1.0, (300, 2048), &dev)?.to_dtype(DType::BF16)?;
        let y_ref = x
            .matmul(&w_bf.t()?)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let mx_file = File::open(mx_path)?;
        let mx_mmap = unsafe { MmapOptions::new().map(&mx_file)? };
        let mx_st = SafeTensors::deserialize(&mx_mmap).unwrap();
        let mx_wv = mx_st.tensor(key).unwrap();
        let mx_sv = mx_st.tensor(&format!("{key}_scale")).unwrap();
        let mx_w = Tensor::from_raw_buffer(mx_wv.data(), DType::U8, mx_wv.shape(), &dev)?;
        let mx_s = Tensor::from_raw_buffer(mx_sv.data(), DType::U8, mx_sv.shape(), &dev)?;
        let y_mx = mxfp8_linear(&x, &mx_w, &mx_s)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mx_cos = cosine_sim(&y_mx, &y_ref);
        println!("Blackwell MXFP8 cuBLASLt linear vs BF16: cos={mx_cos:.6}");
        assert!(mx_cos > 0.995, "MXFP8 cos too low: {mx_cos}");

        let f4_file = File::open(fp4_path)?;
        let f4_mmap = unsafe { MmapOptions::new().map(&f4_file)? };
        let f4_st = SafeTensors::deserialize(&f4_mmap).unwrap();
        let f4_wv = f4_st.tensor(key).unwrap();
        let f4_sv = f4_st.tensor(&format!("{key}_scale")).unwrap();
        let f4_s2v = f4_st.tensor(&format!("{key}_scale_2")).unwrap();
        let s2 = f32::from_le_bytes(f4_s2v.data().try_into().unwrap());
        let f4_w = Tensor::from_raw_buffer(f4_wv.data(), DType::U8, f4_wv.shape(), &dev)?;
        let f4_s = Tensor::from_raw_buffer(f4_sv.data(), DType::U8, f4_sv.shape(), &dev)?;
        let y_f4 = nvfp4_linear(&x, &f4_w, &f4_s, s2)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let f4_cos = cosine_sim(&y_f4, &y_ref);
        println!("Blackwell NVFP4 cuBLASLt linear vs BF16: cos={f4_cos:.6}");
        assert!(f4_cos > 0.98, "NVFP4 cos too low: {f4_cos}");
        dev.synchronize()?;
        Ok(())
    }

    #[test]
    fn fused_bf16_ops_and_adaln_nvfp4_prequant_accuracy() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let eps = 1e-6f32;

        // 1. fused_rmsnorm_bf16 (D=128 warp path & D=2048 block path)
        for &d in &[128usize, 2048usize] {
            let x = Tensor::randn(0.0f32, 1.0, (2, 17, 4, d), &dev)?.to_dtype(DType::BF16)?;
            let w = Tensor::randn(1.0f32, 0.2, (d,), &dev)?.to_dtype(DType::BF16)?;
            let got = fused_rmsnorm_bf16(&x, &w, eps)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let xf = x.to_dtype(DType::F32)?;
            let wf = w.to_dtype(DType::F32)?;
            let rms = (xf.sqr()?.mean_keepdim(xf.rank() - 1)? + eps as f64)?.sqrt()?;
            let ref_out = xf
                .broadcast_div(&rms)?
                .broadcast_mul(&wf)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let cos = cosine_sim(&got, &ref_out);
            let max_err = got
                .iter()
                .zip(ref_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("fused_rmsnorm_bf16 D={d}: cos={cos:.6} max_err={max_err:.5}");
            assert!(cos > 0.9999 && max_err < 0.05);
        }

        // 2. fused_adaln_layernorm_bf16 (D=2048 register-resident & D=1280 general)
        for &d in &[2048usize, 1280usize] {
            let (g, s) = (2usize, 64usize);
            let x = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
            let scale = Tensor::randn(0.0f32, 0.3, (g, d), &dev)?.to_dtype(DType::BF16)?;
            let shift = Tensor::randn(0.0f32, 0.3, (g, d), &dev)?.to_dtype(DType::BF16)?;
            let got = fused_adaln_layernorm_bf16(&x, &scale, &shift, eps)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let xf = x.to_dtype(DType::F32)?;
            let mean = xf.mean_keepdim(2)?;
            let centered = xf.broadcast_sub(&mean)?;
            let var = centered.sqr()?.mean_keepdim(2)?;
            let norm = centered.broadcast_div(&(var + eps as f64)?.sqrt()?)?;
            let scf = (scale.to_dtype(DType::F32)?.unsqueeze(1)? + 1.0)?;
            let shf = shift.to_dtype(DType::F32)?.unsqueeze(1)?;
            let ref_out = norm
                .broadcast_mul(&scf)?
                .broadcast_add(&shf)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let cos = cosine_sim(&got, &ref_out);
            let max_err = got
                .iter()
                .zip(ref_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("fused_adaln_layernorm_bf16 D={d}: cos={cos:.6} max_err={max_err:.5}");
            assert!(cos > 0.9999 && max_err < 0.05);
        }

        // 3. fused_rope_3d_bshd_bf16 vs split-half RoPE
        {
            let (b, s, h, d) = (2usize, 64usize, 16usize, 128usize);
            let x_bshd = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
            let ang = Tensor::randn(0.0f32, 1.0, (1, 1, s, d / 2), &dev)?;
            let cos_half = ang.cos()?;
            let sin_half = ang.sin()?;
            let cos_t = Tensor::cat(&[&cos_half, &cos_half], 3)?.to_dtype(DType::BF16)?;
            let sin_t = Tensor::cat(&[&sin_half, &sin_half], 3)?.to_dtype(DType::BF16)?;

            let got = fused_rope_3d_bshd_bf16(&x_bshd, &cos_t, &sin_t)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let x_bhsd = x_bshd.transpose(1, 2)?.contiguous()?;
            let x1 = x_bhsd.narrow(3, 0, d / 2)?;
            let x2 = x_bhsd.narrow(3, d / 2, d / 2)?;
            let rot = Tensor::cat(&[&x2.neg()?, &x1], 3)?;
            let ref_out = x_bhsd
                .broadcast_mul(&cos_t)?
                .broadcast_add(&rot.broadcast_mul(&sin_t)?)?
                .transpose(1, 2)?
                .contiguous()?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let cos = cosine_sim(&got, &ref_out);
            let max_err = got
                .iter()
                .zip(ref_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("fused_rope_3d_bshd_bf16: cos={cos:.6} max_err={max_err:.5}");
            assert!(cos > 0.9999 && max_err < 0.03);
        }

        // 4. fused_residual_gate_bf16
        {
            let (g, s, d) = (2usize, 64usize, 2048usize);
            let x = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
            let y = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
            let gate = Tensor::randn(0.0f32, 0.5, (g, d), &dev)?.to_dtype(DType::BF16)?;
            let got = fused_residual_gate_bf16(&x, &y, &gate)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let ref_out = (x.to_dtype(DType::F32)?
                + y.to_dtype(DType::F32)?
                    .broadcast_mul(&gate.to_dtype(DType::F32)?.unsqueeze(1)?)?)?
            .flatten_all()?
            .to_vec1::<f32>()?;
            let cos = cosine_sim(&got, &ref_out);
            let max_err = got
                .iter()
                .zip(ref_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("fused_residual_gate_bf16: cos={cos:.6} max_err={max_err:.5}");
            assert!(cos > 0.9999 && max_err < 0.03);
        }

        // 5. flash_attn_fa2_bshd vs flash_attn_fa2 (BHSD)
        {
            let (b, s, h, d) = (2usize, 256usize, 16usize, 128usize);
            let q_bshd = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
            let k_bshd = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
            let v_bshd = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
            let scale = (d as f64).powf(-0.5) as f32;
            let got = flash_attn_fa2_bshd(&q_bshd, &k_bshd, &v_bshd, scale, false)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let ref_out = flash_attn_fa2(
                &q_bshd.transpose(1, 2)?,
                &k_bshd.transpose(1, 2)?,
                &v_bshd.transpose(1, 2)?,
                scale,
                false,
            )?
            .transpose(1, 2)?
            .contiguous()?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
            let cos = cosine_sim(&got, &ref_out);
            println!("flash_attn_fa2_bshd vs BHSD: cos={cos:.6}");
            assert!(cos > 0.99999);
        }

        // 6. adaln_quantize_nvfp4_bf16 + nvfp4_linear_prequant vs fused_adaln + nvfp4_linear
        let fp4_path = Path::new("/home/zkz098/ComfyUI/models/diffusion_models/MiaoMiao RealSkin _Anima2.9b_v1_n_nvfp4.safetensors");
        if fp4_path.exists() {
            let key = "net.blocks.2.self_attn.q_proj.weight";
            let f4_file = File::open(fp4_path)?;
            let f4_mmap = unsafe { MmapOptions::new().map(&f4_file)? };
            let f4_st = SafeTensors::deserialize(&f4_mmap).unwrap();
            let f4_wv = f4_st.tensor(key).unwrap();
            let f4_sv = f4_st.tensor(&format!("{key}_scale")).unwrap();
            let f4_s2v = f4_st.tensor(&format!("{key}_scale_2")).unwrap();
            let s2 = f32::from_le_bytes(f4_s2v.data().try_into().unwrap());
            let f4_w = Tensor::from_raw_buffer(f4_wv.data(), DType::U8, f4_wv.shape(), &dev)?;
            let f4_s = Tensor::from_raw_buffer(f4_sv.data(), DType::U8, f4_sv.shape(), &dev)?;

            let (g, s, d) = (2usize, 150usize, 2048usize);
            let x = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
            let scale = Tensor::randn(0.0f32, 0.3, (g, d), &dev)?.to_dtype(DType::BF16)?;
            let shift = Tensor::randn(0.0f32, 0.3, (g, d), &dev)?.to_dtype(DType::BF16)?;

            let xq = adaln_quantize_nvfp4_bf16(&x, &scale, &shift, eps)?;
            let got = nvfp4_linear_prequant(&xq, &f4_w, &f4_s, s2, &[g, s])?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let mod_bf16 = fused_adaln_layernorm_bf16(&x, &scale, &shift, eps)?;
            let ref_out = nvfp4_linear(&mod_bf16, &f4_w, &f4_s, s2)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let cos = cosine_sim(&got, &ref_out);
            println!("adaln_quantize_nvfp4_bf16 + prequant vs fused_adaln + nvfp4_linear: cos={cos:.6}");
            assert!(cos > 0.999, "AdaLN NVFP4 prequant cos too low: {cos}");
        }
        Ok(())
    }

    #[test]
    fn fused_rmsnorm_rope_strided_v_and_gelu_adaln_nvfp4() -> Result<()> {
        let _nvfp4_guard = lock_nvfp4_test();
        let dev = Device::new_cuda(0)?;
        let eps = 1e-6f32;

        // 1. fused_rmsnorm_rope_3d_bshd_bf16 (contiguous & packed 3*H*D QKV stride)
        {
            let (b, s, h, d) = (2usize, 64usize, 16usize, 128usize);
            let inner = h * d;
            let qkv = Tensor::randn(0.0f32, 0.5, (b, s, 3 * inner), &dev)?.to_dtype(DType::BF16)?;
            let w = Tensor::randn(1.0f32, 0.2, (d,), &dev)?.to_dtype(DType::BF16)?;
            let ang = Tensor::randn(0.0f32, 1.0, (1, 1, s, d / 2), &dev)?;
            let ch = ang.cos()?;
            let sh = ang.sin()?;
            let cos_t = Tensor::cat(&[&ch, &ch], 3)?.to_dtype(DType::BF16)?;
            let sin_t = Tensor::cat(&[&sh, &sh], 3)?.to_dtype(DType::BF16)?;

            // Q slice (offset=0, stride=3*inner)
            let q_packed =
                fused_rmsnorm_rope_3d_bshd_bf16(&qkv, &w, &cos_t, &sin_t, h, d, 3 * inner, 0, eps)?;
            let q_slice = qkv.narrow(2, 0, inner)?.contiguous()?.reshape((b, s, h, d))?;
            let q_contig =
                fused_rmsnorm_rope_3d_bshd_bf16(&q_slice, &w, &cos_t, &sin_t, h, d, inner, 0, eps)?;
            let q_ref = fused_rope_3d_bshd_bf16(&fused_rmsnorm_bf16(&q_slice, &w, eps)?, &cos_t, &sin_t)?;

            let gp = q_packed.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let gc = q_contig.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let rf = q_ref.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let cos_p = cosine_sim(&gp, &rf);
            let cos_c = cosine_sim(&gc, &rf);
            let max_err = gp.iter().zip(rf.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("fused_rmsnorm_rope_3d Q: packed cos={cos_p:.6} contig cos={cos_c:.6} max_err={max_err:.5}");
            // Note: max_err=0.03125 is 1 BF16 ULP at |x|>=4.0 (fused skips intermediate BF16 rounding).
            assert!(cos_p > 0.99999 && cos_c > 0.99999 && max_err < 0.05);

            // K slice (offset=inner, stride=3*inner)
            let k_packed = fused_rmsnorm_rope_3d_bshd_bf16(
                &qkv, &w, &cos_t, &sin_t, h, d, 3 * inner, inner, eps,
            )?;
            let k_slice = qkv
                .narrow(2, inner, inner)?
                .contiguous()?
                .reshape((b, s, h, d))?;
            let k_ref = fused_rope_3d_bshd_bf16(&fused_rmsnorm_bf16(&k_slice, &w, eps)?, &cos_t, &sin_t)?;
            let kp = k_packed.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let kr = k_ref.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let cos_k = cosine_sim(&kp, &kr);
            println!("fused_rmsnorm_rope_3d K packed: cos={cos_k:.6}");
            assert!(cos_k > 0.99999);

            // 2. flash_attn_fa2_bshd_strided_v (offset=2*inner, stride=3*inner)
            let v_slice = qkv
                .narrow(2, 2 * inner, inner)?
                .contiguous()?
                .reshape((b, s, h, d))?;
            let scale = (d as f64).powf(-0.5) as f32;
            let out_sv =
                flash_attn_fa2_bshd_strided_v(&q_packed, &k_packed, &qkv, 3 * inner, 2 * inner, scale, false)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
            let out_ref = flash_attn_fa2_bshd(&q_packed, &k_packed, &v_slice, scale, false)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let cos_sv = cosine_sim(&out_sv, &out_ref);
            println!("flash_attn_fa2_bshd_strided_v vs BSHD: cos={cos_sv:.6}");
            assert!(cos_sv > 0.99999);
        }

        // 3. gelu_nvfp4_linear, adaln_nvfp4_linear, adaln_nvfp4_qkv
        let fp4_path = Path::new("/home/zkz098/ComfyUI/models/diffusion_models/MiaoMiao RealSkin _Anima2.9b_v1_n_nvfp4.safetensors");
        if fp4_path.exists() {
            let f4_file = File::open(fp4_path)?;
            let f4_mmap = unsafe { MmapOptions::new().map(&f4_file)? };
            let f4_st = SafeTensors::deserialize(&f4_mmap).unwrap();
            let load_f4 = |base: &str| -> Result<(Tensor, Tensor, f32)> {
                let wv = f4_st.tensor(&format!("{base}.weight")).unwrap();
                let sv = f4_st.tensor(&format!("{base}.weight_scale")).unwrap();
                let s2v = f4_st.tensor(&format!("{base}.weight_scale_2")).unwrap();
                let s2 = f32::from_le_bytes(s2v.data().try_into().unwrap());
                Ok((
                    Tensor::from_raw_buffer(wv.data(), DType::U8, wv.shape(), &dev)?,
                    Tensor::from_raw_buffer(sv.data(), DType::U8, sv.shape(), &dev)?,
                    s2,
                ))
            };

            let (wq, wqs, s2q) = load_f4("net.blocks.2.self_attn.q_proj")?;
            let (wk, wks, s2k) = load_f4("net.blocks.2.self_attn.k_proj")?;
            let (wv, wvs, s2v) = load_f4("net.blocks.2.self_attn.v_proj")?;
            let (wl2, wl2s, s2l2) = load_f4("net.blocks.2.mlp.layer2")?;

            // gelu_nvfp4_linear (K=8192 -> N=2048)
            // Warm up delayed amax cache so both calls use the same single-pass scale.
            let h = Tensor::randn(0.0f32, 1.0, (2, 150, 8192), &dev)?.to_dtype(DType::BF16)?;
            let _ = gelu_nvfp4_linear(&h, &wl2, &wl2s, s2l2)?;
            let y_gelu = gelu_nvfp4_linear(&h, &wl2, &wl2s, s2l2)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let y_gelu_ref = nvfp4_linear(&h.gelu_erf()?, &wl2, &wl2s, s2l2)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let cos_gelu = cosine_sim(&y_gelu, &y_gelu_ref);
            println!("gelu_nvfp4_linear vs gelu_erf + nvfp4_linear: cos={cos_gelu:.6}");
            assert!(cos_gelu > 0.999, "gelu_nvfp4_linear cos too low: {cos_gelu}");

            // adaln_nvfp4_linear & adaln_nvfp4_qkv
            let (g, s, d) = (2usize, 150usize, 2048usize);
            let x = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
            let scale = Tensor::randn(0.0f32, 0.3, (g, d), &dev)?.to_dtype(DType::BF16)?;
            let shift = Tensor::randn(0.0f32, 0.3, (g, d), &dev)?.to_dtype(DType::BF16)?;
            let mod_ref = fused_adaln_layernorm_bf16(&x, &scale, &shift, eps)?;

            let y_lin = adaln_nvfp4_linear(&x, &scale, &shift, &wq, &wqs, s2q, eps, &[g, s])?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let q_ref = nvfp4_linear(&mod_ref, &wq, &wqs, s2q)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let k_ref = nvfp4_linear(&mod_ref, &wk, &wks, s2k)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let v_ref = nvfp4_linear(&mod_ref, &wv, &wvs, s2v)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let cos_lin = cosine_sim(&y_lin, &q_ref);
            println!("adaln_nvfp4_linear vs fused_adaln + nvfp4_linear: cos={cos_lin:.6}");
            assert!(cos_lin > 0.999);

            let (qo, ko, vo) = adaln_nvfp4_qkv(
                &x, &scale, &shift, &wq, &wqs, s2q, &wk, &wks, s2k, &wv, &wvs, s2v, eps, g, s,
            )?;
            let cq = cosine_sim(&qo.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?, &q_ref);
            let ck = cosine_sim(&ko.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?, &k_ref);
            let cv = cosine_sim(&vo.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?, &v_ref);
            println!("adaln_nvfp4_qkv vs separate: cos_q={cq:.6} cos_k={ck:.6} cos_v={cv:.6}");
            assert!(cq > 0.999 && ck > 0.999 && cv > 0.999);

            // Verify packed modulation variants match unpacked variants exactly.
            let gate = Tensor::randn(0.0f32, 0.3, (g, d), &dev)?.to_dtype(DType::BF16)?;
            let mod_sum_3 = Tensor::cat(&[&shift, &scale, &gate], 1)?.contiguous()?;
            let mod_sum_2 = Tensor::cat(&[&shift, &scale], 1)?.contiguous()?;

            let a_unp = fused_adaln_layernorm_bf16(&x, &scale, &shift, eps)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let a_pk3 = fused_adaln_layernorm_packed_bf16(&x, &mod_sum_3, eps)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let a_pk2 = fused_adaln_layernorm_packed_bf16(&x, &mod_sum_2, eps)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let cos_a3 = cosine_sim(&a_pk3, &a_unp);
            let cos_a2 = cosine_sim(&a_pk2, &a_unp);
            println!("packed adaln_layernorm: cos_3d={cos_a3:.6} cos_2d={cos_a2:.6}");
            assert!(cos_a3 > 0.99999 && cos_a2 > 0.99999);

            let y_res = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
            let r_unp = fused_residual_gate_bf16(&x, &y_res, &gate)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let r_pk = fused_residual_gate_packed_bf16(&x, &y_res, &mod_sum_3)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let cos_r = cosine_sim(&r_pk, &r_unp);
            println!("packed residual_gate: cos={cos_r:.6}");
            assert!(cos_r > 0.99999);

            // Reset delayed amax cache so packed call runs exact first pass matching unpacked y_lin.
            cuda_impl::clear_nvfp4_delayed_amax_cache();
            let l_pk = adaln_nvfp4_linear_packed(&x, &mod_sum_3, &wq, &wqs, s2q, eps, &[g, s])?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let cos_lp = cosine_sim(
                &l_pk,
                &y_lin,
            );
            println!("packed adaln_nvfp4_linear vs unpacked: cos={cos_lp:.6}");
            assert!(cos_lp > 0.99999);
            // Also verify the single-pass delayed path on the second call.
            let l_pk_delayed = adaln_nvfp4_linear_packed(&x, &mod_sum_3, &wq, &wqs, s2q, eps, &[g, s])?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let cos_lp_delayed = cosine_sim(&l_pk_delayed, &y_lin);
            println!("packed adaln_nvfp4_linear (delayed) vs unpacked: cos={cos_lp_delayed:.6}");
            assert!(cos_lp_delayed > 0.99);

            let (qp, kp, vp) = adaln_nvfp4_qkv_packed(
                &x, &mod_sum_3, &wq, &wqs, s2q, &wk, &wks, s2k, &wv, &wvs, s2v, eps, g, s,
            )?;
            let cqp = cosine_sim(
                &qp.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
                &qo.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            );
            let ckp = cosine_sim(
                &kp.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
                &ko.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            );
            let cvp = cosine_sim(
                &vp.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
                &vo.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            );
            println!("packed adaln_nvfp4_qkv vs unpacked: cos_q={cqp:.6} cos_k={ckp:.6} cos_v={cvp:.6}");
            assert!(cqp > 0.99999 && ckp > 0.99999 && cvp > 0.99999);
        }
        dev.synchronize()?;
        Ok(())
    }

    #[test]
    fn fused_channel_rmsnorm_bf16_accuracy() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        for &(c, h, w, apply_silu) in &[
            (96usize, 64usize, 64usize, false),
            (96, 64, 64, true),
            (192, 33, 31, false),
            (192, 33, 31, true),
            (384, 16, 16, true),
        ] {
            let x = Tensor::randn(0.0f32, 1.0, (1, c, h, w), &dev)?.to_dtype(DType::BF16)?;
            let gamma = Tensor::randn(1.0f32, 0.2, (1, c, 1, 1), &dev)?.to_dtype(DType::BF16)?;
            let got = fused_channel_rmsnorm_bf16(&x, &gamma, apply_silu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let xf = x.to_dtype(DType::F32)?;
            let norm = xf.sqr()?.sum_keepdim(1)?.sqrt()?.clamp(1e-12f32, f32::MAX)?;
            let mut ref_t = ((xf.broadcast_div(&norm)? * (c as f64).sqrt())?)
                .broadcast_mul(&gamma.to_dtype(DType::F32)?)?;
            if apply_silu {
                ref_t = ref_t.silu()?;
            }
            let ref_out = ref_t.flatten_all()?.to_vec1::<f32>()?;
            let cos = cosine_sim(&got, &ref_out);
            let max_err = got
                .iter()
                .zip(ref_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("fused_channel_rmsnorm_bf16 C={c} {h}x{w} silu={apply_silu}: cos={cos:.6} max_err={max_err:.5}");
            assert!(cos > 0.9999 && max_err < 0.05);
        }
        Ok(())
    }

    #[test]
    fn residual_gate_adaln_and_vae_u8_accuracy() -> Result<()> {
        let _nvfp4_guard = lock_nvfp4_test();
        let dev = Device::new_cuda(0)?;
        let eps = 1e-6f32;
        let (g, s, d) = (2usize, 150usize, 2048usize);
        let x = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
        let y = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
        let mod_prev = Tensor::randn(0.0f32, 0.3, (g, 3 * d), &dev)?.to_dtype(DType::BF16)?;
        let mod_next = Tensor::randn(0.0f32, 0.3, (g, 3 * d), &dev)?.to_dtype(DType::BF16)?;

        let ref_x = fused_residual_gate_packed_bf16(&x, &y, &mod_prev)?;
        let ref_norm = fused_adaln_layernorm_packed_bf16(&ref_x, &mod_next, eps)?;
        let (got_x, got_norm) =
            residual_gate_adaln_layernorm_packed_bf16(&x, &y, &mod_prev, &mod_next, eps)?;
        let cos_x = cosine_sim(
            &got_x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            &ref_x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
        );
        let cos_n = cosine_sim(
            &got_norm.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            &ref_norm.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
        );
        println!("residual_gate_adaln_layernorm_packed: cos_x={cos_x:.6} cos_norm={cos_n:.6}");
        assert!(cos_x > 0.99999 && cos_n > 0.99999);

        let fp4_path = Path::new("/home/zkz098/ComfyUI/models/diffusion_models/MiaoMiao RealSkin _Anima2.9b_v1_n_nvfp4.safetensors");
        if fp4_path.exists() {
            let f4_file = File::open(fp4_path)?;
            let f4_mmap = unsafe { MmapOptions::new().map(&f4_file)? };
            let f4_st = SafeTensors::deserialize(&f4_mmap).unwrap();
            let base = "net.blocks.2.self_attn.q_proj";
            let wv = f4_st.tensor(&format!("{base}.weight")).unwrap();
            let sv = f4_st.tensor(&format!("{base}.weight_scale")).unwrap();
            let s2v = f4_st.tensor(&format!("{base}.weight_scale_2")).unwrap();
            let s2 = f32::from_le_bytes(s2v.data().try_into().unwrap());
            let w = Tensor::from_raw_buffer(wv.data(), DType::U8, wv.shape(), &dev)?;
            let ws = Tensor::from_raw_buffer(sv.data(), DType::U8, sv.shape(), &dev)?;

            // Warm up delayed amax cache so reference and fused calls share the same single-pass scale.
            let _ = adaln_nvfp4_linear_packed(&ref_x, &mod_next, &w, &ws, s2, eps, &[g, s])?;
            let ref_lin = adaln_nvfp4_linear_packed(&ref_x, &mod_next, &w, &ws, s2, eps, &[g, s])?;
            let (got_x2, got_lin) = residual_gate_adaln_nvfp4_linear_packed(
                &x, &y, &mod_prev, &mod_next, &w, &ws, s2, eps, &[g, s],
            )?;
            let cos_x2 = cosine_sim(
                &got_x2.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
                &ref_x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            );
            let cos_l = cosine_sim(
                &got_lin.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
                &ref_lin.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            );
            println!("residual_gate_adaln_nvfp4_linear_packed: cos_x={cos_x2:.6} cos_lin={cos_l:.6}");
            assert!(cos_x2 > 0.99999 && cos_l > 0.99999);
        }

        // Verify vae_nchw_to_rgb_u8
        let img_nchw = Tensor::randn(0.0f32, 0.8, (1, 3, 64, 64), &dev)?.to_dtype(DType::BF16)?;
        let (rw, rh, u8_got) = vae_nchw_to_rgb_u8(&img_nchw)?;
        assert_eq!((rw, rh, u8_got.len()), (64, 64, 64 * 64 * 3));
        let ref_f = ((img_nchw.to_dtype(DType::F32)?.permute([0, 2, 3, 1])?.contiguous()? + 1.0)? * 0.5)?
            .clamp(0.0f32, 1.0f32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let max_px_diff = u8_got
            .iter()
            .zip(ref_f.iter())
            .map(|(&g, &r)| (g as i32 - (r * 255.0).round() as i32).abs())
            .max()
            .unwrap_or(0);
        println!("vae_nchw_to_rgb_u8: max_px_diff={max_px_diff}");
        assert!(max_px_diff <= 1);

        // Verify rescale_fp8_e4m3_u8 over all 256 byte values (ratio = 0.64)
        let all_bytes: Vec<u8> = (0..=255u8).collect();
        let t_in = Tensor::from_vec(all_bytes.clone(), (256,), &dev)?;
        let ratio = 0.64f32;
        let got = rescale_fp8_e4m3_u8(&t_in, ratio)?.to_vec1::<u8>()?;
        let fp8_to_f32 = |b: u8| -> f32 {
            let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let exp = ((b >> 3) & 0x0F) as i32;
            let mant = (b & 0x07) as f32;
            if exp == 0 {
                sign * (mant / 8.0) * 2.0f32.powi(-6)
            } else if exp == 15 && (b & 0x07) == 7 {
                f32::NAN
            } else {
                sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
            }
        };
        for &b in &all_bytes {
            if (b & 0x7F) == 0x7F {
                assert_eq!(got[b as usize], b);
                continue;
            }
            let expected_f = fp8_to_f32(b) * ratio;
            let got_f = fp8_to_f32(got[b as usize]);
            let err = (got_f - expected_f).abs();
            // Within half an FP8 E4M3FN ULP at expected_f magnitude
            let tol = expected_f.abs() * 0.08 + 0.001;
            assert!(err <= tol, "byte={b:#x} expected={expected_f} got={got_f} err={err}");
        }
        println!("rescale_fp8_e4m3_u8: all 256 byte values verified (ratio={ratio})");
        dev.synchronize()?;
        Ok(())
    }

    #[test]
    fn fbcache_ops_accuracy() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        // 1. rel_l1_diff_bf16
        let a = Tensor::randn(0.0f32, 1.0, (2, 1024, 2048), &dev)?.to_dtype(DType::BF16)?;
        let b = (&a + &Tensor::randn(0.0f32, 0.05, (2, 1024, 2048), &dev)?.to_dtype(DType::BF16)?)?;
        let got_rel = rel_l1_diff_bf16(&a, &b)?;
        let af = a.to_dtype(DType::F32)?;
        let bf = b.to_dtype(DType::F32)?;
        let ref_rel = (&af - &bf)?.abs()?.sum_all()?.to_scalar::<f32>()?
            / bf.abs()?.sum_all()?.to_scalar::<f32>()?.max(1e-6);
        let rel_err = (got_rel - ref_rel).abs();
        println!("rel_l1_diff_bf16: got={got_rel:.6} ref={ref_rel:.6} err={rel_err:.6}");
        assert!(rel_err < 1e-4, "rel_l1_diff error too large: {rel_err}");

        // 2. sub_into_bf16 & add_into_bf16
        let out = Tensor::zeros(a.shape(), DType::BF16, &dev)?;
        sub_into_bf16(&b, &a, &out)?;
        let diff_ref = (&b - &a)?;
        let max_sub = (&out.to_dtype(DType::F32)? - &diff_ref.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(max_sub < 1e-5, "sub_into max_err={max_sub}");

        let out2 = Tensor::zeros(a.shape(), DType::BF16, &dev)?;
        add_into_bf16(&a, &out, &out2)?;
        let add_ref = (&a + &out)?;
        let max_add = (&out2.to_dtype(DType::F32)? - &add_ref.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(max_add < 1e-5, "add_into max_err={max_add}");
        Ok(())
    }

    #[test]
    fn cudnn_nhwc_vae_ops_accuracy() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        assert!(cudnn_available(), "expected cuDNN 9 to be available via dlopen");

        let (b, h, w, cin, cout, kh, pad) = (1usize, 32usize, 32usize, 96usize, 192usize, 3usize, 1usize);
        let x_nchw = Tensor::randn(0.0f32, 0.5, (b, cin, h, w), &dev)?.to_dtype(DType::BF16)?;
        let w_nchw = Tensor::randn(0.0f32, 0.1, (cout, cin, kh, kh), &dev)?.to_dtype(DType::BF16)?;
        let bias = Tensor::randn(0.0f32, 0.1, (cout,), &dev)?.to_dtype(DType::BF16)?;
        let skip_nchw = Tensor::randn(0.0f32, 0.5, (b, cout, h, w), &dev)?.to_dtype(DType::BF16)?;

        let x_nhwc = x_nchw.permute([0, 2, 3, 1])?.contiguous()?;
        let w_nhwc = w_nchw.permute([0, 2, 3, 1])?.contiguous()?;
        let skip_nhwc = skip_nchw.permute([0, 2, 3, 1])?.contiguous()?;

        // 1. Conv2d + bias + skip
        let ref_conv = (x_nchw
            .conv2d(&w_nchw, pad, 1, 1, 1)?
            .broadcast_add(&bias.reshape((1, cout, 1, 1))?)?
            + &skip_nchw)?
            .permute([0, 2, 3, 1])?
            .contiguous()?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let got_conv = cudnn_conv2d_nhwc_bf16(&x_nhwc, &w_nhwc, &bias, Some(&skip_nhwc), pad)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos_c = cosine_sim(&got_conv, &ref_conv);
        let err_c = got_conv
            .iter()
            .zip(ref_conv.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("cudnn_conv2d_nhwc_bf16 (with skip): cos={cos_c:.6} max_err={err_c:.5}");
        assert!(cos_c > 0.9999 && err_c < 0.05);

        // 2. Fused NHWC ChannelRmsNorm + SiLU
        let gamma = Tensor::randn(1.0f32, 0.2, (cin,), &dev)?.to_dtype(DType::BF16)?;
        let got_rmsn = fused_nhwc_rmsnorm_bf16(&x_nhwc, &gamma, true)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let xf = x_nhwc.to_dtype(DType::F32)?;
        let norm = xf.sqr()?.sum_keepdim(3)?.sqrt()?.clamp(1e-12f32, f32::MAX)?;
        let ref_rmsn = (((xf.broadcast_div(&norm)? * (cin as f64).sqrt())?)
            .broadcast_mul(&gamma.to_dtype(DType::F32)?.reshape((1, 1, 1, cin))?)?)
            .silu()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos_r = cosine_sim(&got_rmsn, &ref_rmsn);
        let err_r = got_rmsn
            .iter()
            .zip(ref_rmsn.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("fused_nhwc_rmsnorm_bf16 silu=true: cos={cos_r:.6} max_err={err_r:.5}");
        assert!(cos_r > 0.9999 && err_r < 0.05);

        // 3. NHWC nearest 2x upsample
        let got_up = upsample_nearest2d_nhwc_bf16(&x_nhwc)?
            .permute([0, 3, 1, 2])?
            .contiguous()?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let ref_up = x_nchw
            .upsample_nearest2d(h * 2, w * 2)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let err_u = got_up
            .iter()
            .zip(ref_up.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("upsample_nearest2d_nhwc_bf16: max_err={err_u:.6}");
        assert!(err_u == 0.0);

        // 4. NHWC -> RGB U8
        let rgb_nchw = Tensor::randn(0.0f32, 0.8, (1, 3, 32, 32), &dev)?.to_dtype(DType::BF16)?;
        let rgb_nhwc = rgb_nchw.permute([0, 2, 3, 1])?.contiguous()?;
        let (rw1, rh1, b1) = vae_nchw_to_rgb_u8(&rgb_nchw)?;
        let (rw2, rh2, b2) = vae_nhwc_to_rgb_u8(&rgb_nhwc)?;
        assert_eq!((rw1, rh1), (rw2, rh2));
        assert_eq!(b1, b2);
        println!("vae_nhwc_to_rgb_u8: exact match with NCHW variant");
        Ok(())
    }

    #[test]
    fn fused_mxfp8_ops_accuracy() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let mx_path = Path::new("/home/zkz098/ComfyUI/models/diffusion_models/MiaoMiao_RealSkin_Anima_mxfp8.safetensors");
        if !mx_path.exists() {
            println!("skipping fused_mxfp8_ops_accuracy: model not found");
            return Ok(());
        }
        let file = File::open(mx_path)?;
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let st = SafeTensors::deserialize(&mmap).unwrap();
        let eps = 1e-6f32;
        let (g, s, d) = (2usize, 150usize, 2048usize);

        let load_mx = |base: &str| -> Result<(Tensor, Tensor)> {
            let wv = st.tensor(&format!("{base}.weight")).unwrap();
            let sv = st.tensor(&format!("{base}.weight_scale")).unwrap();
            Ok((
                Tensor::from_raw_buffer(wv.data(), DType::U8, wv.shape(), &dev)?,
                Tensor::from_raw_buffer(sv.data(), DType::U8, sv.shape(), &dev)?,
            ))
        };

        let (wq, wqs) = load_mx("net.blocks.2.self_attn.q_proj")?;
        let x = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
        let y = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
        let mod_prev = Tensor::randn(0.0f32, 0.3, (g, 3 * d), &dev)?.to_dtype(DType::BF16)?;
        let mod_next = Tensor::randn(0.0f32, 0.3, (g, 3 * d), &dev)?.to_dtype(DType::BF16)?;

        // 1. adaln_mxfp8_linear_packed (fused keeps F32 before E4M3 quant, so minor BF16-round diff vs unfused)
        let norm_ref = fused_adaln_layernorm_packed_bf16(&x, &mod_next, eps)?;
        let y_ref = mxfp8_linear(&norm_ref, &wq, &wqs)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let y_got = adaln_mxfp8_linear_packed(&x, &mod_next, &wq, &wqs, eps, &[g, s])?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos_a = cosine_sim(&y_got, &y_ref);
        println!("adaln_mxfp8_linear_packed: cos={cos_a:.6}");
        assert!(cos_a > 0.9998, "adaln_mxfp8 cos={cos_a}");

        // 2. residual_gate_adaln_mxfp8_linear_packed
        let ref_x = fused_residual_gate_packed_bf16(&x, &y, &mod_prev)?;
        let ref_n2 = fused_adaln_layernorm_packed_bf16(&ref_x, &mod_next, eps)?;
        let ref_lin2 = mxfp8_linear(&ref_n2, &wq, &wqs)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let (got_x, got_lin2) = residual_gate_adaln_mxfp8_linear_packed(
            &x, &y, &mod_prev, &mod_next, &wq, &wqs, eps, &[g, s],
        )?;
        let cos_rx = cosine_sim(
            &got_x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            &ref_x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
        );
        let cos_rl = cosine_sim(
            &got_lin2.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?,
            &ref_lin2,
        );
        println!("residual_gate_adaln_mxfp8_linear_packed: cos_x={cos_rx:.6} cos_lin={cos_rl:.6}");
        assert!(cos_rx > 0.99999 && cos_rl > 0.9998);

        // 3. gelu_mxfp8_linear (using real MLP layer2 weight [2048, 8192])
        let (w2, w2s) = load_mx("net.blocks.2.mlp.layer2")?;
        let h = Tensor::randn(0.0f32, 1.0, (g * s, 8192), &dev)?.to_dtype(DType::BF16)?;
        let g_ref = mxfp8_linear(&h.gelu_erf()?, &w2, &w2s)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let g_got = gelu_mxfp8_linear(&h, &w2, &w2s)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos_g = cosine_sim(&g_got, &g_ref);
        println!("gelu_mxfp8_linear: cos={cos_g:.6}");
        assert!(cos_g > 0.9998, "gelu_mxfp8 cos={cos_g}");
        Ok(())
    }

    #[test]
    fn beta1_inplace_add_and_pinned_async_h2d() -> Result<()> {
        let _nvfp4_guard = lock_nvfp4_test();
        let dev = Device::new_cuda(0)?;
        // 1. Pinned host register + async non-blocking copy stream exact byte check
        let data: Vec<u8> = (0..(128 * 1024)).map(|i| (i * 37 + 13) as u8).collect();
        let t_cpu = Tensor::from_vec(data.clone(), (128 * 1024,), &Device::Cpu)?;
        let _pin = pin_cpu_tensor(&t_cpu).expect("pin_cpu_tensor should succeed on 128KiB host tensor");
        let t_gpu = copy_h2d_async_tensor(&t_cpu, &dev)?;
        copy_stream_commit()?;
        copy_stream_wait(&dev)?;
        let got = t_gpu.to_vec1::<u8>()?;
        assert_eq!(got, data, "pinned async H2D bytes mismatch");

        // 2. beta=1.0 in-place add on MXFP8 (real checkpoint weights, cache-miss + cache-hit)
        let mx_path = Path::new("/home/zkz098/ComfyUI/models/diffusion_models/MiaoMiao_RealSkin_Anima_mxfp8.safetensors");
        if mx_path.exists() {
            let file = File::open(mx_path)?;
            let mmap = unsafe { MmapOptions::new().map(&file)? };
            let st = SafeTensors::deserialize(&mmap)?;
            let load_mx = |base: &str| -> Result<(Tensor, Tensor)> {
                let wt = st.tensor(&format!("{base}.weight"))?;
                let sc = st.tensor(&format!("{base}.weight_scale"))?;
                let w = Tensor::from_raw_buffer(wt.data(), DType::U8, wt.shape(), &dev)?;
                let s = Tensor::from_raw_buffer(sc.data(), DType::U8, sc.shape(), &dev)?;
                Ok((w, s))
            };
            let (wq, wqs) = load_mx("net.blocks.2.self_attn.q_proj")?;
            let x = Tensor::randn(0.0f32, 1.0, (256, 2048), &dev)?.to_dtype(DType::BF16)?;
            let acc = Tensor::randn(0.0f32, 0.5, (256, 2048), &dev)?.to_dtype(DType::BF16)?;
            let ref_out = (mxfp8_linear(&x, &wq, &wqs)? + &acc)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for iter in 0..2 {
                let acc_mut = acc.copy()?;
                mxfp8_linear_add_inplace(&x, &wq, &wqs, &acc_mut)?;
                let got_out = acc_mut.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                let cos = cosine_sim(&got_out, &ref_out);
                println!("mxfp8_linear_add_inplace iter={iter}: cos={cos:.6}");
                assert!(cos > 0.9999, "mxfp8 beta=1.0 iter={iter} cos={cos}");
            }
        }

        // 3. beta=1.0 in-place add on NVFP4 (real checkpoint weights, cache-miss + cache-hit)
        let nv_path = Path::new("/home/zkz098/ComfyUI/models/diffusion_models/MiaoMiao RealSkin _Anima2.9b_v1_n_nvfp4.safetensors");
        if nv_path.exists() {
            let file = File::open(nv_path)?;
            let mmap = unsafe { MmapOptions::new().map(&file)? };
            let st = SafeTensors::deserialize(&mmap)?;
            let wt = st.tensor("net.blocks.2.self_attn.q_proj.weight")?;
            let sc = st.tensor("net.blocks.2.self_attn.q_proj.weight_scale")?;
            let s2t = st.tensor("net.blocks.2.self_attn.q_proj.weight_scale_2")?;
            let w = Tensor::from_raw_buffer(wt.data(), DType::U8, wt.shape(), &dev)?;
            let s = Tensor::from_raw_buffer(sc.data(), DType::U8, sc.shape(), &dev)?;
            let s2 = f32::from_le_bytes(s2t.data()[0..4].try_into().unwrap());
            let x = Tensor::randn(0.0f32, 1.0, (256, 2048), &dev)?.to_dtype(DType::BF16)?;
            let acc = Tensor::randn(0.0f32, 0.5, (256, 2048), &dev)?.to_dtype(DType::BF16)?;
            // Warm up delayed amax cache so reference and in-place beta=1.0 calls share the same scale.
            let _ = nvfp4_linear(&x, &w, &s, s2)?;
            let ref_out = (nvfp4_linear(&x, &w, &s, s2)? + &acc)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for iter in 0..2 {
                let acc_mut = acc.copy()?;
                nvfp4_linear_add_inplace(&x, &w, &s, s2, &acc_mut)?;
                let got_out = acc_mut.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                let cos = cosine_sim(&got_out, &ref_out);
                println!("nvfp4_linear_add_inplace iter={iter}: cos={cos:.6}");
                assert!(cos > 0.9999, "nvfp4 beta=1.0 iter={iter} cos={cos}");
            }
        }
        dev.synchronize()?;
        Ok(())
    }

    #[test]
    fn parallel_upload_and_mempool() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        cuda_mempool_set_threshold(u64::MAX)?;

        // Verify ParallelUploadPool uploads multi-chunk tensors byte-exactly across workers.
        let pool = ParallelUploadPool::new(4, 1024 * 1024)?;
        let n = 3 * 1024 * 1024 + 17;
        let data0: Vec<u8> = (0..n).map(|i| (i * 13 + 7) as u8).collect();
        let data1: Vec<u8> = (0..n).map(|i| (i * 29 + 3) as u8).collect();
        let (t0, p0) = ParallelUploadPool::alloc_uninit_tensor(DType::U8, &[n], &dev)?;
        let (t1, p1) = ParallelUploadPool::alloc_uninit_tensor(DType::U8, &[n], &dev)?;
        pool.mark_allocs(&dev)?;
        std::thread::scope(|s| -> Result<()> {
            let h0 = s.spawn(|| pool.upload_raw(0, p0, &data0));
            let h1 = s.spawn(|| pool.upload_raw(1, p1, &data1));
            h0.join().unwrap()?;
            h1.join().unwrap()?;
            Ok(())
        })?;
        pool.finish()?;
        drop(pool);

        assert_eq!(t0.to_vec1::<u8>()?, data0, "worker 0 upload mismatch");
        assert_eq!(t1.to_vec1::<u8>()?, data1, "worker 1 upload mismatch");
        drop(t0);
        drop(t1);
        cuda_mempool_trim(0)?;
        let (free, total) = cuda_mem_info()?;
        println!("parallel_upload_and_mempool ok: free={}/{} MiB", free / (1024 * 1024), total / (1024 * 1024));
        assert!(total > 0 && free > 0);
        Ok(())
    }

    #[test]
    fn vae_attn_d384_qkv_bf16_accuracy() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let scale = (384.0f64).powf(-0.5) as f32;
        for &hw in &[64usize, 100usize, 1024usize] {
            let qkv_f32 = Tensor::randn(0.0f32, 0.5, (1, hw, 1152), &dev)?;
            let qkv_bf16 = qkv_f32.to_dtype(DType::BF16)?;

            let got = vae_attn_d384_qkv_bf16(&qkv_bf16, scale)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let q = qkv_bf16.to_dtype(DType::F32)?.narrow(2, 0, 384)?.contiguous()?;
            let k = qkv_bf16.to_dtype(DType::F32)?.narrow(2, 384, 384)?.transpose(1, 2)?.contiguous()?;
            let v = qkv_bf16.to_dtype(DType::F32)?.narrow(2, 768, 384)?.contiguous()?;
            let scores = (q.matmul(&k)? * (scale as f64))?;
            let max_s = scores.max_keepdim(2)?;
            let exps = scores.broadcast_sub(&max_s)?.exp()?;
            let attn = exps.broadcast_div(&exps.sum_keepdim(2)?)?;
            let ref_out = attn.matmul(&v)?.flatten_all()?.to_vec1::<f32>()?;

            let cos = cosine_sim(&got, &ref_out);
            let max_err = got
                .iter()
                .zip(ref_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("vae_attn_d384_qkv_bf16 hw={hw}: cos={cos:.6} max_err={max_err:.5}");
            assert!(cos > 0.9999, "hw={hw} cos={cos}");
            assert!(max_err < 2e-2, "hw={hw} max_err={max_err}");
        }
        Ok(())
    }

    #[test]
    fn vae_tile_scatter_add_accuracy() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let (out_h, out_w, th, tw, feather) = (24usize, 24usize, 16usize, 16usize, 4usize);
        let accum = Tensor::zeros((1, out_h, out_w, 3), DType::F32, &dev)?;
        let wsum = Tensor::zeros((out_h, out_w), DType::F32, &dev)?;

        let mut ref_acc = vec![0.0f32; out_h * out_w * 3];
        let mut ref_w = vec![0.0f32; out_h * out_w];

        let coords = [(0usize, 0usize), (0, 8), (8, 0), (8, 8)];
        for (idx, &(gy, gx)) in coords.iter().enumerate() {
            let vals: Vec<f32> = (0..(th * tw * 3))
                .map(|i| (((i + idx * 17) % 101) as f32 / 50.0) - 1.0)
                .collect();
            let tile = Tensor::from_vec(vals.clone(), (1, th, tw, 3), &dev)?.to_dtype(DType::BF16)?;
            let tile_f = tile.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let (ht, hb, hl, hr) = (gy > 0, gy + th < out_h, gx > 0, gx + tw < out_w);
            vae_tile_scatter_add_nhwc_bf16(&tile, &accum, &wsum, gy, gx, feather, ht, hb, hl, hr)?;
            for dy in 0..th {
                let wy = if ht && dy < feather {
                    (dy as f32 + 0.5) / feather as f32
                } else if hb && dy >= th - feather {
                    ((th - 1 - dy) as f32 + 0.5) / feather as f32
                } else {
                    1.0
                };
                for dx in 0..tw {
                    let wx = if hl && dx < feather {
                        (dx as f32 + 0.5) / feather as f32
                    } else if hr && dx >= tw - feather {
                        ((tw - 1 - dx) as f32 + 0.5) / feather as f32
                    } else {
                        1.0
                    };
                    let w = wy * wx;
                    let src = (dy * tw + dx) * 3;
                    let px = (gy + dy) * out_w + (gx + dx);
                    ref_w[px] += w;
                    for c in 0..3 {
                        ref_acc[px * 3 + c] += tile_f[src + c] * w;
                    }
                }
            }
        }

        let (_, _, got_u8) = vae_accum_nhwc_f32_to_rgb_u8(&accum, &wsum)?;
        for px in 0..(out_h * out_w) {
            let iw = 1.0 / ref_w[px].max(1e-6);
            for c in 0..3 {
                let v = ((ref_acc[px * 3 + c] * iw + 1.0) * 0.5).clamp(0.0, 1.0);
                let exp = (v * 255.0).round() as i32;
                let diff = (got_u8[px * 3 + c] as i32 - exp).abs();
                assert!(diff <= 1, "px={px} c={c} got={} exp={exp}", got_u8[px * 3 + c]);
            }
        }
        Ok(())
    }
}
