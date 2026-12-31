use std::ffi::c_void;

unsafe extern "C" {
    pub(super) fn anima_mxfp8_linear_bf16(
        x_bf16: *const c_void,
        w_fp8: *const c_void,
        w_scale_blocked: *const c_void,
        y_bf16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub(super) fn anima_nvfp4_linear_bf16(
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

    pub(super) fn anima_flash_attn_bf16(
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

    pub(super) fn anima_fa2_bf16(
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

    pub(super) fn anima_cuda_graph_begin_capture(stream: *mut c_void) -> i32;
    pub(super) fn anima_cuda_graph_end_capture(stream: *mut c_void, out_exec: *mut *mut c_void) -> i32;
    pub(super) fn anima_cuda_graph_abort_capture(stream: *mut c_void) -> i32;
    pub(super) fn anima_cuda_graph_launch(exec: *mut c_void, stream: *mut c_void) -> i32;
    pub(super) fn anima_cuda_graph_destroy(exec: *mut c_void) -> i32;
    pub(super) fn anima_cuda_memcpy_dtod_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    pub(super) fn anima_cuda_stream_sync(stream: *mut c_void) -> i32;

    pub(super) fn anima_fused_rmsnorm_bf16(
        x: *const c_void,
        w: *const c_void,
        out: *mut c_void,
        rows: i32,
        d: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    pub(super) fn anima_fused_adaln_layernorm_bf16(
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

    pub(super) fn anima_fused_adaln_layernorm_packed_bf16(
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

    pub(super) fn anima_fused_rope_3d_bshd_bf16(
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

    pub(super) fn anima_fused_residual_gate_bf16(
        x: *const c_void,
        y: *const c_void,
        gate: *const c_void,
        out: *mut c_void,
        g: i32,
        s: i32,
        d: i32,
        stream: *mut c_void,
    ) -> i32;

    pub(super) fn anima_fused_residual_gate_packed_bf16(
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

    pub(super) fn anima_adaln_quantize_nvfp4_bf16(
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

    pub(super) fn anima_nvfp4_linear_prequant_bf16(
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

    pub(super) fn anima_fused_rmsnorm_rope_3d_bshd_bf16(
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

    pub(super) fn anima_gelu_nvfp4_linear_bf16(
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

    pub(super) fn anima_adaln_nvfp4_linear_bf16(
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

    pub(super) fn anima_adaln_nvfp4_linear_packed_bf16(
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

    pub(super) fn anima_adaln_nvfp4_qkv_bf16(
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

    pub(super) fn anima_adaln_nvfp4_qkv_packed_bf16(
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

    pub(super) fn anima_sage2pp_bshd_bf16(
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

    pub(super) fn anima_fused_channel_rmsnorm_bf16(
        x: *const c_void,
        gamma: *const c_void,
        out: *mut c_void,
        b: i32,
        c: i32,
        hw: i32,
        apply_silu: i32,
        stream: *mut c_void,
    ) -> i32;

    pub(super) fn anima_residual_gate_adaln_layernorm_packed_bf16(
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

    pub(super) fn anima_residual_gate_adaln_nvfp4_linear_packed_bf16(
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

    pub(super) fn anima_vae_nchw_to_rgb_u8(
        in_nchw_bf16: *const c_void,
        out_nhwc_u8: *mut c_void,
        b: i32,
        h: i32,
        w: i32,
        stream: *mut c_void,
    ) -> i32;

    pub(super) fn anima_rescale_fp8_e4m3_u8(
        in_u8: *const c_void,
        out_u8: *mut c_void,
        ratio: f32,
        n: usize,
        stream: *mut c_void,
    ) -> i32;

    pub(super) fn anima_rel_l1_diff_bf16(
        a: *const c_void,
        b: *const c_void,
        out_pair_host: *mut f32,
        n: usize,
        stream: *mut c_void,
    ) -> i32;

    pub(super) fn anima_sub_into_bf16(
        a: *const c_void,
        b: *const c_void,
        out: *mut c_void,
        n: usize,
        stream: *mut c_void,
    ) -> i32;

    pub(super) fn anima_add_into_bf16(
        a: *const c_void,
        b: *const c_void,
        out: *mut c_void,
        n: usize,
        stream: *mut c_void,
    ) -> i32;

    pub(super) fn anima_cudnn_available() -> i32;

    pub(super) fn anima_cudnn_conv2d_nhwc_bf16(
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

    pub(super) fn anima_fused_nhwc_rmsnorm_bf16(
        x: *const c_void,
        gamma: *const c_void,
        out: *mut c_void,
        b_hw: i32,
        c: i32,
        apply_silu: i32,
        stream: *mut c_void,
    ) -> i32;

    pub(super) fn anima_upsample_nearest2d_nhwc_bf16(
        x: *const c_void,
        out: *mut c_void,
        b: i32,
        h: i32,
        w: i32,
        c: i32,
        stream: *mut c_void,
    ) -> i32;

    pub(super) fn anima_vae_nhwc_to_rgb_u8(
        in_nhwc_bf16: *const c_void,
        out_nhwc_u8: *mut c_void,
        b: i32,
        h: i32,
        w: i32,
        stream: *mut c_void,
    ) -> i32;

    pub(super) fn anima_gelu_mxfp8_linear_bf16(
        x_bf16: *const c_void,
        w_fp8: *const c_void,
        w_scale_blocked: *const c_void,
        y_bf16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub(super) fn anima_adaln_mxfp8_linear_packed_bf16(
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

    pub(super) fn anima_residual_gate_adaln_mxfp8_linear_packed_bf16(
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

    pub(super) fn anima_mxfp8_linear_add_bf16(
        x_bf16: *const c_void,
        w_fp8: *const c_void,
        w_scale_blocked: *const c_void,
        y_inout_bf16: *mut c_void,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;

    pub(super) fn anima_nvfp4_linear_add_bf16(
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

    pub(super) fn anima_cuda_host_register(ptr: *mut c_void, bytes: usize) -> i32;
    pub(super) fn anima_cuda_host_unregister(ptr: *mut c_void) -> i32;
    pub(super) fn anima_cuda_copy_h2d_async(
        dst_dev: *mut c_void,
        src_host: *const c_void,
        bytes: usize,
        compute_stream: *mut c_void,
    ) -> i32;
    pub(super) fn anima_cuda_copy_stream_commit() -> i32;
    pub(super) fn anima_cuda_copy_stream_wait(compute_stream: *mut c_void) -> i32;

    pub(super) fn anima_cuda_mem_info(free_bytes: *mut usize, total_bytes: *mut usize) -> i32;
    pub(super) fn anima_cuda_mempool_set_threshold(threshold: u64) -> i32;
    pub(super) fn anima_cuda_mempool_trim(min_bytes_to_keep: usize) -> i32;
    pub(super) fn anima_madvise_willneed(ptr: *const c_void, len: usize) -> i32;
    pub(super) fn anima_upload_pool_create(n_workers: i32, stage_bytes: usize) -> *mut c_void;
    pub(super) fn anima_upload_pool_mark_allocs(pool: *mut c_void, compute_stream: *mut c_void) -> i32;
    pub(super) fn anima_upload_pool_copy_h2d(
        pool: *mut c_void,
        worker_id: i32,
        dst_dev: *mut c_void,
        src_host: *const c_void,
        bytes: usize,
    ) -> i32;
    pub(super) fn anima_upload_pool_sync(pool: *mut c_void) -> i32;
    pub(super) fn anima_upload_pool_destroy(pool: *mut c_void);

    pub(super) fn anima_cuda_slot_mark_done(slot: i32, compute_stream: *mut c_void) -> i32;
    pub(super) fn anima_cuda_copy_h2d_slot_async(
        slot: i32,
        wait_slot_event: i32,
        dst_dev: *mut c_void,
        src_host: *const c_void,
        bytes: usize,
    ) -> i32;

    pub(super) fn anima_sage2pp_qkv_rope_bshd_bf16(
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

    pub(super) fn anima_copy_broadcast_b2_bf16(
        dst_b2: *mut c_void,
        src_b1: *const c_void,
        n_elems: usize,
        stream: *mut c_void,
    ) -> i32;
    pub(super) fn anima_fill_scalar_bf16(
        dst: *mut c_void,
        val: f32,
        count: i32,
        stream: *mut c_void,
    ) -> i32;
    pub(super) fn anima_cfg_euler_step_bf16(
        x_inout: *mut c_void,
        v_b: *const c_void,
        batch: i32,
        cfg: f32,
        dt: f32,
        n_elems: usize,
        stream: *mut c_void,
    ) -> i32;
    pub(super) fn anima_cfg_dpmpp2m_step_bf16(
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

    pub(super) fn anima_fbcache_cond_graph_create_root(
        out_ctx: *mut *mut c_void,
        out_head_graph: *mut *mut c_void,
        out_tail_graph: *mut *mut c_void,
    ) -> i32;
    pub(super) fn anima_fbcache_cond_graph_add_topology(
        ctx: *mut c_void,
        head_graph: *mut c_void,
        tail_graph: *mut c_void,
        out_body_graph: *mut *mut c_void,
        out_skip_graph: *mut *mut c_void,
        s_r0: *const c_void,
        prev_r0: *const c_void,
        r0_elems: usize,
    ) -> i32;
    pub(super) fn anima_fbcache_cond_graph_begin_child(
        stream: *mut c_void,
        child_graph: *mut c_void,
    ) -> i32;
    pub(super) fn anima_fbcache_cond_graph_end_child(stream: *mut c_void) -> i32;
    pub(super) fn anima_fbcache_cond_graph_instantiate(ctx: *mut c_void) -> i32;
    pub(super) fn anima_fbcache_cond_graph_set_params(
        ctx: *mut c_void,
        eligible: i32,
        max_skips: i32,
        threshold: f32,
        reset_state: i32,
        seed_has_cache: i32,
        stream: *mut c_void,
    ) -> i32;
    pub(super) fn anima_fbcache_cond_graph_launch(ctx: *mut c_void, stream: *mut c_void) -> i32;
    pub(super) fn anima_fbcache_cond_graph_read_stats(
        ctx: *mut c_void,
        out_hits: *mut i32,
        out_evals: *mut i32,
        stream: *mut c_void,
    ) -> i32;
    pub(super) fn anima_fbcache_cond_graph_destroy(ctx: *mut c_void);
    pub(super) fn anima_nvfp4_clear_delayed_amax_cache();

    pub(super) fn anima_vae_tile_scatter_add_nhwc_bf16(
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
    pub(super) fn anima_vae_accum_nhwc_f32_to_rgb_u8(
        accum_nhwc: *const c_void,
        weight_sum: *const c_void,
        out_u8: *mut c_void,
        h: i32,
        w: i32,
        stream: *mut c_void,
    ) -> i32;
    pub(super) fn anima_vae_accum_nhwc_f32_to_image_f32(
        accum_nhwc: *mut c_void,
        weight_sum: *const c_void,
        b: i32,
        h: i32,
        w: i32,
        stream: *mut c_void,
    ) -> i32;
    pub(super) fn anima_vae_attn_d384_qkv_bf16(
        qkv_ptr: *const c_void,
        out_ptr: *mut c_void,
        b: i32,
        hw: i32,
        scale: f32,
        stream: *mut c_void,
    ) -> i32;
}

#[doc(hidden)]
pub fn clear_nvfp4_delayed_amax_cache() {
    // SAFETY: clears the process-global delayed-amax cache map; caller serializes test access.
    unsafe { anima_nvfp4_clear_delayed_amax_cache() };
}

