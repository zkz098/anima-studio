mod api_dit_fused;
mod api_fused;
mod api_quantize;
mod api_sampler;
mod api_vae_nhwc;
#[cfg(feature = "cuda")]
mod cuda_impl;
#[cfg(feature = "cuda")]
pub mod native;
#[cfg(not(feature = "cuda"))]
pub mod native_stubs;
#[cfg(not(feature = "cuda"))]
pub use self::native_stubs as native;

use candle_core::{DType, Result, Tensor};

pub use self::api_dit_fused::*;
pub use self::api_fused::*;
pub use self::api_quantize::*;
pub use self::api_sampler::*;
pub use self::api_vae_nhwc::*;

#[cfg(feature = "cuda")]
pub use cuda_impl::{
    CudaGraphExec, FbCacheCondGraph, ParallelUploadPool, PinnedHostGuard, RelL1Probe,
    capture_cuda_graph, copy_tensor_inplace, launch_cuda_graph,
};

pub fn cutile_fa_aot_supported(dev: &candle_core::Device) -> bool {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::cutile_fa_aot_supported(dev)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = dev;
        false
    }
}

pub fn cutile_fa_aot_bhsd_bf16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::cutile_fa_aot_bhsd_bf16(q, k, v, scale, is_causal)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, scale, is_causal);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn cutile_fa_aot_bshd_bf16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::cutile_fa_aot_bshd_bf16(q, k, v, scale, is_causal)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, scale, is_causal);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn cutile_fa_aot_bshd_strided_v_bf16(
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
        cuda_impl::cutile_fa_aot_bshd_strided_v_bf16(
            q,
            k,
            v_packed,
            v_row_stride,
            v_col_offset,
            scale,
            is_causal,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v_packed, v_row_stride, v_col_offset, scale, is_causal);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[cfg(feature = "cutile")]
pub use cuda_impl::{
    AotFmhaBshdModule, compile_fmha_bhsd_aot_cubin, compile_fmha_bhsd_aot_cubin_for_host,
    compile_fmha_bshd_aot_cubin, compile_fmha_bshd_aot_cubin_for_host, cutile_flash_attn_bf16,
    cutile_flash_attn_bf16_into, cutile_flash_attn_bf16_tuned_into, cutile_flash_attn_bshd_bf16,
    cutile_flash_attn_bshd_bf16_into, cutile_flash_attn_bshd_strided_v_bf16,
    cutile_flash_attn_bshd_strided_v_bf16_into, cutile_rmsnorm_bf16, cutile_rmsnorm_bf16_into,
    cutile_rmsnorm_bf16_tuned_into, cutile_vae_attn_d384_qkv_bf16,
    cutile_vae_attn_d384_qkv_bf16_into, cutile_vae_attn_d384_qkv_bf16_tuned_into,
};

pub fn dequant_int8_rowwise_bf16(w_u8: &Tensor, scale_f32: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::dequant_int8_rowwise_bf16(w_u8, scale_f32)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (w_u8, scale_f32);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn clear_nvfp4_delayed_amax_cache() {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::clear_nvfp4_delayed_amax_cache();
    }
}

pub fn release_cuda_scratch() {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::release_cuda_scratch();
    }
}

pub fn cuda_mempool_set_threshold(threshold: u64) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::cuda_mempool_set_threshold(threshold)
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
        cuda_impl::cuda_mempool_trim(min_bytes_to_keep)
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
        cuda_impl::pin_cpu_tensor(t)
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
        cuda_impl::copy_h2d_async_tensor(t, gpu)
    }
    #[cfg(not(feature = "cuda"))]
    {
        t.to_device(gpu)
    }
}

pub fn copy_stream_commit() -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::copy_stream_commit()
    }
    #[cfg(not(feature = "cuda"))]
    {
        Ok(())
    }
}

pub fn copy_stream_wait(gpu: &candle_core::Device) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::copy_stream_wait(gpu)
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
        cuda_impl::slot_mark_done(slot, gpu)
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
        cuda_impl::copy_h2d_slot_async_into(slot, wait_slot_event, dst_gpu, src_cpu)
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
        cuda_impl::copy_broadcast_b2_bf16(dst_b2, src_b1)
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
        cuda_impl::fill_scalar_bf16(dst, val)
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
        cuda_impl::cfg_euler_step_bf16(x_inout, v_b, batch, cfg, dt)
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
        cuda_impl::cfg_dpmpp2m_step_bf16(
            x_inout,
            v_b,
            prev_x0_inout,
            has_prev,
            batch,
            cfg,
            sigma,
            ratio,
            corr_coeff,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x_inout,
            v_b,
            prev_x0_inout,
            has_prev,
            batch,
            cfg,
            sigma,
            ratio,
            corr_coeff,
        );
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fill_scalar_f32(dst: &Tensor, val: f32) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::fill_scalar_f32(dst, val)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dst, val);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn copy_f32_to_bf16(dst_bf16: &Tensor, src_f32: &Tensor) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::copy_f32_to_bf16(dst_bf16, src_f32)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dst_bf16, src_f32);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn copy_f32_to_b2_bf16(dst_b2_bf16: &Tensor, src_b1_f32: &Tensor) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::copy_f32_to_b2_bf16(dst_b2_bf16, src_b1_f32)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dst_b2_bf16, src_b1_f32);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn cfg_euler_step_f32(
    x_f32_inout: &Tensor,
    v_b_bf16: &Tensor,
    batch: usize,
    cfg: f32,
    dt: f32,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::cfg_euler_step_f32(x_f32_inout, v_b_bf16, batch, cfg, dt)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x_f32_inout, v_b_bf16, batch, cfg, dt);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cfg_dpmpp2m_step_f32(
    x_f32_inout: &Tensor,
    v_b_bf16: &Tensor,
    prev_x0_f32_inout: &Tensor,
    has_prev: bool,
    batch: usize,
    cfg: f32,
    sigma: f32,
    ratio: f32,
    corr_coeff: f32,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::cfg_dpmpp2m_step_f32(
            x_f32_inout,
            v_b_bf16,
            prev_x0_f32_inout,
            has_prev,
            batch,
            cfg,
            sigma,
            ratio,
            corr_coeff,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x_f32_inout,
            v_b_bf16,
            prev_x0_f32_inout,
            has_prev,
            batch,
            cfg,
            sigma,
            ratio,
            corr_coeff,
        );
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
        cuda_impl::sage2pp_qkv_rope_bshd_bf16(
            qkv, q_norm_w, k_norm_w, cos, sin, b, s, h, d, eps, sm_scale,
        )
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
        cuda_impl::mxfp8_linear_add_inplace(x, w_fp8, w_scale_blocked, y_inout)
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
        cuda_impl::nvfp4_linear_add_inplace(x, w_fp4, w_scale_blocked, w_scale_2, y_inout)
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
        cuda_impl::cuda_mem_info()
    }
    #[cfg(not(feature = "cuda"))]
    {
        Ok((0, 0))
    }
}

pub fn mxfp8_linear(x: &Tensor, w_fp8: &Tensor, w_scale_blocked: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::mxfp8_linear(x, w_fp8, w_scale_blocked)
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
        cuda_impl::nvfp4_linear(x, w_fp4, w_scale_blocked, w_scale_2)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, w_fp4, w_scale_blocked, w_scale_2);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

/// Selectable BF16 attention backend controlled via `ANIMA_ATTN=sage|fa2|cutile|wmma|sdpa`
/// (or legacy `ANIMA_DISABLE_FLASH_ATTN=1` -> `Sdpa`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnBackend {
    Sage,
    Fa2,
    CutileAot,
    Wmma,
    Sdpa,
}

static ATTN_BACKEND_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub fn set_attn_backend_override(backend: Option<AttnBackend>) {
    let code = match backend {
        None => 0,
        Some(AttnBackend::Sage) => 1,
        Some(AttnBackend::Fa2) => 2,
        Some(AttnBackend::CutileAot) => 3,
        Some(AttnBackend::Wmma) => 4,
        Some(AttnBackend::Sdpa) => 5,
    };
    ATTN_BACKEND_OVERRIDE.store(code, std::sync::atomic::Ordering::Relaxed);
}

pub fn attn_backend_override() -> Option<AttnBackend> {
    match ATTN_BACKEND_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Some(AttnBackend::Sage),
        2 => Some(AttnBackend::Fa2),
        3 => Some(AttnBackend::CutileAot),
        4 => Some(AttnBackend::Wmma),
        5 => Some(AttnBackend::Sdpa),
        _ => None,
    }
}

pub fn selected_attn_backend() -> AttnBackend {
    if let Some(backend) = attn_backend_override() {
        return backend;
    }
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
        "cutile" | "cutile_aot" | "cutile-aot" => AttnBackend::CutileAot,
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
        cuda_impl::flash_attn_bf16(q, k, v, scale, is_causal)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, scale, is_causal);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

/// FlashAttention-2 equivalent (BF16: D=64/128, causal/non-causal) accepting contiguous
/// `[B, H, S, D]` tensors directly. Dispatches to zero-dep AOT `cutile` cubins on `sm_120`,
/// with WMMA fallback on other GPU architectures.
pub fn flash_attn_fa2(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::flash_attn_fa2_bf16(q, k, v, scale, is_causal)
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
        AttnBackend::CutileAot if cutile_fa_aot_supported(q.device()) => {
            cutile_fa_aot_bhsd_bf16(q, k, v, scale, is_causal)
        }
        AttnBackend::Sage | AttnBackend::Fa2 | AttnBackend::CutileAot => {
            flash_attn_fa2(q, k, v, scale, is_causal)
        }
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

/// Returns true when a `[B, S, H, D]` tensor should dispatch to BSHD Sage2++ / FA2 / CutileAot.
pub fn supports_flash_attn_bshd(q: &Tensor) -> bool {
    cfg!(feature = "cuda")
        && matches!(
            selected_attn_backend(),
            AttnBackend::Sage | AttnBackend::Fa2 | AttnBackend::CutileAot
        )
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
        cuda_impl::sage2pp_bshd_bf16(q, k, v, scale, is_causal)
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
        cuda_impl::sage2pp_bshd_strided_v_bf16(
            q,
            k,
            v_packed,
            v_row_stride,
            v_col_offset,
            scale,
            is_causal,
        )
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
    let backend = selected_attn_backend();
    if backend == AttnBackend::CutileAot && cutile_fa_aot_supported(q.device()) {
        cutile_fa_aot_bshd_bf16(q, k, v, scale, is_causal)
    } else if backend == AttnBackend::Sage && sq >= 2048 && sk >= 2048 {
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
    let backend = selected_attn_backend();
    if backend == AttnBackend::CutileAot && cutile_fa_aot_supported(q.device()) {
        cutile_fa_aot_bshd_strided_v_bf16(
            q,
            k,
            v_packed,
            v_row_stride,
            v_col_offset,
            scale,
            is_causal,
        )
    } else if backend == AttnBackend::Sage && sq >= 2048 && sk >= 2048 {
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

mod moss_api;

pub use self::moss_api::*;

/// Zero-transpose FlashAttention operating directly on `[B, S, H, D]` BF16 tensors.
/// Dispatches to zero-dep AOT `cutile` cubins on `sm_120`, with WMMA fallback on other GPUs.
pub fn flash_attn_fa2_bshd(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::flash_attn_fa2_bshd(q, k, v, scale, is_causal)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, scale, is_causal);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}
