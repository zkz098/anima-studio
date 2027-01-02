use anima_tensor::{DType, Error, Result, Tensor};

use super::{alloc_uninit, check_rc, require_cuda_contig, require_same_ctx};
use crate::cuda_impl::ffi::{
    anima_flash_attn_bf16, anima_sage2pp_bshd_bf16, anima_sage2pp_qkv_rope_bshd_bf16,
};

/// FlashAttention forward on BF16 BHSD `[B, H, Sq, D]` / `[B, H, Sk, D]`.
pub fn flash_attn_bf16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    let (b, h, sq, d) = q.dims4()?;
    let (bk, hk, sk, dk) = k.dims4()?;
    let (bv, hv, sv, dv) = v.dims4()?;
    if bk != b || bv != b || hk != h || hv != h || sv != sk || dk != d || dv != d {
        return Err(Error::ShapeMismatch(format!(
            "flash_attn_bf16 shape mismatch: q={:?}, k={:?}, v={:?}",
            q.dims(),
            k.dims(),
            v.dims()
        )));
    }
    let ctx = require_cuda_contig(q, DType::BF16, "q")?;
    require_cuda_contig(k, DType::BF16, "k")?;
    require_cuda_contig(v, DType::BF16, "v")?;
    require_same_ctx(ctx, k, "k")?;
    require_same_ctx(ctx, v, "v")?;

    let out = alloc_uninit(ctx, (b, h, sq, d), DType::BF16)?;
    // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
    let rc = unsafe {
        anima_flash_attn_bf16(
            q.cuda_ptr()?,
            k.cuda_ptr()?,
            v.cuda_ptr()?,
            out.cuda_mut_ptr()?,
            b as i32,
            h as i32,
            sq as i32,
            sk as i32,
            d as i32,
            scale,
            i32::from(is_causal),
            ctx.compute_stream(),
        )
    };
    check_rc("anima_flash_attn_bf16", rc)?;
    Ok(out)
}

/// SageAttention2++ forward on BF16 BSHD `[B, Sq, H, D]` / `[B, Sk, H_k, D]` with optional strided V.
#[allow(clippy::too_many_arguments)]
pub fn sage2pp_bshd_bf16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    v_row_stride: usize,
    v_col_offset: usize,
    sm_scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    let (b, sq, h, d) = q.dims4()?;
    let (bk, sk, h_k, dk) = k.dims4()?;
    if bk != b || dk != d || h_k == 0 || !h.is_multiple_of(h_k) || (d != 64 && d != 128) {
        return Err(Error::ShapeMismatch(format!(
            "sage2pp_bshd_bf16 invalid shapes: q={:?}, k={:?}, v={:?}",
            q.dims(),
            k.dims(),
            v.dims()
        )));
    }
    let ctx = require_cuda_contig(q, DType::BF16, "q")?;
    require_cuda_contig(k, DType::BF16, "k")?;
    require_cuda_contig(v, DType::BF16, "v")?;
    require_same_ctx(ctx, k, "k")?;
    require_same_ctx(ctx, v, "v")?;

    let out = alloc_uninit(ctx, (b, sq, h, d), DType::BF16)?;
    // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
    let rc = unsafe {
        anima_sage2pp_bshd_bf16(
            q.cuda_ptr()?,
            k.cuda_ptr()?,
            v.cuda_ptr()?,
            out.cuda_mut_ptr()?,
            b as i32,
            sq as i32,
            sk as i32,
            h as i32,
            h_k as i32,
            d as i32,
            v_row_stride as i32,
            v_col_offset as i32,
            sm_scale,
            i32::from(is_causal),
            ctx.compute_stream(),
        )
    };
    check_rc("anima_sage2pp_bshd_bf16", rc)?;
    Ok(out)
}

/// Fused QK RMSNorm + 3D RoPE + SageAttention2++ on packed BF16 QKV `[B, S, 3 * H * D]`.
#[allow(clippy::too_many_arguments)]
pub fn sage2pp_qkv_rope_bshd_bf16(
    qkv: &Tensor,
    q_norm_w: &Tensor,
    k_norm_w: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    h: usize,
    d: usize,
    eps: f32,
    sm_scale: f32,
) -> Result<Tensor> {
    let (b, s, qkv_dim) = qkv.dims3()?;
    if qkv_dim != 3 * h * d {
        return Err(Error::ShapeMismatch(format!(
            "sage2pp_qkv_rope_bshd_bf16 expected qkv last dim {}, got {qkv_dim}",
            3 * h * d
        )));
    }
    if q_norm_w.elem_count() != d || k_norm_w.elem_count() != d {
        return Err(Error::ShapeMismatch(format!(
            "q/k norm weights must have length {d}"
        )));
    }
    let ctx = require_cuda_contig(qkv, DType::BF16, "qkv")?;
    require_cuda_contig(q_norm_w, DType::BF16, "q_norm_w")?;
    require_cuda_contig(k_norm_w, DType::BF16, "k_norm_w")?;
    require_cuda_contig(cos, DType::F32, "cos")?;
    require_cuda_contig(sin, DType::F32, "sin")?;
    require_same_ctx(ctx, q_norm_w, "q_norm_w")?;
    require_same_ctx(ctx, k_norm_w, "k_norm_w")?;
    require_same_ctx(ctx, cos, "cos")?;
    require_same_ctx(ctx, sin, "sin")?;

    let out = alloc_uninit(ctx, (b, s, h, d), DType::BF16)?;
    // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
    let rc = unsafe {
        anima_sage2pp_qkv_rope_bshd_bf16(
            qkv.cuda_ptr()?,
            q_norm_w.cuda_ptr()?,
            k_norm_w.cuda_ptr()?,
            cos.cuda_ptr()?,
            sin.cuda_ptr()?,
            out.cuda_mut_ptr()?,
            b as i32,
            s as i32,
            h as i32,
            d as i32,
            eps,
            sm_scale,
            ctx.compute_stream(),
        )
    };
    check_rc("anima_sage2pp_qkv_rope_bshd_bf16", rc)?;
    Ok(out)
}
