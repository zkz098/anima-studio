use anima_tensor::{DType, Device, Error, Result, Tensor};

#[cfg(feature = "cuda")]
use super::{alloc_uninit, check_rc, require_cuda_contig, require_same_ctx};
use super::{require_contig, require_dtype, require_same_device};
#[cfg(feature = "cuda")]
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
    let (b, h, _sq, d) = q.dims4()?;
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
    let dev = q.device();
    require_dtype(q, DType::BF16, "q")?;
    require_dtype(k, DType::BF16, "k")?;
    require_dtype(v, DType::BF16, "v")?;
    require_contig(q, "q")?;
    require_contig(k, "k")?;
    require_contig(v, "v")?;
    require_same_device(&dev, k, "k")?;
    require_same_device(&dev, v, "v")?;

    match dev {
        Device::Cpu => crate::cpu_ops::attention::flash_attn_bf16(q, k, v, scale, is_causal),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let (b, h, sq, d) = q.dims4()?;
            let out = alloc_uninit(&ctx, (b, h, sq, d), DType::BF16)?;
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
    }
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
    let (b, _sq, h, d) = q.dims4()?;
    let (bk, _sk, h_k, dk) = k.dims4()?;
    if bk != b || dk != d || h_k == 0 || !h.is_multiple_of(h_k) || (d != 64 && d != 128) {
        return Err(Error::ShapeMismatch(format!(
            "sage2pp_bshd_bf16 invalid shapes: q={:?}, k={:?}, v={:?}",
            q.dims(),
            k.dims(),
            v.dims()
        )));
    }
    let dev = q.device();
    require_dtype(q, DType::BF16, "q")?;
    require_dtype(k, DType::BF16, "k")?;
    require_dtype(v, DType::BF16, "v")?;
    require_contig(q, "q")?;
    require_contig(k, "k")?;
    require_contig(v, "v")?;
    require_same_device(&dev, k, "k")?;
    require_same_device(&dev, v, "v")?;

    match dev {
        Device::Cpu => crate::cpu_ops::attention::attn_bshd_bf16(
            q,
            k,
            v,
            v_row_stride,
            v_col_offset,
            sm_scale,
            is_causal,
        ),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let (b, sq, h, d) = q.dims4()?;
            let (_, sk, h_k, _) = k.dims4()?;
            let out = alloc_uninit(&ctx, (b, sq, h, d), DType::BF16)?;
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
    }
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
    let (_b, _s, qkv_dim) = qkv.dims3()?;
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
    let dev = qkv.device();
    require_dtype(qkv, DType::BF16, "qkv")?;
    require_dtype(q_norm_w, DType::BF16, "q_norm_w")?;
    require_dtype(k_norm_w, DType::BF16, "k_norm_w")?;
    require_dtype(cos, DType::BF16, "cos")?;
    require_dtype(sin, DType::BF16, "sin")?;
    require_contig(qkv, "qkv")?;
    require_contig(q_norm_w, "q_norm_w")?;
    require_contig(k_norm_w, "k_norm_w")?;
    require_contig(cos, "cos")?;
    require_contig(sin, "sin")?;
    require_same_device(&dev, q_norm_w, "q_norm_w")?;
    require_same_device(&dev, k_norm_w, "k_norm_w")?;
    require_same_device(&dev, cos, "cos")?;
    require_same_device(&dev, sin, "sin")?;

    match dev {
        Device::Cpu => crate::cpu_ops::attention::sage2pp_qkv_rope_bshd_bf16(
            qkv, q_norm_w, k_norm_w, cos, sin, h, d, eps, sm_scale,
        ),
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => {
            let (b, s, _) = qkv.dims3()?;
            let ctx = require_cuda_contig(qkv, DType::BF16, "qkv")?;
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
    }
}

fn flash_attn_bshd_fallback(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    sm_scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    let (_b, _sq, h, _d) = q.dims4()?;
    let (_bk, _sk, h_k, _dk) = k.dims4()?;
    if h != h_k {
        return Err(Error::ShapeMismatch(format!(
            "flash_attn_bf16 fallback requires h == h_k, got {h} vs {h_k}"
        )));
    }
    let qt = q.transpose(1, 2)?.contiguous()?;
    let kt = k.transpose(1, 2)?.contiguous()?;
    let vt = v.transpose(1, 2)?.contiguous()?;
    flash_attn_bf16(&qt, &kt, &vt, sm_scale, is_causal)?
        .transpose(1, 2)?
        .contiguous()
}

/// BSHD attention dispatcher selecting SageAttention2++ on CUDA or tiled SDPA on CPU.
pub fn attn_bshd_auto(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    sm_scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    let (_b, _sq, h, d) = q.dims4()?;
    let (_bk, _sk, h_k, _dk) = k.dims4()?;
    if q.device().is_cpu() {
        require_dtype(q, DType::BF16, "q")?;
        require_dtype(k, DType::BF16, "k")?;
        require_dtype(v, DType::BF16, "v")?;
        require_contig(q, "q")?;
        require_contig(k, "k")?;
        require_contig(v, "v")?;
        require_same_device(&q.device(), k, "k")?;
        require_same_device(&q.device(), v, "v")?;
        if h_k == 0 || !h.is_multiple_of(h_k) {
            return Err(Error::ShapeMismatch(format!(
                "attn_bshd_auto invalid head counts: h={h}, h_k={h_k}"
            )));
        }
        return crate::cpu_ops::attention::attn_bshd_bf16(q, k, v, h_k * d, 0, sm_scale, is_causal);
    }
    if crate::selected_attn_backend() == crate::AttnBackend::Sage
        && (d == 64 || d == 128)
        && h_k > 0
        && h.is_multiple_of(h_k)
        && q.dtype() == DType::BF16
    {
        return sage2pp_bshd_bf16(q, k, v, h_k * d, 0, sm_scale, is_causal);
    }
    flash_attn_bshd_fallback(q, k, v, sm_scale, is_causal)
}

/// BSHD attention dispatcher with strided V (`v_packed` shaped `[B, Sk, >= v_col_offset + H_k*D]`).
pub fn attn_bshd_strided_v_auto(
    q: &Tensor,
    k: &Tensor,
    v_packed: &Tensor,
    v_row_stride: usize,
    v_col_offset: usize,
    sm_scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    let (_b, _sq, h, d) = q.dims4()?;
    let (bk, sk, h_k, dk) = k.dims4()?;
    if q.device().is_cpu() {
        require_dtype(q, DType::BF16, "q")?;
        require_dtype(k, DType::BF16, "k")?;
        require_dtype(v_packed, DType::BF16, "v_packed")?;
        require_contig(q, "q")?;
        require_contig(k, "k")?;
        require_contig(v_packed, "v_packed")?;
        require_same_device(&q.device(), k, "k")?;
        require_same_device(&q.device(), v_packed, "v_packed")?;
        if h_k == 0 || !h.is_multiple_of(h_k) {
            return Err(Error::ShapeMismatch(format!(
                "attn_bshd_strided_v_auto invalid head counts: h={h}, h_k={h_k}"
            )));
        }
        return crate::cpu_ops::attention::attn_bshd_bf16(
            q,
            k,
            v_packed,
            v_row_stride,
            v_col_offset,
            sm_scale,
            is_causal,
        );
    }
    if crate::selected_attn_backend() == crate::AttnBackend::Sage
        && (d == 64 || d == 128)
        && h_k > 0
        && h.is_multiple_of(h_k)
        && q.dtype() == DType::BF16
    {
        return sage2pp_bshd_bf16(
            q,
            k,
            v_packed,
            v_row_stride,
            v_col_offset,
            sm_scale,
            is_causal,
        );
    }
    let v = v_packed
        .narrow(2, v_col_offset, h_k * dk)?
        .contiguous()?
        .reshape((bk, sk, h_k, dk))?;
    flash_attn_bshd_fallback(q, k, &v, sm_scale, is_causal)
}
