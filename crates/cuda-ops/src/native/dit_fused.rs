use anima_tensor::{DType, Error, Result, Shape, Tensor};

use super::{alloc_uninit, alloc_uninit_padded, check_rc, require_cuda_contig, require_same_ctx};
use crate::cuda_impl::ffi::{
    anima_fused_rmsnorm_rope_interleaved_bshd_bf16, anima_fused_rmsnorm_tanh_gate_res_bf16,
    anima_fused_swiglu_bf16, anima_fused_swiglu_split_bf16, anima_swiglu_nvfp4_linear_bf16,
    anima_swiglu_split_nvfp4_linear_bf16,
};

fn require_packed_u8_or(t: &Tensor, alt: DType, name: &str) -> Result<()> {
    if t.dtype() != DType::U8 && t.dtype() != alt {
        return Err(Error::InvalidArg(format!(
            "{name} expected dtype u8 or {}, got {}",
            alt.name(),
            t.dtype().name()
        )));
    }
    if !t.is_contiguous() {
        return Err(Error::InvalidArg(format!(
            "{name} must be contiguous for native CUDA op"
        )));
    }
    Ok(())
}

/// Fused RMSNorm + interleaved 2×2 RoPE on BF16 `[B, S, x_row_stride]` with F32 `cos`/`sin` `[S, D/2]`.
#[allow(clippy::too_many_arguments)]
pub fn fused_rmsnorm_rope_interleaved_bshd_bf16(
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
    let (b, s, _) = x.dims3()?;
    if weight.elem_count() != d {
        return Err(Error::ShapeMismatch(format!(
            "weight len {} != D {d}",
            weight.elem_count()
        )));
    }
    if cos.elem_count() != s * (d / 2) || sin.elem_count() != s * (d / 2) {
        return Err(Error::ShapeMismatch(format!(
            "cos/sin must have {} elems for S={s}, D={d}",
            s * (d / 2)
        )));
    }
    let ctx = require_cuda_contig(x, DType::BF16, "x")?;
    require_cuda_contig(weight, DType::BF16, "weight")?;
    require_cuda_contig(cos, DType::F32, "cos")?;
    require_cuda_contig(sin, DType::F32, "sin")?;
    require_same_ctx(ctx, weight, "weight")?;
    require_same_ctx(ctx, cos, "cos")?;
    require_same_ctx(ctx, sin, "sin")?;

    let out = alloc_uninit(ctx, (b, s, h, d), DType::BF16)?;
    // SAFETY: All pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
    let rc = unsafe {
        anima_fused_rmsnorm_rope_interleaved_bshd_bf16(
            x.cuda_ptr()?,
            weight.cuda_ptr()?,
            cos.cuda_ptr()?,
            sin.cuda_ptr()?,
            out.cuda_mut_ptr()?,
            b as i32,
            s as i32,
            h as i32,
            d as i32,
            x_row_stride as i32,
            x_col_offset as i32,
            eps,
            ctx.compute_stream(),
        )
    };
    check_rc("anima_fused_rmsnorm_rope_interleaved_bshd_bf16", rc)?;
    Ok(out)
}

/// Fused `out = x + tanh(gate) * rms_norm(y, norm_w, eps)` on BF16 CUDA tensors.
pub fn fused_rmsnorm_tanh_gate_res_bf16(
    x: &Tensor,
    y: &Tensor,
    norm_w: &Tensor,
    gate: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let (b, s, d) = x.dims3()?;
    if y.dims() != x.dims() {
        return Err(Error::ShapeMismatch(format!(
            "y shape {:?} != x shape {:?}",
            y.dims(),
            x.dims()
        )));
    }
    if norm_w.elem_count() != d || gate.elem_count() != b * d {
        return Err(Error::ShapeMismatch(format!(
            "expected norm_w len {d} and gate len {}, got {} and {}",
            b * d,
            norm_w.elem_count(),
            gate.elem_count()
        )));
    }
    let ctx = require_cuda_contig(x, DType::BF16, "x")?;
    require_cuda_contig(y, DType::BF16, "y")?;
    require_cuda_contig(norm_w, DType::BF16, "norm_w")?;
    require_cuda_contig(gate, DType::BF16, "gate")?;
    require_same_ctx(ctx, y, "y")?;
    require_same_ctx(ctx, norm_w, "norm_w")?;
    require_same_ctx(ctx, gate, "gate")?;

    let out = alloc_uninit(ctx, (b, s, d), DType::BF16)?;
    // SAFETY: All pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
    let rc = unsafe {
        anima_fused_rmsnorm_tanh_gate_res_bf16(
            x.cuda_ptr()?,
            y.cuda_ptr()?,
            norm_w.cuda_ptr()?,
            gate.cuda_ptr()?,
            out.cuda_mut_ptr()?,
            b as i32,
            s as i32,
            d as i32,
            eps,
            ctx.compute_stream(),
        )
    };
    check_rc("anima_fused_rmsnorm_tanh_gate_res_bf16", rc)?;
    Ok(out)
}

/// Fused SwiGLU activation on packed BF16 `[..., 2 * K]` -> `[..., K]`.
pub fn fused_swiglu_bf16(up_gate: &Tensor) -> Result<Tensor> {
    let dims = up_gate.dims();
    if dims.is_empty() || !dims[dims.len() - 1].is_multiple_of(2) {
        return Err(Error::ShapeMismatch(format!(
            "fused_swiglu_bf16 expects even last dim, got {dims:?}"
        )));
    }
    let ctx = require_cuda_contig(up_gate, DType::BF16, "up_gate")?;
    let k = dims[dims.len() - 1] / 2;
    let m: usize = dims[..dims.len() - 1].iter().product();
    let mut out_dims = dims.to_vec();
    let last = out_dims.len() - 1;
    out_dims[last] = k;
    let out = alloc_uninit(ctx, Shape::from_dims(&out_dims), DType::BF16)?;
    // SAFETY: All pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
    let rc = unsafe {
        anima_fused_swiglu_bf16(
            up_gate.cuda_ptr()?,
            out.cuda_mut_ptr()?,
            m as i32,
            k as i32,
            ctx.compute_stream(),
        )
    };
    check_rc("anima_fused_swiglu_bf16", rc)?;
    Ok(out)
}

/// Fused split SwiGLU activation: `silu(x1) * x3` on BF16 CUDA tensors.
pub fn fused_swiglu_split_bf16(x1: &Tensor, x3: &Tensor) -> Result<Tensor> {
    if x1.dims() != x3.dims() {
        return Err(Error::ShapeMismatch(format!(
            "x1 shape {:?} != x3 shape {:?}",
            x1.dims(),
            x3.dims()
        )));
    }
    let ctx = require_cuda_contig(x1, DType::BF16, "x1")?;
    require_cuda_contig(x3, DType::BF16, "x3")?;
    require_same_ctx(ctx, x3, "x3")?;
    let n_elems = x1.elem_count();
    let out = alloc_uninit(ctx, x1.shape().clone(), DType::BF16)?;
    // SAFETY: All pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
    let rc = unsafe {
        anima_fused_swiglu_split_bf16(
            x1.cuda_ptr()?,
            x3.cuda_ptr()?,
            out.cuda_mut_ptr()?,
            n_elems,
            ctx.compute_stream(),
        )
    };
    check_rc("anima_fused_swiglu_split_bf16", rc)?;
    Ok(out)
}

/// Fused packed SwiGLU + NVFP4 activation quantization + cuBLASLt NVFP4 GEMM.
pub fn swiglu_nvfp4_linear(
    up_gate: &Tensor,
    w_fp4: &Tensor,
    w_scale: &Tensor,
    scale_2: f32,
) -> Result<Tensor> {
    let dims = up_gate.dims();
    if dims.is_empty() || !dims[dims.len() - 1].is_multiple_of(2) {
        return Err(Error::ShapeMismatch(format!(
            "swiglu_nvfp4_linear expects even last dim, got {dims:?}"
        )));
    }
    let k = dims[dims.len() - 1] / 2;
    let m: usize = dims[..dims.len() - 1].iter().product();
    let n = w_fp4.dims()[0];
    let ctx = require_cuda_contig(up_gate, DType::BF16, "up_gate")?;
    require_packed_u8_or(w_fp4, DType::FP4E2M1, "w_fp4")?;
    require_packed_u8_or(w_scale, DType::FP8E4M3, "w_scale")?;
    require_same_ctx(ctx, w_fp4, "w_fp4")?;
    require_same_ctx(ctx, w_scale, "w_scale")?;

    let mut out_dims = dims[..dims.len() - 1].to_vec();
    out_dims.push(n);
    let m_pad = m.div_ceil(128) * 128;
    let out = alloc_uninit_padded(
        ctx,
        Shape::from_dims(&out_dims),
        DType::BF16,
        DType::BF16.byte_len(m_pad * n),
    )?;
    // SAFETY: All pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`,
    // and `out` has capacity for `m_pad * n` BF16 elements so `y_padded = 1` writes in bounds.
    let rc = unsafe {
        anima_swiglu_nvfp4_linear_bf16(
            up_gate.cuda_ptr()?,
            w_fp4.cuda_ptr()?,
            w_scale.cuda_ptr()?,
            scale_2,
            out.cuda_mut_ptr()?,
            m as i32,
            n as i32,
            k as i32,
            1,
            ctx.compute_stream(),
        )
    };
    check_rc("anima_swiglu_nvfp4_linear_bf16", rc)?;
    Ok(out)
}

/// Fused split SwiGLU (`silu(x1) * x3`) + NVFP4 activation quantization + cuBLASLt NVFP4 GEMM.
pub fn swiglu_split_nvfp4_linear(
    x1: &Tensor,
    x3: &Tensor,
    w_fp4: &Tensor,
    w_scale: &Tensor,
    scale_2: f32,
) -> Result<Tensor> {
    if x1.dims() != x3.dims() {
        return Err(Error::ShapeMismatch(format!(
            "x1 shape {:?} != x3 shape {:?}",
            x1.dims(),
            x3.dims()
        )));
    }
    let dims = x1.dims();
    if dims.is_empty() {
        return Err(Error::ShapeMismatch(
            "swiglu_split_nvfp4_linear expects rank >= 1".to_string(),
        ));
    }
    let k = dims[dims.len() - 1];
    let m: usize = dims[..dims.len() - 1].iter().product();
    let n = w_fp4.dims()[0];
    let ctx = require_cuda_contig(x1, DType::BF16, "x1")?;
    require_cuda_contig(x3, DType::BF16, "x3")?;
    require_packed_u8_or(w_fp4, DType::FP4E2M1, "w_fp4")?;
    require_packed_u8_or(w_scale, DType::FP8E4M3, "w_scale")?;
    require_same_ctx(ctx, x3, "x3")?;
    require_same_ctx(ctx, w_fp4, "w_fp4")?;
    require_same_ctx(ctx, w_scale, "w_scale")?;

    let mut out_dims = dims[..dims.len() - 1].to_vec();
    out_dims.push(n);
    let m_pad = m.div_ceil(128) * 128;
    let out = alloc_uninit_padded(
        ctx,
        Shape::from_dims(&out_dims),
        DType::BF16,
        DType::BF16.byte_len(m_pad * n),
    )?;
    // SAFETY: All pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`,
    // and `out` has capacity for `m_pad * n` BF16 elements so `y_padded = 1` writes in bounds.
    let rc = unsafe {
        anima_swiglu_split_nvfp4_linear_bf16(
            x1.cuda_ptr()?,
            x3.cuda_ptr()?,
            w_fp4.cuda_ptr()?,
            w_scale.cuda_ptr()?,
            scale_2,
            out.cuda_mut_ptr()?,
            m as i32,
            n as i32,
            k as i32,
            1,
            ctx.compute_stream(),
        )
    };
    check_rc("anima_swiglu_split_nvfp4_linear_bf16", rc)?;
    Ok(out)
}
