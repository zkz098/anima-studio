#[cfg(feature = "cuda")]
use anima_tensor::Shape;
use anima_tensor::{DType, Device, Error, Result, Tensor};

#[cfg(feature = "cuda")]
use super::{alloc_uninit, alloc_uninit_padded, check_rc};
use super::{require_contig, require_dtype, require_same_device};
#[cfg(feature = "cuda")]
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
    require_contig(t, name)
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
    let (_b, s, _) = x.dims3()?;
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
    let dev = x.device();
    require_dtype(x, DType::BF16, "x")?;
    require_dtype(weight, DType::BF16, "weight")?;
    require_dtype(cos, DType::F32, "cos")?;
    require_dtype(sin, DType::F32, "sin")?;
    require_contig(x, "x")?;
    require_contig(weight, "weight")?;
    require_contig(cos, "cos")?;
    require_contig(sin, "sin")?;
    require_same_device(&dev, weight, "weight")?;
    require_same_device(&dev, cos, "cos")?;
    require_same_device(&dev, sin, "sin")?;

    match dev {
        Device::Cpu => crate::cpu_ops::dit_fused::fused_rmsnorm_rope_interleaved_bshd_bf16(
            x,
            weight,
            cos,
            sin,
            h,
            d,
            x_row_stride,
            x_col_offset,
            eps,
        ),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let (b, s, _) = x.dims3()?;
            let out = alloc_uninit(&ctx, (b, s, h, d), DType::BF16)?;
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
    }
}

/// Fused `out = x + tanh(gate) * rms_norm(y, norm_w, eps)` on BF16 tensors.
pub fn fused_rmsnorm_tanh_gate_res_bf16(
    x: &Tensor,
    y: &Tensor,
    norm_w: &Tensor,
    gate: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let (b, _s, d) = x.dims3()?;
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
    let dev = x.device();
    require_dtype(x, DType::BF16, "x")?;
    require_dtype(y, DType::BF16, "y")?;
    require_dtype(norm_w, DType::BF16, "norm_w")?;
    require_dtype(gate, DType::BF16, "gate")?;
    require_contig(x, "x")?;
    require_contig(y, "y")?;
    require_contig(norm_w, "norm_w")?;
    require_contig(gate, "gate")?;
    require_same_device(&dev, y, "y")?;
    require_same_device(&dev, norm_w, "norm_w")?;
    require_same_device(&dev, gate, "gate")?;

    match dev {
        Device::Cpu => {
            crate::cpu_ops::dit_fused::fused_rmsnorm_tanh_gate_res_bf16(x, y, norm_w, gate, eps)
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let (b, s, d) = x.dims3()?;
            let out = alloc_uninit(&ctx, (b, s, d), DType::BF16)?;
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
    }
}

/// Fused SwiGLU activation on packed BF16 `[..., 2 * K]` -> `[..., K]`.
pub fn fused_swiglu_bf16(up_gate: &Tensor) -> Result<Tensor> {
    let dims = up_gate.dims();
    if dims.is_empty() || !dims[dims.len() - 1].is_multiple_of(2) {
        return Err(Error::ShapeMismatch(format!(
            "fused_swiglu_bf16 expects even last dim, got {dims:?}"
        )));
    }
    require_dtype(up_gate, DType::BF16, "up_gate")?;
    require_contig(up_gate, "up_gate")?;
    match up_gate.device() {
        Device::Cpu => crate::cpu_ops::dit_fused::fused_swiglu_bf16(up_gate),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let k = dims[dims.len() - 1] / 2;
            let m: usize = dims[..dims.len() - 1].iter().product();
            let mut out_dims = dims.to_vec();
            let last = out_dims.len() - 1;
            out_dims[last] = k;
            let out = alloc_uninit(&ctx, Shape::from_dims(&out_dims), DType::BF16)?;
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
    }
}

/// Fused split SwiGLU activation: `silu(x1) * x3` on BF16 tensors.
pub fn fused_swiglu_split_bf16(x1: &Tensor, x3: &Tensor) -> Result<Tensor> {
    if x1.dims() != x3.dims() {
        return Err(Error::ShapeMismatch(format!(
            "x1 shape {:?} != x3 shape {:?}",
            x1.dims(),
            x3.dims()
        )));
    }
    let dev = x1.device();
    require_dtype(x1, DType::BF16, "x1")?;
    require_dtype(x3, DType::BF16, "x3")?;
    require_contig(x1, "x1")?;
    require_contig(x3, "x3")?;
    require_same_device(&dev, x3, "x3")?;

    match dev {
        Device::Cpu => crate::cpu_ops::dit_fused::fused_swiglu_split_bf16(x1, x3),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let n_elems = x1.elem_count();
            let out = alloc_uninit(&ctx, x1.shape().clone(), DType::BF16)?;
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
    }
}

/// Fused packed SwiGLU + NVFP4 activation quantization + linear (`cuBLASLt` on CUDA, dequant+`faer` on CPU).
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
    let dev = up_gate.device();
    require_dtype(up_gate, DType::BF16, "up_gate")?;
    require_contig(up_gate, "up_gate")?;
    require_packed_u8_or(w_fp4, DType::FP4E2M1, "w_fp4")?;
    require_packed_u8_or(w_scale, DType::FP8E4M3, "w_scale")?;
    require_same_device(&dev, w_fp4, "w_fp4")?;
    require_same_device(&dev, w_scale, "w_scale")?;

    match dev {
        Device::Cpu => {
            let act = crate::cpu_ops::dit_fused::fused_swiglu_bf16(up_gate)?;
            crate::cpu_ops::linear::nvfp4_linear(&act, w_fp4, w_scale, scale_2)
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let k = dims[dims.len() - 1] / 2;
            let m: usize = dims[..dims.len() - 1].iter().product();
            let n = w_fp4.dims()[0];
            let mut out_dims = dims[..dims.len() - 1].to_vec();
            out_dims.push(n);
            let m_pad = m.div_ceil(128) * 128;
            let out = alloc_uninit_padded(
                &ctx,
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
    }
}

/// Fused split SwiGLU (`silu(x1) * x3`) + NVFP4 linear (`cuBLASLt` on CUDA, dequant+`faer` on CPU).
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
    let dev = x1.device();
    require_dtype(x1, DType::BF16, "x1")?;
    require_dtype(x3, DType::BF16, "x3")?;
    require_contig(x1, "x1")?;
    require_contig(x3, "x3")?;
    require_packed_u8_or(w_fp4, DType::FP4E2M1, "w_fp4")?;
    require_packed_u8_or(w_scale, DType::FP8E4M3, "w_scale")?;
    require_same_device(&dev, x3, "x3")?;
    require_same_device(&dev, w_fp4, "w_fp4")?;
    require_same_device(&dev, w_scale, "w_scale")?;

    match dev {
        Device::Cpu => {
            let act = crate::cpu_ops::dit_fused::fused_swiglu_split_bf16(x1, x3)?;
            crate::cpu_ops::linear::nvfp4_linear(&act, w_fp4, w_scale, scale_2)
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let k = dims[dims.len() - 1];
            let m: usize = dims[..dims.len() - 1].iter().product();
            let n = w_fp4.dims()[0];
            let mut out_dims = dims[..dims.len() - 1].to_vec();
            out_dims.push(n);
            let m_pad = m.div_ceil(128) * 128;
            let out = alloc_uninit_padded(
                &ctx,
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
    }
}
