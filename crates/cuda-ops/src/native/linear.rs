#[cfg(feature = "cuda")]
use anima_tensor::Shape;
use anima_tensor::{DType, Device, Error, Result, Tensor};
use half::bf16;

#[cfg(feature = "cuda")]
use super::{alloc_uninit, alloc_uninit_padded, check_rc};
use super::{require_contig, require_dtype, require_same_device};
#[cfg(feature = "cuda")]
use crate::cuda_impl::ffi::{
    anima_dequant_int8_rowwise_bf16, anima_int8_convrot_linear_bf16, anima_mxfp8_linear_bf16,
    anima_nvfp4_linear_bf16, anima_situ_int8_convrot_linear_bf16,
};

fn require_packed_dtype(t: &Tensor, alt: DType, name: &str) -> Result<()> {
    if t.dtype() != DType::U8 && t.dtype() != alt {
        return Err(Error::InvalidArg(format!(
            "{name} expected dtype u8 or {}, got {}",
            alt.name(),
            t.dtype().name()
        )));
    }
    require_contig(t, name)
}

/// Native NVFP4 linear (`y = x @ W^T`) on BF16 activations with packed FP4 weights (`U8` or `FP4E2M1`).
pub fn nvfp4_linear(x: &Tensor, w_fp4: &Tensor, w_scale: &Tensor, scale_2: f32) -> Result<Tensor> {
    let dims = x.dims();
    if dims.is_empty() {
        return Err(Error::ShapeMismatch(
            "nvfp4_linear expects rank >= 1".to_string(),
        ));
    }
    let k = dims[dims.len() - 1];
    let (_n, kw_packed) = w_fp4.dims2()?;
    let expected_k = if w_fp4.dtype() == DType::FP4E2M1 {
        kw_packed
    } else {
        kw_packed * 2
    };
    if k != expected_k {
        return Err(Error::ShapeMismatch(format!(
            "nvfp4_linear mismatch: x has K={k}, w expects K={expected_k}"
        )));
    }
    let dev = x.device();
    require_dtype(x, DType::BF16, "x")?;
    require_contig(x, "x")?;
    require_packed_dtype(w_fp4, DType::FP4E2M1, "w_fp4")?;
    require_packed_dtype(w_scale, DType::FP8E4M3, "w_scale")?;
    require_same_device(&dev, w_fp4, "w_fp4")?;
    require_same_device(&dev, w_scale, "w_scale")?;

    match dev {
        Device::Cpu => crate::cpu_ops::linear::nvfp4_linear(x, w_fp4, w_scale, scale_2),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let (n, _) = w_fp4.dims2()?;
            let m: usize = dims[..dims.len() - 1].iter().product();
            let mut out_dims = dims[..dims.len() - 1].to_vec();
            out_dims.push(n);
            let m_pad = m.div_ceil(128) * 128;
            let out = alloc_uninit_padded(
                &ctx,
                Shape::from_dims(&out_dims),
                DType::BF16,
                DType::BF16.byte_len(m_pad * n),
            )?;
            // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`,
            // and `out` has capacity for `m_pad * n` BF16 elements so `y_padded = 1` writes in bounds.
            let rc = unsafe {
                anima_nvfp4_linear_bf16(
                    x.cuda_ptr()?,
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
            check_rc("anima_nvfp4_linear_bf16", rc)?;
            Ok(out)
        }
    }
}

/// Native MXFP8 linear (`y = x @ W^T`) on BF16 activations with FP8 weights (`U8` or `FP8E4M3`).
pub fn mxfp8_linear(x: &Tensor, w_fp8: &Tensor, w_scale: &Tensor) -> Result<Tensor> {
    let dims = x.dims();
    if dims.is_empty() {
        return Err(Error::ShapeMismatch(
            "mxfp8_linear expects rank >= 1".to_string(),
        ));
    }
    let k = dims[dims.len() - 1];
    let (_n, kw) = w_fp8.dims2()?;
    if k != kw {
        return Err(Error::ShapeMismatch(format!(
            "mxfp8_linear mismatch: x has K={k}, w has K={kw}"
        )));
    }
    let dev = x.device();
    require_dtype(x, DType::BF16, "x")?;
    require_contig(x, "x")?;
    require_packed_dtype(w_fp8, DType::FP8E4M3, "w_fp8")?;
    require_packed_dtype(w_scale, DType::FP8E4M3, "w_scale")?;
    require_same_device(&dev, w_fp8, "w_fp8")?;
    require_same_device(&dev, w_scale, "w_scale")?;

    match dev {
        Device::Cpu => crate::cpu_ops::linear::mxfp8_linear(x, w_fp8, w_scale),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let (n, _) = w_fp8.dims2()?;
            let m: usize = dims[..dims.len() - 1].iter().product();
            let mut out_dims = dims[..dims.len() - 1].to_vec();
            out_dims.push(n);
            let m_pad = m.div_ceil(128) * 128;
            let out = alloc_uninit_padded(
                &ctx,
                Shape::from_dims(&out_dims),
                DType::BF16,
                DType::BF16.byte_len(m_pad * n),
            )?;
            // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`,
            // and `out` has capacity for `m_pad * n` BF16 elements so `y_padded = 1` writes in bounds.
            let rc = unsafe {
                anima_mxfp8_linear_bf16(
                    x.cuda_ptr()?,
                    w_fp8.cuda_ptr()?,
                    w_scale.cuda_ptr()?,
                    out.cuda_mut_ptr()?,
                    m as i32,
                    n as i32,
                    k as i32,
                    1,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_mxfp8_linear_bf16", rc)?;
            Ok(out)
        }
    }
}

/// Dequantize row-wise INT8 weights (`U8` raw bytes or `I8`) with F32 scales into BF16 `[N, K]`.
pub fn dequant_int8_rowwise_bf16(w_i8: &Tensor, w_scale_f32: &Tensor) -> Result<Tensor> {
    let (n, k) = w_i8.dims2()?;
    if w_scale_f32.elem_count() != n {
        return Err(Error::ShapeMismatch(format!(
            "dequant_int8_rowwise_bf16 mismatch: w has N={n}, scale has {} elems",
            w_scale_f32.elem_count()
        )));
    }
    let dev = w_i8.device();
    require_packed_dtype(w_i8, DType::I8, "w_i8")?;
    require_dtype(w_scale_f32, DType::F32, "w_scale_f32")?;
    require_contig(w_scale_f32, "w_scale_f32")?;
    require_same_device(&dev, w_scale_f32, "w_scale_f32")?;

    match dev {
        Device::Cpu => {
            let w_bytes = w_i8.host_bytes()?;
            let s_bytes = w_scale_f32.host_bytes()?;
            let scales = s_bytes.as_chunks::<4>().0;
            let mut out = Vec::with_capacity(n * k * 2);
            for (row, sc) in scales.iter().enumerate().take(n) {
                let s = f32::from_ne_bytes(*sc);
                let base = row * k;
                for &q in &w_bytes[base..base + k] {
                    let v = (q as i8) as f32 * s;
                    out.extend_from_slice(&bf16::from_f32(v).to_ne_bytes());
                }
            }
            Ok(crate::cpu_ops::tensor_from_cpu_bytes(
                out,
                (n, k),
                DType::BF16,
            ))
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let out = alloc_uninit(&ctx, (n, k), DType::BF16)?;
            // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_dequant_int8_rowwise_bf16(
                    w_i8.cuda_ptr()?,
                    w_scale_f32.cuda_ptr()?,
                    out.cuda_mut_ptr()?,
                    n as i32,
                    k as i32,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_dequant_int8_rowwise_bf16", rc)?;
            Ok(out)
        }
    }
}

/// Native INT8 ConvRot linear (`y = x @ W^T`) on BF16 activations with INT8 (`U8` or `I8`) weights.
pub fn int8_convrot_linear_bf16(
    x: &Tensor,
    w_i8: &Tensor,
    w_scale_f32: &Tensor,
    convrot_groupsize: usize,
) -> Result<Tensor> {
    let dims = x.dims();
    if dims.is_empty() {
        return Err(Error::ShapeMismatch(
            "int8_convrot_linear_bf16 expects rank >= 1".to_string(),
        ));
    }
    let k = dims[dims.len() - 1];
    let (_n, kw) = w_i8.dims2()?;
    if k != kw {
        return Err(Error::ShapeMismatch(format!(
            "int8_convrot_linear_bf16 mismatch: x has K={k}, w has K={kw}"
        )));
    }
    let dev = x.device();
    require_dtype(x, DType::BF16, "x")?;
    require_contig(x, "x")?;
    require_packed_dtype(w_i8, DType::I8, "w_i8")?;
    require_dtype(w_scale_f32, DType::F32, "w_scale_f32")?;
    require_contig(w_scale_f32, "w_scale_f32")?;
    require_same_device(&dev, w_i8, "w_i8")?;
    require_same_device(&dev, w_scale_f32, "w_scale_f32")?;

    match dev {
        Device::Cpu => crate::cpu_ops::linear::int8_convrot_linear_bf16(
            x,
            w_i8,
            w_scale_f32,
            convrot_groupsize,
        ),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let (n, _) = w_i8.dims2()?;
            let m: usize = dims[..dims.len() - 1].iter().product();
            let mut out_dims = dims[..dims.len() - 1].to_vec();
            out_dims.push(n);
            let out = alloc_uninit(&ctx, Shape::from_dims(&out_dims), DType::BF16)?;
            // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_int8_convrot_linear_bf16(
                    x.cuda_ptr()?,
                    w_i8.cuda_ptr()?,
                    w_scale_f32.cuda_ptr()?,
                    out.cuda_mut_ptr()?,
                    m as i32,
                    n as i32,
                    k as i32,
                    w_scale_f32.elem_count() as i32,
                    convrot_groupsize as i32,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_int8_convrot_linear_bf16", rc)?;
            Ok(out)
        }
    }
}

/// Fused SiTU activation + INT8 ConvRot linear (`y = situ(up_gate) @ W^T`).
pub fn situ_int8_convrot_linear_bf16(
    up_gate: &Tensor,
    w_i8: &Tensor,
    w_scale_f32: &Tensor,
    convrot_groupsize: usize,
) -> Result<Tensor> {
    let dims = up_gate.dims();
    if dims.is_empty() || !dims[dims.len() - 1].is_multiple_of(2) {
        return Err(Error::ShapeMismatch(format!(
            "situ_int8_convrot_linear_bf16 expects even last dim, got {dims:?}"
        )));
    }
    let k = dims[dims.len() - 1] / 2;
    let (_n, kw) = w_i8.dims2()?;
    if k != kw {
        return Err(Error::ShapeMismatch(format!(
            "situ_int8_convrot_linear_bf16 mismatch: k={k}, w has K={kw}"
        )));
    }
    let dev = up_gate.device();
    require_dtype(up_gate, DType::BF16, "up_gate")?;
    require_contig(up_gate, "up_gate")?;
    require_packed_dtype(w_i8, DType::I8, "w_i8")?;
    require_dtype(w_scale_f32, DType::F32, "w_scale_f32")?;
    require_contig(w_scale_f32, "w_scale_f32")?;
    require_same_device(&dev, w_i8, "w_i8")?;
    require_same_device(&dev, w_scale_f32, "w_scale_f32")?;

    match dev {
        Device::Cpu => crate::cpu_ops::linear::situ_int8_convrot_linear_bf16(
            up_gate,
            w_i8,
            w_scale_f32,
            convrot_groupsize,
        ),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let (n, _) = w_i8.dims2()?;
            let m: usize = dims[..dims.len() - 1].iter().product();
            let mut out_dims = dims[..dims.len() - 1].to_vec();
            out_dims.push(n);
            let out = alloc_uninit(&ctx, Shape::from_dims(&out_dims), DType::BF16)?;
            // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_situ_int8_convrot_linear_bf16(
                    up_gate.cuda_ptr()?,
                    w_i8.cuda_ptr()?,
                    w_scale_f32.cuda_ptr()?,
                    out.cuda_mut_ptr()?,
                    m as i32,
                    n as i32,
                    k as i32,
                    w_scale_f32.elem_count() as i32,
                    convrot_groupsize as i32,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_situ_int8_convrot_linear_bf16", rc)?;
            Ok(out)
        }
    }
}
