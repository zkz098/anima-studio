use anima_tensor::{DType, Device, Error, Result, Tensor};

#[cfg(feature = "cuda")]
use super::{alloc_uninit, check_rc};
use super::{require_contig, require_dtype, require_same_device};
#[cfg(feature = "cuda")]
use crate::cuda_impl::ffi::{
    anima_conv2d_nhwc_bf16, anima_fused_nhwc_groupnorm_bf16, anima_fused_nhwc_rmsnorm_bf16,
};

/// NHWC BF16 Conv2d (`kh=1, pad=0` or `kh=3, pad=1`) using cuDNN/cuBLASLt on CUDA or `faer` GEMM on CPU.
pub fn conv2d_nhwc_bf16(
    x: &Tensor,
    w_nhwc: &Tensor,
    bias: Option<&Tensor>,
    skip: Option<&Tensor>,
    kh: usize,
    pad: usize,
) -> Result<Tensor> {
    let (_b, _h, _w, c_in) = x.dims4()?;
    let (_c_out, k1, k2, wc_in) = w_nhwc.dims4()?;
    if k1 != kh || k2 != kh || wc_in != c_in {
        return Err(Error::ShapeMismatch(format!(
            "conv2d_nhwc_bf16 weight mismatch: x={:?}, w={:?}, kh={kh}",
            x.dims(),
            w_nhwc.dims()
        )));
    }
    let dev = x.device();
    require_dtype(x, DType::BF16, "x")?;
    require_dtype(w_nhwc, DType::BF16, "w_nhwc")?;
    require_contig(x, "x")?;
    require_contig(w_nhwc, "w_nhwc")?;
    require_same_device(&dev, w_nhwc, "w_nhwc")?;
    if let Some(bt) = bias {
        require_dtype(bt, DType::BF16, "bias")?;
        require_contig(bt, "bias")?;
        require_same_device(&dev, bt, "bias")?;
    }
    if let Some(st) = skip {
        require_dtype(st, DType::BF16, "skip")?;
        require_contig(st, "skip")?;
        require_same_device(&dev, st, "skip")?;
    }

    match dev {
        Device::Cpu => crate::cpu_ops::vae_nhwc::conv2d_nhwc_bf16(x, w_nhwc, bias, skip, kh, pad),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let (b, h, w, c_in) = x.dims4()?;
            let (c_out, _, _, _) = w_nhwc.dims4()?;
            let bp = match bias {
                Some(bt) => bt.cuda_ptr()?,
                None => std::ptr::null(),
            };
            let sp = match skip {
                Some(st) => st.cuda_ptr()?,
                None => std::ptr::null(),
            };
            let out = alloc_uninit(&ctx, (b, h, w, c_out), DType::BF16)?;
            // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_conv2d_nhwc_bf16(
                    x.cuda_ptr()?,
                    w_nhwc.cuda_ptr()?,
                    bp,
                    sp,
                    out.cuda_mut_ptr()?,
                    b as i32,
                    h as i32,
                    w as i32,
                    c_in as i32,
                    c_out as i32,
                    kh as i32,
                    pad as i32,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_conv2d_nhwc_bf16", rc)?;
            Ok(out)
        }
    }
}

/// Fused two-pass F64-accumulated NHWC GroupNorm (+ optional SiLU) on BF16 `[B, H, W, C]`.
pub fn fused_nhwc_groupnorm_bf16(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    groups: usize,
    eps: f32,
    apply_silu: bool,
) -> Result<Tensor> {
    let (_b, _h, _w, c) = x.dims4()?;
    if weight.elem_count() != c || bias.elem_count() != c {
        return Err(Error::ShapeMismatch(format!(
            "fused_nhwc_groupnorm_bf16 expects weight/bias len {c}, got {} and {}",
            weight.elem_count(),
            bias.elem_count()
        )));
    }
    let dev = x.device();
    require_dtype(x, DType::BF16, "x")?;
    require_dtype(weight, DType::BF16, "weight")?;
    require_dtype(bias, DType::BF16, "bias")?;
    require_contig(x, "x")?;
    require_contig(weight, "weight")?;
    require_contig(bias, "bias")?;
    require_same_device(&dev, weight, "weight")?;
    require_same_device(&dev, bias, "bias")?;

    match dev {
        Device::Cpu => crate::cpu_ops::vae_nhwc::fused_nhwc_groupnorm_bf16(
            x, weight, bias, groups, eps, apply_silu,
        ),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let (b, h, w, c) = x.dims4()?;
            let out = alloc_uninit(&ctx, (b, h, w, c), DType::BF16)?;
            // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_fused_nhwc_groupnorm_bf16(
                    x.cuda_ptr()?,
                    weight.cuda_ptr()?,
                    bias.cuda_ptr()?,
                    out.cuda_mut_ptr()?,
                    b as i32,
                    (h * w) as i32,
                    c as i32,
                    groups as i32,
                    eps,
                    i32::from(apply_silu),
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_fused_nhwc_groupnorm_bf16", rc)?;
            Ok(out)
        }
    }
}

/// Fused NHWC BF16 channel RMSNorm (+ optional SiLU) matching `ChannelRmsNorm` in Wan2.1 VAE.
pub fn fused_nhwc_rmsnorm_bf16(x: &Tensor, gamma: &Tensor, apply_silu: bool) -> Result<Tensor> {
    let (_b, _h, _w, c) = x.dims4()?;
    if gamma.elem_count() != c {
        return Err(Error::ShapeMismatch(format!(
            "fused_nhwc_rmsnorm_bf16 expects gamma len {c}, got {}",
            gamma.elem_count()
        )));
    }
    let dev = x.device();
    require_dtype(x, DType::BF16, "x")?;
    require_dtype(gamma, DType::BF16, "gamma")?;
    require_contig(x, "x")?;
    require_contig(gamma, "gamma")?;
    require_same_device(&dev, gamma, "gamma")?;

    match dev {
        Device::Cpu => crate::cpu_ops::vae_nhwc::fused_nhwc_rmsnorm_bf16(x, gamma, apply_silu),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let (b, h, w, c) = x.dims4()?;
            let b_hw = b * h * w;
            let out = alloc_uninit(&ctx, (b, h, w, c), DType::BF16)?;
            // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_fused_nhwc_rmsnorm_bf16(
                    x.cuda_ptr()?,
                    gamma.cuda_ptr()?,
                    out.cuda_mut_ptr()?,
                    b_hw as i32,
                    c as i32,
                    i32::from(apply_silu),
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_fused_nhwc_rmsnorm_bf16", rc)?;
            Ok(out)
        }
    }
}
