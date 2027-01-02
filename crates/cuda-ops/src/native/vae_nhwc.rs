use anima_tensor::{DType, Error, Result, Tensor};

use super::{alloc_uninit, check_rc, require_cuda_contig, require_same_ctx};
use crate::cuda_impl::ffi::{
    anima_conv2d_nhwc_bf16, anima_fused_nhwc_groupnorm_bf16, anima_fused_nhwc_rmsnorm_bf16,
};

/// NHWC BF16 Conv2d (`kh=1, pad=0` or `kh=3, pad=1`) using cuDNN 9 when available,
/// otherwise pure CUDA row-tiled vectorized im2col + cached cuBLASLt BF16 Tensor Core GEMM.
pub fn conv2d_nhwc_bf16(
    x: &Tensor,
    w_nhwc: &Tensor,
    bias: Option<&Tensor>,
    skip: Option<&Tensor>,
    kh: usize,
    pad: usize,
) -> Result<Tensor> {
    let (b, h, w, c_in) = x.dims4()?;
    let (c_out, k1, k2, wc_in) = w_nhwc.dims4()?;
    if k1 != kh || k2 != kh || wc_in != c_in {
        return Err(Error::ShapeMismatch(format!(
            "conv2d_nhwc_bf16 weight mismatch: x={:?}, w={:?}, kh={kh}",
            x.dims(),
            w_nhwc.dims()
        )));
    }
    let ctx = require_cuda_contig(x, DType::BF16, "x")?;
    require_cuda_contig(w_nhwc, DType::BF16, "w_nhwc")?;
    require_same_ctx(ctx, w_nhwc, "w_nhwc")?;

    let bp = if let Some(bt) = bias {
        require_cuda_contig(bt, DType::BF16, "bias")?;
        require_same_ctx(ctx, bt, "bias")?;
        bt.cuda_ptr()?
    } else {
        std::ptr::null()
    };
    let sp = if let Some(st) = skip {
        require_cuda_contig(st, DType::BF16, "skip")?;
        require_same_ctx(ctx, st, "skip")?;
        st.cuda_ptr()?
    } else {
        std::ptr::null()
    };

    let out = alloc_uninit(ctx, (b, h, w, c_out), DType::BF16)?;
    let rc = {
        let xp = x.cuda_ptr()?;
        let wp = w_nhwc.cuda_ptr()?;
        let op = out.cuda_mut_ptr()?;
        // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
        unsafe {
            anima_conv2d_nhwc_bf16(
                xp,
                wp,
                bp,
                sp,
                op,
                b as i32,
                h as i32,
                w as i32,
                c_in as i32,
                c_out as i32,
                kh as i32,
                pad as i32,
                ctx.compute_stream(),
            )
        }
    };
    check_rc("anima_conv2d_nhwc_bf16", rc)?;
    Ok(out)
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
    let (b, h, w, c) = x.dims4()?;
    if weight.elem_count() != c || bias.elem_count() != c {
        return Err(Error::ShapeMismatch(format!(
            "fused_nhwc_groupnorm_bf16 expects weight/bias len {c}, got {} and {}",
            weight.elem_count(),
            bias.elem_count()
        )));
    }
    let ctx = require_cuda_contig(x, DType::BF16, "x")?;
    require_cuda_contig(weight, DType::BF16, "weight")?;
    require_cuda_contig(bias, DType::BF16, "bias")?;
    require_same_ctx(ctx, weight, "weight")?;
    require_same_ctx(ctx, bias, "bias")?;

    let out = alloc_uninit(ctx, (b, h, w, c), DType::BF16)?;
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

/// Fused NHWC BF16 channel RMSNorm (+ optional SiLU) matching `ChannelRmsNorm` in Wan2.1 VAE.
pub fn fused_nhwc_rmsnorm_bf16(x: &Tensor, gamma: &Tensor, apply_silu: bool) -> Result<Tensor> {
    let (b, h, w, c) = x.dims4()?;
    if gamma.elem_count() != c {
        return Err(Error::ShapeMismatch(format!(
            "fused_nhwc_rmsnorm_bf16 expects gamma len {c}, got {}",
            gamma.elem_count()
        )));
    }
    let ctx = require_cuda_contig(x, DType::BF16, "x")?;
    require_cuda_contig(gamma, DType::BF16, "gamma")?;
    require_same_ctx(ctx, gamma, "gamma")?;

    let b_hw = b * h * w;
    let out = alloc_uninit(ctx, (b, h, w, c), DType::BF16)?;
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
