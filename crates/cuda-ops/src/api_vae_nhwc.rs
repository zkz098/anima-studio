use candle_core::{Result, Tensor};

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
    #[cfg(feature = "cuda")]
    {
        crate::cuda_impl::conv2d_nhwc_bf16(x, w_nhwc, bias, skip, kh, pad)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, w_nhwc, bias, skip, kh, pad);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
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
    #[cfg(feature = "cuda")]
    {
        crate::cuda_impl::fused_nhwc_groupnorm_bf16(x, weight, bias, groups, eps, apply_silu)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, weight, bias, groups, eps, apply_silu);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}
