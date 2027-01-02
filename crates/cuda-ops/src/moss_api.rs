use candle_core::{Result, Tensor};

/// Fused RMSNorm (`scale = None, shift = None`) or modulated RMSNorm
/// `rms_norm(x, weight, eps) * (1 + scale) + shift` on BF16 CUDA tensors.
pub fn fused_modulated_rmsnorm_bf16(
    x: &Tensor,
    weight: &Tensor,
    scale: Option<&Tensor>,
    shift: Option<&Tensor>,
    eps: f32,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        crate::cuda_impl::fused_modulated_rmsnorm_bf16(x, weight, scale, shift, eps)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, weight, scale, shift, eps);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

/// Fused RMSNorm + split-half RoPE operating on BF16 `[B, S, x_row_stride]` with F32 `cos`/`sin`.
#[allow(clippy::too_many_arguments)]
pub fn fused_rmsnorm_rope_split_half_bshd_bf16(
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
    #[cfg(feature = "cuda")]
    {
        crate::cuda_impl::fused_rmsnorm_rope_split_half_bshd_bf16(
            x,
            weight,
            cos,
            sin,
            h,
            d,
            x_row_stride,
            x_col_offset,
            eps,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, weight, cos, sin, h, d, x_row_stride, x_col_offset, eps);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

/// Fused SiTU activation on packed BF16 `[..., 2 * ffn_dim]` → `[..., ffn_dim]`.
pub fn fused_situ_bf16(up_gate: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        crate::cuda_impl::fused_situ_bf16(up_gate)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = up_gate;
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

/// Fused MOSS residual gate: `out[b, s, d] = x[b, s, d] + y[b, s, d] * gate[b, d]`.
pub fn moss_residual_gate_bf16(x: &Tensor, y: &Tensor, gate: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        crate::cuda_impl::moss_residual_gate_bf16(x, y, gate)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, y, gate);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

/// Fused ConvRot (radix-4 FWHT-256) + dynamic per-row INT8 quantization +
/// native `cublasLt` INT8×INT8→INT32 GEMM + dual-scale BF16 epilogue.
pub fn int8_convrot_linear_bf16(
    x: &Tensor,
    w_u8: &Tensor,
    w_scale: &Tensor,
    convrot_groupsize: usize,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        crate::cuda_impl::int8_convrot_linear_bf16(x, w_u8, w_scale, convrot_groupsize)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, w_u8, w_scale, convrot_groupsize);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

/// Fused SiTU + ConvRot (radix-4 FWHT-256) + dynamic per-row INT8 quantization +
/// native `cublasLt` INT8×INT8→INT32 GEMM + dual-scale BF16 epilogue.
pub fn situ_int8_convrot_linear_bf16(
    up_gate: &Tensor,
    w_u8: &Tensor,
    w_scale: &Tensor,
    convrot_groupsize: usize,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        crate::cuda_impl::situ_int8_convrot_linear_bf16(up_gate, w_u8, w_scale, convrot_groupsize)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (up_gate, w_u8, w_scale, convrot_groupsize);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}
