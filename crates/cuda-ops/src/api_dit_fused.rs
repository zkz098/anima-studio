use candle_core::{Result, Tensor};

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
    #[cfg(feature = "cuda")]
    {
        crate::cuda_impl::fused_rmsnorm_rope_interleaved_bshd_bf16(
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

/// Fused `out = x + tanh(gate) * rms_norm(y, norm_w, eps)` on BF16 CUDA tensors.
pub fn fused_rmsnorm_tanh_gate_res_bf16(
    x: &Tensor,
    y: &Tensor,
    norm_w: &Tensor,
    gate: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        crate::cuda_impl::fused_rmsnorm_tanh_gate_res_bf16(x, y, norm_w, gate, eps)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, y, norm_w, gate, eps);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

/// Fused SwiGLU activation on packed BF16 `[..., 2 * K]` → `[..., K]`.
pub fn fused_swiglu_bf16(up_gate: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        crate::cuda_impl::fused_swiglu_bf16(up_gate)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = up_gate;
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

/// Fused split SwiGLU activation: `silu(x1) * x3` on BF16 CUDA tensors.
pub fn fused_swiglu_split_bf16(x1: &Tensor, x3: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        crate::cuda_impl::fused_swiglu_split_bf16(x1, x3)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x1, x3);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

/// Fused packed SwiGLU + NVFP4 activation quantization + cuBLASLt NVFP4 GEMM.
pub fn swiglu_nvfp4_linear(
    up_gate: &Tensor,
    w_fp4: &Tensor,
    w_scale: &Tensor,
    scale_2: f32,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        crate::cuda_impl::swiglu_nvfp4_linear(up_gate, w_fp4, w_scale, scale_2)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (up_gate, w_fp4, w_scale, scale_2);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

/// Fused split SwiGLU (`silu(x1) * x3`) + NVFP4 activation quantization + cuBLASLt NVFP4 GEMM.
pub fn swiglu_split_nvfp4_linear(
    x1: &Tensor,
    x3: &Tensor,
    w_fp4: &Tensor,
    w_scale: &Tensor,
    scale_2: f32,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        crate::cuda_impl::swiglu_split_nvfp4_linear(x1, x3, w_fp4, w_scale, scale_2)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x1, x3, w_fp4, w_scale, scale_2);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}
