use candle_core::{Result, Tensor};

#[cfg(feature = "cuda")]
use crate::cuda_impl;

/// GPU-side MXFP8 quantized weight buffers and optional reconstruction metrics `(sqnr_db, rmse, max_abs_err)`.
#[derive(Debug, Clone)]
pub struct GpuMxfp8QuantResult {
    pub weight: Tensor,
    pub scale_blocked: Tensor,
    pub scale_shape: [usize; 2],
    pub metrics: Option<(f32, f32, f32)>,
}

/// GPU-side NVFP4 quantized weight buffers, optional dequantized weight, and optional metrics.
#[derive(Debug, Clone)]
pub struct GpuNvfp4QuantResult {
    pub weight: Tensor,
    pub scale_blocked: Tensor,
    pub scale_2: f32,
    pub scale_shape: [usize; 2],
    pub deq: Option<Tensor>,
    pub metrics: Option<(f32, f32, f32)>,
}

pub fn quantize_weight_mxfp8_f32_gpu(
    w_f32: &Tensor,
    imp: Option<&Tensor>,
    mode: i32,
    compute_metrics: bool,
) -> Result<GpuMxfp8QuantResult> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::quantize_weight_mxfp8_f32_gpu(w_f32, imp, mode, compute_metrics)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (w_f32, imp, mode, compute_metrics);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn quantize_weight_nvfp4_f32_gpu(
    w_f32: &Tensor,
    imp: Option<&Tensor>,
    mode: i32,
    scale_2: f32,
    return_deq: bool,
    compute_metrics: bool,
) -> Result<GpuNvfp4QuantResult> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::quantize_weight_nvfp4_f32_gpu(
            w_f32,
            imp,
            mode,
            scale_2,
            return_deq,
            compute_metrics,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (w_f32, imp, mode, scale_2, return_deq, compute_metrics);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn eval_quant_metrics_f32_gpu(
    orig: &Tensor,
    recon_a: &Tensor,
    recon_b: Option<&Tensor>,
) -> Result<(f32, f32, f32)> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::eval_quant_metrics_f32_gpu(orig, recon_a, recon_b)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (orig, recon_a, recon_b);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn quantize_weight_mxfp8_gptq_f32_gpu(
    w_f32: &Tensor,
    imp: &Tensor,
    u_tiles: &Tensor,
    u_valid: &Tensor,
    tile_size: usize,
    compute_metrics: bool,
) -> Result<GpuMxfp8QuantResult> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::quantize_weight_mxfp8_gptq_f32_gpu(
            w_f32,
            imp,
            u_tiles,
            u_valid,
            tile_size,
            compute_metrics,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (w_f32, imp, u_tiles, u_valid, tile_size, compute_metrics);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn quantize_weight_nvfp4_gptq_f32_gpu(
    w_f32: &Tensor,
    imp: &Tensor,
    u_tiles: &Tensor,
    u_valid: &Tensor,
    tile_size: usize,
    scale_2: f32,
    return_deq: bool,
    compute_metrics: bool,
) -> Result<GpuNvfp4QuantResult> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::quantize_weight_nvfp4_gptq_f32_gpu(
            w_f32,
            imp,
            u_tiles,
            u_valid,
            tile_size,
            scale_2,
            return_deq,
            compute_metrics,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            w_f32,
            imp,
            u_tiles,
            u_valid,
            tile_size,
            scale_2,
            return_deq,
            compute_metrics,
        );
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}
