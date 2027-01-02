#[cfg(feature = "cuda")]
use anima_tensor::DType;
use anima_tensor::{Error, Result, Tensor};

#[cfg(feature = "cuda")]
use super::{require_cuda_contig, require_same_ctx};
#[cfg(feature = "cuda")]
use crate::cuda_impl::ffi::*;

/// Zero-Candle GPU-side MXFP8 quantized weight buffers and optional metrics `(sqnr_db, rmse, max_abs_err)`.
#[derive(Clone)]
pub struct NativeGpuMxfp8QuantResult {
    pub weight: Tensor,
    pub scale_blocked: Tensor,
    pub scale_shape: [usize; 2],
    pub metrics: Option<(f32, f32, f32)>,
}

/// Zero-Candle GPU-side NVFP4 quantized weight buffers, optional dequantized weight, and optional metrics.
#[derive(Clone)]
pub struct NativeGpuNvfp4QuantResult {
    pub weight: Tensor,
    pub scale_blocked: Tensor,
    pub scale_2: f32,
    pub scale_shape: [usize; 2],
    pub deq: Option<Tensor>,
    pub metrics: Option<(f32, f32, f32)>,
}

#[cfg(feature = "cuda")]
fn finalize_metrics_from_buf(metrics_dev: &Tensor, n_elems: usize) -> Result<(f32, f32, f32)> {
    let raw = metrics_dev.to_vec1::<u8>()?;
    if raw.len() != 24 {
        return Err(Error::ShapeMismatch(format!(
            "expected 24 bytes for f64x3 metrics buffer, got {}",
            raw.len()
        )));
    }
    let sig = f64::from_le_bytes([
        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
    ]);
    let noise = f64::from_le_bytes([
        raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
    ]);
    let max_err = f64::from_le_bytes([
        raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
    ]) as f32;
    if n_elems == 0 {
        return Ok((f32::INFINITY, 0.0, 0.0));
    }
    let sqnr_db = if noise == 0.0 {
        f32::INFINITY
    } else if sig == 0.0 {
        0.0
    } else {
        (10.0 * (sig / noise).log10()) as f32
    };
    let rmse = (noise / n_elems as f64).sqrt() as f32;
    Ok((sqnr_db, rmse, max_err))
}

#[cfg(feature = "cuda")]
fn check_rc_msg(op: &'static str, rc: i32) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(Error::Cuda {
            op,
            code: rc,
            msg: format!("{op} failed with error code {rc}"),
        })
    }
}

pub fn quantize_weight_mxfp8_f32_gpu(
    w_f32: &Tensor,
    imp: Option<&Tensor>,
    mode: i32,
    compute_metrics: bool,
) -> Result<NativeGpuMxfp8QuantResult> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (w_f32, imp, mode, compute_metrics);
        Err(Error::Unsupported(
            "quantize_weight_mxfp8_f32_gpu requires CUDA".to_string(),
        ))
    }
    #[cfg(feature = "cuda")]
    {
        let (rows, cols) = w_f32.dims2()?;
        if rows == 0 || cols == 0 || !cols.is_multiple_of(32) {
            return Err(Error::InvalidArg(format!(
                "quantize_weight_mxfp8_f32_gpu requires cols divisible by 32, got ({rows}, {cols})"
            )));
        }
        let w_f32 = w_f32.to_dtype(DType::F32)?.contiguous()?;
        let ctx = require_cuda_contig(&w_f32, DType::F32, "w_f32")?;
        let imp_contig = imp
            .map(|t| t.to_dtype(DType::F32)?.contiguous())
            .transpose()?;
        if let Some(it) = &imp_contig {
            require_same_ctx(ctx, it, "imp")?;
        }

        let dev = w_f32.device();
        let scale_cols = cols / 32;
        let rows_pad = rows.div_ceil(128) * 128;
        let scale_cols_pad = scale_cols.div_ceil(4) * 4;
        let out_q = Tensor::zeros((rows, cols), DType::U8, &dev)?;
        let out_scale = Tensor::zeros((rows_pad, scale_cols_pad), DType::U8, &dev)?;
        let metrics_dev = compute_metrics
            .then(|| Tensor::zeros((24,), DType::U8, &dev))
            .transpose()?;

        let imp_ptr = match &imp_contig {
            Some(t) => t.cuda_ptr()? as *const f32,
            None => std::ptr::null(),
        };
        let met_ptr = match &metrics_dev {
            Some(t) => t.cuda_mut_ptr()? as *mut f64,
            None => std::ptr::null_mut(),
        };
        // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
        let rc = unsafe {
            anima_quantize_weight_mxfp8_f32(
                w_f32.cuda_ptr()? as *const f32,
                imp_ptr,
                out_q.cuda_mut_ptr()? as *mut u8,
                out_scale.cuda_mut_ptr()? as *mut u8,
                met_ptr,
                rows as i32,
                cols as i32,
                mode,
                ctx.compute_stream(),
            )
        };
        check_rc_msg("anima_quantize_weight_mxfp8_f32", rc)?;
        let metrics = metrics_dev
            .as_ref()
            .map(|m| finalize_metrics_from_buf(m, rows * cols))
            .transpose()?;
        Ok(NativeGpuMxfp8QuantResult {
            weight: out_q,
            scale_blocked: out_scale,
            scale_shape: [rows_pad, scale_cols_pad],
            metrics,
        })
    }
}

pub fn quantize_weight_nvfp4_f32_gpu(
    w_f32: &Tensor,
    imp: Option<&Tensor>,
    mode: i32,
    scale_2: f32,
    return_deq: bool,
    compute_metrics: bool,
) -> Result<NativeGpuNvfp4QuantResult> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (w_f32, imp, mode, scale_2, return_deq, compute_metrics);
        Err(Error::Unsupported(
            "quantize_weight_nvfp4_f32_gpu requires CUDA".to_string(),
        ))
    }
    #[cfg(feature = "cuda")]
    {
        let (rows, cols) = w_f32.dims2()?;
        if rows == 0 || cols == 0 || !cols.is_multiple_of(16) {
            return Err(Error::InvalidArg(format!(
                "quantize_weight_nvfp4_f32_gpu requires cols divisible by 16, got ({rows}, {cols})"
            )));
        }
        let w_f32 = w_f32.to_dtype(DType::F32)?.contiguous()?;
        let ctx = require_cuda_contig(&w_f32, DType::F32, "w_f32")?;
        let imp_contig = imp
            .map(|t| t.to_dtype(DType::F32)?.contiguous())
            .transpose()?;
        if let Some(it) = &imp_contig {
            require_same_ctx(ctx, it, "imp")?;
        }

        let dev = w_f32.device();
        let scale_cols = cols / 16;
        let rows_pad = rows.div_ceil(128) * 128;
        let scale_cols_pad = scale_cols.div_ceil(4) * 4;
        let out_q = Tensor::zeros((rows, cols / 2), DType::U8, &dev)?;
        let out_scale = Tensor::zeros((rows_pad, scale_cols_pad), DType::U8, &dev)?;
        let scale_2_dev = Tensor::zeros((1,), DType::F32, &dev)?;
        let out_deq = return_deq
            .then(|| Tensor::zeros((rows, cols), DType::F32, &dev))
            .transpose()?;
        let metrics_dev = compute_metrics
            .then(|| Tensor::zeros((24,), DType::U8, &dev))
            .transpose()?;

        let imp_ptr = match &imp_contig {
            Some(t) => t.cuda_ptr()? as *const f32,
            None => std::ptr::null(),
        };
        let deq_ptr = match &out_deq {
            Some(t) => t.cuda_mut_ptr()? as *mut f32,
            None => std::ptr::null_mut(),
        };
        let met_ptr = match &metrics_dev {
            Some(t) => t.cuda_mut_ptr()? as *mut f64,
            None => std::ptr::null_mut(),
        };
        // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
        let rc = unsafe {
            anima_quantize_weight_nvfp4_f32(
                w_f32.cuda_ptr()? as *const f32,
                imp_ptr,
                out_q.cuda_mut_ptr()? as *mut u8,
                out_scale.cuda_mut_ptr()? as *mut u8,
                deq_ptr,
                met_ptr,
                scale_2,
                scale_2_dev.cuda_mut_ptr()? as *mut f32,
                rows as i32,
                cols as i32,
                mode,
                ctx.compute_stream(),
            )
        };
        check_rc_msg("anima_quantize_weight_nvfp4_f32", rc)?;
        let used_scale_2 = if scale_2 > 0.0 {
            scale_2
        } else {
            scale_2_dev.to_vec1::<f32>()?[0]
        };
        let metrics = metrics_dev
            .as_ref()
            .map(|m| finalize_metrics_from_buf(m, rows * cols))
            .transpose()?;
        Ok(NativeGpuNvfp4QuantResult {
            weight: out_q,
            scale_blocked: out_scale,
            scale_2: used_scale_2,
            scale_shape: [rows_pad, scale_cols_pad],
            deq: out_deq,
            metrics,
        })
    }
}

pub fn eval_quant_metrics_f32_gpu(
    orig: &Tensor,
    recon_a: &Tensor,
    recon_b: Option<&Tensor>,
) -> Result<(f32, f32, f32)> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (orig, recon_a, recon_b);
        Err(Error::Unsupported(
            "eval_quant_metrics_f32_gpu requires CUDA".to_string(),
        ))
    }
    #[cfg(feature = "cuda")]
    {
        let n_elems = orig.elem_count();
        if recon_a.elem_count() != n_elems {
            return Err(Error::ShapeMismatch(format!(
                "eval_quant_metrics_f32_gpu length mismatch: {n_elems} vs {}",
                recon_a.elem_count()
            )));
        }
        let orig = orig.to_dtype(DType::F32)?.contiguous()?;
        let recon_a = recon_a.to_dtype(DType::F32)?.contiguous()?;
        let ctx = require_cuda_contig(&orig, DType::F32, "orig")?;
        require_same_ctx(ctx, &recon_a, "recon_a")?;
        let recon_b_c = match recon_b {
            Some(b) => {
                if b.elem_count() != n_elems {
                    return Err(Error::ShapeMismatch(
                        "eval_quant_metrics_f32_gpu recon_b length mismatch".to_string(),
                    ));
                }
                let bc = b.to_dtype(DType::F32)?.contiguous()?;
                require_same_ctx(ctx, &bc, "recon_b")?;
                Some(bc)
            }
            None => None,
        };
        let metrics_dev = Tensor::zeros((24,), DType::U8, &orig.device())?;
        let b_ptr = match &recon_b_c {
            Some(t) => t.cuda_ptr()? as *const f32,
            None => std::ptr::null(),
        };
        // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
        let rc = unsafe {
            anima_eval_quant_metrics_f32(
                orig.cuda_ptr()? as *const f32,
                recon_a.cuda_ptr()? as *const f32,
                b_ptr,
                metrics_dev.cuda_mut_ptr()? as *mut f64,
                n_elems,
                ctx.compute_stream(),
            )
        };
        check_rc_msg("anima_eval_quant_metrics_f32", rc)?;
        finalize_metrics_from_buf(&metrics_dev, n_elems)
    }
}

pub fn quantize_weight_mxfp8_gptq_f32_gpu(
    w_f32: &Tensor,
    imp: &Tensor,
    u_tiles: &Tensor,
    u_valid: &Tensor,
    tile_size: usize,
    compute_metrics: bool,
) -> Result<NativeGpuMxfp8QuantResult> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (w_f32, imp, u_tiles, u_valid, tile_size, compute_metrics);
        Err(Error::Unsupported(
            "quantize_weight_mxfp8_gptq_f32_gpu requires CUDA".to_string(),
        ))
    }
    #[cfg(feature = "cuda")]
    {
        let (rows, cols) = w_f32.dims2()?;
        if rows == 0 || cols == 0 || !cols.is_multiple_of(32) || tile_size == 0 || tile_size > 128 {
            return Err(Error::InvalidArg(format!(
                "quantize_weight_mxfp8_gptq_f32_gpu invalid shape ({rows}, {cols}), tile={tile_size}"
            )));
        }
        let w_f32 = w_f32.to_dtype(DType::F32)?.contiguous()?;
        let imp = imp.to_dtype(DType::F32)?.contiguous()?;
        let u_tiles = u_tiles.to_dtype(DType::F32)?.contiguous()?;
        let u_valid = u_valid.to_dtype(DType::U8)?.contiguous()?;
        let ctx = require_cuda_contig(&w_f32, DType::F32, "w_f32")?;
        require_same_ctx(ctx, &imp, "imp")?;
        require_same_ctx(ctx, &u_tiles, "u_tiles")?;
        require_same_ctx(ctx, &u_valid, "u_valid")?;

        let dev = w_f32.device();
        let scale_cols = cols / 32;
        let rows_pad = rows.div_ceil(128) * 128;
        let scale_cols_pad = scale_cols.div_ceil(4) * 4;
        let out_q = Tensor::zeros((rows, cols), DType::U8, &dev)?;
        let out_scale = Tensor::zeros((rows_pad, scale_cols_pad), DType::U8, &dev)?;
        let metrics_dev = compute_metrics
            .then(|| Tensor::zeros((24,), DType::U8, &dev))
            .transpose()?;
        let met_ptr = match &metrics_dev {
            Some(t) => t.cuda_mut_ptr()? as *mut f64,
            None => std::ptr::null_mut(),
        };
        // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
        let rc = unsafe {
            anima_quantize_weight_mxfp8_gptq_f32(
                w_f32.cuda_ptr()? as *const f32,
                imp.cuda_ptr()? as *const f32,
                u_tiles.cuda_ptr()? as *const f32,
                u_valid.cuda_ptr()? as *const u8,
                out_q.cuda_mut_ptr()? as *mut u8,
                out_scale.cuda_mut_ptr()? as *mut u8,
                met_ptr,
                rows as i32,
                cols as i32,
                tile_size as i32,
                ctx.compute_stream(),
            )
        };
        check_rc_msg("anima_quantize_weight_mxfp8_gptq_f32", rc)?;
        let metrics = metrics_dev
            .as_ref()
            .map(|m| finalize_metrics_from_buf(m, rows * cols))
            .transpose()?;
        Ok(NativeGpuMxfp8QuantResult {
            weight: out_q,
            scale_blocked: out_scale,
            scale_shape: [rows_pad, scale_cols_pad],
            metrics,
        })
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
) -> Result<NativeGpuNvfp4QuantResult> {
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
        Err(Error::Unsupported(
            "quantize_weight_nvfp4_gptq_f32_gpu requires CUDA".to_string(),
        ))
    }
    #[cfg(feature = "cuda")]
    {
        let (rows, cols) = w_f32.dims2()?;
        if rows == 0 || cols == 0 || !cols.is_multiple_of(16) || tile_size == 0 || tile_size > 128 {
            return Err(Error::InvalidArg(format!(
                "quantize_weight_nvfp4_gptq_f32_gpu invalid shape ({rows}, {cols}), tile={tile_size}"
            )));
        }
        let w_f32 = w_f32.to_dtype(DType::F32)?.contiguous()?;
        let imp = imp.to_dtype(DType::F32)?.contiguous()?;
        let u_tiles = u_tiles.to_dtype(DType::F32)?.contiguous()?;
        let u_valid = u_valid.to_dtype(DType::U8)?.contiguous()?;
        let ctx = require_cuda_contig(&w_f32, DType::F32, "w_f32")?;
        require_same_ctx(ctx, &imp, "imp")?;
        require_same_ctx(ctx, &u_tiles, "u_tiles")?;
        require_same_ctx(ctx, &u_valid, "u_valid")?;

        let dev = w_f32.device();
        let scale_cols = cols / 16;
        let rows_pad = rows.div_ceil(128) * 128;
        let scale_cols_pad = scale_cols.div_ceil(4) * 4;
        let out_q = Tensor::zeros((rows, cols / 2), DType::U8, &dev)?;
        let out_scale = Tensor::zeros((rows_pad, scale_cols_pad), DType::U8, &dev)?;
        let scale_2_dev = Tensor::zeros((1,), DType::F32, &dev)?;
        let out_deq = return_deq
            .then(|| Tensor::zeros((rows, cols), DType::F32, &dev))
            .transpose()?;
        let metrics_dev = compute_metrics
            .then(|| Tensor::zeros((24,), DType::U8, &dev))
            .transpose()?;
        let deq_ptr = match &out_deq {
            Some(t) => t.cuda_mut_ptr()? as *mut f32,
            None => std::ptr::null_mut(),
        };
        let met_ptr = match &metrics_dev {
            Some(t) => t.cuda_mut_ptr()? as *mut f64,
            None => std::ptr::null_mut(),
        };
        // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
        let rc = unsafe {
            anima_quantize_weight_nvfp4_gptq_f32(
                w_f32.cuda_ptr()? as *const f32,
                imp.cuda_ptr()? as *const f32,
                u_tiles.cuda_ptr()? as *const f32,
                u_valid.cuda_ptr()? as *const u8,
                out_q.cuda_mut_ptr()? as *mut u8,
                out_scale.cuda_mut_ptr()? as *mut u8,
                deq_ptr,
                met_ptr,
                scale_2,
                scale_2_dev.cuda_mut_ptr()? as *mut f32,
                rows as i32,
                cols as i32,
                tile_size as i32,
                ctx.compute_stream(),
            )
        };
        check_rc_msg("anima_quantize_weight_nvfp4_gptq_f32", rc)?;
        let used_scale_2 = if scale_2 > 0.0 {
            scale_2
        } else {
            scale_2_dev.to_vec1::<f32>()?[0]
        };
        let metrics = metrics_dev
            .as_ref()
            .map(|m| finalize_metrics_from_buf(m, rows * cols))
            .transpose()?;
        Ok(NativeGpuNvfp4QuantResult {
            weight: out_q,
            scale_blocked: out_scale,
            scale_2: used_scale_2,
            scale_shape: [rows_pad, scale_cols_pad],
            deq: out_deq,
            metrics,
        })
    }
}
