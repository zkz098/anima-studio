use std::ffi::c_void;

use candle_core::{DType, Result, Storage, Tensor, bail};

use super::ffi::*;
use super::{f32_ptr, f64_ptr, u8_ptr};
use crate::{GpuMxfp8QuantResult, GpuNvfp4QuantResult};

fn finalize_metrics_from_buf(metrics_dev: &Tensor, n_elems: usize) -> Result<(f32, f32, f32)> {
    let vals = metrics_dev.to_vec1::<f64>()?;
    let (sig, noise, max_err) = (vals[0], vals[1], vals[2] as f32);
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

pub fn quantize_weight_mxfp8_f32_gpu(
    w_f32: &Tensor,
    imp: Option<&Tensor>,
    mode: i32,
    compute_metrics: bool,
) -> Result<GpuMxfp8QuantResult> {
    let (rows, cols) = w_f32.dims2()?;
    if rows == 0 || cols == 0 || !cols.is_multiple_of(32) {
        bail!("quantize_weight_mxfp8_f32_gpu requires cols divisible by 32, got ({rows}, {cols})");
    }
    let w_f32 = w_f32.to_dtype(DType::F32)?.contiguous()?;
    let imp_contig = match imp {
        Some(t) => Some(t.to_dtype(DType::F32)?.contiguous()?),
        None => None,
    };
    let dev = w_f32.device();
    let scale_cols = cols / 32;
    let rows_pad = rows.div_ceil(128) * 128;
    let scale_cols_pad = scale_cols.div_ceil(4) * 4;

    let out_q = Tensor::zeros((rows, cols), DType::U8, dev)?;
    let out_scale = Tensor::zeros((rows_pad, scale_cols_pad), DType::U8, dev)?;
    let metrics_dev = if compute_metrics {
        Some(Tensor::zeros((3,), DType::F64, dev)?)
    } else {
        None
    };

    {
        let (ws, wl) = w_f32.storage_and_layout();
        let (qs, ql) = out_q.storage_and_layout();
        let (ss, sl) = out_scale.storage_and_layout();
        let (Storage::Cuda(wc), Storage::Cuda(qc), Storage::Cuda(sc)) = (&*ws, &*qs, &*ss) else {
            bail!("quantize_weight_mxfp8_f32_gpu requires CUDA tensors");
        };
        let stream = wc.device.cuda_stream();
        let (wp, _gw) = f32_ptr(wc, wl, &stream)?;
        let (qp, _gq) = u8_ptr(qc, ql, &stream)?;
        let (sp, _gs) = u8_ptr(sc, sl, &stream)?;

        let imp_guard = imp_contig.as_ref().map(|t| t.storage_and_layout());
        let (imp_ptr, _gimp) = match &imp_guard {
            Some((s, l)) => match &**s {
                Storage::Cuda(c) => {
                    let (p, g) = f32_ptr(c, l, &stream)?;
                    (p as *const f32, Some(g))
                }
                _ => bail!("imp tensor must be on CUDA"),
            },
            None => (std::ptr::null(), None),
        };

        let met_guard = metrics_dev.as_ref().map(|t| t.storage_and_layout());
        let (met_ptr, _gmet) = match &met_guard {
            Some((s, l)) => match &**s {
                Storage::Cuda(c) => {
                    let (p, g) = f64_ptr(c, l, &stream)?;
                    (p as *mut f64, Some(g))
                }
                _ => bail!("metrics tensor must be on CUDA"),
            },
            None => (std::ptr::null_mut(), None),
        };

        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes and dtypes on the active stream.
        let rc = unsafe {
            anima_quantize_weight_mxfp8_f32(
                wp as *const f32,
                imp_ptr,
                qp as *mut u8,
                sp as *mut u8,
                met_ptr,
                rows as i32,
                cols as i32,
                mode,
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_quantize_weight_mxfp8_f32 failed with error code {rc}");
        }
    }

    let metrics = match &metrics_dev {
        Some(m) => Some(finalize_metrics_from_buf(m, rows * cols)?),
        None => None,
    };

    Ok(GpuMxfp8QuantResult {
        weight: out_q,
        scale_blocked: out_scale,
        scale_shape: [rows_pad, scale_cols_pad],
        metrics,
    })
}

pub fn quantize_weight_nvfp4_f32_gpu(
    w_f32: &Tensor,
    imp: Option<&Tensor>,
    mode: i32,
    scale_2: f32,
    return_deq: bool,
    compute_metrics: bool,
) -> Result<GpuNvfp4QuantResult> {
    let (rows, cols) = w_f32.dims2()?;
    if rows == 0 || cols == 0 || !cols.is_multiple_of(16) {
        bail!("quantize_weight_nvfp4_f32_gpu requires cols divisible by 16, got ({rows}, {cols})");
    }
    let w_f32 = w_f32.to_dtype(DType::F32)?.contiguous()?;
    let imp_contig = match imp {
        Some(t) => Some(t.to_dtype(DType::F32)?.contiguous()?),
        None => None,
    };
    let dev = w_f32.device();
    let scale_cols = cols / 16;
    let rows_pad = rows.div_ceil(128) * 128;
    let scale_cols_pad = scale_cols.div_ceil(4) * 4;

    let out_q = Tensor::zeros((rows, cols / 2), DType::U8, dev)?;
    let out_scale = Tensor::zeros((rows_pad, scale_cols_pad), DType::U8, dev)?;
    let scale_2_dev = Tensor::zeros((1,), DType::F32, dev)?;
    let out_deq = if return_deq {
        Some(Tensor::zeros((rows, cols), DType::F32, dev)?)
    } else {
        None
    };
    let metrics_dev = if compute_metrics {
        Some(Tensor::zeros((3,), DType::F64, dev)?)
    } else {
        None
    };

    {
        let (ws, wl) = w_f32.storage_and_layout();
        let (qs, ql) = out_q.storage_and_layout();
        let (ss, sl) = out_scale.storage_and_layout();
        let (s2s, s2l) = scale_2_dev.storage_and_layout();
        let (Storage::Cuda(wc), Storage::Cuda(qc), Storage::Cuda(sc), Storage::Cuda(s2c)) =
            (&*ws, &*qs, &*ss, &*s2s)
        else {
            bail!("quantize_weight_nvfp4_f32_gpu requires CUDA tensors");
        };
        let stream = wc.device.cuda_stream();
        let (wp, _gw) = f32_ptr(wc, wl, &stream)?;
        let (qp, _gq) = u8_ptr(qc, ql, &stream)?;
        let (sp, _gs) = u8_ptr(sc, sl, &stream)?;
        let (s2p, _gs2) = f32_ptr(s2c, s2l, &stream)?;

        let imp_guard = imp_contig.as_ref().map(|t| t.storage_and_layout());
        let (imp_ptr, _gimp) = match &imp_guard {
            Some((s, l)) => match &**s {
                Storage::Cuda(c) => {
                    let (p, g) = f32_ptr(c, l, &stream)?;
                    (p as *const f32, Some(g))
                }
                _ => bail!("imp tensor must be on CUDA"),
            },
            None => (std::ptr::null(), None),
        };

        let deq_guard = out_deq.as_ref().map(|t| t.storage_and_layout());
        let (deq_ptr, _gdeq) = match &deq_guard {
            Some((s, l)) => match &**s {
                Storage::Cuda(c) => {
                    let (p, g) = f32_ptr(c, l, &stream)?;
                    (p as *mut f32, Some(g))
                }
                _ => bail!("deq tensor must be on CUDA"),
            },
            None => (std::ptr::null_mut(), None),
        };

        let met_guard = metrics_dev.as_ref().map(|t| t.storage_and_layout());
        let (met_ptr, _gmet) = match &met_guard {
            Some((s, l)) => match &**s {
                Storage::Cuda(c) => {
                    let (p, g) = f64_ptr(c, l, &stream)?;
                    (p as *mut f64, Some(g))
                }
                _ => bail!("metrics tensor must be on CUDA"),
            },
            None => (std::ptr::null_mut(), None),
        };

        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes and dtypes on the active stream.
        let rc = unsafe {
            anima_quantize_weight_nvfp4_f32(
                wp as *const f32,
                imp_ptr,
                qp as *mut u8,
                sp as *mut u8,
                deq_ptr,
                met_ptr,
                scale_2,
                s2p as *mut f32,
                rows as i32,
                cols as i32,
                mode,
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_quantize_weight_nvfp4_f32 failed with error code {rc}");
        }
    }

    let used_scale_2 = if scale_2 > 0.0 {
        scale_2
    } else {
        scale_2_dev.to_vec1::<f32>()?[0]
    };
    let metrics = match &metrics_dev {
        Some(m) => Some(finalize_metrics_from_buf(m, rows * cols)?),
        None => None,
    };

    Ok(GpuNvfp4QuantResult {
        weight: out_q,
        scale_blocked: out_scale,
        scale_2: used_scale_2,
        scale_shape: [rows_pad, scale_cols_pad],
        deq: out_deq,
        metrics,
    })
}

pub fn eval_quant_metrics_f32_gpu(
    orig: &Tensor,
    recon_a: &Tensor,
    recon_b: Option<&Tensor>,
) -> Result<(f32, f32, f32)> {
    let n_elems = orig.elem_count();
    if recon_a.elem_count() != n_elems {
        bail!(
            "eval_quant_metrics_f32_gpu length mismatch: {} vs {}",
            n_elems,
            recon_a.elem_count()
        );
    }
    let orig = orig.to_dtype(DType::F32)?.contiguous()?;
    let recon_a = recon_a.to_dtype(DType::F32)?.contiguous()?;
    let recon_b_contig = match recon_b {
        Some(b) => {
            if b.elem_count() != n_elems {
                bail!("eval_quant_metrics_f32_gpu recon_b length mismatch");
            }
            Some(b.to_dtype(DType::F32)?.contiguous()?)
        }
        None => None,
    };
    let metrics_dev = Tensor::zeros((3,), DType::F64, orig.device())?;

    {
        let (os, ol) = orig.storage_and_layout();
        let (as_, al) = recon_a.storage_and_layout();
        let (ms, ml) = metrics_dev.storage_and_layout();
        let (Storage::Cuda(oc), Storage::Cuda(ac), Storage::Cuda(mc)) = (&*os, &*as_, &*ms) else {
            bail!("eval_quant_metrics_f32_gpu requires CUDA tensors");
        };
        let stream = oc.device.cuda_stream();
        let (op, _go) = f32_ptr(oc, ol, &stream)?;
        let (ap, _ga) = f32_ptr(ac, al, &stream)?;
        let (mp, _gm) = f64_ptr(mc, ml, &stream)?;

        let b_guard = recon_b_contig.as_ref().map(|t| t.storage_and_layout());
        let (bp, _gb) = match &b_guard {
            Some((s, l)) => match &**s {
                Storage::Cuda(c) => {
                    let (p, g) = f32_ptr(c, l, &stream)?;
                    (p as *const f32, Some(g))
                }
                _ => bail!("recon_b tensor must be on CUDA"),
            },
            None => (std::ptr::null(), None),
        };

        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes and dtypes on the active stream.
        let rc = unsafe {
            anima_eval_quant_metrics_f32(
                op as *const f32,
                ap as *const f32,
                bp,
                mp as *mut f64,
                n_elems,
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_eval_quant_metrics_f32 failed with error code {rc}");
        }
    }

    finalize_metrics_from_buf(&metrics_dev, n_elems)
}

pub fn quantize_weight_mxfp8_gptq_f32_gpu(
    w_f32: &Tensor,
    imp: &Tensor,
    u_tiles: &Tensor,
    u_valid: &Tensor,
    tile_size: usize,
    compute_metrics: bool,
) -> Result<GpuMxfp8QuantResult> {
    let (rows, cols) = w_f32.dims2()?;
    if rows == 0 || cols == 0 || !cols.is_multiple_of(32) || tile_size == 0 || tile_size > 128 {
        bail!(
            "quantize_weight_mxfp8_gptq_f32_gpu invalid shape ({rows}, {cols}), tile={tile_size}"
        );
    }
    let w_f32 = w_f32.to_dtype(DType::F32)?.contiguous()?;
    let imp = imp.to_dtype(DType::F32)?.contiguous()?;
    let u_tiles = u_tiles.to_dtype(DType::F32)?.contiguous()?;
    let u_valid = u_valid.to_dtype(DType::U8)?.contiguous()?;
    let dev = w_f32.device();
    let scale_cols = cols / 32;
    let rows_pad = rows.div_ceil(128) * 128;
    let scale_cols_pad = scale_cols.div_ceil(4) * 4;

    let out_q = Tensor::zeros((rows, cols), DType::U8, dev)?;
    let out_scale = Tensor::zeros((rows_pad, scale_cols_pad), DType::U8, dev)?;
    let metrics_dev = if compute_metrics {
        Some(Tensor::zeros((3,), DType::F64, dev)?)
    } else {
        None
    };

    {
        let (ws, wl) = w_f32.storage_and_layout();
        let (is_, il) = imp.storage_and_layout();
        let (us, ul) = u_tiles.storage_and_layout();
        let (vs, vl) = u_valid.storage_and_layout();
        let (qs, ql) = out_q.storage_and_layout();
        let (ss, sl) = out_scale.storage_and_layout();
        let (
            Storage::Cuda(wc),
            Storage::Cuda(ic),
            Storage::Cuda(uc),
            Storage::Cuda(vc),
            Storage::Cuda(qc),
            Storage::Cuda(sc),
        ) = (&*ws, &*is_, &*us, &*vs, &*qs, &*ss)
        else {
            bail!("quantize_weight_mxfp8_gptq_f32_gpu requires CUDA tensors");
        };
        let stream = wc.device.cuda_stream();
        let (wp, _gw) = f32_ptr(wc, wl, &stream)?;
        let (ip, _gi) = f32_ptr(ic, il, &stream)?;
        let (up, _gu) = f32_ptr(uc, ul, &stream)?;
        let (vp, _gv) = u8_ptr(vc, vl, &stream)?;
        let (qp, _gq) = u8_ptr(qc, ql, &stream)?;
        let (sp, _gs) = u8_ptr(sc, sl, &stream)?;

        let met_guard = metrics_dev.as_ref().map(|t| t.storage_and_layout());
        let (met_ptr, _gmet) = match &met_guard {
            Some((s, l)) => match &**s {
                Storage::Cuda(c) => {
                    let (p, g) = f64_ptr(c, l, &stream)?;
                    (p as *mut f64, Some(g))
                }
                _ => bail!("metrics tensor must be on CUDA"),
            },
            None => (std::ptr::null_mut(), None),
        };

        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes and dtypes on the active stream.
        let rc = unsafe {
            anima_quantize_weight_mxfp8_gptq_f32(
                wp as *const f32,
                ip as *const f32,
                up as *const f32,
                vp as *const u8,
                qp as *mut u8,
                sp as *mut u8,
                met_ptr,
                rows as i32,
                cols as i32,
                tile_size as i32,
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_quantize_weight_mxfp8_gptq_f32 failed with error code {rc}");
        }
    }

    let metrics = match &metrics_dev {
        Some(m) => Some(finalize_metrics_from_buf(m, rows * cols)?),
        None => None,
    };

    Ok(GpuMxfp8QuantResult {
        weight: out_q,
        scale_blocked: out_scale,
        scale_shape: [rows_pad, scale_cols_pad],
        metrics,
    })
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
    let (rows, cols) = w_f32.dims2()?;
    if rows == 0 || cols == 0 || !cols.is_multiple_of(16) || tile_size == 0 || tile_size > 128 {
        bail!(
            "quantize_weight_nvfp4_gptq_f32_gpu invalid shape ({rows}, {cols}), tile={tile_size}"
        );
    }
    let w_f32 = w_f32.to_dtype(DType::F32)?.contiguous()?;
    let imp = imp.to_dtype(DType::F32)?.contiguous()?;
    let u_tiles = u_tiles.to_dtype(DType::F32)?.contiguous()?;
    let u_valid = u_valid.to_dtype(DType::U8)?.contiguous()?;
    let dev = w_f32.device();
    let scale_cols = cols / 16;
    let rows_pad = rows.div_ceil(128) * 128;
    let scale_cols_pad = scale_cols.div_ceil(4) * 4;

    let out_q = Tensor::zeros((rows, cols / 2), DType::U8, dev)?;
    let out_scale = Tensor::zeros((rows_pad, scale_cols_pad), DType::U8, dev)?;
    let scale_2_dev = Tensor::zeros((1,), DType::F32, dev)?;
    let out_deq = if return_deq {
        Some(Tensor::zeros((rows, cols), DType::F32, dev)?)
    } else {
        None
    };
    let metrics_dev = if compute_metrics {
        Some(Tensor::zeros((3,), DType::F64, dev)?)
    } else {
        None
    };

    {
        let (ws, wl) = w_f32.storage_and_layout();
        let (is_, il) = imp.storage_and_layout();
        let (us, ul) = u_tiles.storage_and_layout();
        let (vs, vl) = u_valid.storage_and_layout();
        let (qs, ql) = out_q.storage_and_layout();
        let (ss, sl) = out_scale.storage_and_layout();
        let (s2s, s2l) = scale_2_dev.storage_and_layout();
        let (
            Storage::Cuda(wc),
            Storage::Cuda(ic),
            Storage::Cuda(uc),
            Storage::Cuda(vc),
            Storage::Cuda(qc),
            Storage::Cuda(sc),
            Storage::Cuda(s2c),
        ) = (&*ws, &*is_, &*us, &*vs, &*qs, &*ss, &*s2s)
        else {
            bail!("quantize_weight_nvfp4_gptq_f32_gpu requires CUDA tensors");
        };
        let stream = wc.device.cuda_stream();
        let (wp, _gw) = f32_ptr(wc, wl, &stream)?;
        let (ip, _gi) = f32_ptr(ic, il, &stream)?;
        let (up, _gu) = f32_ptr(uc, ul, &stream)?;
        let (vp, _gv) = u8_ptr(vc, vl, &stream)?;
        let (qp, _gq) = u8_ptr(qc, ql, &stream)?;
        let (sp, _gs) = u8_ptr(sc, sl, &stream)?;
        let (s2p, _gs2) = f32_ptr(s2c, s2l, &stream)?;

        let deq_guard = out_deq.as_ref().map(|t| t.storage_and_layout());
        let (deq_ptr, _gdeq) = match &deq_guard {
            Some((s, l)) => match &**s {
                Storage::Cuda(c) => {
                    let (p, g) = f32_ptr(c, l, &stream)?;
                    (p as *mut f32, Some(g))
                }
                _ => bail!("deq tensor must be on CUDA"),
            },
            None => (std::ptr::null_mut(), None),
        };

        let met_guard = metrics_dev.as_ref().map(|t| t.storage_and_layout());
        let (met_ptr, _gmet) = match &met_guard {
            Some((s, l)) => match &**s {
                Storage::Cuda(c) => {
                    let (p, g) = f64_ptr(c, l, &stream)?;
                    (p as *mut f64, Some(g))
                }
                _ => bail!("metrics tensor must be on CUDA"),
            },
            None => (std::ptr::null_mut(), None),
        };

        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes and dtypes on the active stream.
        let rc = unsafe {
            anima_quantize_weight_nvfp4_gptq_f32(
                wp as *const f32,
                ip as *const f32,
                up as *const f32,
                vp as *const u8,
                qp as *mut u8,
                sp as *mut u8,
                deq_ptr,
                met_ptr,
                scale_2,
                s2p as *mut f32,
                rows as i32,
                cols as i32,
                tile_size as i32,
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_quantize_weight_nvfp4_gptq_f32 failed with error code {rc}");
        }
    }

    let used_scale_2 = if scale_2 > 0.0 {
        scale_2
    } else {
        scale_2_dev.to_vec1::<f32>()?[0]
    };
    let metrics = match &metrics_dev {
        Some(m) => Some(finalize_metrics_from_buf(m, rows * cols)?),
        None => None,
    };

    Ok(GpuNvfp4QuantResult {
        weight: out_q,
        scale_blocked: out_scale,
        scale_2: used_scale_2,
        scale_shape: [rows_pad, scale_cols_pad],
        deq: out_deq,
        metrics,
    })
}
