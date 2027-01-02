use anyhow::{Result, bail};
use candle_core::{DType, Device, Tensor};
use safetensors::Dtype as StDtype;
use safetensors::tensor::TensorView;

use super::calibrate::LayerCalibration;
use super::gptq::{precompute_tile_factors, tempered_channel_importance};
use super::quantize::{QuantChoice, QuantFormat, QuantizeConfig, QuantizedEntry};
use super::quantize_ops::{Mxfp8QuantizedWeight, Nvfp4QuantizedWeight, ScaleCalibration};
use super::svdquant::{
    SvdBranch, deterministic_gaussian, fast_orthonormalize_cols, jacobi_eigen_desc,
    tempered_diag_weights,
};

struct GpuCalibPrep {
    imp_gpu: Tensor,
    gptq: Option<(Tensor, Tensor, usize)>,
}

fn prepare_gpu_calib(
    cols: usize,
    block_size: usize,
    cal: ScaleCalibration,
    calib: Option<&LayerCalibration>,
    device: &Device,
) -> Result<Option<GpuCalibPrep>> {
    let (Some(c), true) = (
        calib.filter(|c| c.in_features == cols && c.n_samples > 0),
        matches!(cal, ScaleCalibration::AwqMse | ScaleCalibration::Gptq),
    ) else {
        return Ok(None);
    };
    let imp = tempered_channel_importance(c);
    let imp_gpu = Tensor::from_vec(imp, (cols,), device)?;

    let gptq = if cal == ScaleCalibration::Gptq
        && c.tile_size > 0
        && c.tile_size <= 128
        && c.tile_size.is_multiple_of(block_size)
        && c.n_samples >= (4 * c.tile_size) as u64
    {
        let factors = precompute_tile_factors(c);
        let n_tiles = factors.len();
        let t2 = c.tile_size * c.tile_size;
        let mut u_flat = vec![0.0f32; n_tiles * t2];
        let mut u_valid = vec![0u8; n_tiles];
        for (ti, u_opt) in factors.into_iter().enumerate() {
            if let Some(u) = u_opt {
                u_valid[ti] = 1;
                let dst = &mut u_flat[ti * t2..(ti + 1) * t2];
                for (d, v) in dst.iter_mut().zip(u) {
                    *d = v as f32;
                }
            }
        }
        let u_tiles_gpu = Tensor::from_vec(u_flat, (n_tiles, c.tile_size, c.tile_size), device)?;
        let u_valid_gpu = Tensor::from_vec(u_valid, (n_tiles,), device)?;
        Some((u_tiles_gpu, u_valid_gpu, c.tile_size))
    } else {
        None
    };

    Ok(Some(GpuCalibPrep { imp_gpu, gptq }))
}

fn fallback_mode(cal: ScaleCalibration) -> i32 {
    if cal == ScaleCalibration::Amax { 0 } else { 1 }
}

#[allow(dead_code)]
pub(super) fn view_to_gpu_f32(view: &TensorView<'_>, device: &Device) -> Result<Tensor> {
    let dtype = match view.dtype() {
        StDtype::BF16 => DType::BF16,
        StDtype::F16 => DType::F16,
        StDtype::F32 => DType::F32,
        other => bail!("unsupported floating-point dtype for quantization: {other:?}"),
    };
    let cpu = Tensor::from_raw_buffer(view.data(), dtype, view.shape(), &Device::Cpu)?;
    let gpu = cpu.to_device(device)?;
    if dtype == DType::F32 {
        Ok(gpu)
    } else {
        Ok(gpu.to_dtype(DType::F32)?)
    }
}

fn download_u8_vec(t: &Tensor) -> Result<Vec<u8>> {
    Ok(t.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<u8>()?)
}

fn download_bf16_le_bytes(t_bf16: &Tensor) -> Result<Vec<u8>> {
    let cpu = t_bf16.to_device(&Device::Cpu)?.contiguous()?;
    let n = cpu.elem_count();
    let (storage, layout) = cpu.storage_and_layout();
    let candle_core::Storage::Cpu(candle_core::CpuStorage::BF16(v)) = &*storage else {
        bail!("expected CPU BF16 tensor");
    };
    let off = layout.start_offset();
    let slice = &v[off..off + n];
    let mut out = Vec::with_capacity(n * 2);
    for &x in slice {
        out.extend_from_slice(&x.to_bits().to_le_bytes());
    }
    Ok(out)
}

pub(super) fn quantize_mxfp8_tensor_gpu(
    w_gpu: &Tensor,
    cal: ScaleCalibration,
    calib: Option<&LayerCalibration>,
) -> Result<(Mxfp8QuantizedWeight, (f32, f32, f32))> {
    let (rows, cols) = w_gpu.dims2()?;
    let prep = prepare_gpu_calib(cols, 32, cal, calib, w_gpu.device())?;
    let res = match &prep {
        Some(GpuCalibPrep {
            imp_gpu,
            gptq: Some((u_tiles, u_valid, tile_size)),
        }) => anima_cuda_ops::quantize_weight_mxfp8_gptq_f32_gpu(
            w_gpu, imp_gpu, u_tiles, u_valid, *tile_size, true,
        )?,
        Some(GpuCalibPrep { imp_gpu, .. }) => {
            anima_cuda_ops::quantize_weight_mxfp8_f32_gpu(w_gpu, Some(imp_gpu), 2, true)?
        }
        None => {
            anima_cuda_ops::quantize_weight_mxfp8_f32_gpu(w_gpu, None, fallback_mode(cal), true)?
        }
    };
    let metrics = res.metrics.unwrap_or((0.0, 0.0, 0.0));
    let q = Mxfp8QuantizedWeight {
        weight: download_u8_vec(&res.weight)?,
        scale_blocked: download_u8_vec(&res.scale_blocked)?,
        rows,
        cols,
        scale_shape: res.scale_shape,
    };
    Ok((q, metrics))
}

fn quantize_nvfp4_tensor_gpu_with_prep(
    w_gpu: &Tensor,
    cal: ScaleCalibration,
    prep: Option<&GpuCalibPrep>,
    return_deq: bool,
    compute_metrics: bool,
) -> Result<anima_cuda_ops::GpuNvfp4QuantResult> {
    let res = match prep {
        Some(GpuCalibPrep {
            imp_gpu,
            gptq: Some((u_tiles, u_valid, tile_size)),
        }) => anima_cuda_ops::quantize_weight_nvfp4_gptq_f32_gpu(
            w_gpu,
            imp_gpu,
            u_tiles,
            u_valid,
            *tile_size,
            0.0,
            return_deq,
            compute_metrics,
        )?,
        Some(GpuCalibPrep { imp_gpu, .. }) => anima_cuda_ops::quantize_weight_nvfp4_f32_gpu(
            w_gpu,
            Some(imp_gpu),
            2,
            0.0,
            return_deq,
            compute_metrics,
        )?,
        None => anima_cuda_ops::quantize_weight_nvfp4_f32_gpu(
            w_gpu,
            None,
            fallback_mode(cal),
            0.0,
            return_deq,
            compute_metrics,
        )?,
    };
    Ok(res)
}

fn download_nvfp4_gpu(
    res: &anima_cuda_ops::GpuNvfp4QuantResult,
    rows: usize,
    cols: usize,
) -> Result<Nvfp4QuantizedWeight> {
    Ok(Nvfp4QuantizedWeight {
        weight: download_u8_vec(&res.weight)?,
        scale_blocked: download_u8_vec(&res.scale_blocked)?,
        scale_2: res.scale_2,
        rows,
        cols,
        scale_shape: res.scale_shape,
    })
}

pub(super) fn quantize_nvfp4_tensor_gpu(
    w_gpu: &Tensor,
    cal: ScaleCalibration,
    calib: Option<&LayerCalibration>,
) -> Result<(Nvfp4QuantizedWeight, (f32, f32, f32))> {
    let (rows, cols) = w_gpu.dims2()?;
    let prep = prepare_gpu_calib(cols, 16, cal, calib, w_gpu.device())?;
    let res = quantize_nvfp4_tensor_gpu_with_prep(w_gpu, cal, prep.as_ref(), false, true)?;
    let metrics = res.metrics.unwrap_or((0.0, 0.0, 0.0));
    let q = download_nvfp4_gpu(&res, rows, cols)?;
    Ok((q, metrics))
}

fn decompose_svd_branch_gpu_tensors(
    target_gpu: &Tensor,
    rank: usize,
    d_opt: Option<&Tensor>,
) -> Result<(Tensor, Tensor, Tensor, usize)> {
    let (rows, cols) = target_gpu.dims2()?;
    let device = target_gpu.device();
    let r = rank.min(rows / 4).min(cols / 4).max(1);
    let l = (r + 8).min(rows).min(cols);

    let w_s = match d_opt {
        Some(d) => target_gpu.broadcast_mul(d)?,
        None => target_gpu.clone(),
    };
    let w_s_t = w_s.transpose(0, 1)?.contiguous()?;

    let omega = deterministic_gaussian(
        cols,
        l,
        0x51D_A110 ^ ((rows as u64) << 16) ^ cols as u64,
        device,
    )?;
    let mut q = fast_orthonormalize_cols(&w_s.matmul(&omega)?)?;
    for _ in 0..2 {
        let z = fast_orthonormalize_cols(&w_s_t.matmul(&q)?)?;
        q = fast_orthonormalize_cols(&w_s.matmul(&z)?)?;
    }

    let b = q.transpose(0, 1)?.contiguous()?.matmul(&w_s)?;
    let g_cpu = b
        .matmul(&b.transpose(0, 1)?.contiguous()?)?
        .flatten_all()?
        .to_device(&Device::Cpu)?
        .to_vec1::<f32>()?;
    let g_f64: Vec<f64> = g_cpu.into_iter().map(f64::from).collect();
    let (eigvals, eigvecs) = jacobi_eigen_desc(&g_f64, l);

    let mut ub_data = vec![0.0f32; l * r];
    let mut sqrt_s = vec![0.0f32; r];
    let mut inv_sqrt_s = vec![0.0f32; r];
    for c_idx in 0..r {
        let sigma = eigvals[c_idx].max(0.0).sqrt();
        let ss = sigma.sqrt();
        sqrt_s[c_idx] = ss as f32;
        inv_sqrt_s[c_idx] = if ss > 1e-12 { (1.0 / ss) as f32 } else { 0.0 };
        for row_idx in 0..l {
            ub_data[row_idx * r + c_idx] = eigvecs[row_idx * l + c_idx] as f32;
        }
    }

    let ub = Tensor::from_vec(ub_data, (l, r), device)?;
    let u_r = q.matmul(&ub)?;
    let v_scaled = ub.transpose(0, 1)?.contiguous()?.matmul(&b)?;
    let v_t = match d_opt {
        Some(d) => v_scaled.broadcast_div(d)?,
        None => v_scaled,
    };

    let sqrt_row = Tensor::from_vec(sqrt_s, (1, r), device)?;
    let inv_sqrt_col = Tensor::from_vec(inv_sqrt_s, (r, 1), device)?;
    let down_t = v_t
        .broadcast_mul(&inv_sqrt_col)?
        .transpose(0, 1)?
        .contiguous()?;
    let up_t = u_r
        .broadcast_mul(&sqrt_row)?
        .transpose(0, 1)?
        .contiguous()?;

    let down_bf16 = down_t.to_dtype(DType::BF16)?;
    let up_bf16 = up_t.to_dtype(DType::BF16)?;
    let approx = down_bf16
        .to_dtype(DType::F32)?
        .matmul(&up_bf16.to_dtype(DType::F32)?)?
        .transpose(0, 1)?
        .contiguous()?;
    Ok((down_bf16, up_bf16, approx, r))
}

/// GPU-resident alternating residual SVDQuant-NVFP4 decomposition minimizing `||W - (W_lr + Q(R))||_2`.
pub(super) fn decompose_svd_alternating_nvfp4_gpu(
    w_gpu: &Tensor,
    rank: usize,
    iters: usize,
    cal: ScaleCalibration,
    calib: Option<&LayerCalibration>,
) -> Result<(Nvfp4QuantizedWeight, SvdBranch, (f32, f32, f32))> {
    let (rows, cols) = w_gpu.dims2()?;
    let device = w_gpu.device();
    let n_iters = iters.max(1);

    let d_opt: Option<Tensor> = calib
        .filter(|c| c.in_features == cols && c.n_samples > 0)
        .map(|c| Tensor::from_vec(tempered_diag_weights(c), (1, cols), device))
        .transpose()?;
    let prep = prepare_gpu_calib(cols, 16, cal, calib, device)?;

    let (mut best_down, mut best_up, approx0, used_rank) =
        decompose_svd_branch_gpu_tensors(w_gpu, rank, d_opt.as_ref())?;
    let residual0 = (w_gpu - &approx0)?;
    let mut best_q =
        quantize_nvfp4_tensor_gpu_with_prep(&residual0, cal, prep.as_ref(), true, false)?;
    let mut cur_deq_r = best_q
        .deq
        .take()
        .ok_or_else(|| anyhow::anyhow!("missing GPU deq tensor"))?;
    let mut best_metrics =
        anima_cuda_ops::eval_quant_metrics_f32_gpu(w_gpu, &approx0, Some(&cur_deq_r))?;

    for _iter in 1..n_iters {
        let target_lr = (w_gpu - &cur_deq_r)?;
        let (down_bf16, up_bf16, approx, _) =
            decompose_svd_branch_gpu_tensors(&target_lr, rank, d_opt.as_ref())?;
        let residual = (w_gpu - &approx)?;
        let mut q =
            quantize_nvfp4_tensor_gpu_with_prep(&residual, cal, prep.as_ref(), true, false)?;
        let deq_r = q
            .deq
            .take()
            .ok_or_else(|| anyhow::anyhow!("missing GPU deq tensor"))?;
        let metrics = anima_cuda_ops::eval_quant_metrics_f32_gpu(w_gpu, &approx, Some(&deq_r))?;
        cur_deq_r = deq_r;
        if metrics.0 > best_metrics.0 {
            best_down = down_bf16;
            best_up = up_bf16;
            best_q = q;
            best_metrics = metrics;
        }
    }

    let q_host = download_nvfp4_gpu(&best_q, rows, cols)?;
    let branch = SvdBranch {
        down_t_bf16: download_bf16_le_bytes(&best_down)?,
        up_t_bf16: download_bf16_le_bytes(&best_up)?,
        approx_f32: Vec::new(),
        residual_f32: Vec::new(),
        rank: used_rank,
        in_dim: cols,
        out_dim: rows,
    };
    Ok((q_host, branch, best_metrics))
}

#[allow(dead_code)]
fn quantize_and_eval_gpu(
    w_gpu: &Tensor,
    rows: usize,
    cols: usize,
    format: QuantFormat,
    cfg: &QuantizeConfig,
    calib: Option<&LayerCalibration>,
) -> Result<(QuantizedEntry, (f32, f32, f32))> {
    let cal = cfg.scale_calibration;
    match format {
        QuantFormat::Mxfp8 => {
            let (q, metrics) = quantize_mxfp8_tensor_gpu(w_gpu, cal, calib)?;
            Ok((QuantizedEntry::Mxfp8(q), metrics))
        }
        QuantFormat::Nvfp4 if cfg.svd_rank > 0 && rows >= 32 && cols >= 32 => {
            let (q, branch, metrics) = decompose_svd_alternating_nvfp4_gpu(
                w_gpu,
                cfg.svd_rank,
                cfg.svd_iters,
                cal,
                calib,
            )?;
            Ok((QuantizedEntry::Nvfp4(q, Some(Box::new(branch))), metrics))
        }
        QuantFormat::Nvfp4 => {
            let (q, metrics) = quantize_nvfp4_tensor_gpu(w_gpu, cal, calib)?;
            Ok((QuantizedEntry::Nvfp4(q, None), metrics))
        }
    }
}

#[allow(dead_code)]
pub(super) fn quantize_with_fallback_gpu(
    w_gpu: &Tensor,
    rows: usize,
    cols: usize,
    initial_fmt: QuantFormat,
    cfg: &QuantizeConfig,
    calib: Option<&LayerCalibration>,
) -> Result<QuantChoice> {
    let (entry, metrics) = quantize_and_eval_gpu(w_gpu, rows, cols, initial_fmt, cfg, calib)?;
    let Some(min_sqnr) = cfg.min_sqnr_db else {
        return Ok((Some((entry, initial_fmt)), metrics));
    };
    if metrics.0 >= min_sqnr {
        return Ok((Some((entry, initial_fmt)), metrics));
    }
    if initial_fmt == QuantFormat::Nvfp4 && cfg.fallback_to_mxfp8 && cols.is_multiple_of(32) {
        let (m8_entry, m8_metrics) =
            quantize_and_eval_gpu(w_gpu, rows, cols, QuantFormat::Mxfp8, cfg, calib)?;
        return if m8_metrics.0 >= min_sqnr {
            Ok((Some((m8_entry, QuantFormat::Mxfp8)), m8_metrics))
        } else {
            Ok((None, m8_metrics))
        };
    }
    Ok((None, metrics))
}

/// Public GPU helper to quantize a row-major `[rows, cols]` f32 slice to MXFP8 on CUDA.
pub fn quantize_mxfp8_f32_gpu(
    weights: &[f32],
    rows: usize,
    cols: usize,
    cal: ScaleCalibration,
    calib: Option<&LayerCalibration>,
    device: &Device,
) -> Result<(Mxfp8QuantizedWeight, (f32, f32, f32))> {
    let w_gpu = Tensor::from_slice(weights, (rows, cols), device)?;
    quantize_mxfp8_tensor_gpu(&w_gpu, cal, calib)
}

/// Public GPU helper to quantize a row-major `[rows, cols]` f32 slice to NVFP4 on CUDA.
pub fn quantize_nvfp4_f32_gpu(
    weights: &[f32],
    rows: usize,
    cols: usize,
    cal: ScaleCalibration,
    calib: Option<&LayerCalibration>,
    device: &Device,
) -> Result<(Nvfp4QuantizedWeight, (f32, f32, f32))> {
    let w_gpu = Tensor::from_slice(weights, (rows, cols), device)?;
    quantize_nvfp4_tensor_gpu(&w_gpu, cal, calib)
}
