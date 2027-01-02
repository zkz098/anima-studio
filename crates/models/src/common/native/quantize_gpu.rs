use anima_tensor::{DType, Device, Tensor};
use anyhow::{Result, bail};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::common::quant::gptq::{
    cholesky_lower, invert_lower, precompute_tile_factors, tempered_channel_importance,
};
use crate::common::quant::quantize::{QuantChoice, QuantFormat, QuantizeConfig, QuantizedEntry};
use crate::common::quant::svdquant::{jacobi_eigen_desc, tempered_diag_weights};
use crate::common::quant::{
    LayerCalibration, Mxfp8QuantizedWeight, Nvfp4QuantizedWeight, ScaleCalibration, SvdBranch,
};
use safetensors::Dtype as StDtype;
use safetensors::tensor::TensorView;

struct NativeGpuCalibPrep {
    imp_gpu: Tensor,
    gptq: Option<(Tensor, Tensor, usize)>,
}

fn prepare_gpu_calib(
    cols: usize,
    block_size: usize,
    cal: ScaleCalibration,
    calib: Option<&LayerCalibration>,
    device: &Device,
) -> Result<Option<NativeGpuCalibPrep>> {
    let (Some(c), true) = (
        calib.filter(|c| c.in_features == cols && c.n_samples > 0),
        matches!(cal, ScaleCalibration::AwqMse | ScaleCalibration::Gptq),
    ) else {
        return Ok(None);
    };
    let imp = tempered_channel_importance(c);
    let imp_gpu = Tensor::from_slice(&imp, (cols,), device)?;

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
        let u_tiles_gpu = Tensor::from_slice(&u_flat, (n_tiles, c.tile_size, c.tile_size), device)?;
        let u_valid_gpu = Tensor::from_slice(&u_valid, (n_tiles,), device)?;
        Some((u_tiles_gpu, u_valid_gpu, c.tile_size))
    } else {
        None
    };

    Ok(Some(NativeGpuCalibPrep { imp_gpu, gptq }))
}

fn fallback_mode(cal: ScaleCalibration) -> i32 {
    if cal == ScaleCalibration::Amax { 0 } else { 1 }
}

fn download_bf16_le_bytes(t_bf16: &Tensor) -> Result<Vec<u8>> {
    let cpu = t_bf16.contiguous()?.to_device(&Device::Cpu)?;
    if cpu.dtype() != DType::BF16 {
        bail!(
            "expected BF16 tensor in download_bf16_le_bytes, got {}",
            cpu.dtype().name()
        );
    }
    Ok(cpu.host_bytes()?.to_vec())
}

fn download_nvfp4_gpu(
    res: &anima_cuda_ops::native::NativeGpuNvfp4QuantResult,
    rows: usize,
    cols: usize,
) -> Result<Nvfp4QuantizedWeight> {
    Ok(Nvfp4QuantizedWeight {
        weight: res.weight.to_vec1::<u8>()?,
        scale_blocked: res.scale_blocked.to_vec1::<u8>()?,
        scale_2: res.scale_2,
        rows,
        cols,
        scale_shape: res.scale_shape,
    })
}

fn native_quantize_nvfp4_with_prep(
    w_gpu: &Tensor,
    cal: ScaleCalibration,
    prep: Option<&NativeGpuCalibPrep>,
    return_deq: bool,
    compute_metrics: bool,
) -> Result<anima_cuda_ops::native::NativeGpuNvfp4QuantResult> {
    let res = match prep {
        Some(NativeGpuCalibPrep {
            imp_gpu,
            gptq: Some((u_tiles, u_valid, tile_size)),
        }) => anima_cuda_ops::native::quantize_weight_nvfp4_gptq_f32_gpu(
            w_gpu,
            imp_gpu,
            u_tiles,
            u_valid,
            *tile_size,
            0.0,
            return_deq,
            compute_metrics,
        )?,
        Some(NativeGpuCalibPrep { imp_gpu, .. }) => {
            anima_cuda_ops::native::quantize_weight_nvfp4_f32_gpu(
                w_gpu,
                Some(imp_gpu),
                2,
                0.0,
                return_deq,
                compute_metrics,
            )?
        }
        None => anima_cuda_ops::native::quantize_weight_nvfp4_f32_gpu(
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

fn native_deterministic_gaussian(
    rows: usize,
    cols: usize,
    seed: u64,
    device: &Device,
) -> Result<Tensor> {
    let mut rng = StdRng::seed_from_u64(seed);
    let data: Vec<f32> = (0..rows * cols)
        .map(|_| {
            let u1: f32 = rng.random_range(1e-6f32..1.0f32);
            let u2: f32 = rng.random_range(0.0f32..std::f32::consts::TAU);
            (-2.0 * u1.ln()).sqrt() * u2.cos()
        })
        .collect();
    Ok(Tensor::from_slice(&data, (rows, cols), device)?)
}

fn native_cholesky_qr_cols(mat: &Tensor) -> Result<Option<Tensor>> {
    let (_m, l) = mat.dims2()?;
    let gram = mat.transpose(0, 1)?.contiguous()?.matmul(mat)?;
    let g_cpu = gram.to_vec1::<f32>()?;
    let mut g_f64: Vec<f64> = g_cpu.into_iter().map(f64::from).collect();
    let max_diag = (0..l)
        .map(|i| g_f64[i * l + i].abs())
        .fold(0.0f64, f64::max);
    if !max_diag.is_finite() || max_diag < 1e-24 {
        return Ok(None);
    }
    let eps = max_diag * 1e-6;
    for i in 0..l {
        g_f64[i * l + i] += eps;
    }
    let Some(chol) = cholesky_lower(&g_f64, l) else {
        return Ok(None);
    };
    let l_inv = invert_lower(&chol, l);
    let mut r_inv = vec![0.0f32; l * l];
    for i in 0..l {
        for j in 0..l {
            r_inv[i * l + j] = l_inv[j * l + i] as f32;
        }
    }
    let r_inv_t = Tensor::from_slice(&r_inv, (l, l), &mat.device())?;
    Ok(Some(mat.matmul(&r_inv_t)?))
}

fn native_orthonormalize_cols(mat: &Tensor) -> Result<Tensor> {
    if let Some(q) = native_cholesky_qr_cols(mat)? {
        return Ok(q);
    }
    let (m, l) = mat.dims2()?;
    let dev = mat.device();
    let raw = mat.to_vec1::<f32>()?;
    let mut cols_data = vec![vec![0.0f64; m]; l];
    for (j, dst) in cols_data.iter_mut().enumerate() {
        for r in 0..m {
            dst[r] = f64::from(raw[r * l + j]);
        }
    }
    for j in 0..l {
        for prev in 0..j {
            let dot: f64 = cols_data[prev]
                .iter()
                .zip(cols_data[j].iter())
                .map(|(a, b)| a * b)
                .sum();
            for r in 0..m {
                cols_data[j][r] -= dot * cols_data[prev][r];
            }
        }
        let norm_sq: f64 = cols_data[j].iter().map(|v| v * v).sum();
        if norm_sq > 1e-18 && norm_sq.is_finite() {
            let inv = 1.0 / norm_sq.sqrt();
            for v in &mut cols_data[j] {
                *v *= inv;
            }
        } else {
            cols_data[j].fill(0.0);
        }
    }
    let mut out = vec![0.0f32; m * l];
    for (j, src) in cols_data.iter().enumerate() {
        for r in 0..m {
            out[r * l + j] = src[r] as f32;
        }
    }
    Ok(Tensor::from_slice(&out, (m, l), &dev)?)
}

fn native_decompose_svd_branch_gpu(
    target_gpu: &Tensor,
    rank: usize,
    d_opt: Option<&Tensor>,
) -> Result<(Tensor, Tensor, Tensor, usize)> {
    let (rows, cols) = target_gpu.dims2()?;
    let dev = target_gpu.device();
    let r = rank.min(rows / 4).min(cols / 4).max(1);
    let l = (r + 8).min(rows).min(cols);

    let w_s = match d_opt {
        Some(d) => target_gpu.broadcast_mul(d)?,
        None => target_gpu.clone(),
    };
    let w_s_t = w_s.transpose(0, 1)?.contiguous()?;
    let omega = native_deterministic_gaussian(
        cols,
        l,
        0x51D_A110 ^ ((rows as u64) << 16) ^ cols as u64,
        &dev,
    )?;
    let mut q = native_orthonormalize_cols(&w_s.matmul(&omega)?)?;
    for _ in 0..2 {
        let z = native_orthonormalize_cols(&w_s_t.matmul(&q)?)?;
        q = native_orthonormalize_cols(&w_s.matmul(&z)?)?;
    }

    let b = q.transpose(0, 1)?.contiguous()?.matmul(&w_s)?;
    let g_cpu = b
        .matmul(&b.transpose(0, 1)?.contiguous()?)?
        .to_vec1::<f32>()?;
    let g_f64: Vec<f64> = g_cpu.into_iter().map(f64::from).collect();
    let (eigvals, eigvecs) = jacobi_eigen_desc(&g_f64, l);

    let mut ub_data = vec![0.0f32; l * r];
    let mut sqrt_s = vec![0.0f32; r];
    let mut inv_sqrt_s = vec![0.0f32; r];
    for c_idx in 0..r {
        let ss = eigvals[c_idx].max(0.0).sqrt().sqrt();
        sqrt_s[c_idx] = ss as f32;
        inv_sqrt_s[c_idx] = if ss > 1e-12 { (1.0 / ss) as f32 } else { 0.0 };
        for row_idx in 0..l {
            ub_data[row_idx * r + c_idx] = eigvecs[row_idx * l + c_idx] as f32;
        }
    }

    let ub = Tensor::from_slice(&ub_data, (l, r), &dev)?;
    let u_r = q.matmul(&ub)?;
    let v_scaled = ub.transpose(0, 1)?.contiguous()?.matmul(&b)?;
    let v_t = match d_opt {
        Some(d) => v_scaled.broadcast_div(d)?,
        None => v_scaled,
    };
    let sqrt_row = Tensor::from_slice(&sqrt_s, (1, r), &dev)?;
    let inv_sqrt_col = Tensor::from_slice(&inv_sqrt_s, (r, 1), &dev)?;
    let down_bf16 = v_t
        .broadcast_mul(&inv_sqrt_col)?
        .transpose(0, 1)?
        .contiguous()?
        .to_dtype(DType::BF16)?;
    let up_bf16 = u_r
        .broadcast_mul(&sqrt_row)?
        .transpose(0, 1)?
        .contiguous()?
        .to_dtype(DType::BF16)?;
    let approx = down_bf16
        .to_dtype(DType::F32)?
        .matmul(&up_bf16.to_dtype(DType::F32)?)?
        .transpose(0, 1)?
        .contiguous()?;
    Ok((down_bf16, up_bf16, approx, r))
}

/// Convert a safetensors tensor view directly into a GPU F32 `anima_tensor::Tensor`.
pub(crate) fn view_to_native_gpu_f32(view: &TensorView<'_>, device: &Device) -> Result<Tensor> {
    let dt = match view.dtype() {
        StDtype::BF16 => DType::BF16,
        StDtype::F16 => DType::F16,
        StDtype::F32 => DType::F32,
        other => bail!("unsupported floating-point dtype for quantization: {other:?}"),
    };
    let cpu = Tensor::from_bytes(
        view.data().to_vec(),
        anima_tensor::Shape::from_dims(view.shape()),
        dt,
        &Device::Cpu,
    )?;
    let gpu = cpu.to_device(device)?;
    if dt == DType::F32 {
        Ok(gpu)
    } else {
        Ok(gpu.to_dtype(DType::F32)?)
    }
}

fn native_quantize_mxfp8_tensor_gpu(
    w_gpu: &Tensor,
    rows: usize,
    cols: usize,
    cal: ScaleCalibration,
    calib: Option<&LayerCalibration>,
) -> Result<(Mxfp8QuantizedWeight, (f32, f32, f32))> {
    let dev = w_gpu.device();
    let prep = prepare_gpu_calib(cols, 32, cal, calib, &dev)?;
    let res = match &prep {
        Some(NativeGpuCalibPrep {
            imp_gpu,
            gptq: Some((u_tiles, u_valid, tile_size)),
        }) => anima_cuda_ops::native::quantize_weight_mxfp8_gptq_f32_gpu(
            w_gpu, imp_gpu, u_tiles, u_valid, *tile_size, true,
        )?,
        Some(NativeGpuCalibPrep { imp_gpu, .. }) => {
            anima_cuda_ops::native::quantize_weight_mxfp8_f32_gpu(w_gpu, Some(imp_gpu), 2, true)?
        }
        None => anima_cuda_ops::native::quantize_weight_mxfp8_f32_gpu(
            w_gpu,
            None,
            fallback_mode(cal),
            true,
        )?,
    };
    let metrics = res.metrics.unwrap_or((0.0, 0.0, 0.0));
    Ok((
        Mxfp8QuantizedWeight {
            weight: res.weight.to_vec1::<u8>()?,
            scale_blocked: res.scale_blocked.to_vec1::<u8>()?,
            rows,
            cols,
            scale_shape: res.scale_shape,
        },
        metrics,
    ))
}

fn native_quantize_and_eval_gpu(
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
            let (q, metrics) = native_quantize_mxfp8_tensor_gpu(w_gpu, rows, cols, cal, calib)?;
            Ok((QuantizedEntry::Mxfp8(q), metrics))
        }
        QuantFormat::Nvfp4 if cfg.svd_rank > 0 && rows >= 32 && cols >= 32 => {
            let (q, branch, metrics) = native_decompose_svd_alternating_nvfp4_gpu(
                w_gpu,
                cfg.svd_rank,
                cfg.svd_iters,
                cal,
                calib,
            )?;
            Ok((QuantizedEntry::Nvfp4(q, Some(Box::new(branch))), metrics))
        }
        QuantFormat::Nvfp4 => {
            let dev = w_gpu.device();
            let prep = prepare_gpu_calib(cols, 16, cal, calib, &dev)?;
            let res = native_quantize_nvfp4_with_prep(w_gpu, cal, prep.as_ref(), false, true)?;
            let metrics = res.metrics.unwrap_or((0.0, 0.0, 0.0));
            let q = download_nvfp4_gpu(&res, rows, cols)?;
            Ok((QuantizedEntry::Nvfp4(q, None), metrics))
        }
    }
}

/// Zero-Candle GPU quantization with optional SQNR threshold fallback to MXFP8 or dense.
pub(crate) fn native_quantize_with_fallback_gpu(
    w_gpu: &Tensor,
    rows: usize,
    cols: usize,
    initial_fmt: QuantFormat,
    cfg: &QuantizeConfig,
    calib: Option<&LayerCalibration>,
) -> Result<QuantChoice> {
    let (entry, metrics) =
        native_quantize_and_eval_gpu(w_gpu, rows, cols, initial_fmt, cfg, calib)?;
    let Some(min_sqnr) = cfg.min_sqnr_db else {
        return Ok((Some((entry, initial_fmt)), metrics));
    };
    if metrics.0 >= min_sqnr {
        return Ok((Some((entry, initial_fmt)), metrics));
    }
    if initial_fmt == QuantFormat::Nvfp4 && cfg.fallback_to_mxfp8 && cols.is_multiple_of(32) {
        let (m8_entry, m8_metrics) =
            native_quantize_and_eval_gpu(w_gpu, rows, cols, QuantFormat::Mxfp8, cfg, calib)?;
        return if m8_metrics.0 >= min_sqnr {
            Ok((Some((m8_entry, QuantFormat::Mxfp8)), m8_metrics))
        } else {
            Ok((None, m8_metrics))
        };
    }
    Ok((None, metrics))
}

/// Zero-Candle GPU helper to quantize a row-major `[rows, cols]` f32 slice to MXFP8 on CUDA.
pub fn native_quantize_mxfp8_f32_gpu(
    weights_f32: &[f32],
    rows: usize,
    cols: usize,
    cal: ScaleCalibration,
    calib: Option<&LayerCalibration>,
    device: &Device,
) -> Result<(Mxfp8QuantizedWeight, (f32, f32, f32))> {
    let w_gpu = Tensor::from_slice(weights_f32, (rows, cols), device)?;
    let prep = prepare_gpu_calib(cols, 32, cal, calib, device)?;
    let res = match &prep {
        Some(NativeGpuCalibPrep {
            imp_gpu,
            gptq: Some((u_tiles, u_valid, tile_size)),
        }) => anima_cuda_ops::native::quantize_weight_mxfp8_gptq_f32_gpu(
            &w_gpu, imp_gpu, u_tiles, u_valid, *tile_size, true,
        )?,
        Some(NativeGpuCalibPrep { imp_gpu, .. }) => {
            anima_cuda_ops::native::quantize_weight_mxfp8_f32_gpu(&w_gpu, Some(imp_gpu), 2, true)?
        }
        None => anima_cuda_ops::native::quantize_weight_mxfp8_f32_gpu(
            &w_gpu,
            None,
            fallback_mode(cal),
            true,
        )?,
    };
    let metrics = res.metrics.unwrap_or((0.0, 0.0, 0.0));
    Ok((
        Mxfp8QuantizedWeight {
            weight: res.weight.to_vec1::<u8>()?,
            scale_blocked: res.scale_blocked.to_vec1::<u8>()?,
            rows,
            cols,
            scale_shape: res.scale_shape,
        },
        metrics,
    ))
}

/// Zero-Candle GPU helper to quantize a row-major `[rows, cols]` f32 slice to NVFP4 on CUDA.
pub fn native_quantize_nvfp4_f32_gpu(
    weights_f32: &[f32],
    rows: usize,
    cols: usize,
    cal: ScaleCalibration,
    calib: Option<&LayerCalibration>,
    device: &Device,
) -> Result<(Nvfp4QuantizedWeight, (f32, f32, f32))> {
    let w_gpu = Tensor::from_slice(weights_f32, (rows, cols), device)?;
    let prep = prepare_gpu_calib(cols, 16, cal, calib, device)?;
    let res = native_quantize_nvfp4_with_prep(&w_gpu, cal, prep.as_ref(), false, true)?;
    let metrics = res.metrics.unwrap_or((0.0, 0.0, 0.0));
    Ok((download_nvfp4_gpu(&res, rows, cols)?, metrics))
}

/// Zero-Candle GPU-resident alternating residual SVDQuant-NVFP4 decomposition.
pub fn native_decompose_svd_alternating_nvfp4_gpu(
    w_gpu: &Tensor,
    rank: usize,
    iters: usize,
    cal: ScaleCalibration,
    calib: Option<&LayerCalibration>,
) -> Result<(Nvfp4QuantizedWeight, SvdBranch, (f32, f32, f32))> {
    let (rows, cols) = w_gpu.dims2()?;
    let dev = w_gpu.device();
    let n_iters = iters.max(1);
    let d_opt = calib
        .filter(|c| c.in_features == cols && c.n_samples > 0)
        .map(|c| Tensor::from_slice(&tempered_diag_weights(c), (1, cols), &dev))
        .transpose()?;
    let prep = prepare_gpu_calib(cols, 16, cal, calib, &dev)?;

    let (mut best_down, mut best_up, approx0, used_rank) =
        native_decompose_svd_branch_gpu(w_gpu, rank, d_opt.as_ref())?;
    let residual0 = w_gpu.sub(&approx0)?;
    let mut best_q = native_quantize_nvfp4_with_prep(&residual0, cal, prep.as_ref(), true, false)?;
    let mut cur_deq_r = best_q
        .deq
        .take()
        .ok_or_else(|| anyhow::anyhow!("missing GPU deq tensor"))?;
    let mut best_metrics =
        anima_cuda_ops::native::eval_quant_metrics_f32_gpu(w_gpu, &approx0, Some(&cur_deq_r))?;

    for _ in 1..n_iters {
        let target_lr = w_gpu.sub(&cur_deq_r)?;
        let (down_bf16, up_bf16, approx, _) =
            native_decompose_svd_branch_gpu(&target_lr, rank, d_opt.as_ref())?;
        let residual = w_gpu.sub(&approx)?;
        let mut q = native_quantize_nvfp4_with_prep(&residual, cal, prep.as_ref(), true, false)?;
        let deq_r = q
            .deq
            .take()
            .ok_or_else(|| anyhow::anyhow!("missing GPU deq tensor"))?;
        let metrics =
            anima_cuda_ops::native::eval_quant_metrics_f32_gpu(w_gpu, &approx, Some(&deq_r))?;
        cur_deq_r = deq_r;
        if metrics.0 > best_metrics.0 {
            best_down = down_bf16;
            best_up = up_bf16;
            best_q = q;
            best_metrics = metrics;
        }
    }

    let branch = SvdBranch {
        down_t_bf16: download_bf16_le_bytes(&best_down)?,
        up_t_bf16: download_bf16_le_bytes(&best_up)?,
        approx_f32: Vec::new(),
        residual_f32: Vec::new(),
        rank: used_rank,
        in_dim: cols,
        out_dim: rows,
    };
    Ok((
        download_nvfp4_gpu(&best_q, rows, cols)?,
        branch,
        best_metrics,
    ))
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use candle_core::Device as CDevice;

    use super::*;
    use crate::common::native::default_cuda_device;
    use crate::common::quant::{
        decompose_svd_alternating_nvfp4, quantize_mxfp8_f32_gpu, quantize_nvfp4_f32_gpu,
    };

    fn make_vals(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.max(1);
        (0..n)
            .map(|i| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                let v = (s as f32 / u32::MAX as f32 - 0.5) * 0.4;
                if i % 64 == 0 { v * 6.0 } else { v }
            })
            .collect()
    }

    #[test]
    fn parity_native_quantize_mxfp8_nvfp4_gptq_svdquant_vs_candle() -> Result<()> {
        let c_dev = CDevice::new_cuda(0)?;
        let a_dev = default_cuda_device()?;
        let (rows, cols) = (130usize, 256usize);
        let weights = make_vals(rows * cols, 2027);
        let x_data = make_vals(640 * cols, 9001);
        let x_a = Tensor::from_slice(&x_data, (640, cols), &Device::Cpu)?;
        let calib = LayerCalibration::from_native_tensor(&x_a)?;

        for cal in [ScaleCalibration::MseSearch, ScaleCalibration::Gptq] {
            let cal_ref = (cal == ScaleCalibration::Gptq).then_some(&calib);

            let (cq8, cm8) = quantize_mxfp8_f32_gpu(&weights, rows, cols, cal, cal_ref, &c_dev)?;
            let (aq8, am8) =
                native_quantize_mxfp8_f32_gpu(&weights, rows, cols, cal, cal_ref, &a_dev)?;
            assert_eq!(cq8.weight, aq8.weight, "MXFP8 {cal:?} weight mismatch");
            assert_eq!(
                cq8.scale_blocked, aq8.scale_blocked,
                "MXFP8 {cal:?} scale mismatch"
            );
            assert!((cm8.0 - am8.0).abs() < 1e-4, "MXFP8 {cal:?} SQNR mismatch");

            let (cq4, cm4) = quantize_nvfp4_f32_gpu(&weights, rows, cols, cal, cal_ref, &c_dev)?;
            let (aq4, am4) =
                native_quantize_nvfp4_f32_gpu(&weights, rows, cols, cal, cal_ref, &a_dev)?;
            assert_eq!(cq4.weight, aq4.weight, "NVFP4 {cal:?} weight mismatch");
            assert_eq!(
                cq4.scale_blocked, aq4.scale_blocked,
                "NVFP4 {cal:?} scale mismatch"
            );
            assert!((cq4.scale_2 - aq4.scale_2).abs() < 1e-6);
            assert!((cm4.0 - am4.0).abs() < 1e-4, "NVFP4 {cal:?} SQNR mismatch");
        }

        let (_, plain_m) = native_quantize_nvfp4_f32_gpu(
            &weights,
            rows,
            cols,
            ScaleCalibration::MseSearch,
            None,
            &a_dev,
        )?;
        let (_, _, c_svd_m) = decompose_svd_alternating_nvfp4(
            &weights,
            rows,
            cols,
            8,
            2,
            ScaleCalibration::MseSearch,
            None,
            &c_dev,
        )?;
        let w_gpu = Tensor::from_slice(&weights, (rows, cols), &a_dev)?;
        let (_, _, a_svd_m) = native_decompose_svd_alternating_nvfp4_gpu(
            &w_gpu,
            8,
            2,
            ScaleCalibration::MseSearch,
            None,
        )?;
        assert!(
            a_svd_m.0 > plain_m.0,
            "SVDQuant should beat plain NVFP4: svd={} vs plain={}",
            a_svd_m.0,
            plain_m.0
        );
        assert!(
            (c_svd_m.0 - a_svd_m.0).abs() < 0.1,
            "SVDQuant parity mismatch: candle={} vs native={}",
            c_svd_m.0,
            a_svd_m.0
        );
        Ok(())
    }
}
