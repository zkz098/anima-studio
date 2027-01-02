use anima_tensor::Device;
use anyhow::{Result, bail};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::calibrate::LayerCalibration;
use super::dequant::dequantize_nvfp4_f32;
use super::gptq::{cholesky_lower, invert_lower, quantize_nvfp4_f32_calibrated};
use super::quantize_ops::{Nvfp4QuantizedWeight, ScaleCalibration, compute_weight_quant_metrics};

/// Low-rank BF16 SVD branch paired with a quantized residual weight matrix.
#[derive(Debug, Clone)]
pub struct SvdBranch {
    /// Raw little-endian BF16 bytes for `down_t` with shape `[in_dim, rank]`.
    pub down_t_bf16: Vec<u8>,
    /// Raw little-endian BF16 bytes for `up_t` with shape `[rank, out_dim]`.
    pub up_t_bf16: Vec<u8>,
    /// Exact BF16-rounded low-rank approximation `W_lr` with shape `[out_dim, in_dim]`.
    pub approx_f32: Vec<f32>,
    /// Quantization residual `W - W_lr` with shape `[out_dim, in_dim]`.
    pub residual_f32: Vec<f32>,
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
}

fn positive_median(vals: &[f64]) -> Option<f64> {
    let mut pos: Vec<f64> = vals
        .iter()
        .copied()
        .filter(|&v| v > 0.0 && v.is_finite())
        .collect();
    if pos.is_empty() {
        return None;
    }
    pos.sort_by(f64::total_cmp);
    Some(pos[pos.len() / 2])
}

pub(crate) fn tempered_diag_weights(calib: &LayerCalibration) -> Vec<f32> {
    let rms: Vec<f64> = calib
        .channel_rms_sq()
        .into_iter()
        .map(|v| (v.max(0.0) as f64).sqrt())
        .collect();
    let med = positive_median(&rms).unwrap_or(1.0).max(1e-12);
    rms.into_iter()
        .map(|r| (r / med).clamp(0.25, 4.0) as f32)
        .collect()
}

fn jacobi_max_off(a: &[f64], n: usize) -> f64 {
    let mut max_off = 0.0f64;
    for p in 0..n {
        for q in (p + 1)..n {
            max_off = max_off.max(a[p * n + q].abs());
        }
    }
    max_off
}

fn jacobi_rotate(a: &mut [f64], v: &mut [f64], n: usize, p: usize, q: usize) {
    let apq = a[p * n + q];
    if apq.abs() < 1e-12 {
        return;
    }
    let (app, aqq) = (a[p * n + p], a[q * n + q]);
    let tau = (aqq - app) / (2.0 * apq);
    let t = if tau >= 0.0 {
        1.0 / (tau + (1.0 + tau * tau).sqrt())
    } else {
        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
    };
    let c = 1.0 / (1.0 + t * t).sqrt();
    let s = t * c;
    a[p * n + p] = app - t * apq;
    a[q * n + q] = aqq + t * apq;
    a[p * n + q] = 0.0;
    a[q * n + p] = 0.0;
    for k in 0..n {
        if k != p && k != q {
            let (akp, akq) = (a[k * n + p], a[k * n + q]);
            a[k * n + p] = c * akp - s * akq;
            a[p * n + k] = a[k * n + p];
            a[k * n + q] = s * akp + c * akq;
            a[q * n + k] = a[k * n + q];
        }
        let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
        v[k * n + p] = c * vkp - s * vkq;
        v[k * n + q] = s * vkp + c * vkq;
    }
}

/// Symmetric Jacobi eigendecomposition returning `(eigenvalues_desc, eigenvectors_col_major)`.
pub(crate) fn jacobi_eigen_desc(src: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = src.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..64 {
        if jacobi_max_off(&a, n) < 1e-11 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                jacobi_rotate(&mut a, &mut v, n, p, q);
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]));
    let eigvals = order.iter().map(|&i| a[i * n + i].max(0.0)).collect();
    let mut eigvecs = vec![0.0f64; n * n];
    for (dst_c, &src_c) in order.iter().enumerate() {
        for r in 0..n {
            eigvecs[r * n + dst_c] = v[r * n + src_c];
        }
    }
    (eigvals, eigvecs)
}

fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let o_row = &mut out[i * n..(i + 1) * n];
        for (p, &av) in a_row.iter().enumerate() {
            let b_row = &b[p * n..(p + 1) * n];
            for (dst, &bv) in o_row.iter_mut().zip(b_row.iter()) {
                *dst += av * bv;
            }
        }
    }
    out
}

fn transpose(a: &[f32], m: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            out[j * m + i] = a[i * n + j];
        }
    }
    out
}

fn gram_schmidt_cols_cpu(mat: &[f32], m: usize, l: usize) -> Vec<f32> {
    let mut cols: Vec<Vec<f32>> = Vec::with_capacity(l);
    for j in 0..l {
        let mut col: Vec<f32> = (0..m).map(|r| mat[r * l + j]).collect();
        for prev in &cols {
            let dot: f32 = prev.iter().zip(&col).map(|(a, b)| a * b).sum();
            for (dst, &p) in col.iter_mut().zip(prev.iter()) {
                *dst -= dot * p;
            }
        }
        let norm_sq: f64 = col.iter().map(|&v| (v as f64) * (v as f64)).sum();
        if norm_sq > 1e-18 && norm_sq.is_finite() {
            let inv = (1.0 / norm_sq.sqrt()) as f32;
            for v in &mut col {
                *v *= inv;
            }
        } else {
            col.fill(0.0);
        }
        cols.push(col);
    }
    let mut out = vec![0.0f32; m * l];
    for (j, col) in cols.iter().enumerate() {
        for (r, &v) in col.iter().enumerate() {
            out[r * l + j] = v;
        }
    }
    out
}

fn orthonormalize_cols_cpu(mat: &[f32], m: usize, l: usize) -> Vec<f32> {
    let mt = transpose(mat, m, l);
    let gram_f32 = matmul(&mt, mat, l, m, l);
    let mut gram = vec![0.0f64; l * l];
    let mut mean_diag = 0.0f64;
    for i in 0..l {
        for j in 0..l {
            gram[i * l + j] = 0.5 * (gram_f32[i * l + j] as f64 + gram_f32[j * l + i] as f64);
        }
        mean_diag += gram[i * l + i].max(0.0);
    }
    mean_diag /= l.max(1) as f64;
    if mean_diag > 1e-18 && mean_diag.is_finite() {
        let jitter = 1e-10 * mean_diag;
        for i in 0..l {
            gram[i * l + i] += jitter;
        }
        if let Some(chol) = cholesky_lower(&gram, l) {
            let l_inv = invert_lower(&chol, l);
            let mut r_inv = vec![0.0f32; l * l];
            for i in 0..l {
                for j in i..l {
                    r_inv[i * l + j] = l_inv[j * l + i] as f32;
                }
            }
            return matmul(mat, &r_inv, m, l, l);
        }
    }
    gram_schmidt_cols_cpu(mat, m, l)
}

fn deterministic_gaussian_cpu(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..rows * cols)
        .map(|_| {
            let u1: f32 = rng.random_range(1e-6f32..1.0f32);
            let u2: f32 = rng.random_range(0.0f32..std::f32::consts::TAU);
            (-2.0 * u1.ln()).sqrt() * u2.cos()
        })
        .collect()
}

fn round_bf16_bytes(vals: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    let mut exact = Vec::with_capacity(vals.len());
    for &v in vals {
        let bits = v.to_bits();
        let rounding = 0x7FFFu32 + ((bits >> 16) & 1);
        let bf16 = (bits.wrapping_add(rounding) >> 16) as u16;
        bytes.extend_from_slice(&bf16.to_le_bytes());
        exact.push(f32::from_bits((bf16 as u32) << 16));
    }
    (bytes, exact)
}

/// Decompose `[rows, cols]` weight matrix into a BF16 low-rank bypass branch (`rank`)
/// plus the residual `W - W_lr` ready for NVFP4 quantization.
pub fn decompose_svd_branch(
    weights_f32: &[f32],
    rows: usize,
    cols: usize,
    rank: usize,
    calib: Option<&LayerCalibration>,
    _device: &Device,
) -> Result<SvdBranch> {
    if rows == 0 || cols == 0 || weights_f32.len() != rows * cols {
        bail!(
            "invalid weight shape ({rows}, {cols}) for len {}",
            weights_f32.len()
        );
    }
    let r = rank.min(rows / 4).min(cols / 4).max(1);
    let l = (r + 8).min(rows).min(cols);

    let d_opt = calib
        .filter(|c| c.in_features == cols && c.n_samples > 0)
        .map(tempered_diag_weights);
    let w_s: Vec<f32> = match &d_opt {
        Some(d) => weights_f32
            .chunks_exact(cols)
            .flat_map(|row| row.iter().zip(d.iter()).map(|(w, dv)| w * dv))
            .collect(),
        None => weights_f32.to_vec(),
    };
    let w_s_t = transpose(&w_s, rows, cols);

    let omega =
        deterministic_gaussian_cpu(cols, l, 0x51D_A110 ^ ((rows as u64) << 16) ^ cols as u64);
    let mut q = orthonormalize_cols_cpu(&matmul(&w_s, &omega, rows, cols, l), rows, l);
    for _ in 0..2 {
        let z = orthonormalize_cols_cpu(&matmul(&w_s_t, &q, cols, rows, l), cols, l);
        q = orthonormalize_cols_cpu(&matmul(&w_s, &z, rows, cols, l), rows, l);
    }

    let qt = transpose(&q, rows, l);
    let b = matmul(&qt, &w_s, l, rows, cols);
    let bt = transpose(&b, l, cols);
    let g_f32 = matmul(&b, &bt, l, cols, l);
    let g_f64: Vec<f64> = g_f32.into_iter().map(f64::from).collect();
    let (eigvals, eigvecs) = jacobi_eigen_desc(&g_f64, l);

    let mut ub = vec![0.0f32; l * r];
    let mut sqrt_s = vec![0.0f32; r];
    let mut inv_sqrt_s = vec![0.0f32; r];
    for c_idx in 0..r {
        let ss = eigvals[c_idx].max(0.0).sqrt().sqrt();
        sqrt_s[c_idx] = ss as f32;
        inv_sqrt_s[c_idx] = if ss > 1e-12 { (1.0 / ss) as f32 } else { 0.0 };
        for row_idx in 0..l {
            ub[row_idx * r + c_idx] = eigvecs[row_idx * l + c_idx] as f32;
        }
    }

    let u_r = matmul(&q, &ub, rows, l, r);
    let ub_t = transpose(&ub, l, r);
    let mut v_t = matmul(&ub_t, &b, r, l, cols);
    if let Some(d) = &d_opt {
        for row in v_t.chunks_exact_mut(cols) {
            for (v, &dv) in row.iter_mut().zip(d.iter()) {
                *v /= dv;
            }
        }
    }

    let mut down_scaled = v_t;
    for (ri, row) in down_scaled.chunks_exact_mut(cols).enumerate() {
        let s = inv_sqrt_s[ri];
        for v in row {
            *v *= s;
        }
    }
    let down_t = transpose(&down_scaled, r, cols);

    let mut up_scaled = u_r;
    for row in up_scaled.chunks_exact_mut(r) {
        for (v, &s) in row.iter_mut().zip(sqrt_s.iter()) {
            *v *= s;
        }
    }
    let up_t = transpose(&up_scaled, rows, r);

    let (down_t_bf16, down_f32) = round_bf16_bytes(&down_t);
    let (up_t_bf16, up_f32) = round_bf16_bytes(&up_t);
    let approx_t = matmul(&down_f32, &up_f32, cols, r, rows);
    let approx_f32 = transpose(&approx_t, cols, rows);
    let residual_f32: Vec<f32> = weights_f32
        .iter()
        .zip(&approx_f32)
        .map(|(w, a)| w - a)
        .collect();

    Ok(SvdBranch {
        down_t_bf16,
        up_t_bf16,
        approx_f32,
        residual_f32,
        rank: r,
        in_dim: cols,
        out_dim: rows,
    })
}

fn eval_svd_nvfp4_combo(
    weights_f32: &[f32],
    branch: &SvdBranch,
    q: &Nvfp4QuantizedWeight,
) -> Result<(Vec<f32>, (f32, f32, f32))> {
    let deq_r = dequantize_nvfp4_f32(&q.weight, &q.scale_blocked, q.scale_2, q.rows, q.cols, true)?;
    let combined: Vec<f32> = branch
        .approx_f32
        .iter()
        .zip(deq_r.iter())
        .map(|(a, r)| a + r)
        .collect();
    let metrics = compute_weight_quant_metrics(weights_f32, &combined);
    Ok((deq_r, metrics))
}

/// Alternating residual SVDQuant-NVFP4 decomposition minimizing `||W - (W_lr + Q(R))||_2`.
#[allow(clippy::too_many_arguments)]
pub fn decompose_svd_alternating_nvfp4(
    weights_f32: &[f32],
    rows: usize,
    cols: usize,
    rank: usize,
    iters: usize,
    cal: ScaleCalibration,
    calib: Option<&LayerCalibration>,
    device: &Device,
) -> Result<(Nvfp4QuantizedWeight, SvdBranch, (f32, f32, f32))> {
    #[cfg(feature = "cuda")]
    if device.is_cuda() {
        let w_gpu = anima_tensor::Tensor::from_slice(weights_f32, (rows, cols), device)?;
        return crate::common::native::native_decompose_svd_alternating_nvfp4_gpu(
            &w_gpu, rank, iters, cal, calib,
        );
    }
    let n_iters = iters.max(1);
    let mut best_branch = decompose_svd_branch(weights_f32, rows, cols, rank, calib, device)?;
    let mut best_q =
        quantize_nvfp4_f32_calibrated(&best_branch.residual_f32, rows, cols, cal, calib)?;
    let (mut cur_deq_r, mut best_metrics) =
        eval_svd_nvfp4_combo(weights_f32, &best_branch, &best_q)?;

    for _iter in 1..n_iters {
        let target_lr: Vec<f32> = weights_f32
            .iter()
            .zip(cur_deq_r.iter())
            .map(|(w, rq)| w - rq)
            .collect();
        let branch = decompose_svd_branch(&target_lr, rows, cols, rank, calib, device)?;
        let residual: Vec<f32> = weights_f32
            .iter()
            .zip(branch.approx_f32.iter())
            .map(|(w, a)| w - a)
            .collect();
        let q = quantize_nvfp4_f32_calibrated(&residual, rows, cols, cal, calib)?;
        let (deq_r, metrics) = eval_svd_nvfp4_combo(weights_f32, &branch, &q)?;
        cur_deq_r = deq_r;
        if metrics.0 > best_metrics.0 {
            best_branch = branch;
            best_q = q;
            best_metrics = metrics;
        }
    }
    Ok((best_q, best_branch, best_metrics))
}
