use anima_tensor::Device;
use anyhow::{Result, bail};
use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par, Side};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::calibrate::LayerCalibration;
use super::dequant::dequantize_nvfp4_f32;
use super::gptq::{
    cholesky_lower, ensure_faer_seq_global, invert_lower, quantize_nvfp4_f32_calibrated,
};
use super::quantize_ops::{Nvfp4QuantizedWeight, ScaleCalibration, compute_weight_quant_metrics};

const PAR_GEMM_THRESHOLD: usize = 65_536;

#[inline]
fn faer_par_for(work: usize) -> Par {
    if work >= PAR_GEMM_THRESHOLD {
        Par::rayon(0)
    } else {
        Par::Seq
    }
}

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

/// Symmetric eigendecomposition via `faer` returning `(eigenvalues_desc, eigenvectors_col_major)`.
pub(crate) fn jacobi_eigen_desc(src: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    ensure_faer_seq_global();
    let g = Mat::from_fn(n, n, |i, j| 0.5 * (src[i * n + j] + src[j * n + i]));
    if let Ok(eig) = g.self_adjoint_eigen(Side::Lower) {
        let s_all = eig.S().column_vector();
        let u_all = eig.U();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| s_all[j].total_cmp(&s_all[i]));
        let eigvals = order.iter().map(|&i| s_all[i].max(0.0)).collect();
        let mut eigvecs = vec![0.0f64; n * n];
        for (dst_c, &src_c) in order.iter().enumerate() {
            for r in 0..n {
                eigvecs[r * n + dst_c] = u_all[(r, src_c)];
            }
        }
        return (eigvals, eigvecs);
    }
    let mut eigvecs = vec![0.0f64; n * n];
    for i in 0..n {
        eigvecs[i * n + i] = 1.0;
    }
    (vec![0.0; n], eigvecs)
}

fn matmul_f32_row_major(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, par: Par) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    if m > 0 && k > 0 && n > 0 {
        let a_ref = MatRef::from_row_major_slice(a, m, k);
        let b_ref = MatRef::from_row_major_slice(b, k, n);
        let c_mut = MatMut::from_row_major_slice_mut(&mut out, m, n);
        faer_matmul(c_mut, Accum::Replace, a_ref, b_ref, 1.0f32, par);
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
    let mut gram_f32 = vec![0.0f32; l * l];
    if m > 0 && l > 0 {
        let m_ref = MatRef::from_row_major_slice(mat, m, l);
        let g_mut = MatMut::from_row_major_slice_mut(&mut gram_f32, l, l);
        faer_matmul(
            g_mut,
            Accum::Replace,
            m_ref.transpose(),
            m_ref,
            1.0f32,
            Par::Seq,
        );
    }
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
            return matmul_f32_row_major(mat, &r_inv, m, l, l, Par::Seq);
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
    let w_s_ref = MatRef::from_row_major_slice(&w_s, rows, cols);
    let proj_par = faer_par_for(rows.saturating_mul(cols).saturating_mul(l));

    let omega =
        deterministic_gaussian_cpu(cols, l, 0x51D_A110 ^ ((rows as u64) << 16) ^ cols as u64);
    let mut y = vec![0.0f32; rows * l];
    faer_matmul(
        MatMut::from_row_major_slice_mut(&mut y, rows, l),
        Accum::Replace,
        w_s_ref,
        MatRef::from_row_major_slice(&omega, cols, l),
        1.0f32,
        proj_par,
    );
    let mut q = orthonormalize_cols_cpu(&y, rows, l);
    let mut z_raw = vec![0.0f32; cols * l];
    for _ in 0..2 {
        faer_matmul(
            MatMut::from_row_major_slice_mut(&mut z_raw, cols, l),
            Accum::Replace,
            w_s_ref.transpose(),
            MatRef::from_row_major_slice(&q, rows, l),
            1.0f32,
            proj_par,
        );
        let z = orthonormalize_cols_cpu(&z_raw, cols, l);
        faer_matmul(
            MatMut::from_row_major_slice_mut(&mut y, rows, l),
            Accum::Replace,
            w_s_ref,
            MatRef::from_row_major_slice(&z, cols, l),
            1.0f32,
            proj_par,
        );
        q = orthonormalize_cols_cpu(&y, rows, l);
    }

    let mut b = vec![0.0f32; l * cols];
    let q_ref = MatRef::from_row_major_slice(&q, rows, l);
    faer_matmul(
        MatMut::from_row_major_slice_mut(&mut b, l, cols),
        Accum::Replace,
        q_ref.transpose(),
        w_s_ref,
        1.0f32,
        proj_par,
    );
    let mut g_f32 = vec![0.0f32; l * l];
    let b_ref = MatRef::from_row_major_slice(&b, l, cols);
    faer_matmul(
        MatMut::from_row_major_slice_mut(&mut g_f32, l, l),
        Accum::Replace,
        b_ref,
        b_ref.transpose(),
        1.0f32,
        faer_par_for(l.saturating_mul(cols).saturating_mul(l)),
    );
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

    let ub_ref = MatRef::from_row_major_slice(&ub, l, r);
    let u_r = matmul_f32_row_major(&q, &ub, rows, l, r, faer_par_for(rows * l * r));
    let mut v_t = vec![0.0f32; r * cols];
    faer_matmul(
        MatMut::from_row_major_slice_mut(&mut v_t, r, cols),
        Accum::Replace,
        ub_ref.transpose(),
        b_ref,
        1.0f32,
        faer_par_for(r.saturating_mul(l).saturating_mul(cols)),
    );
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
    // `down_f32` is `[cols, r]` (row-major), `up_f32` is `[r, rows]` (row-major).
    // `(down_f32 @ up_f32)^T = up_f32^T @ down_f32^T` written directly to row-major `[rows, cols]`.
    let mut approx_f32 = vec![0.0f32; rows * cols];
    faer_matmul(
        MatMut::from_row_major_slice_mut(&mut approx_f32, rows, cols),
        Accum::Replace,
        MatRef::from_row_major_slice(&up_f32, r, rows).transpose(),
        MatRef::from_row_major_slice(&down_f32, cols, r).transpose(),
        1.0f32,
        faer_par_for(rows.saturating_mul(r).saturating_mul(cols)),
    );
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
