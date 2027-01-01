use anyhow::{Result, bail};
use candle_core::{DType, Device, Tensor};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::calibrate::LayerCalibration;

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

fn tempered_diag_weights(calib: &LayerCalibration) -> Vec<f32> {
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
fn jacobi_eigen_desc(src: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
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

fn orthonormalize_cols(mat: &Tensor) -> Result<Tensor> {
    let (_m, l) = mat.dims2()?;
    let mut cols: Vec<Tensor> = Vec::with_capacity(l);
    for j in 0..l {
        let mut col = mat.narrow(1, j, 1)?.contiguous()?;
        for prev in &cols {
            let dot = (prev * &col)?.sum(0)?.reshape((1, 1))?;
            col = (&col - prev.broadcast_mul(&dot)?)?;
        }
        let norm_sq = col.sqr()?.sum_all()?.to_scalar::<f32>()?;
        if norm_sq > 1e-18 && norm_sq.is_finite() {
            let inv_n = 1.0 / (norm_sq as f64).sqrt();
            col = (&col * inv_n)?;
        } else {
            col = Tensor::zeros(col.shape(), col.dtype(), col.device())?;
        }
        cols.push(col);
    }
    let refs: Vec<&Tensor> = cols.iter().collect();
    Ok(Tensor::cat(&refs, 1)?.contiguous()?)
}

fn deterministic_gaussian(rows: usize, cols: usize, seed: u64, device: &Device) -> Result<Tensor> {
    let mut rng = StdRng::seed_from_u64(seed);
    let data: Vec<f32> = (0..rows * cols)
        .map(|_| {
            let u1: f32 = rng.random_range(1e-6f32..1.0f32);
            let u2: f32 = rng.random_range(0.0f32..std::f32::consts::TAU);
            (-2.0 * u1.ln()).sqrt() * u2.cos()
        })
        .collect();
    Ok(Tensor::from_vec(data, (rows, cols), device)?)
}

fn bf16_bytes_from_f32_rounded(t: &Tensor) -> Result<(Vec<u8>, Tensor)> {
    let bf = t.to_dtype(DType::BF16)?;
    let f32_exact = bf.to_dtype(DType::F32)?;
    let vals = f32_exact
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        bytes.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
    }
    Ok((bytes, f32_exact))
}

/// Decompose `[rows, cols]` weight matrix into a BF16 low-rank bypass branch (`rank`)
/// plus the residual `W - W_lr` ready for NVFP4 quantization.
pub fn decompose_svd_branch(
    weights_f32: &[f32],
    rows: usize,
    cols: usize,
    rank: usize,
    calib: Option<&LayerCalibration>,
    device: &Device,
) -> Result<SvdBranch> {
    if rows == 0 || cols == 0 || weights_f32.len() != rows * cols {
        bail!(
            "invalid weight shape ({rows}, {cols}) for len {}",
            weights_f32.len()
        );
    }
    let r = rank.min(rows / 4).min(cols / 4).max(1);
    let l = (r + 8).min(rows).min(cols);

    let w = Tensor::from_slice(weights_f32, (rows, cols), device)?;
    let d_opt: Option<Tensor> = calib
        .filter(|c| c.in_features == cols && c.n_samples > 0)
        .map(|c| Tensor::from_vec(tempered_diag_weights(c), (1, cols), device))
        .transpose()?;
    let w_s = match &d_opt {
        Some(d) => w.broadcast_mul(d)?,
        None => w.clone(),
    };
    let w_s_t = w_s.transpose(0, 1)?.contiguous()?;

    // Deterministic Randomized SVD with 2 power iterations on `device`.
    let omega = deterministic_gaussian(
        cols,
        l,
        0x51D_A110 ^ ((rows as u64) << 16) ^ cols as u64,
        device,
    )?;
    let mut q = orthonormalize_cols(&w_s.matmul(&omega)?)?;
    for _ in 0..2 {
        let z = orthonormalize_cols(&w_s_t.matmul(&q)?)?;
        q = orthonormalize_cols(&w_s.matmul(&z)?)?;
    }

    let b = q.transpose(0, 1)?.contiguous()?.matmul(&w_s)?; // [l, cols]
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
    let u_r = q.matmul(&ub)?; // [rows, r]
    let v_scaled = ub.transpose(0, 1)?.contiguous()?.matmul(&b)?; // [r, cols] = diag(sigma) * V^T * D
    let v_t = match &d_opt {
        Some(d) => v_scaled.broadcast_div(d)?,
        None => v_scaled,
    };

    let sqrt_row = Tensor::from_vec(sqrt_s, (1, r), device)?;
    let inv_sqrt_col = Tensor::from_vec(inv_sqrt_s, (r, 1), device)?;
    let down_t = v_t
        .broadcast_mul(&inv_sqrt_col)?
        .transpose(0, 1)?
        .contiguous()?; // [cols, r]
    let up_t = u_r
        .broadcast_mul(&sqrt_row)?
        .transpose(0, 1)?
        .contiguous()?; // [r, rows]

    let (down_t_bf16, down_f32) = bf16_bytes_from_f32_rounded(&down_t)?;
    let (up_t_bf16, up_f32) = bf16_bytes_from_f32_rounded(&up_t)?;
    let approx = down_f32.matmul(&up_f32)?.transpose(0, 1)?.contiguous()?;
    let residual = (&w - &approx)?;
    let approx_f32 = approx
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let residual_f32 = residual
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;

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
