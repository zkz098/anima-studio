use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, MatMut, MatRef, Par};
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::ops_cpu::{
    PAR_ELEMS_THRESHOLD, PAR_SOFTMAX_ELEMS_THRESHOLD, PAR_SOFTMAX_ROWS_THRESHOLD,
    f32_to_dtype_bytes, read_as_f32, tensor_from_cpu_bytes,
};
use crate::shape::Shape;
use crate::tensor::Tensor;

const PAR_GEMM_THRESHOLD: usize = 65_536;

#[inline]
fn faer_par_for(work: usize) -> Par {
    if work >= PAR_GEMM_THRESHOLD {
        Par::rayon(0)
    } else {
        Par::Seq
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_cpu(
    a: &Tensor,
    b: &Tensor,
    out_dims: &[usize],
    batch_a: usize,
    batch_b: usize,
    m: usize,
    n: usize,
    k: usize,
) -> Result<Tensor> {
    let dtype = a.dtype();
    let a_vals = read_as_f32(a.host_bytes()?, dtype)?;
    let b_vals = read_as_f32(b.host_bytes()?, dtype)?;
    let out_elems = batch_a * m * n;
    let mut c_vals = vec![0.0f32; out_elems];
    let stride_a = m * k;
    let stride_b = if batch_b == 1 { 0 } else { k * n };
    let stride_c = m * n;

    if m > 0 && n > 0 && k > 0 && batch_a > 0 {
        if batch_a >= 4 {
            c_vals
                .par_chunks_exact_mut(stride_c)
                .enumerate()
                .for_each(|(bi, c_slice)| {
                    let a_slice = &a_vals[bi * stride_a..(bi + 1) * stride_a];
                    let b_off = bi * stride_b;
                    let b_slice = &b_vals[b_off..b_off + k * n];
                    let a_ref = MatRef::from_row_major_slice(a_slice, m, k);
                    let b_ref = MatRef::from_row_major_slice(b_slice, k, n);
                    let c_mut = MatMut::from_row_major_slice_mut(c_slice, m, n);
                    faer_matmul(c_mut, Accum::Replace, a_ref, b_ref, 1.0f32, Par::Seq);
                });
        } else {
            let par = faer_par_for(m.saturating_mul(n).saturating_mul(k));
            for bi in 0..batch_a {
                let a_slice = &a_vals[bi * stride_a..(bi + 1) * stride_a];
                let b_off = bi * stride_b;
                let b_slice = &b_vals[b_off..b_off + k * n];
                let c_slice = &mut c_vals[bi * stride_c..(bi + 1) * stride_c];
                let a_ref = MatRef::from_row_major_slice(a_slice, m, k);
                let b_ref = MatRef::from_row_major_slice(b_slice, k, n);
                let c_mut = MatMut::from_row_major_slice_mut(c_slice, m, n);
                faer_matmul(c_mut, Accum::Replace, a_ref, b_ref, 1.0f32, par);
            }
        }
    }
    let out_bytes = f32_to_dtype_bytes(&c_vals, dtype)?;
    Ok(tensor_from_cpu_bytes(
        out_bytes,
        Shape::from_dims(out_dims),
        dtype,
    ))
}

pub(crate) fn linear_cpu(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    out_dims: &[usize],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Tensor> {
    let dtype = x.dtype();
    let x_vals = read_as_f32(x.host_bytes()?, dtype)?;
    let w_vals = read_as_f32(weight.host_bytes()?, dtype)?;
    let bias_vals = match bias {
        Some(bt) => Some(read_as_f32(bt.host_bytes()?, dtype)?),
        None => None,
    };
    let mut y_vals = vec![0.0f32; m * n];
    if m > 0 && n > 0 && k > 0 {
        let x_ref = MatRef::from_row_major_slice(&x_vals, m, k);
        let w_ref = MatRef::from_row_major_slice(&w_vals, n, k);
        let y_mut = MatMut::from_row_major_slice_mut(&mut y_vals, m, n);
        let par = faer_par_for(m.saturating_mul(n).saturating_mul(k));
        faer_matmul(y_mut, Accum::Replace, x_ref, w_ref.transpose(), 1.0f32, par);
    }
    if let Some(bv) = bias_vals
        && m > 0
        && n > 0
    {
        if m * n >= PAR_ELEMS_THRESHOLD {
            y_vals.par_chunks_exact_mut(n).for_each(|row| {
                for (dst, &b) in row.iter_mut().zip(bv.iter()) {
                    *dst += b;
                }
            });
        } else {
            for row in y_vals.chunks_exact_mut(n) {
                for (dst, &b) in row.iter_mut().zip(bv.iter()) {
                    *dst += b;
                }
            }
        }
    }
    let out_bytes = f32_to_dtype_bytes(&y_vals, dtype)?;
    Ok(tensor_from_cpu_bytes(
        out_bytes,
        Shape::from_dims(out_dims),
        dtype,
    ))
}

pub(crate) fn rmsnorm_cpu(
    x: &Tensor,
    weight: &Tensor,
    rows: usize,
    d: usize,
    eps: f32,
) -> Result<Tensor> {
    let dtype = x.dtype();
    if weight.dtype() != dtype {
        return Err(Error::DTypeMismatch {
            expected: dtype,
            actual: weight.dtype(),
        });
    }
    let x_vals = read_as_f32(x.host_bytes()?, dtype)?;
    let w_vals = read_as_f32(weight.host_bytes()?, dtype)?;
    let mut out_vals = vec![0.0f32; rows * d];
    if rows > 0 && d > 0 {
        let process_row = |x_row: &[f32], dst: &mut [f32]| {
            let sq_sum: f32 = x_row.iter().map(|&v| v * v).sum();
            let inv_rms = (sq_sum / d as f32 + eps).sqrt().recip();
            for ((y, &xv), &wv) in dst.iter_mut().zip(x_row.iter()).zip(w_vals.iter()) {
                *y = xv * inv_rms * wv;
            }
        };
        if rows >= PAR_SOFTMAX_ROWS_THRESHOLD && rows * d >= PAR_SOFTMAX_ELEMS_THRESHOLD {
            out_vals
                .par_chunks_exact_mut(d)
                .zip(x_vals.par_chunks_exact(d))
                .for_each(|(dst, x_row)| process_row(x_row, dst));
        } else {
            for (dst, x_row) in out_vals.chunks_exact_mut(d).zip(x_vals.chunks_exact(d)) {
                process_row(x_row, dst);
            }
        }
    }
    let out_bytes = f32_to_dtype_bytes(&out_vals, dtype)?;
    Ok(tensor_from_cpu_bytes(out_bytes, x.shape().clone(), dtype))
}

pub(crate) fn layernorm_cpu(
    x: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    rows: usize,
    d: usize,
    eps: f32,
) -> Result<Tensor> {
    let dtype = x.dtype();
    if let Some(w) = weight
        && w.dtype() != dtype
    {
        return Err(Error::DTypeMismatch {
            expected: dtype,
            actual: w.dtype(),
        });
    }
    if let Some(b) = bias
        && b.dtype() != dtype
    {
        return Err(Error::DTypeMismatch {
            expected: dtype,
            actual: b.dtype(),
        });
    }
    let x_vals = read_as_f32(x.host_bytes()?, dtype)?;
    let w_vals = weight
        .map(|w| read_as_f32(w.host_bytes()?, dtype))
        .transpose()?;
    let b_vals = bias
        .map(|b| read_as_f32(b.host_bytes()?, dtype))
        .transpose()?;
    let mut out_vals = vec![0.0f32; rows * d];
    if rows > 0 && d > 0 {
        let process_row = |x_row: &[f32], dst: &mut [f32]| {
            let mean: f32 = x_row.iter().sum::<f32>() / d as f32;
            let var: f32 = x_row
                .iter()
                .map(|&v| {
                    let df = v - mean;
                    df * df
                })
                .sum::<f32>()
                / d as f32;
            let inv_std = (var + eps).sqrt().recip();
            for (i, (y, &xv)) in dst.iter_mut().zip(x_row.iter()).enumerate() {
                let mut v = (xv - mean) * inv_std;
                if let Some(w) = &w_vals {
                    v *= w[i];
                }
                if let Some(b) = &b_vals {
                    v += b[i];
                }
                *y = v;
            }
        };
        if rows >= PAR_SOFTMAX_ROWS_THRESHOLD && rows * d >= PAR_SOFTMAX_ELEMS_THRESHOLD {
            out_vals
                .par_chunks_exact_mut(d)
                .zip(x_vals.par_chunks_exact(d))
                .for_each(|(dst, x_row)| process_row(x_row, dst));
        } else {
            for (dst, x_row) in out_vals.chunks_exact_mut(d).zip(x_vals.chunks_exact(d)) {
                process_row(x_row, dst);
            }
        }
    }
    let out_bytes = f32_to_dtype_bytes(&out_vals, dtype)?;
    Ok(tensor_from_cpu_bytes(out_bytes, x.shape().clone(), dtype))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn groupnorm_nchw_cpu(
    x: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    b: usize,
    c: usize,
    hw: usize,
    groups: usize,
    eps: f32,
) -> Result<Tensor> {
    let dtype = x.dtype();
    if let Some(w) = weight
        && w.dtype() != dtype
    {
        return Err(Error::DTypeMismatch {
            expected: dtype,
            actual: w.dtype(),
        });
    }
    if let Some(bi) = bias
        && bi.dtype() != dtype
    {
        return Err(Error::DTypeMismatch {
            expected: dtype,
            actual: bi.dtype(),
        });
    }
    let x_vals = read_as_f32(x.host_bytes()?, dtype)?;
    let w_vals = weight
        .map(|w| read_as_f32(w.host_bytes()?, dtype))
        .transpose()?;
    let b_vals = bias
        .map(|bi| read_as_f32(bi.host_bytes()?, dtype))
        .transpose()?;
    let mut out_vals = vec![0.0f32; b * c * hw];
    if b > 0 && c > 0 && hw > 0 {
        let c_per_group = c / groups;
        let group_elems = c_per_group * hw;
        let total_groups = b * groups;
        let process_group = |bg: usize, dst: &mut [f32]| {
            let bi = bg / groups;
            let g = bg % groups;
            let c_start = g * c_per_group;
            let src_start = bg * group_elems;
            let src_group = &x_vals[src_start..src_start + group_elems];
            let mean: f32 = src_group.iter().sum::<f32>() / group_elems as f32;
            let var: f32 = src_group
                .iter()
                .map(|&v| {
                    let df = v - mean;
                    df * df
                })
                .sum::<f32>()
                / group_elems as f32;
            let inv_std = (var + eps).sqrt().recip();
            let _ = bi;
            for lc in 0..c_per_group {
                let ch = c_start + lc;
                let w = w_vals.as_ref().map_or(1.0, |wv| wv[ch]);
                let bias_v = b_vals.as_ref().map_or(0.0, |bv| bv[ch]);
                let off = lc * hw;
                for i in 0..hw {
                    dst[off + i] = (src_group[off + i] - mean) * inv_std * w + bias_v;
                }
            }
        };
        if total_groups >= 4 && b * c * hw >= PAR_SOFTMAX_ELEMS_THRESHOLD {
            out_vals
                .par_chunks_exact_mut(group_elems)
                .enumerate()
                .for_each(|(bg, dst)| process_group(bg, dst));
        } else {
            for (bg, dst) in out_vals.chunks_exact_mut(group_elems).enumerate() {
                process_group(bg, dst);
            }
        }
    }
    let out_bytes = f32_to_dtype_bytes(&out_vals, dtype)?;
    Ok(tensor_from_cpu_bytes(out_bytes, x.shape().clone(), dtype))
}
