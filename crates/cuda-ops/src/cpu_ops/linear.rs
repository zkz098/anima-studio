use anima_tensor::{DType, Error, Result, Shape, Tensor};
use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, MatMut, MatRef};
use rayon::prelude::*;

use super::{
    bf16_bytes_from_f32, faer_par_for, moss_eval_situ, read_bf16_as_f32, read_f32,
    tensor_from_cpu_bytes,
};

const TILE_N: usize = 256;

/// Exact OCP FP4 E2M1 lookup table (sign in bit 3, exp in bits 2..1, mantissa in bit 0).
const FP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[inline]
fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 0 {
        sign * (mant / 8.0) * 2.0f32.powi(-6)
    } else if exp == 15 && (b & 0x07) == 7 {
        f32::NAN
    } else {
        sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    }
}

#[inline]
fn e8m0_to_f32(b: u8) -> f32 {
    if b == 255 {
        f32::NAN
    } else if b == 0 {
        2.0f32.powi(-127)
    } else {
        2.0f32.powi(b as i32 - 127)
    }
}

/// O(1) lookup into a cuBLAS 128×4 blocked scale buffer (`to_blocked` swizzle).
#[inline]
fn blocked_scale_at(blocked: &[u8], n_cb: usize, row: usize, sc: usize) -> u8 {
    let rb = row / 128;
    let r_local = row % 128;
    let g = r_local / 32;
    let r_in = r_local % 32;
    let cb = sc / 4;
    let c_in = sc % 4;
    let idx = (((rb * n_cb + cb) * 32 + r_in) * 4 + g) * 4 + c_in;
    blocked[idx]
}

/// Regular Radix-4 FWHT-256 in-place transform matching `bw_moss.cuh::moss_fwht256_regular_inplace`
/// scaled by `1/16` (`1/sqrt(256)`).
fn fwht256_regular_inplace(row: &mut [f32]) {
    for group in row.as_chunks_mut::<256>().0 {
        for st in 0..4 {
            let stride = 1usize << (st * 2);
            for lane in 0..64 {
                let low = lane & (stride - 1);
                let high = lane & !(stride - 1);
                let base = (high << 2) | low;
                let a = group[base];
                let b = group[base + stride];
                let c = group[base + 2 * stride];
                let d = group[base + 3 * stride];
                let s = a + b + c + d;
                group[base] = s - 2.0 * d;
                group[base + stride] = s - 2.0 * c;
                group[base + 2 * stride] = s - 2.0 * b;
                group[base + 3 * stride] = s - 2.0 * a;
            }
        }
        for v in group.iter_mut() {
            *v *= 0.0625;
        }
    }
}

/// Shared row-tiled dequant + `faer` GEMM helper (`y = x @ W^T`) outputting BF16.
fn tiled_dequant_gemm_bf16<F>(
    x_vals: &[f32],
    m: usize,
    n: usize,
    k: usize,
    out_dims: &[usize],
    fill_w_tile: F,
) -> Result<Tensor>
where
    F: Fn(usize, usize, &mut [f32]) + Sync,
{
    let mut y_vals = vec![0.0f32; m * n];
    if m > 0 && n > 0 && k > 0 {
        let x_ref = MatRef::from_row_major_slice(x_vals, m, k);
        let max_tile = n.min(TILE_N);
        let mut w_tile = vec![0.0f32; max_tile * k];
        let mut y_tile = vec![0.0f32; m * max_tile];

        let mut n0 = 0usize;
        while n0 < n {
            let tn = (n - n0).min(TILE_N);
            let w_slice = &mut w_tile[..tn * k];
            fill_w_tile(n0, tn, w_slice);
            let w_ref = MatRef::from_row_major_slice(w_slice, tn, k);
            let yt_slice = &mut y_tile[..m * tn];
            let yt_mut = MatMut::from_row_major_slice_mut(yt_slice, m, tn);
            let par = faer_par_for(m.saturating_mul(tn).saturating_mul(k));
            faer_matmul(
                yt_mut,
                Accum::Replace,
                x_ref,
                w_ref.transpose(),
                1.0f32,
                par,
            );

            for r in 0..m {
                let dst_off = r * n + n0;
                let src_off = r * tn;
                y_vals[dst_off..dst_off + tn].copy_from_slice(&yt_slice[src_off..src_off + tn]);
            }
            n0 += tn;
        }
    }
    Ok(tensor_from_cpu_bytes(
        bf16_bytes_from_f32(&y_vals),
        Shape::from_dims(out_dims),
        DType::BF16,
    ))
}

/// CPU NVFP4 linear (`y = x @ W^T`) with row-tiled dequantization and `faer` GEMM.
/// Matches `bw_quantize.cu:287` & `dequant.rs:221` (high nibble = even col, low nibble = odd col).
pub(crate) fn nvfp4_linear(
    x: &Tensor,
    w_fp4: &Tensor,
    w_scale: &Tensor,
    scale_2: f32,
) -> Result<Tensor> {
    let dims = x.dims();
    let k = dims[dims.len() - 1];
    let m: usize = dims[..dims.len() - 1].iter().product();
    let (n, kw_packed) = w_fp4.dims2()?;
    let expected_k = if w_fp4.dtype() == DType::FP4E2M1 {
        kw_packed
    } else {
        kw_packed * 2
    };
    if k != expected_k || !k.is_multiple_of(16) {
        return Err(Error::ShapeMismatch(format!(
            "nvfp4_linear mismatch: x has K={k}, w expects K={expected_k} (divisible by 16)"
        )));
    }
    let packed_cols = k / 2;
    let scale_cols = k / 16;
    let n_rb = n.div_ceil(128);
    let n_cb = scale_cols.div_ceil(4);
    let min_scale_bytes = n_rb * 128 * n_cb * 4;
    let w_bytes = w_fp4.host_bytes()?;
    let s_bytes = w_scale.host_bytes()?;
    if s_bytes.len() < min_scale_bytes {
        return Err(Error::ShapeMismatch(format!(
            "nvfp4_linear blocked scale buffer too small: got {}, need {min_scale_bytes}",
            s_bytes.len()
        )));
    }

    let x_vals = read_bf16_as_f32(x)?;
    let mut out_dims = dims[..dims.len() - 1].to_vec();
    out_dims.push(n);

    tiled_dequant_gemm_bf16(&x_vals, m, n, k, &out_dims, |n0, _tn, w_dst| {
        w_dst
            .par_chunks_exact_mut(k)
            .enumerate()
            .for_each(|(lr, dst_row)| {
                let row = n0 + lr;
                let w_row = &w_bytes[row * packed_cols..(row + 1) * packed_cols];
                for sc in 0..scale_cols {
                    let s = fp8_e4m3_to_f32(blocked_scale_at(s_bytes, n_cb, row, sc)) * scale_2;
                    let p_start = sc * 8;
                    let o_start = sc * 16;
                    for (j, &pb) in w_row[p_start..p_start + 8].iter().enumerate() {
                        let hi = ((pb >> 4) & 0x0F) as usize;
                        let lo = (pb & 0x0F) as usize;
                        dst_row[o_start + 2 * j] = FP4_E2M1_LUT[hi] * s;
                        dst_row[o_start + 2 * j + 1] = FP4_E2M1_LUT[lo] * s;
                    }
                }
            });
    })
}

/// CPU MXFP8 linear (`y = x @ W^T`) with row-tiled dequantization and `faer` GEMM.
pub(crate) fn mxfp8_linear(x: &Tensor, w_fp8: &Tensor, w_scale: &Tensor) -> Result<Tensor> {
    let dims = x.dims();
    let k = dims[dims.len() - 1];
    let m: usize = dims[..dims.len() - 1].iter().product();
    let (n, kw) = w_fp8.dims2()?;
    if k != kw || !k.is_multiple_of(32) {
        return Err(Error::ShapeMismatch(format!(
            "mxfp8_linear mismatch: x has K={k}, w has K={kw} (divisible by 32)"
        )));
    }
    let scale_cols = k / 32;
    let n_rb = n.div_ceil(128);
    let n_cb = scale_cols.div_ceil(4);
    let min_scale_bytes = n_rb * 128 * n_cb * 4;
    let w_bytes = w_fp8.host_bytes()?;
    let s_bytes = w_scale.host_bytes()?;
    if s_bytes.len() < min_scale_bytes {
        return Err(Error::ShapeMismatch(format!(
            "mxfp8_linear blocked scale buffer too small: got {}, need {min_scale_bytes}",
            s_bytes.len()
        )));
    }

    let x_vals = read_bf16_as_f32(x)?;
    let mut out_dims = dims[..dims.len() - 1].to_vec();
    out_dims.push(n);

    tiled_dequant_gemm_bf16(&x_vals, m, n, k, &out_dims, |n0, _tn, w_dst| {
        w_dst
            .par_chunks_exact_mut(k)
            .enumerate()
            .for_each(|(lr, dst_row)| {
                let row = n0 + lr;
                let w_row = &w_bytes[row * k..(row + 1) * k];
                for sc in 0..scale_cols {
                    let s = e8m0_to_f32(blocked_scale_at(s_bytes, n_cb, row, sc));
                    let start = sc * 32;
                    for (dst, &qb) in dst_row[start..start + 32]
                        .iter_mut()
                        .zip(w_row[start..start + 32].iter())
                    {
                        *dst = fp8_e4m3_to_f32(qb) * s;
                    }
                }
            });
    })
}

fn int8_convrot_linear_impl(
    x: &Tensor,
    w_i8: &Tensor,
    w_scale_f32: &Tensor,
    convrot_groupsize: usize,
    fuse_situ: bool,
) -> Result<Tensor> {
    let dims = x.dims();
    let raw_k = dims[dims.len() - 1];
    let k = if fuse_situ {
        if !raw_k.is_multiple_of(2) {
            return Err(Error::ShapeMismatch(format!(
                "situ_int8_convrot_linear_bf16 expects even last dim, got {dims:?}"
            )));
        }
        raw_k / 2
    } else {
        raw_k
    };
    let m: usize = dims[..dims.len() - 1].iter().product();
    let (n, kw) = w_i8.dims2()?;
    if k != kw {
        return Err(Error::ShapeMismatch(format!(
            "int8_convrot_linear mismatch: k={k}, w has K={kw}"
        )));
    }
    if convrot_groupsize != 0 && (convrot_groupsize != 256 || !k.is_multiple_of(256)) {
        return Err(Error::InvalidArg(format!(
            "unsupported convrot_groupsize={convrot_groupsize} for K={k} (expected 0 or 256 with K%256==0)"
        )));
    }
    let w_scales = read_f32(w_scale_f32)?;
    if w_scales.len() != 1 && w_scales.len() != n {
        return Err(Error::ShapeMismatch(format!(
            "int8_convrot_linear scale len {} must be 1 or N={n}",
            w_scales.len()
        )));
    }

    let raw_x = read_bf16_as_f32(x)?;
    let mut x_vals = if fuse_situ {
        let mut act = vec![0.0f32; m * k];
        act.par_chunks_exact_mut(k)
            .enumerate()
            .for_each(|(r, dst)| {
                let base = r * k * 2;
                for c in 0..k {
                    dst[c] = moss_eval_situ(raw_x[base + c], raw_x[base + k + c]);
                }
            });
        act
    } else {
        raw_x
    };

    if convrot_groupsize == 256 && m > 0 && k > 0 {
        x_vals
            .par_chunks_exact_mut(k)
            .for_each(fwht256_regular_inplace);
    }

    let w_bytes = w_i8.host_bytes()?;
    let per_tensor = w_scales.len() == 1;
    let mut out_dims = dims[..dims.len() - 1].to_vec();
    out_dims.push(n);

    tiled_dequant_gemm_bf16(&x_vals, m, n, k, &out_dims, |n0, _tn, w_dst| {
        w_dst
            .par_chunks_exact_mut(k)
            .enumerate()
            .for_each(|(lr, dst_row)| {
                let row = n0 + lr;
                let s = if per_tensor {
                    w_scales[0]
                } else {
                    w_scales[row]
                };
                let w_row = &w_bytes[row * k..(row + 1) * k];
                for (dst, &qb) in dst_row.iter_mut().zip(w_row.iter()) {
                    *dst = (qb as i8) as f32 * s;
                }
            });
    })
}

pub(crate) fn int8_convrot_linear_bf16(
    x: &Tensor,
    w_i8: &Tensor,
    w_scale_f32: &Tensor,
    convrot_groupsize: usize,
) -> Result<Tensor> {
    int8_convrot_linear_impl(x, w_i8, w_scale_f32, convrot_groupsize, false)
}

pub(crate) fn situ_int8_convrot_linear_bf16(
    up_gate: &Tensor,
    w_i8: &Tensor,
    w_scale_f32: &Tensor,
    convrot_groupsize: usize,
) -> Result<Tensor> {
    int8_convrot_linear_impl(up_gate, w_i8, w_scale_f32, convrot_groupsize, true)
}
