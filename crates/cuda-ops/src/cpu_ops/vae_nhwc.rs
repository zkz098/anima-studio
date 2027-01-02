use anima_tensor::{DType, Error, Result, Tensor};
use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, MatMut, MatRef};
use rayon::prelude::*;

use super::{bf16_bytes_from_f32, faer_par_for, read_bf16_as_f32, silu, tensor_from_cpu_bytes};

#[allow(clippy::too_many_arguments)]
fn im2col_nhwc_row(
    xv: &[f32],
    col_row: &mut [f32],
    bi: usize,
    hi: isize,
    wi: isize,
    h: usize,
    w: usize,
    c_in: usize,
    kh: usize,
    pad: isize,
) {
    let h_i = h as isize;
    let w_i = w as isize;
    for ky in 0..kh {
        let iy = hi + ky as isize - pad;
        if iy < 0 || iy >= h_i {
            continue;
        }
        for kx in 0..kh {
            let ix = wi + kx as isize - pad;
            if ix < 0 || ix >= w_i {
                continue;
            }
            let src_off = ((bi * h + iy as usize) * w + ix as usize) * c_in;
            let dst_off = (ky * kh + kx) * c_in;
            col_row[dst_off..dst_off + c_in].copy_from_slice(&xv[src_off..src_off + c_in]);
        }
    }
}

fn im2col_nhwc(
    xv: &[f32],
    b: usize,
    h: usize,
    w: usize,
    c_in: usize,
    kh: usize,
    pad: usize,
) -> Vec<f32> {
    let m = b * h * w;
    let k = kh * kh * c_in;
    let mut col = vec![0.0f32; m * k];
    let pad_i = pad as isize;
    col.par_chunks_exact_mut(k)
        .enumerate()
        .for_each(|(row, col_row)| {
            let wi = (row % w) as isize;
            let tmp = row / w;
            let hi = (tmp % h) as isize;
            let bi = tmp / h;
            im2col_nhwc_row(xv, col_row, bi, hi, wi, h, w, c_in, kh, pad_i);
        });
    col
}

fn add_bias_and_skip(out: &mut [f32], c_out: usize, bv: Option<&[f32]>, sv: Option<&[f32]>) {
    if bv.is_none() && sv.is_none() {
        return;
    }
    out.par_chunks_exact_mut(c_out)
        .enumerate()
        .for_each(|(row, o_row)| {
            if let Some(bt) = bv {
                for (dst, &b0) in o_row.iter_mut().zip(bt.iter()) {
                    *dst += b0;
                }
            }
            if let Some(st) = sv {
                let s_row = &st[row * c_out..(row + 1) * c_out];
                for (dst, &s0) in o_row.iter_mut().zip(s_row.iter()) {
                    *dst += s0;
                }
            }
        });
}

/// CPU NHWC BF16 Conv2d via `faer` GEMM (`1x1 pad=0` zero-im2col fast path, general im2col otherwise).
pub(crate) fn conv2d_nhwc_bf16(
    x: &Tensor,
    w_nhwc: &Tensor,
    bias: Option<&Tensor>,
    skip: Option<&Tensor>,
    kh: usize,
    pad: usize,
) -> Result<Tensor> {
    let (b, h, w, c_in) = x.dims4()?;
    let (c_out, _, _, _) = w_nhwc.dims4()?;
    let xv = read_bf16_as_f32(x)?;
    let wv = read_bf16_as_f32(w_nhwc)?;
    let bv = bias.map(read_bf16_as_f32).transpose()?;
    let sv = skip.map(read_bf16_as_f32).transpose()?;

    if let Some(bt) = &bv
        && bt.len() != c_out
    {
        return Err(Error::ShapeMismatch(format!(
            "conv2d bias len {} != c_out {c_out}",
            bt.len()
        )));
    }
    let m = b * h * w;
    let k = kh * kh * c_in;
    let mut out = vec![0.0f32; m * c_out];

    if let Some(st) = &sv
        && st.len() != out.len()
    {
        return Err(Error::ShapeMismatch(format!(
            "conv2d skip len {} != out len {}",
            st.len(),
            out.len()
        )));
    }

    if m > 0 && c_out > 0 && k > 0 {
        let par = faer_par_for(m.saturating_mul(c_out).saturating_mul(k));
        let w_ref = MatRef::from_row_major_slice(&wv, c_out, k);
        let y_mut = MatMut::from_row_major_slice_mut(&mut out, m, c_out);
        if kh == 1 && pad == 0 {
            let x_ref = MatRef::from_row_major_slice(&xv, m, c_in);
            faer_matmul(y_mut, Accum::Replace, x_ref, w_ref.transpose(), 1.0f32, par);
        } else {
            let col = im2col_nhwc(&xv, b, h, w, c_in, kh, pad);
            let c_ref = MatRef::from_row_major_slice(&col, m, k);
            faer_matmul(y_mut, Accum::Replace, c_ref, w_ref.transpose(), 1.0f32, par);
        }
    }

    add_bias_and_skip(&mut out, c_out, bv.as_deref(), sv.as_deref());

    Ok(tensor_from_cpu_bytes(
        bf16_bytes_from_f32(&out),
        (b, h, w, c_out),
        DType::BF16,
    ))
}

/// CPU two-pass F64-accumulated NHWC GroupNorm (+ optional SiLU).
pub(crate) fn fused_nhwc_groupnorm_bf16(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    groups: usize,
    eps: f32,
    apply_silu: bool,
) -> Result<Tensor> {
    let (b, h, w, c) = x.dims4()?;
    if groups == 0 || !c.is_multiple_of(groups) {
        return Err(Error::InvalidArg(format!(
            "GroupNorm channels ({c}) must be divisible by groups ({groups})"
        )));
    }
    let hw = h * w;
    let c_per_group = c / groups;
    let group_elems = hw * c_per_group;
    let xv = read_bf16_as_f32(x)?;
    let wv = read_bf16_as_f32(weight)?;
    let bv = read_bf16_as_f32(bias)?;
    let mut out = vec![0.0f32; b * hw * c];

    let stats: Vec<(f32, f32)> = (0..(b * groups))
        .into_par_iter()
        .map(|bg| {
            let bi = bg / groups;
            let g = bg % groups;
            let c0 = g * c_per_group;
            let b_off = bi * hw * c;
            let mut sum = 0.0f64;
            for p in 0..hw {
                let row_off = b_off + p * c + c0;
                for lc in 0..c_per_group {
                    sum += xv[row_off + lc] as f64;
                }
            }
            let mean = sum / group_elems as f64;
            let mut var_sum = 0.0f64;
            for p in 0..hw {
                let row_off = b_off + p * c + c0;
                for lc in 0..c_per_group {
                    let df = xv[row_off + lc] as f64 - mean;
                    var_sum += df * df;
                }
            }
            let var = var_sum / group_elems as f64;
            let inv_std = 1.0 / (var + eps as f64).sqrt();
            (mean as f32, inv_std as f32)
        })
        .collect();

    out.par_chunks_exact_mut(c)
        .enumerate()
        .for_each(|(bp, o_row)| {
            let bi = bp / hw;
            let x_row = &xv[bp * c..(bp + 1) * c];
            for ch in 0..c {
                let g = ch / c_per_group;
                let (mean, inv_std) = stats[bi * groups + g];
                let mut v = (x_row[ch] - mean) * inv_std * wv[ch] + bv[ch];
                if apply_silu {
                    v = silu(v);
                }
                o_row[ch] = v;
            }
        });

    Ok(tensor_from_cpu_bytes(
        bf16_bytes_from_f32(&out),
        (b, h, w, c),
        DType::BF16,
    ))
}

/// CPU NHWC BF16 channel RMSNorm (+ optional SiLU), matching `bw_cudnn.cu:528`.
pub(crate) fn fused_nhwc_rmsnorm_bf16(
    x: &Tensor,
    gamma: &Tensor,
    apply_silu: bool,
) -> Result<Tensor> {
    let (b, h, w, c) = x.dims4()?;
    let b_hw = b * h * w;
    let xv = read_bf16_as_f32(x)?;
    let gv = read_bf16_as_f32(gamma)?;
    let scale_c = (c as f32).sqrt();
    let mut out = vec![0.0f32; b_hw * c];

    out.par_chunks_exact_mut(c)
        .zip(xv.par_chunks_exact(c))
        .for_each(|(o_row, x_row)| {
            let sum_sq: f32 = x_row.iter().map(|&v| v * v).sum();
            let inv_norm = sum_sq.max(1e-24).sqrt().recip() * scale_c;
            for ch in 0..c {
                let mut v = x_row[ch] * inv_norm * gv[ch];
                if apply_silu {
                    v = silu(v);
                }
                o_row[ch] = v;
            }
        });

    Ok(tensor_from_cpu_bytes(
        bf16_bytes_from_f32(&out),
        (b, h, w, c),
        DType::BF16,
    ))
}
