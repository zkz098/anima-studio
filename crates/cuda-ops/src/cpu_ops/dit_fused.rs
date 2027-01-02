use anima_tensor::{DType, Result, Shape, Tensor};
use rayon::prelude::*;

use super::{
    PAR_ELEMS_THRESHOLD, PAR_ROWS_THRESHOLD, bf16_bytes_from_f32, read_bf16_as_f32, read_f32, silu,
    tensor_from_cpu_bytes,
};

#[allow(clippy::too_many_arguments)]
pub(crate) fn fused_rmsnorm_rope_interleaved_bshd_bf16(
    x: &Tensor,
    weight: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    h: usize,
    d: usize,
    x_row_stride: usize,
    x_col_offset: usize,
    eps: f32,
) -> Result<Tensor> {
    let (b, s, _) = x.dims3()?;
    let half = d / 2;
    let xv = read_bf16_as_f32(x)?;
    let wv = read_bf16_as_f32(weight)?;
    let cv = read_f32(cos)?;
    let sv = read_f32(sin)?;
    let mut out = vec![0.0f32; b * s * h * d];

    out.par_chunks_exact_mut(d)
        .enumerate()
        .for_each(|(idx, dst)| {
            let hi = idx % h;
            let bs = idx / h;
            let si = bs % s;
            let x_off = bs * x_row_stride + x_col_offset + hi * d;
            let xr = &xv[x_off..x_off + d];
            let inv = (xr.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps)
                .sqrt()
                .recip();
            let cs_off = si * half;
            for j in 0..half {
                let a = xr[2 * j] * inv * wv[2 * j];
                let bb = xr[2 * j + 1] * inv * wv[2 * j + 1];
                let c = cv[cs_off + j];
                let sv0 = sv[cs_off + j];
                dst[2 * j] = a * c - bb * sv0;
                dst[2 * j + 1] = a * sv0 + bb * c;
            }
        });
    Ok(tensor_from_cpu_bytes(
        bf16_bytes_from_f32(&out),
        (b, s, h, d),
        DType::BF16,
    ))
}

pub(crate) fn fused_rmsnorm_tanh_gate_res_bf16(
    x: &Tensor,
    y: &Tensor,
    norm_w: &Tensor,
    gate: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let (b, s, d) = x.dims3()?;
    let xv = read_bf16_as_f32(x)?;
    let yv = read_bf16_as_f32(y)?;
    let nw = read_bf16_as_f32(norm_w)?;
    let gv = read_bf16_as_f32(gate)?;
    let mut out = vec![0.0f32; b * s * d];

    let process = |row: usize, dst: &mut [f32]| {
        let bi = row / s;
        let xr = &xv[row * d..(row + 1) * d];
        let yr = &yv[row * d..(row + 1) * d];
        let gr = &gv[bi * d..(bi + 1) * d];
        let inv = (yr.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps)
            .sqrt()
            .recip();
        for c in 0..d {
            dst[c] = xr[c] + gr[c].tanh() * (yr[c] * inv * nw[c]);
        }
    };
    if b * s >= PAR_ROWS_THRESHOLD && b * s * d >= 4_096 {
        out.par_chunks_exact_mut(d)
            .enumerate()
            .for_each(|(r, dst)| process(r, dst));
    } else {
        for (r, dst) in out.chunks_exact_mut(d).enumerate() {
            process(r, dst);
        }
    }
    Ok(tensor_from_cpu_bytes(
        bf16_bytes_from_f32(&out),
        (b, s, d),
        DType::BF16,
    ))
}

pub(crate) fn fused_swiglu_bf16(up_gate: &Tensor) -> Result<Tensor> {
    let dims = up_gate.dims();
    let k = dims[dims.len() - 1] / 2;
    let m: usize = dims[..dims.len() - 1].iter().product();
    let xv = read_bf16_as_f32(up_gate)?;
    let mut out = vec![0.0f32; m * k];
    let mut out_dims = dims.to_vec();
    let last = out_dims.len() - 1;
    out_dims[last] = k;

    let process = |r: usize, dst: &mut [f32]| {
        let base = r * k * 2;
        for c in 0..k {
            dst[c] = silu(xv[base + c]) * xv[base + k + c];
        }
    };
    if m * k >= PAR_ELEMS_THRESHOLD {
        out.par_chunks_exact_mut(k)
            .enumerate()
            .for_each(|(r, dst)| process(r, dst));
    } else {
        for (r, dst) in out.chunks_exact_mut(k).enumerate() {
            process(r, dst);
        }
    }
    Ok(tensor_from_cpu_bytes(
        bf16_bytes_from_f32(&out),
        Shape::from_dims(&out_dims),
        DType::BF16,
    ))
}

pub(crate) fn fused_swiglu_split_bf16(x1: &Tensor, x3: &Tensor) -> Result<Tensor> {
    let a = read_bf16_as_f32(x1)?;
    let b = read_bf16_as_f32(x3)?;
    let n = a.len();
    let mut out = vec![0.0f32; n];
    if n >= PAR_ELEMS_THRESHOLD {
        out.par_iter_mut()
            .zip(a.par_iter())
            .zip(b.par_iter())
            .for_each(|((dst, &av), &bv)| *dst = silu(av) * bv);
    } else {
        for ((dst, &av), &bv) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
            *dst = silu(av) * bv;
        }
    }
    Ok(tensor_from_cpu_bytes(
        bf16_bytes_from_f32(&out),
        x1.shape().clone(),
        DType::BF16,
    ))
}
