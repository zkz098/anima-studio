use anima_tensor::{DType, Result, Tensor};
use rayon::prelude::*;

use super::{
    PAR_ELEMS_THRESHOLD, PAR_ROWS_THRESHOLD, bf16_bytes_from_f32, moss_eval_situ, read_bf16_as_f32,
    read_f32, tensor_from_cpu_bytes,
};

pub(crate) fn fused_rmsnorm_bf16(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    let dims = x.dims();
    let d = dims[dims.len() - 1];
    let rows = x.elem_count() / d;
    let xv = read_bf16_as_f32(x)?;
    let wv = read_bf16_as_f32(weight)?;
    let mut out = vec![0.0f32; rows * d];

    let process = |xr: &[f32], dst: &mut [f32]| {
        let inv = (xr.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps)
            .sqrt()
            .recip();
        for ((y, &x0), &w0) in dst.iter_mut().zip(xr.iter()).zip(wv.iter()) {
            *y = x0 * inv * w0;
        }
    };
    if rows >= PAR_ROWS_THRESHOLD && rows * d >= 4_096 {
        out.par_chunks_exact_mut(d)
            .zip(xv.par_chunks_exact(d))
            .for_each(|(dst, xr)| process(xr, dst));
    } else {
        for (dst, xr) in out.chunks_exact_mut(d).zip(xv.chunks_exact(d)) {
            process(xr, dst);
        }
    }
    Ok(tensor_from_cpu_bytes(
        bf16_bytes_from_f32(&out),
        x.shape().clone(),
        DType::BF16,
    ))
}

pub(crate) fn fused_adaln_layernorm_bf16(
    x: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let (g, d) = scale.dims2()?;
    let s = x.elem_count() / (g * d);
    let xv = read_bf16_as_f32(x)?;
    let scv = read_bf16_as_f32(scale)?;
    let shv = read_bf16_as_f32(shift)?;
    let mut out = vec![0.0f32; g * s * d];

    let process = |row: usize, xr: &[f32], dst: &mut [f32]| {
        let gi = row / s;
        let scr = &scv[gi * d..(gi + 1) * d];
        let shr = &shv[gi * d..(gi + 1) * d];
        let mean: f32 = xr.iter().sum::<f32>() / d as f32;
        let var: f32 = xr
            .iter()
            .map(|&v| {
                let df = v - mean;
                df * df
            })
            .sum::<f32>()
            / d as f32;
        let inv = (var + eps).sqrt().recip();
        for c in 0..d {
            dst[c] = (xr[c] - mean) * inv * (1.0 + scr[c]) + shr[c];
        }
    };
    if g * s >= PAR_ROWS_THRESHOLD && g * s * d >= 4_096 {
        out.par_chunks_exact_mut(d)
            .zip(xv.par_chunks_exact(d))
            .enumerate()
            .for_each(|(r, (dst, xr))| process(r, xr, dst));
    } else {
        for (r, (dst, xr)) in out.chunks_exact_mut(d).zip(xv.chunks_exact(d)).enumerate() {
            process(r, xr, dst);
        }
    }
    Ok(tensor_from_cpu_bytes(
        bf16_bytes_from_f32(&out),
        x.shape().clone(),
        DType::BF16,
    ))
}

pub(crate) fn fused_residual_gate_bf16(x: &Tensor, y: &Tensor, gate: &Tensor) -> Result<Tensor> {
    let (g, d) = gate.dims2()?;
    let s = x.elem_count() / (g * d);
    let xv = read_bf16_as_f32(x)?;
    let yv = read_bf16_as_f32(y)?;
    let gv = read_bf16_as_f32(gate)?;
    let mut out = vec![0.0f32; g * s * d];

    let process = |row: usize, dst: &mut [f32]| {
        let gi = row / s;
        let gr = &gv[gi * d..(gi + 1) * d];
        let xr = &xv[row * d..(row + 1) * d];
        let yr = &yv[row * d..(row + 1) * d];
        for c in 0..d {
            dst[c] = xr[c] + yr[c] * gr[c];
        }
    };
    if g * s * d >= PAR_ELEMS_THRESHOLD {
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
        x.shape().clone(),
        DType::BF16,
    ))
}

pub(crate) fn fused_rope_3d_bshd_bf16(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (b, s, h, d) = x.dims4()?;
    let half = d / 2;
    let xv = read_bf16_as_f32(x)?;
    let cv = read_bf16_as_f32(cos)?;
    let sv = read_bf16_as_f32(sin)?;
    let mut out = vec![0.0f32; b * s * h * d];

    out.par_chunks_exact_mut(h * d)
        .enumerate()
        .for_each(|(bs, dst)| {
            let si = bs % s;
            let cs_base = si * d;
            let src = &xv[bs * h * d..(bs + 1) * h * d];
            for hi in 0..h {
                let off = hi * d;
                for j in 0..half {
                    let x0 = src[off + j];
                    let x1 = src[off + j + half];
                    let c0 = cv[cs_base + j];
                    let s0 = sv[cs_base + j];
                    let c1 = cv[cs_base + j + half];
                    let s1 = sv[cs_base + j + half];
                    dst[off + j] = x0 * c0 - x1 * s0;
                    dst[off + j + half] = x1 * c1 + x0 * s1;
                }
            }
        });
    Ok(tensor_from_cpu_bytes(
        bf16_bytes_from_f32(&out),
        (b, s, h, d),
        DType::BF16,
    ))
}

pub(crate) fn fused_modulated_rmsnorm_bf16(
    x: &Tensor,
    weight: &Tensor,
    scale: Option<&Tensor>,
    shift: Option<&Tensor>,
    eps: f32,
) -> Result<Tensor> {
    let (b, s, d) = x.dims3()?;
    let xv = read_bf16_as_f32(x)?;
    let wv = read_bf16_as_f32(weight)?;
    let scv = scale.map(read_bf16_as_f32).transpose()?;
    let shv = shift.map(read_bf16_as_f32).transpose()?;
    let mut out = vec![0.0f32; b * s * d];

    let process = |row: usize, xr: &[f32], dst: &mut [f32]| {
        let bi = row / s;
        let inv = (xr.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps)
            .sqrt()
            .recip();
        for c in 0..d {
            let mut v = xr[c] * inv * wv[c];
            if let Some(sc) = &scv {
                let sh = shv.as_ref().map_or(0.0, |sv| sv[bi * d + c]);
                v = v * (1.0 + sc[bi * d + c]) + sh;
            }
            dst[c] = v;
        }
    };
    if b * s >= PAR_ROWS_THRESHOLD && b * s * d >= 4_096 {
        out.par_chunks_exact_mut(d)
            .zip(xv.par_chunks_exact(d))
            .enumerate()
            .for_each(|(r, (dst, xr))| process(r, xr, dst));
    } else {
        for (r, (dst, xr)) in out.chunks_exact_mut(d).zip(xv.chunks_exact(d)).enumerate() {
            process(r, xr, dst);
        }
    }
    Ok(tensor_from_cpu_bytes(
        bf16_bytes_from_f32(&out),
        (b, s, d),
        DType::BF16,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fused_rmsnorm_rope_split_half_bshd_bf16(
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
                let a = xr[j] * inv * wv[j];
                let bb = xr[j + half] * inv * wv[j + half];
                let c = cv[cs_off + j];
                let sv0 = sv[cs_off + j];
                dst[j] = a * c - bb * sv0;
                dst[j + half] = a * sv0 + bb * c;
            }
        });
    Ok(tensor_from_cpu_bytes(
        bf16_bytes_from_f32(&out),
        (b, s, h, d),
        DType::BF16,
    ))
}

pub(crate) fn fused_situ_bf16(up_gate: &Tensor) -> Result<Tensor> {
    let dims = up_gate.dims();
    let ffn_dim = dims[dims.len() - 1] / 2;
    let rows: usize = dims[..dims.len() - 1].iter().product();
    let xv = read_bf16_as_f32(up_gate)?;
    let mut out = vec![0.0f32; rows * ffn_dim];
    let mut out_dims = dims.to_vec();
    let last = out_dims.len() - 1;
    out_dims[last] = ffn_dim;

    let process = |r: usize, dst: &mut [f32]| {
        let base = r * ffn_dim * 2;
        for c in 0..ffn_dim {
            dst[c] = moss_eval_situ(xv[base + c], xv[base + ffn_dim + c]);
        }
    };
    if rows * ffn_dim >= PAR_ELEMS_THRESHOLD {
        out.par_chunks_exact_mut(ffn_dim)
            .enumerate()
            .for_each(|(r, dst)| process(r, dst));
    } else {
        for (r, dst) in out.chunks_exact_mut(ffn_dim).enumerate() {
            process(r, dst);
        }
    }
    Ok(tensor_from_cpu_bytes(
        bf16_bytes_from_f32(&out),
        anima_tensor::Shape::from_dims(&out_dims),
        DType::BF16,
    ))
}

pub(crate) fn moss_residual_gate_bf16(x: &Tensor, y: &Tensor, gate: &Tensor) -> Result<Tensor> {
    let (b, s, d) = x.dims3()?;
    let xv = read_bf16_as_f32(x)?;
    let yv = read_bf16_as_f32(y)?;
    let gv = read_bf16_as_f32(gate)?;
    let mut out = vec![0.0f32; b * s * d];

    let process = |row: usize, dst: &mut [f32]| {
        let bi = row / s;
        let gr = &gv[bi * d..(bi + 1) * d];
        let xr = &xv[row * d..(row + 1) * d];
        let yr = &yv[row * d..(row + 1) * d];
        for c in 0..d {
            dst[c] = xr[c] + yr[c] * gr[c];
        }
    };
    if b * s * d >= PAR_ELEMS_THRESHOLD {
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

pub(crate) fn fused_adaln_layernorm_packed_bf16(
    x: &Tensor,
    mod_sum: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let x_dims = x.dims();
    let d = x_dims[x_dims.len() - 1];
    let (g, mod_stride) = mod_sum.dims2()?;
    let s = x.elem_count() / (g * d);
    let xv = read_bf16_as_f32(x)?;
    let mv = read_bf16_as_f32(mod_sum)?;
    let mut out = vec![0.0f32; g * s * d];

    let process = |row: usize, xr: &[f32], dst: &mut [f32]| {
        let gi = row / s;
        let shift = &mv[gi * mod_stride..gi * mod_stride + d];
        let scale = &mv[gi * mod_stride + d..gi * mod_stride + 2 * d];
        let mean: f32 = xr.iter().sum::<f32>() / d as f32;
        let var: f32 = xr
            .iter()
            .map(|&v| {
                let df = v - mean;
                df * df
            })
            .sum::<f32>()
            / d as f32;
        let inv = (var + eps).sqrt().recip();
        for c in 0..d {
            dst[c] = (xr[c] - mean) * inv * (1.0 + scale[c]) + shift[c];
        }
    };
    if g * s >= PAR_ROWS_THRESHOLD && g * s * d >= 4_096 {
        out.par_chunks_exact_mut(d)
            .zip(xv.par_chunks_exact(d))
            .enumerate()
            .for_each(|(r, (dst, xr))| process(r, xr, dst));
    } else {
        for (r, (dst, xr)) in out.chunks_exact_mut(d).zip(xv.chunks_exact(d)).enumerate() {
            process(r, xr, dst);
        }
    }
    Ok(tensor_from_cpu_bytes(
        bf16_bytes_from_f32(&out),
        x.shape().clone(),
        DType::BF16,
    ))
}

pub(crate) fn fused_residual_gate_packed_bf16(
    x: &Tensor,
    y: &Tensor,
    mod_sum: &Tensor,
) -> Result<Tensor> {
    let x_dims = x.dims();
    let d = x_dims[x_dims.len() - 1];
    let (g, mod_stride) = mod_sum.dims2()?;
    let s = x.elem_count() / (g * d);
    let xv = read_bf16_as_f32(x)?;
    let yv = read_bf16_as_f32(y)?;
    let mv = read_bf16_as_f32(mod_sum)?;
    let mut out = vec![0.0f32; g * s * d];

    let process = |row: usize, dst: &mut [f32]| {
        let gi = row / s;
        let gate = &mv[gi * mod_stride + 2 * d..gi * mod_stride + 3 * d];
        let xr = &xv[row * d..(row + 1) * d];
        let yr = &yv[row * d..(row + 1) * d];
        for c in 0..d {
            dst[c] = xr[c] + yr[c] * gate[c];
        }
    };
    if g * s * d >= PAR_ELEMS_THRESHOLD {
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
        x.shape().clone(),
        DType::BF16,
    ))
}

pub(crate) fn residual_gate_adaln_layernorm_packed_bf16(
    x: &Tensor,
    y: &Tensor,
    mod_prev: &Tensor,
    mod_next: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    let x_dims = x.dims();
    let d = x_dims[x_dims.len() - 1];
    let (g, prev_stride) = mod_prev.dims2()?;
    let (_, next_stride) = mod_next.dims2()?;
    let s = x.elem_count() / (g * d);
    let xv = read_bf16_as_f32(x)?;
    let yv = read_bf16_as_f32(y)?;
    let mp = read_bf16_as_f32(mod_prev)?;
    let mn = read_bf16_as_f32(mod_next)?;
    let mut out_x = vec![0.0f32; g * s * d];
    let mut out_norm = vec![0.0f32; g * s * d];

    let process = |row: usize, ox: &mut [f32], on: &mut [f32]| {
        let gi = row / s;
        let gate = &mp[gi * prev_stride + 2 * d..gi * prev_stride + 3 * d];
        let shift = &mn[gi * next_stride..gi * next_stride + d];
        let scale = &mn[gi * next_stride + d..gi * next_stride + 2 * d];
        let xr = &xv[row * d..(row + 1) * d];
        let yr = &yv[row * d..(row + 1) * d];
        let mut sum = 0.0f32;
        for c in 0..d {
            let v = xr[c] + yr[c] * gate[c];
            ox[c] = v;
            sum += v;
        }
        let mean = sum / d as f32;
        let var: f32 = ox
            .iter()
            .map(|&v| {
                let df = v - mean;
                df * df
            })
            .sum::<f32>()
            / d as f32;
        let inv = (var + eps).sqrt().recip();
        for c in 0..d {
            on[c] = (ox[c] - mean) * inv * (1.0 + scale[c]) + shift[c];
        }
    };
    if g * s >= PAR_ROWS_THRESHOLD && g * s * d >= 4_096 {
        out_x
            .par_chunks_exact_mut(d)
            .zip(out_norm.par_chunks_exact_mut(d))
            .enumerate()
            .for_each(|(r, (ox, on))| process(r, ox, on));
    } else {
        for (r, (ox, on)) in out_x
            .chunks_exact_mut(d)
            .zip(out_norm.chunks_exact_mut(d))
            .enumerate()
        {
            process(r, ox, on);
        }
    }
    Ok((
        tensor_from_cpu_bytes(bf16_bytes_from_f32(&out_x), x.shape().clone(), DType::BF16),
        tensor_from_cpu_bytes(
            bf16_bytes_from_f32(&out_norm),
            x.shape().clone(),
            DType::BF16,
        ),
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fused_rmsnorm_rope_3d_bshd_bf16(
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
    let x_dims = x.dims();
    let (b, s) = (x_dims[0], x_dims[1]);
    let half = d / 2;
    let xv = read_bf16_as_f32(x)?;
    let wv = read_bf16_as_f32(weight)?;
    let cv = read_bf16_as_f32(cos)?;
    let sv = read_bf16_as_f32(sin)?;
    let mut out = vec![0.0f32; b * s * h * d];

    out.par_chunks_exact_mut(d)
        .enumerate()
        .for_each(|(row, dst)| {
            let hi = row % h;
            let bs = row / h;
            let si = bs % s;
            let x_off = bs * x_row_stride + x_col_offset + hi * d;
            let cs_off = si * d;
            let xr = &xv[x_off..x_off + d];
            let inv = (xr.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps)
                .sqrt()
                .recip();
            for j in 0..half {
                let q0 = xr[j] * inv * wv[j];
                let q1 = xr[j + half] * inv * wv[j + half];
                let c0 = cv[cs_off + j];
                let s0 = sv[cs_off + j];
                let c1 = cv[cs_off + j + half];
                let s1 = sv[cs_off + j + half];
                dst[j] = q0 * c0 - q1 * s0;
                dst[j + half] = q1 * c1 + q0 * s1;
            }
        });
    Ok(tensor_from_cpu_bytes(
        bf16_bytes_from_f32(&out),
        (b, s, h, d),
        DType::BF16,
    ))
}
