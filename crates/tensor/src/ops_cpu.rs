use std::sync::Arc;

use half::bf16;
use rayon::prelude::*;

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::shape::{Layout, Shape};
use crate::storage::{CpuBuffer, Storage};
use crate::tensor::Tensor;

pub(crate) const PAR_ELEMS_THRESHOLD: usize = 16_384;
pub(crate) const PAR_SOFTMAX_ROWS_THRESHOLD: usize = 16;
pub(crate) const PAR_SOFTMAX_ELEMS_THRESHOLD: usize = 4_096;
const PAR_INDEX_THRESHOLD: usize = 256;

#[inline]
fn read_f32_slice(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_ne_bytes(*c))
        .collect()
}

#[inline]
fn read_bf16_as_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| bf16::from_ne_bytes(*c).to_f32())
        .collect()
}

#[inline]
pub(crate) fn read_as_f32(bytes: &[u8], dtype: DType) -> Result<Vec<f32>> {
    match dtype {
        DType::F32 => Ok(read_f32_slice(bytes)),
        DType::BF16 => Ok(read_bf16_as_f32(bytes)),
        other => Err(Error::Unsupported(format!(
            "CPU op unsupported for dtype {}",
            other.name()
        ))),
    }
}

#[inline]
fn f32_vec_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(std::mem::size_of_val(vals));
    for &v in vals {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

#[inline]
fn bf16_vec_from_f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_ne_bytes());
    }
    out
}

#[inline]
pub(crate) fn f32_to_dtype_bytes(vals: &[f32], dtype: DType) -> Result<Vec<u8>> {
    match dtype {
        DType::F32 => Ok(f32_vec_to_bytes(vals)),
        DType::BF16 => Ok(bf16_vec_from_f32_bytes(vals)),
        other => Err(Error::Unsupported(format!(
            "CPU op unsupported for dtype {}",
            other.name()
        ))),
    }
}

#[inline]
pub(crate) fn tensor_from_cpu_bytes(bytes: Vec<u8>, shape: Shape, dtype: DType) -> Tensor {
    Tensor::from_parts(
        Storage::Cpu(Arc::new(CpuBuffer::from_vec(bytes))),
        Layout::contiguous(shape),
        dtype,
    )
}

#[inline]
fn read_elem_f32(bytes: &[u8], idx: usize, dtype: DType) -> f32 {
    match dtype {
        DType::F32 => {
            let off = idx * 4;
            f32::from_ne_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        }
        DType::BF16 => {
            let off = idx * 2;
            bf16::from_ne_bytes([bytes[off], bytes[off + 1]]).to_f32()
        }
        _ => 0.0,
    }
}

#[inline]
fn write_elem_f32(dst: &mut [u8], idx: usize, val: f32, dtype: DType) {
    match dtype {
        DType::F32 => {
            let off = idx * 4;
            dst[off..off + 4].copy_from_slice(&val.to_ne_bytes());
        }
        DType::BF16 => {
            let off = idx * 2;
            dst[off..off + 2].copy_from_slice(&bf16::from_f32(val).to_ne_bytes());
        }
        _ => {}
    }
}

#[inline]
fn apply_binary(a: f32, b: f32, opcode: i32) -> f32 {
    match opcode {
        0 => a + b,
        1 => a - b,
        2 => a * b,
        3 => a / b,
        _ => a,
    }
}

#[inline]
fn apply_unary(x: f32, opcode: i32) -> f32 {
    match opcode {
        0 => x / (1.0 + (-x).exp()),
        1 => 1.0 / (1.0 + (-x).exp()),
        2 => {
            const K_BETA: f32 = 0.797_884_6;
            let inner = K_BETA * (x + 0.044_715 * x * x * x);
            0.5 * x * (1.0 + inner.tanh())
        }
        3 => x.tanh(),
        4 => x.max(0.0),
        5 => x.exp(),
        6 => x.sqrt(),
        7 => x.abs(),
        8 => -x,
        _ => x,
    }
}

pub(crate) fn cat_cpu(
    contigs: &[Tensor],
    dim: usize,
    out_dims: &[usize],
    dtype: DType,
    elem_bytes: usize,
) -> Result<Tensor> {
    let total_elems: usize = out_dims.iter().product();
    let mut out = vec![0u8; total_elems * elem_bytes];
    let outer: usize = out_dims[..dim].iter().product();
    let trailing: usize = out_dims[dim + 1..].iter().product();
    let dst_inner_bytes = out_dims[dim] * trailing * elem_bytes;
    let mut offset_bytes = 0usize;
    for t in contigs {
        let src = t.host_bytes()?;
        let src_inner_bytes = t.dims()[dim] * trailing * elem_bytes;
        if src_inner_bytes > 0 {
            for o in 0..outer {
                let s0 = o * src_inner_bytes;
                let d0 = o * dst_inner_bytes + offset_bytes;
                out[d0..d0 + src_inner_bytes].copy_from_slice(&src[s0..s0 + src_inner_bytes]);
            }
        }
        offset_bytes += src_inner_bytes;
    }
    Ok(tensor_from_cpu_bytes(
        out,
        Shape::from_dims(out_dims),
        dtype,
    ))
}

fn checked_id(v: i64, vocab: usize) -> Result<usize> {
    if v < 0 || (v as usize) >= vocab {
        return Err(Error::InvalidArg(format!(
            "index_select index {v} out of range for vocab {vocab}"
        )));
    }
    Ok(v as usize)
}

fn parse_indices(
    id_bytes: &[u8],
    dtype: DType,
    vocab: usize,
    num_indices: usize,
) -> Result<Vec<usize>> {
    let mut parsed = Vec::with_capacity(num_indices);
    match dtype {
        DType::I32 => {
            for c in id_bytes.as_chunks::<4>().0 {
                parsed.push(checked_id(i32::from_ne_bytes(*c) as i64, vocab)?);
            }
        }
        DType::U32 => {
            for c in id_bytes.as_chunks::<4>().0 {
                parsed.push(checked_id(u32::from_ne_bytes(*c) as i64, vocab)?);
            }
        }
        DType::I64 => {
            for c in id_bytes.as_chunks::<8>().0 {
                parsed.push(checked_id(i64::from_ne_bytes(*c), vocab)?);
            }
        }
        other => {
            return Err(Error::InvalidArg(format!(
                "index_select unsupported index dtype {}",
                other.name()
            )));
        }
    }
    Ok(parsed)
}

pub(crate) fn index_select_cpu(
    table: &Tensor,
    ids: &Tensor,
    out_dims: &[usize],
    elem_bytes: usize,
) -> Result<Tensor> {
    let vocab = table.dims()[0];
    let row_bytes = table.elem_count().checked_div(vocab).unwrap_or(0) * elem_bytes;
    let table_bytes = table.host_bytes()?;
    let num_indices = ids.elem_count();
    let parsed_ids = parse_indices(ids.host_bytes()?, ids.dtype(), vocab, num_indices)?;

    let mut out = vec![0u8; num_indices * row_bytes];
    if row_bytes > 0 && num_indices > 0 {
        if num_indices >= PAR_INDEX_THRESHOLD {
            out.par_chunks_exact_mut(row_bytes)
                .zip(parsed_ids.par_iter())
                .for_each(|(dst, &row_idx)| {
                    let s0 = row_idx * row_bytes;
                    dst.copy_from_slice(&table_bytes[s0..s0 + row_bytes]);
                });
        } else {
            for (dst, &row_idx) in out.chunks_exact_mut(row_bytes).zip(parsed_ids.iter()) {
                let s0 = row_idx * row_bytes;
                dst.copy_from_slice(&table_bytes[s0..s0 + row_bytes]);
            }
        }
    }
    Ok(tensor_from_cpu_bytes(
        out,
        Shape::from_dims(out_dims),
        table.dtype(),
    ))
}

fn binary_same_shape(
    a_bytes: &[u8],
    b_bytes: &[u8],
    out: &mut [u8],
    total: usize,
    dtype: DType,
    elem_bytes: usize,
    opcode: i32,
) {
    let step = 1024;
    if total >= PAR_ELEMS_THRESHOLD {
        out.par_chunks_mut(step * elem_bytes)
            .enumerate()
            .for_each(|(chunk_idx, dst)| {
                let start = chunk_idx * step;
                let count = dst.len() / elem_bytes;
                for j in 0..count {
                    let i = start + j;
                    let v = apply_binary(
                        read_elem_f32(a_bytes, i, dtype),
                        read_elem_f32(b_bytes, i, dtype),
                        opcode,
                    );
                    write_elem_f32(dst, j, v, dtype);
                }
            });
    } else {
        for i in 0..total {
            let v = apply_binary(
                read_elem_f32(a_bytes, i, dtype),
                read_elem_f32(b_bytes, i, dtype),
                opcode,
            );
            write_elem_f32(out, i, v, dtype);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn binary_broadcast(
    a_bytes: &[u8],
    b_bytes: &[u8],
    out: &mut [u8],
    out_dims: &[usize],
    sa: &[i64],
    sb: &[i64],
    total: usize,
    dtype: DType,
    elem_bytes: usize,
    opcode: i32,
) {
    let rank = out_dims.len();
    let compute_idx = |mut lin: usize| -> (usize, usize) {
        let (mut ia, mut ib) = (0usize, 0usize);
        for d in (0..rank).rev() {
            let coord = lin % out_dims[d];
            lin /= out_dims[d];
            ia += coord * (sa[d] as usize);
            ib += coord * (sb[d] as usize);
        }
        (ia, ib)
    };
    let step = 1024;
    if total >= PAR_ELEMS_THRESHOLD {
        out.par_chunks_mut(step * elem_bytes)
            .enumerate()
            .for_each(|(chunk_idx, dst)| {
                let start = chunk_idx * step;
                let count = dst.len() / elem_bytes;
                for j in 0..count {
                    let (ia, ib) = compute_idx(start + j);
                    let v = apply_binary(
                        read_elem_f32(a_bytes, ia, dtype),
                        read_elem_f32(b_bytes, ib, dtype),
                        opcode,
                    );
                    write_elem_f32(dst, j, v, dtype);
                }
            });
    } else {
        for i in 0..total {
            let (ia, ib) = compute_idx(i);
            let v = apply_binary(
                read_elem_f32(a_bytes, ia, dtype),
                read_elem_f32(b_bytes, ib, dtype),
                opcode,
            );
            write_elem_f32(out, i, v, dtype);
        }
    }
}

pub(crate) fn binary_op_cpu(
    a: &Tensor,
    b: &Tensor,
    out_dims: &[usize],
    sa: &[i64],
    sb: &[i64],
    opcode: i32,
) -> Result<Tensor> {
    let dtype = a.dtype();
    if !matches!(dtype, DType::F32 | DType::BF16) {
        return Err(Error::Unsupported(format!(
            "binary op unsupported for dtype {}",
            dtype.name()
        )));
    }
    let a_bytes = a.host_bytes()?;
    let b_bytes = b.host_bytes()?;
    let total: usize = out_dims.iter().product();
    let elem_bytes = match dtype {
        DType::F32 => 4,
        DType::BF16 => 2,
        _ => unreachable!(),
    };
    let mut out = vec![0u8; total * elem_bytes];

    if total > 0 {
        if a.dims() == b.dims() {
            binary_same_shape(a_bytes, b_bytes, &mut out, total, dtype, elem_bytes, opcode);
        } else {
            binary_broadcast(
                a_bytes, b_bytes, &mut out, out_dims, sa, sb, total, dtype, elem_bytes, opcode,
            );
        }
    }
    Ok(tensor_from_cpu_bytes(
        out,
        Shape::from_dims(out_dims),
        dtype,
    ))
}

fn map_elemwise_cpu<F>(x: &Tensor, op_name: &str, f: F) -> Result<Tensor>
where
    F: Fn(f32) -> f32 + Sync + Send,
{
    let dtype = x.dtype();
    if !matches!(dtype, DType::F32 | DType::BF16) {
        return Err(Error::Unsupported(format!(
            "{op_name} unsupported for dtype {}",
            dtype.name()
        )));
    }
    let src = x.host_bytes()?;
    let n = x.elem_count();
    let elem_bytes = match dtype {
        DType::F32 => 4,
        DType::BF16 => 2,
        _ => unreachable!(),
    };
    let mut out = vec![0u8; n * elem_bytes];
    if n >= PAR_ELEMS_THRESHOLD {
        let step = 1024;
        out.par_chunks_mut(step * elem_bytes)
            .enumerate()
            .for_each(|(chunk_idx, dst)| {
                let start = chunk_idx * step;
                let count = dst.len() / elem_bytes;
                for j in 0..count {
                    let v = read_elem_f32(src, start + j, dtype);
                    write_elem_f32(dst, j, f(v), dtype);
                }
            });
    } else {
        for i in 0..n {
            let v = read_elem_f32(src, i, dtype);
            write_elem_f32(&mut out, i, f(v), dtype);
        }
    }
    Ok(tensor_from_cpu_bytes(out, x.shape().clone(), dtype))
}

pub(crate) fn affine_cpu(x: &Tensor, scale: f32, bias: f32) -> Result<Tensor> {
    map_elemwise_cpu(x, "affine", |v| v * scale + bias)
}

pub(crate) fn unary_op_cpu(x: &Tensor, opcode: i32) -> Result<Tensor> {
    map_elemwise_cpu(x, "unary op", |v| apply_unary(v, opcode))
}

pub(crate) fn clamp_cpu(x: &Tensor, min_v: f32, max_v: f32) -> Result<Tensor> {
    map_elemwise_cpu(x, "clamp", |v| v.clamp(min_v, max_v))
}

pub(crate) fn softmax_last_dim_cpu(x: &Tensor, rows: usize, cols: usize) -> Result<Tensor> {
    let dtype = x.dtype();
    if !matches!(dtype, DType::F32 | DType::BF16) {
        return Err(Error::Unsupported(format!(
            "softmax unsupported for dtype {}",
            dtype.name()
        )));
    }
    let src = x.host_bytes()?;
    let elem_bytes = match dtype {
        DType::F32 => 4,
        DType::BF16 => 2,
        _ => unreachable!(),
    };
    let row_bytes = cols * elem_bytes;
    let mut out = vec![0u8; rows * row_bytes];
    if rows == 0 || cols == 0 {
        return Ok(tensor_from_cpu_bytes(out, x.shape().clone(), dtype));
    }

    let process_row = |r: usize, dst: &mut [u8]| {
        let base = r * cols;
        let mut max_v = f32::NEG_INFINITY;
        for c in 0..cols {
            max_v = max_v.max(read_elem_f32(src, base + c, dtype));
        }
        let mut sum = 0.0f32;
        let mut exps = vec![0.0f32; cols];
        for (c, e) in exps.iter_mut().enumerate() {
            let v = (read_elem_f32(src, base + c, dtype) - max_v).exp();
            *e = v;
            sum += v;
        }
        let inv = 1.0 / sum;
        for (c, &e) in exps.iter().enumerate() {
            write_elem_f32(dst, c, e * inv, dtype);
        }
    };

    if rows >= PAR_SOFTMAX_ROWS_THRESHOLD && rows * cols >= PAR_SOFTMAX_ELEMS_THRESHOLD {
        out.par_chunks_exact_mut(row_bytes)
            .enumerate()
            .for_each(|(r, dst)| process_row(r, dst));
    } else {
        for (r, dst) in out.chunks_exact_mut(row_bytes).enumerate() {
            process_row(r, dst);
        }
    }
    Ok(tensor_from_cpu_bytes(out, x.shape().clone(), dtype))
}

pub(crate) fn reduce_last_dim_cpu(
    x: &Tensor,
    out_dims: &[usize],
    rows: usize,
    cols: usize,
    opcode: i32,
) -> Result<Tensor> {
    let dtype = x.dtype();
    if !matches!(dtype, DType::F32 | DType::BF16) {
        return Err(Error::Unsupported(format!(
            "reduce unsupported for dtype {}",
            dtype.name()
        )));
    }
    let src = x.host_bytes()?;
    let elem_bytes = match dtype {
        DType::F32 => 4,
        DType::BF16 => 2,
        _ => unreachable!(),
    };
    let mut out = vec![0u8; rows * elem_bytes];

    let process_row = |r: usize| -> f32 {
        let base = r * cols;
        match opcode {
            0 => (0..cols).map(|c| read_elem_f32(src, base + c, dtype)).sum(),
            1 => {
                if cols == 0 {
                    0.0
                } else {
                    let s: f32 = (0..cols).map(|c| read_elem_f32(src, base + c, dtype)).sum();
                    s / cols as f32
                }
            }
            2 => (0..cols)
                .map(|c| read_elem_f32(src, base + c, dtype))
                .fold(f32::NEG_INFINITY, f32::max),
            3 => (0..cols)
                .map(|c| read_elem_f32(src, base + c, dtype))
                .fold(f32::INFINITY, f32::min),
            _ => 0.0,
        }
    };

    if rows >= PAR_SOFTMAX_ROWS_THRESHOLD && rows * cols >= PAR_SOFTMAX_ELEMS_THRESHOLD {
        out.par_chunks_exact_mut(elem_bytes)
            .enumerate()
            .for_each(|(r, dst)| {
                write_elem_f32(dst, 0, process_row(r), dtype);
            });
    } else {
        for r in 0..rows {
            write_elem_f32(&mut out, r, process_row(r), dtype);
        }
    }
    Ok(tensor_from_cpu_bytes(
        out,
        Shape::from_dims(out_dims),
        dtype,
    ))
}
