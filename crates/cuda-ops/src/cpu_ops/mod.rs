pub mod attention;
pub mod dit_fused;
pub mod linear;
pub mod norm_gate;
pub mod runtime;
pub mod sampler;
pub mod vae_nhwc;

use std::sync::Arc;

use anima_tensor::{CpuBuffer, DType, Layout, Result, Shape, Storage, Tensor};
use faer::Par;
use half::bf16;

const PAR_GEMM_THRESHOLD: usize = 65_536;
pub(crate) const PAR_ELEMS_THRESHOLD: usize = 16_384;
pub(crate) const PAR_ROWS_THRESHOLD: usize = 16;

#[inline]
pub(crate) fn faer_par_for(work: usize) -> Par {
    if work >= PAR_GEMM_THRESHOLD {
        Par::rayon(0)
    } else {
        Par::Seq
    }
}

#[inline]
pub(crate) fn read_bf16_as_f32(t: &Tensor) -> Result<Vec<f32>> {
    let bytes = t.host_bytes()?;
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| bf16::from_ne_bytes(*c).to_f32())
        .collect())
}

#[inline]
pub(crate) fn read_f32(t: &Tensor) -> Result<Vec<f32>> {
    let bytes = t.host_bytes()?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_ne_bytes(*c))
        .collect())
}

#[inline]
pub(crate) fn bf16_bytes_from_f32(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_ne_bytes());
    }
    out
}

#[inline]
pub(crate) fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(std::mem::size_of_val(vals));
    for &v in vals {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

#[inline]
pub(crate) fn tensor_from_cpu_bytes<S: Into<Shape>>(
    bytes: Vec<u8>,
    shape: S,
    dtype: DType,
) -> Tensor {
    Tensor::from_parts(
        Storage::Cpu(Arc::new(CpuBuffer::from_vec(bytes))),
        Layout::contiguous(shape.into()),
        dtype,
    )
}

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn moss_eval_situ(h: f32, g: f32) -> f32 {
    let g_sig = 1.0 / (1.0 + (-g).exp());
    let g_cap = 4.0 * (g * 0.25).tanh() * g_sig;
    let h_cap = 25.0 * (h * 0.04).tanh();
    g_cap * h_cap
}
