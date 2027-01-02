use anima_tensor::{DType, Result, Shape, Tensor};
use half::bf16;
use rayon::prelude::*;

use super::{PAR_ELEMS_THRESHOLD, f32_bytes, read_bf16_as_f32, tensor_from_cpu_bytes};

#[inline]
fn mul_hi_u32(a: u32, b: u32) -> u32 {
    (((a as u64) * (b as u64)) >> 32) as u32
}

/// Exact match of `bw_runtime.cu::philox4x32_10`.
#[inline]
fn philox4x32_10(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    const M0: u32 = 0xD251_1F53;
    const M1: u32 = 0xCD9E_8D57;
    const W0: u32 = 0x9E37_79B9;
    const W1: u32 = 0xBB67_AE85;
    for _ in 0..10 {
        let hi0 = mul_hi_u32(M0, ctr[0]);
        let lo0 = M0.wrapping_mul(ctr[0]);
        let hi1 = mul_hi_u32(M1, ctr[2]);
        let lo1 = M1.wrapping_mul(ctr[2]);
        ctr = [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0];
        key[0] = key[0].wrapping_add(W0);
        key[1] = key[1].wrapping_add(W1);
    }
    ctr
}

/// Exact match of `bw_runtime.cu::philox_normal4`.
#[inline]
fn philox_normal4(seed: u64, offset: u64, idx4: u32) -> [f32; 4] {
    const INV_2_32: f32 = 2.328_306_4e-10;
    const TWO_PI: f32 = std::f32::consts::TAU;
    let ctr = [idx4, 0u32, offset as u32, (offset >> 32) as u32];
    let key = [seed as u32, (seed >> 32) as u32];
    let u = philox4x32_10(ctr, key);
    let u0 = (u[0] as f32 + 0.5) * INV_2_32;
    let u1 = (u[1] as f32 + 0.5) * INV_2_32;
    let u2 = (u[2] as f32 + 0.5) * INV_2_32;
    let u3 = (u[3] as f32 + 0.5) * INV_2_32;
    let r0 = (-2.0 * u0.max(1e-37).ln()).sqrt();
    let r1 = (-2.0 * u2.max(1e-37).ln()).sqrt();
    let (s0, c0) = (TWO_PI * u1).sin_cos();
    let (s1, c1) = (TWO_PI * u3).sin_cos();
    [r0 * c0, r0 * s0, r1 * c1, r1 * s1]
}

pub(crate) fn philox_randn_f32(shape: &[usize], seed: u64, offset: u64) -> Result<Tensor> {
    let sh = Shape::from_dims(shape);
    let n_elems = sh.elem_count();
    let mut out = vec![0.0f32; n_elems];
    let n4 = n_elems.div_ceil(4);
    if n_elems >= PAR_ELEMS_THRESHOLD {
        out.par_chunks_mut(4).enumerate().for_each(|(tid, dst)| {
            let z = philox_normal4(seed, offset, tid as u32);
            for (d, &zv) in dst.iter_mut().zip(z.iter()) {
                *d = zv;
            }
        });
    } else {
        for tid in 0..n4 {
            let z = philox_normal4(seed, offset, tid as u32);
            let base = tid * 4;
            for (k, &zv) in z.iter().enumerate() {
                if base + k < n_elems {
                    out[base + k] = zv;
                }
            }
        }
    }
    Ok(tensor_from_cpu_bytes(f32_bytes(&out), sh, DType::F32))
}

pub(crate) fn euler_step_f32_v(x_f32_inout: &Tensor, v_f32: &Tensor, dt: f32) -> Result<()> {
    let v_bytes = v_f32.host_bytes()?;
    // SAFETY: Caller of `euler_step_f32_v` owns exclusive logical access to `x_f32_inout`
    // and does not alias `v_f32`.
    let x_bytes = unsafe { x_f32_inout.host_bytes_mut()? };
    for (xc, vc) in x_bytes
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(v_bytes.as_chunks::<4>().0.iter())
    {
        let x = f32::from_ne_bytes(*xc);
        let v = f32::from_ne_bytes(*vc);
        *xc = (x + v * dt).to_ne_bytes();
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dpmpp2m_step_f32_v(
    x_f32_inout: &Tensor,
    v_f32: &Tensor,
    prev_x0_f32_inout: &Tensor,
    has_prev: bool,
    sigma: f32,
    ratio: f32,
    corr_coeff: f32,
) -> Result<()> {
    let v_bytes = v_f32.host_bytes()?;
    // SAFETY: Caller of `dpmpp2m_step_f32_v` provides distinct non-aliasing in/out buffers.
    let x_bytes = unsafe { x_f32_inout.host_bytes_mut()? };
    // SAFETY: `prev_x0_f32_inout` is a distinct buffer from `x_f32_inout` and `v_f32`.
    let p_bytes = unsafe { prev_x0_f32_inout.host_bytes_mut()? };

    for ((xc, vc), pc) in x_bytes
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(v_bytes.as_chunks::<4>().0.iter())
        .zip(p_bytes.as_chunks_mut::<4>().0.iter_mut())
    {
        let x = f32::from_ne_bytes(*xc);
        let v = f32::from_ne_bytes(*vc);
        let x0 = x - sigma * v;
        let d_eff = if has_prev {
            let last_x0 = f32::from_ne_bytes(*pc);
            x0 + (x0 - last_x0) * corr_coeff
        } else {
            x0
        };
        *pc = x0.to_ne_bytes();
        *xc = (x * ratio + d_eff * (1.0 - ratio)).to_ne_bytes();
    }
    Ok(())
}

pub(crate) fn cfg_euler_step_f32(
    x_f32_inout: &Tensor,
    v_b_bf16: &Tensor,
    batch: usize,
    cfg: f32,
    dt: f32,
) -> Result<()> {
    let v_vals = read_bf16_as_f32(v_b_bf16)?;
    let n_elems = x_f32_inout.elem_count();
    // SAFETY: Caller provides exclusive access to `x_f32_inout`, distinct from `v_b_bf16`.
    let x_bytes = unsafe { x_f32_inout.host_bytes_mut()? };
    for (i, xc) in x_bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let mut v = v_vals[i];
        if batch == 2 {
            let vu = v_vals[i + n_elems];
            v = vu + (v - vu) * cfg;
        }
        let x = f32::from_ne_bytes(*xc);
        *xc = (x + v * dt).to_ne_bytes();
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cfg_dpmpp2m_step_f32(
    x_f32_inout: &Tensor,
    v_b_bf16: &Tensor,
    prev_x0_f32_inout: &Tensor,
    has_prev: bool,
    batch: usize,
    cfg: f32,
    sigma: f32,
    ratio: f32,
    corr_coeff: f32,
) -> Result<()> {
    let v_bytes = v_b_bf16.host_bytes()?;
    let n_elems = x_f32_inout.elem_count();
    let v_chunks = v_bytes.as_chunks::<2>().0;
    // SAFETY: Caller provides distinct non-aliasing buffers for `x_f32_inout` and `prev_x0_f32_inout`.
    let x_bytes = unsafe { x_f32_inout.host_bytes_mut()? };
    // SAFETY: `prev_x0_f32_inout` is distinct from `x_f32_inout` and `v_b_bf16`.
    let p_bytes = unsafe { prev_x0_f32_inout.host_bytes_mut()? };

    for (i, (xc, pc)) in x_bytes
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(p_bytes.as_chunks_mut::<4>().0.iter_mut())
        .enumerate()
    {
        let mut v = bf16::from_ne_bytes(v_chunks[i]).to_f32();
        if batch == 2 {
            let vu = bf16::from_ne_bytes(v_chunks[i + n_elems]).to_f32();
            v = vu + (v - vu) * cfg;
        }
        let x = f32::from_ne_bytes(*xc);
        let x0 = x - sigma * v;
        let d_eff = if has_prev {
            let last_x0 = f32::from_ne_bytes(*pc);
            x0 + (x0 - last_x0) * corr_coeff
        } else {
            x0
        };
        *pc = x0.to_ne_bytes();
        *xc = (x * ratio + d_eff * (1.0 - ratio)).to_ne_bytes();
    }
    Ok(())
}
