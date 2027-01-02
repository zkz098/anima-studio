use std::ffi::c_void;

use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{CudaStorage, DType, Result, Shape, Storage, Tensor, bail};
use half::bf16;

use super::ffi::{
    anima_fused_rmsnorm_rope_interleaved_bshd_bf16, anima_fused_rmsnorm_tanh_gate_res_bf16,
    anima_fused_swiglu_bf16, anima_fused_swiglu_split_bf16, anima_swiglu_nvfp4_linear_bf16,
    anima_swiglu_split_nvfp4_linear_bf16,
};
use super::{bf16_ptr, f32_ptr, u8_ptr};

fn bf16_out_tensor(
    out_slice: candle_core::cuda_backend::cudarc::driver::CudaSlice<bf16>,
    device: candle_core::cuda_backend::CudaDevice,
    shape: Shape,
) -> Tensor {
    Tensor::from_storage(
        Storage::Cuda(CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device,
        }),
        shape,
        candle_core::op::BackpropOp::none(),
        false,
    )
}

/// Fused RMSNorm + interleaved 2×2 RoPE on BF16 `[B, S, x_row_stride]` with F32 `cos`/`sin` `[S, D/2]`.
#[allow(clippy::too_many_arguments)]
pub fn fused_rmsnorm_rope_interleaved_bshd_bf16(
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
    if x.dtype() != DType::BF16 {
        bail!("fused_rmsnorm_rope_interleaved_bshd_bf16 expects BF16 x");
    }
    let x_c = x.contiguous()?;
    let w_c = weight.reshape((d,))?.contiguous()?;
    let cos_c = cos.reshape((s, d / 2))?.contiguous()?;
    let sin_c = sin.reshape((s, d / 2))?.contiguous()?;

    let (sx, lx) = x_c.storage_and_layout();
    let (sw, lw) = w_c.storage_and_layout();
    let (sc, lc) = cos_c.storage_and_layout();
    let (ss, ls) = sin_c.storage_and_layout();
    let (Storage::Cuda(s_x), Storage::Cuda(s_w), Storage::Cuda(s_cos), Storage::Cuda(s_sin)) =
        (&*sx, &*sw, &*sc, &*ss)
    else {
        bail!("anima_fused_rmsnorm_rope_interleaved_bshd_bf16 is CUDA-only");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is completely written by the CUDA kernel immediately below.
    let out_slice = unsafe { dev.alloc::<bf16>(b * s * h * d) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (wp, _gw) = bf16_ptr(s_w, lw, &stream)?;
    let (cp, _gc) = f32_ptr(s_cos, lc, &stream)?;
    let (sp, _gs) = f32_ptr(s_sin, ls, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: Device pointers originate from live validated CUDA allocations on the active stream.
        unsafe {
            anima_fused_rmsnorm_rope_interleaved_bshd_bf16(
                xp as *const c_void,
                wp as *const c_void,
                cp as *const c_void,
                sp as *const c_void,
                op as *mut c_void,
                b as i32,
                s as i32,
                h as i32,
                d as i32,
                x_row_stride as i32,
                x_col_offset as i32,
                eps,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_fused_rmsnorm_rope_interleaved_bshd_bf16 failed with code {rc}");
    }
    Ok(bf16_out_tensor(
        out_slice,
        dev,
        Shape::from_dims(&[b, s, h, d]),
    ))
}

/// Fused `out = x + tanh(gate) * rms_norm(y, norm_w, eps)` on BF16 CUDA tensors.
pub fn fused_rmsnorm_tanh_gate_res_bf16(
    x: &Tensor,
    y: &Tensor,
    norm_w: &Tensor,
    gate: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let (b, s, d) = x.dims3()?;
    let x_c = x.contiguous()?;
    let y_c = y.contiguous()?;
    let w_c = norm_w.reshape((d,))?.contiguous()?;
    let g_c = gate.reshape((b, d))?.contiguous()?;

    let (sx, lx) = x_c.storage_and_layout();
    let (sy, ly) = y_c.storage_and_layout();
    let (sw, lw) = w_c.storage_and_layout();
    let (sg, lg) = g_c.storage_and_layout();
    let (Storage::Cuda(s_x), Storage::Cuda(s_y), Storage::Cuda(s_w), Storage::Cuda(s_g)) =
        (&*sx, &*sy, &*sw, &*sg)
    else {
        bail!("anima_fused_rmsnorm_tanh_gate_res_bf16 is CUDA-only");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is completely written by the CUDA kernel immediately below.
    let out_slice = unsafe { dev.alloc::<bf16>(b * s * d) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (yp, _gy) = bf16_ptr(s_y, ly, &stream)?;
    let (wp, _gw) = bf16_ptr(s_w, lw, &stream)?;
    let (gp, _gg) = bf16_ptr(s_g, lg, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All pointers come from live validated CUDA allocations on the active stream.
        unsafe {
            anima_fused_rmsnorm_tanh_gate_res_bf16(
                xp as *const c_void,
                yp as *const c_void,
                wp as *const c_void,
                gp as *const c_void,
                op as *mut c_void,
                b as i32,
                s as i32,
                d as i32,
                eps,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_fused_rmsnorm_tanh_gate_res_bf16 failed with code {rc}");
    }
    Ok(bf16_out_tensor(out_slice, dev, lx.shape().clone()))
}

pub fn fused_swiglu_bf16(up_gate: &Tensor) -> Result<Tensor> {
    let dims = up_gate.dims();
    let k = dims[dims.len() - 1] / 2;
    let m: usize = dims[..dims.len() - 1].iter().product();
    let mut out_dims = dims.to_vec();
    let last = out_dims.len() - 1;
    out_dims[last] = k;

    let x_c = up_gate.contiguous()?;
    let (sx, lx) = x_c.storage_and_layout();
    let Storage::Cuda(s_in) = &*sx else {
        bail!("anima_fused_swiglu_bf16 is CUDA-only");
    };
    let dev = s_in.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is completely written by the CUDA kernel immediately below.
    let out_slice = unsafe { dev.alloc::<bf16>(m * k) }?;
    let (ip, _gi) = bf16_ptr(s_in, lx, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: Pointers come from live validated CUDA allocations on the active stream.
        unsafe {
            anima_fused_swiglu_bf16(
                ip as *const c_void,
                op as *mut c_void,
                m as i32,
                k as i32,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_fused_swiglu_bf16 failed with code {rc}");
    }
    Ok(bf16_out_tensor(out_slice, dev, Shape::from_dims(&out_dims)))
}

pub fn fused_swiglu_split_bf16(x1: &Tensor, x3: &Tensor) -> Result<Tensor> {
    let x1_c = x1.contiguous()?;
    let x3_c = x3.contiguous()?;
    let n_elems = x1_c.elem_count();

    let (s1, l1) = x1_c.storage_and_layout();
    let (s2, l2) = x3_c.storage_and_layout();
    let (Storage::Cuda(cs1), Storage::Cuda(cs2)) = (&*s1, &*s2) else {
        bail!("anima_fused_swiglu_split_bf16 is CUDA-only");
    };
    let dev = cs1.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is completely written by the CUDA kernel immediately below.
    let out_slice = unsafe { dev.alloc::<bf16>(n_elems) }?;
    let (p1, _g1) = bf16_ptr(cs1, l1, &stream)?;
    let (p2, _g2) = bf16_ptr(cs2, l2, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: Pointers come from live validated CUDA allocations on the active stream.
        unsafe {
            anima_fused_swiglu_split_bf16(
                p1 as *const c_void,
                p2 as *const c_void,
                op as *mut c_void,
                n_elems,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_fused_swiglu_split_bf16 failed with code {rc}");
    }
    Ok(bf16_out_tensor(out_slice, dev, l1.shape().clone()))
}

pub fn swiglu_nvfp4_linear(
    up_gate: &Tensor,
    w_fp4: &Tensor,
    w_scale: &Tensor,
    scale_2: f32,
) -> Result<Tensor> {
    let dims = up_gate.dims();
    let k = dims[dims.len() - 1] / 2;
    let m: usize = dims[..dims.len() - 1].iter().product();
    let n = w_fp4.dims()[0];
    let x_c = up_gate.contiguous()?;

    let (sx, lx) = x_c.storage_and_layout();
    let (sw, lw) = w_fp4.storage_and_layout();
    let (sws, lws) = w_scale.storage_and_layout();
    let (Storage::Cuda(s_x), Storage::Cuda(s_w), Storage::Cuda(s_ws)) = (&*sx, &*sw, &*sws) else {
        bail!("anima_swiglu_nvfp4_linear_bf16 is CUDA-only");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is completely written by cuBLASLt GEMM immediately below.
    let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (wp, _gw) = u8_ptr(s_w, lw, &stream)?;
    let (wsp, _gws) = u8_ptr(s_ws, lws, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: Pointers come from live validated CUDA allocations on the active stream.
        unsafe {
            anima_swiglu_nvfp4_linear_bf16(
                xp as *const c_void,
                wp as *const c_void,
                wsp as *const c_void,
                scale_2,
                op as *mut c_void,
                m as i32,
                n as i32,
                k as i32,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_swiglu_nvfp4_linear_bf16 failed with code {rc}");
    }
    let mut out_dims = dims[..dims.len() - 1].to_vec();
    out_dims.push(n);
    Ok(bf16_out_tensor(out_slice, dev, Shape::from_dims(&out_dims)))
}

pub fn swiglu_split_nvfp4_linear(
    x1: &Tensor,
    x3: &Tensor,
    w_fp4: &Tensor,
    w_scale: &Tensor,
    scale_2: f32,
) -> Result<Tensor> {
    let dims = x1.dims();
    let k = dims[dims.len() - 1];
    let m: usize = dims[..dims.len() - 1].iter().product();
    let n = w_fp4.dims()[0];
    let x1_c = x1.contiguous()?;
    let x3_c = x3.contiguous()?;

    let (sx1, lx1) = x1_c.storage_and_layout();
    let (sx3, lx3) = x3_c.storage_and_layout();
    let (sw, lw) = w_fp4.storage_and_layout();
    let (sws, lws) = w_scale.storage_and_layout();
    let (Storage::Cuda(s_x1), Storage::Cuda(s_x3), Storage::Cuda(s_w), Storage::Cuda(s_ws)) =
        (&*sx1, &*sx3, &*sw, &*sws)
    else {
        bail!("anima_swiglu_split_nvfp4_linear_bf16 is CUDA-only");
    };
    let dev = s_x1.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is completely written by cuBLASLt GEMM immediately below.
    let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;
    let (x1p, _gx1) = bf16_ptr(s_x1, lx1, &stream)?;
    let (x3p, _gx3) = bf16_ptr(s_x3, lx3, &stream)?;
    let (wp, _gw) = u8_ptr(s_w, lw, &stream)?;
    let (wsp, _gws) = u8_ptr(s_ws, lws, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: Pointers come from live validated CUDA allocations on the active stream.
        unsafe {
            anima_swiglu_split_nvfp4_linear_bf16(
                x1p as *const c_void,
                x3p as *const c_void,
                wp as *const c_void,
                wsp as *const c_void,
                scale_2,
                op as *mut c_void,
                m as i32,
                n as i32,
                k as i32,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_swiglu_split_nvfp4_linear_bf16 failed with code {rc}");
    }
    let mut out_dims = dims[..dims.len() - 1].to_vec();
    out_dims.push(n);
    Ok(bf16_out_tensor(out_slice, dev, Shape::from_dims(&out_dims)))
}
