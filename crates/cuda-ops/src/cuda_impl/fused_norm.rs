use std::ffi::c_void;

use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{Result, Shape, Storage, Tensor, bail};
use half::bf16;

use super::ffi::*;
use super::{bf16_out_tensor, bf16_ptr};

pub fn fused_rmsnorm_bf16(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    let x = x.contiguous()?;
    let w = weight.contiguous()?;
    let dims = x.dims();
    let d = dims[dims.len() - 1];
    let rows: usize = dims[..dims.len() - 1].iter().product();
    let (sx, lx) = x.storage_and_layout();
    let (sw, lw) = w.storage_and_layout();
    let (Storage::Cuda(s_x), Storage::Cuda(s_w)) = (&*sx, &*sw) else {
        bail!("anima_fused_rmsnorm_bf16 is CUDA-only");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(rows * d) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (wp, _gw) = bf16_ptr(s_w, lw, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_fused_rmsnorm_bf16(
                xp as *const c_void,
                wp as *const c_void,
                op as *mut c_void,
                rows as i32,
                d as i32,
                eps,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_fused_rmsnorm_bf16 failed with error code {rc}");
    }
    Ok(bf16_out_tensor(out_slice, dev, lx.shape().clone()))
}

pub fn fused_adaln_layernorm_bf16(
    x: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let orig_shape = x.shape().clone();
    let (g, d) = scale.dims2()?;
    let total = x.elem_count();
    if g == 0 || d == 0 || !total.is_multiple_of(g * d) {
        bail!(
            "fused_adaln_layernorm_bf16 shape mismatch: x={:?}, scale={:?}",
            x.shape(),
            scale.shape()
        );
    }
    let s = total / (g * d);
    let x = x.contiguous()?;
    let scale = scale.contiguous()?;
    let shift = shift.contiguous()?;
    let (sx, lx) = x.storage_and_layout();
    let (ssc, lsc) = scale.storage_and_layout();
    let (ssh, lsh) = shift.storage_and_layout();
    let (Storage::Cuda(s_x), Storage::Cuda(s_scale), Storage::Cuda(s_shift)) = (&*sx, &*ssc, &*ssh)
    else {
        bail!("anima_fused_adaln_layernorm_bf16 is CUDA-only");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(g * s * d) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (scp, _gsc) = bf16_ptr(s_scale, lsc, &stream)?;
    let (shp, _gsh) = bf16_ptr(s_shift, lsh, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_fused_adaln_layernorm_bf16(
                xp as *const c_void,
                scp as *const c_void,
                shp as *const c_void,
                op as *mut c_void,
                g as i32,
                s as i32,
                d as i32,
                eps,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_fused_adaln_layernorm_bf16 failed with error code {rc}");
    }
    Ok(bf16_out_tensor(out_slice, dev, orig_shape))
}

pub fn fused_adaln_layernorm_packed_bf16(x: &Tensor, mod_sum: &Tensor, eps: f32) -> Result<Tensor> {
    let orig_shape = x.shape().clone();
    let x_dims = x.dims();
    let d = x_dims[x_dims.len() - 1];
    let (g, mod_stride) = mod_sum.dims2()?;
    let total = x.elem_count();
    if g == 0 || d == 0 || mod_stride < 2 * d || !total.is_multiple_of(g * d) {
        bail!(
            "fused_adaln_layernorm_packed_bf16 shape mismatch: x={:?}, mod_sum={:?}",
            x.shape(),
            mod_sum.shape()
        );
    }
    let s = total / (g * d);
    let x = x.contiguous()?;
    let mod_sum = mod_sum.contiguous()?;
    let (sx, lx) = x.storage_and_layout();
    let (sm, lm) = mod_sum.storage_and_layout();
    let (Storage::Cuda(s_x), Storage::Cuda(s_mod)) = (&*sx, &*sm) else {
        bail!("anima_fused_adaln_layernorm_packed_bf16 is CUDA-only");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(g * s * d) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (mp, _gm) = bf16_ptr(s_mod, lm, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_fused_adaln_layernorm_packed_bf16(
                xp as *const c_void,
                mp as *const c_void,
                op as *mut c_void,
                g as i32,
                s as i32,
                d as i32,
                mod_stride as i32,
                eps,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_fused_adaln_layernorm_packed_bf16 failed with error code {rc}");
    }
    Ok(bf16_out_tensor(out_slice, dev, orig_shape))
}

pub fn fused_rope_3d_bshd_bf16(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (b, s, h, d) = x.dims4()?;
    let x = x.contiguous()?;
    let cos = cos.reshape((s, d))?.contiguous()?;
    let sin = sin.reshape((s, d))?.contiguous()?;
    let (sx, lx) = x.storage_and_layout();
    let (sc, lc) = cos.storage_and_layout();
    let (ss, ls) = sin.storage_and_layout();
    let (Storage::Cuda(s_x), Storage::Cuda(s_cos), Storage::Cuda(s_sin)) = (&*sx, &*sc, &*ss)
    else {
        bail!("anima_fused_rope_3d_bshd_bf16 is CUDA-only");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(b * s * h * d) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (cp, _gc) = bf16_ptr(s_cos, lc, &stream)?;
    let (sp, _gs) = bf16_ptr(s_sin, ls, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_fused_rope_3d_bshd_bf16(
                xp as *const c_void,
                cp as *const c_void,
                sp as *const c_void,
                op as *mut c_void,
                b as i32,
                s as i32,
                h as i32,
                d as i32,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_fused_rope_3d_bshd_bf16 failed with error code {rc}");
    }
    Ok(bf16_out_tensor(
        out_slice,
        dev,
        Shape::from_dims(&[b, s, h, d]),
    ))
}

pub fn fused_residual_gate_bf16(x: &Tensor, y: &Tensor, gate: &Tensor) -> Result<Tensor> {
    let (g, d) = gate.dims2()?;
    let total = x.elem_count();
    if g == 0 || d == 0 || !total.is_multiple_of(g * d) || y.shape() != x.shape() {
        bail!(
            "fused_residual_gate_bf16 shape mismatch: x={:?}, y={:?}, gate={:?}",
            x.shape(),
            y.shape(),
            gate.shape()
        );
    }
    let s = total / (g * d);
    let x = x.contiguous()?;
    let y = y.contiguous()?;
    let gate = gate.contiguous()?;
    let (sx, lx) = x.storage_and_layout();
    let (sy, ly) = y.storage_and_layout();
    let (sg, lg) = gate.storage_and_layout();
    let (Storage::Cuda(s_x), Storage::Cuda(s_y), Storage::Cuda(s_g)) = (&*sx, &*sy, &*sg) else {
        bail!("anima_fused_residual_gate_bf16 is CUDA-only");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(g * s * d) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (yp, _gy) = bf16_ptr(s_y, ly, &stream)?;
    let (gp, _gg) = bf16_ptr(s_g, lg, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_fused_residual_gate_bf16(
                xp as *const c_void,
                yp as *const c_void,
                gp as *const c_void,
                op as *mut c_void,
                g as i32,
                s as i32,
                d as i32,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_fused_residual_gate_bf16 failed with error code {rc}");
    }
    Ok(bf16_out_tensor(out_slice, dev, lx.shape().clone()))
}

pub fn fused_residual_gate_packed_bf16(x: &Tensor, y: &Tensor, mod_sum: &Tensor) -> Result<Tensor> {
    let x_dims = x.dims();
    let d = x_dims[x_dims.len() - 1];
    let (g, mod_stride) = mod_sum.dims2()?;
    let total = x.elem_count();
    if g == 0
        || d == 0
        || mod_stride < 3 * d
        || !total.is_multiple_of(g * d)
        || y.shape() != x.shape()
    {
        bail!(
            "fused_residual_gate_packed_bf16 shape mismatch: x={:?}, y={:?}, mod_sum={:?}",
            x.shape(),
            y.shape(),
            mod_sum.shape()
        );
    }
    let s = total / (g * d);
    let x = x.contiguous()?;
    let y = y.contiguous()?;
    let mod_sum = mod_sum.contiguous()?;
    let (sx, lx) = x.storage_and_layout();
    let (sy, ly) = y.storage_and_layout();
    let (sm, lm) = mod_sum.storage_and_layout();
    let (Storage::Cuda(s_x), Storage::Cuda(s_y), Storage::Cuda(s_m)) = (&*sx, &*sy, &*sm) else {
        bail!("anima_fused_residual_gate_packed_bf16 is CUDA-only");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(g * s * d) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (yp, _gy) = bf16_ptr(s_y, ly, &stream)?;
    let (mp, _gm) = bf16_ptr(s_m, lm, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_fused_residual_gate_packed_bf16(
                xp as *const c_void,
                yp as *const c_void,
                mp as *const c_void,
                op as *mut c_void,
                g as i32,
                s as i32,
                d as i32,
                mod_stride as i32,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_fused_residual_gate_packed_bf16 failed with error code {rc}");
    }
    Ok(bf16_out_tensor(out_slice, dev, lx.shape().clone()))
}
