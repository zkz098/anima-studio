use std::ffi::c_void;

use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{Result, Shape, Storage, Tensor, bail};
use half::bf16;

use super::ffi::*;
use super::{bf16_out_tensor, bf16_ptr, u8_ptr};

pub fn gelu_mxfp8_linear(x: &Tensor, w_fp8: &Tensor, w_scale_blocked: &Tensor) -> Result<Tensor> {
    let orig_dims = x.dims();
    let k = orig_dims[orig_dims.len() - 1];
    let m: usize = orig_dims[..orig_dims.len() - 1].iter().product();
    let (n, kw) = w_fp8.dims2()?;
    if k != kw {
        bail!("gelu_mxfp8_linear shape mismatch: x has K={k}, w has K={kw}");
    }
    let x2 = x.reshape((m, k))?.contiguous()?;
    let (sx, lx) = x2.storage_and_layout();
    let (sw, lw) = w_fp8.storage_and_layout();
    let (ss, ls) = w_scale_blocked.storage_and_layout();
    let (Storage::Cuda(s_x), Storage::Cuda(s_w), Storage::Cuda(s_s)) = (&*sx, &*sw, &*ss) else {
        bail!("anima_gelu_mxfp8_linear_bf16 is CUDA-only");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (wp, _gw) = u8_ptr(s_w, lw, &stream)?;
    let (sp, _gs) = u8_ptr(s_s, ls, &stream)?;
    let rc = {
        let (yp, _gy) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_gelu_mxfp8_linear_bf16(
                xp as *const c_void,
                wp as *const c_void,
                sp as *const c_void,
                yp as *mut c_void,
                m as i32,
                n as i32,
                k as i32,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_gelu_mxfp8_linear_bf16 failed with error code {rc}");
    }
    let mut out_dims = orig_dims[..orig_dims.len() - 1].to_vec();
    out_dims.push(n);
    Ok(bf16_out_tensor(out_slice, dev, Shape::from_dims(&out_dims)))
}

pub fn adaln_mxfp8_linear_packed(
    x: &Tensor,
    mod_sum: &Tensor,
    w_fp8: &Tensor,
    w_scale_blocked: &Tensor,
    eps: f32,
    leading_dims: &[usize],
) -> Result<Tensor> {
    let x_dims = x.dims();
    let k = x_dims[x_dims.len() - 1];
    let (g, mod_stride) = mod_sum.dims2()?;
    let total = x.elem_count();
    if g == 0 || k == 0 || mod_stride < 2 * k || !total.is_multiple_of(g * k) {
        bail!(
            "adaln_mxfp8_linear_packed shape mismatch: x={:?}, mod_sum={:?}",
            x.shape(),
            mod_sum.shape()
        );
    }
    let s = total / (g * k);
    let m = g * s;
    let x = x.contiguous()?;
    let mod_sum = mod_sum.contiguous()?;
    let (sx, lx) = x.storage_and_layout();
    let (sm, lm) = mod_sum.storage_and_layout();
    let (sw, lw) = w_fp8.storage_and_layout();
    let (ss, ls) = w_scale_blocked.storage_and_layout();
    let (Storage::Cuda(s_x), Storage::Cuda(s_m), Storage::Cuda(wc), Storage::Cuda(wsc)) =
        (&*sx, &*sm, &*sw, &*ss)
    else {
        bail!("adaln_mxfp8_linear_packed requires CUDA tensors");
    };
    let n = lw.dims()[0];
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (mp, _gm) = bf16_ptr(s_m, lm, &stream)?;
    let (wp, _gw) = u8_ptr(wc, lw, &stream)?;
    let (wsp, _gws) = u8_ptr(wsc, ls, &stream)?;
    let rc = {
        let (yp, _gy) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_adaln_mxfp8_linear_packed_bf16(
                xp as *const c_void,
                mp as *const c_void,
                wp as *const c_void,
                wsp as *const c_void,
                yp as *mut c_void,
                g as i32,
                s as i32,
                n as i32,
                k as i32,
                mod_stride as i32,
                eps,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_adaln_mxfp8_linear_packed_bf16 failed with error code {rc}");
    }
    let mut out_dims = leading_dims.to_vec();
    out_dims.push(n);
    Ok(bf16_out_tensor(out_slice, dev, Shape::from_dims(&out_dims)))
}

#[allow(clippy::too_many_arguments)]
pub fn residual_gate_adaln_mxfp8_linear_packed(
    x: &Tensor,
    y: &Tensor,
    mod_prev: &Tensor,
    mod_next: &Tensor,
    w_fp8: &Tensor,
    w_scale_blocked: &Tensor,
    eps: f32,
    leading_dims: &[usize],
) -> Result<(Tensor, Tensor)> {
    let orig_shape = x.shape().clone();
    let x_dims = x.dims();
    let k = x_dims[x_dims.len() - 1];
    let (g, mod_prev_stride) = mod_prev.dims2()?;
    let (g2, mod_next_stride) = mod_next.dims2()?;
    let total = x.elem_count();
    if g == 0
        || g != g2
        || k == 0
        || mod_prev_stride < 3 * k
        || mod_next_stride < 2 * k
        || !total.is_multiple_of(g * k)
        || y.shape() != x.shape()
    {
        bail!(
            "residual_gate_adaln_mxfp8_linear_packed shape mismatch: x={:?}, y={:?}, mp={:?}, mn={:?}",
            x.shape(),
            y.shape(),
            mod_prev.shape(),
            mod_next.shape()
        );
    }
    let s = total / (g * k);
    let m = g * s;
    let n = w_fp8.dims()[0];
    let x = x.contiguous()?;
    let y = y.contiguous()?;
    let mod_prev = mod_prev.contiguous()?;
    let mod_next = mod_next.contiguous()?;

    let (sx, lx) = x.storage_and_layout();
    let (sy, ly) = y.storage_and_layout();
    let (smp, lmp) = mod_prev.storage_and_layout();
    let (smn, lmn) = mod_next.storage_and_layout();
    let (sw, lw) = w_fp8.storage_and_layout();
    let (ss, ls) = w_scale_blocked.storage_and_layout();
    let (
        Storage::Cuda(s_x),
        Storage::Cuda(s_y),
        Storage::Cuda(s_mp),
        Storage::Cuda(mnc),
        Storage::Cuda(wc),
        Storage::Cuda(wsc),
    ) = (&*sx, &*sy, &*smp, &*smn, &*sw, &*ss)
    else {
        bail!("residual_gate_adaln_mxfp8_linear_packed requires CUDA tensors");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(m * (k + n)) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (yp, _gy) = bf16_ptr(s_y, ly, &stream)?;
    let (mpp, _gmp) = bf16_ptr(s_mp, lmp, &stream)?;
    let (mnp, _gmn) = bf16_ptr(mnc, lmn, &stream)?;
    let (wp, _gw) = u8_ptr(wc, lw, &stream)?;
    let (wsp, _gws) = u8_ptr(wsc, ls, &stream)?;
    let rc = {
        let (op_base, _go) = out_slice.device_ptr(&stream);
        let x_bytes = (m * k * 2) as u64;
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_residual_gate_adaln_mxfp8_linear_packed_bf16(
                xp as *const c_void,
                yp as *const c_void,
                mpp as *const c_void,
                mnp as *const c_void,
                wp as *const c_void,
                wsp as *const c_void,
                op_base as *mut c_void,
                (op_base + x_bytes) as *mut c_void,
                g as i32,
                s as i32,
                n as i32,
                k as i32,
                mod_prev_stride as i32,
                mod_next_stride as i32,
                eps,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_residual_gate_adaln_mxfp8_linear_packed_bf16 failed with error code {rc}");
    }
    let packed = bf16_out_tensor(out_slice, dev, Shape::from_dims(&[m * (k + n)]));
    let out_x = packed.narrow(0, 0, m * k)?.reshape(orig_shape)?;
    let mut out_dims = leading_dims.to_vec();
    out_dims.push(n);
    let out_lin = packed.narrow(0, m * k, m * n)?.reshape(out_dims)?;
    Ok((out_x, out_lin))
}
