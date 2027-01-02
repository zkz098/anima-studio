use std::ffi::c_void;

use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{DType, Result, Shape, Storage, Tensor, bail};
use half::bf16;

use super::ffi::*;
use super::{bf16_out_tensor, bf16_ptr, f32_ptr, u8_ptr};

pub fn adaln_quantize_nvfp4_bf16(
    x: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    eps: f32,
) -> Result<crate::Nvfp4Quantized> {
    let (g, d) = scale.dims2()?;
    let total = x.elem_count();
    if g == 0 || d == 0 || (d % 16) != 0 || !total.is_multiple_of(g * d) {
        bail!(
            "adaln_quantize_nvfp4_bf16 shape mismatch: x={:?}, scale={:?}",
            x.shape(),
            scale.shape()
        );
    }
    let s = total / (g * d);
    let m = g * s;
    let m_pad = m.div_ceil(128) * 128;
    let scale_cols = d / 16;
    let n_cb = scale_cols.div_ceil(4);
    let scale_cols_pad = n_cb * 4;
    let packed_cols = d / 2;

    let x = x.contiguous()?;
    let scale = scale.contiguous()?;
    let shift = shift.contiguous()?;
    let dev = x.device();

    let q = Tensor::zeros((m_pad, packed_cols), DType::U8, dev)?;
    let q_scale = Tensor::zeros((m_pad, scale_cols_pad), DType::U8, dev)?;
    let amax = Tensor::zeros((1,), DType::F32, dev)?;

    {
        let (xs, xl) = x.storage_and_layout();
        let (scs, scl) = scale.storage_and_layout();
        let (shs, shl) = shift.storage_and_layout();
        let (qs, ql) = q.storage_and_layout();
        let (qss, qsl) = q_scale.storage_and_layout();
        let (ams, aml) = amax.storage_and_layout();
        let (
            Storage::Cuda(xc),
            Storage::Cuda(scc),
            Storage::Cuda(shc),
            Storage::Cuda(qc),
            Storage::Cuda(qsc),
            Storage::Cuda(amc),
        ) = (&*xs, &*scs, &*shs, &*qs, &*qss, &*ams)
        else {
            bail!("adaln_quantize_nvfp4_bf16 requires CUDA tensors");
        };
        let stream = xc.device.cuda_stream();
        let (xp, _gx) = bf16_ptr(xc, xl, &stream)?;
        let (scp, _gsc) = bf16_ptr(scc, scl, &stream)?;
        let (shp, _gsh) = bf16_ptr(shc, shl, &stream)?;
        let (qp, _gq) = u8_ptr(qc, ql, &stream)?;
        let (qsp, _gqs) = u8_ptr(qsc, qsl, &stream)?;
        let (amp, _gam) = f32_ptr(amc, aml, &stream)?;
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        let rc = unsafe {
            anima_adaln_quantize_nvfp4_bf16(
                xp as *const c_void,
                scp as *const c_void,
                shp as *const c_void,
                qp as *mut c_void,
                qsp as *mut c_void,
                amp as *mut c_void,
                g as i32,
                s as i32,
                d as i32,
                eps,
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_adaln_quantize_nvfp4_bf16 failed with error code {rc}");
        }
    }

    Ok(crate::Nvfp4Quantized {
        q,
        scale: q_scale,
        amax,
        m,
        k: d,
    })
}

pub fn nvfp4_linear_prequant(
    xq: &crate::Nvfp4Quantized,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
    leading_dims: &[usize],
) -> Result<Tensor> {
    let (n, _packed_k) = w_fp4.dims2()?;
    let (sxq, lxq) = xq.q.storage_and_layout();
    let (xss, xsl) = xq.scale.storage_and_layout();
    let (ams, aml) = xq.amax.storage_and_layout();
    let (sw, lw) = w_fp4.storage_and_layout();
    let (sws, lws) = w_scale_blocked.storage_and_layout();
    let (
        Storage::Cuda(s_xq),
        Storage::Cuda(xsc),
        Storage::Cuda(amc),
        Storage::Cuda(s_w),
        Storage::Cuda(s_ws),
    ) = (&*sxq, &*xss, &*ams, &*sw, &*sws)
    else {
        bail!("nvfp4_linear_prequant requires CUDA tensors");
    };
    let dev = s_xq.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(xq.m * n) }?;
    let (xqp, _gxq) = u8_ptr(s_xq, lxq, &stream)?;
    let (xsp, _gxs) = u8_ptr(xsc, xsl, &stream)?;
    let (amp, _gam) = f32_ptr(amc, aml, &stream)?;
    let (wp, _gw) = u8_ptr(s_w, lw, &stream)?;
    let (wsp, _gws) = u8_ptr(s_ws, lws, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_nvfp4_linear_prequant_bf16(
                xqp as *const c_void,
                xsp as *const c_void,
                amp as *const c_void,
                wp as *const c_void,
                wsp as *const c_void,
                w_scale_2,
                op as *mut c_void,
                xq.m as i32,
                n as i32,
                xq.k as i32,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_nvfp4_linear_prequant_bf16 failed with error code {rc}");
    }
    let mut out_dims = leading_dims.to_vec();
    out_dims.push(n);
    Ok(bf16_out_tensor(out_slice, dev, Shape::from_dims(&out_dims)))
}

pub fn gelu_nvfp4_linear(
    x: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
) -> Result<Tensor> {
    let dims = x.dims();
    let k = dims[dims.len() - 1];
    let m: usize = dims[..dims.len() - 1].iter().product();
    let (n, _packed_k) = w_fp4.dims2()?;
    let x2 = x.to_dtype(DType::BF16)?.contiguous()?.reshape((m, k))?;
    let (sx, lx) = x2.storage_and_layout();
    let (sw, lw) = w_fp4.storage_and_layout();
    let (sws, lws) = w_scale_blocked.storage_and_layout();
    let (Storage::Cuda(s_x), Storage::Cuda(s_w), Storage::Cuda(s_ws)) = (&*sx, &*sw, &*sws) else {
        bail!("anima_gelu_nvfp4_linear_bf16 is CUDA-only");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (wp, _gw) = u8_ptr(s_w, lw, &stream)?;
    let (wsp, _gws) = u8_ptr(s_ws, lws, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_gelu_nvfp4_linear_bf16(
                xp as *const c_void,
                wp as *const c_void,
                wsp as *const c_void,
                w_scale_2,
                op as *mut c_void,
                m as i32,
                n as i32,
                k as i32,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_gelu_nvfp4_linear_bf16 failed with error code {rc}");
    }
    let mut out_dims = dims[..dims.len() - 1].to_vec();
    out_dims.push(n);
    let out = bf16_out_tensor(out_slice, dev, Shape::from_dims(&out_dims));
    if out.dtype() != x.dtype() {
        out.to_dtype(x.dtype())
    } else {
        Ok(out)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn adaln_nvfp4_linear(
    x: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
    eps: f32,
    leading_dims: &[usize],
) -> Result<Tensor> {
    let (g, k) = scale.dims2()?;
    let s = x.elem_count() / (g * k);
    let m = g * s;
    let x = x.contiguous()?;
    let scale = scale.contiguous()?;
    let shift = shift.contiguous()?;

    let (sx, lx) = x.storage_and_layout();
    let (ssc, lsc) = scale.storage_and_layout();
    let (ssh, lsh) = shift.storage_and_layout();
    let (ws_s, ws_l) = w_fp4.storage_and_layout();
    let (wss_s, wss_l) = w_scale_blocked.storage_and_layout();
    let (
        Storage::Cuda(s_x),
        Storage::Cuda(s_sc),
        Storage::Cuda(s_sh),
        Storage::Cuda(wc),
        Storage::Cuda(wsc),
    ) = (&*sx, &*ssc, &*ssh, &*ws_s, &*wss_s)
    else {
        bail!("adaln_nvfp4_linear requires CUDA tensors");
    };
    let n = ws_l.dims()[0];
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (scp, _gsc) = bf16_ptr(s_sc, lsc, &stream)?;
    let (shp, _gsh) = bf16_ptr(s_sh, lsh, &stream)?;
    let (wp, _gw) = u8_ptr(wc, ws_l, &stream)?;
    let (wsp, _gws) = u8_ptr(wsc, wss_l, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_adaln_nvfp4_linear_bf16(
                xp as *const c_void,
                scp as *const c_void,
                shp as *const c_void,
                wp as *const c_void,
                wsp as *const c_void,
                w_scale_2,
                op as *mut c_void,
                g as i32,
                s as i32,
                n as i32,
                k as i32,
                eps,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_adaln_nvfp4_linear_bf16 failed with error code {rc}");
    }
    let mut out_dims = leading_dims.to_vec();
    out_dims.push(n);
    Ok(bf16_out_tensor(out_slice, dev, Shape::from_dims(&out_dims)))
}

#[allow(clippy::too_many_arguments)]
pub fn adaln_nvfp4_linear_packed(
    x: &Tensor,
    mod_sum: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
    eps: f32,
    leading_dims: &[usize],
) -> Result<Tensor> {
    let x_dims = x.dims();
    let k = x_dims[x_dims.len() - 1];
    let (g, mod_stride) = mod_sum.dims2()?;
    if g == 0 || k == 0 || mod_stride < 2 * k {
        bail!(
            "adaln_nvfp4_linear_packed shape mismatch: x={:?}, mod_sum={:?}",
            x.shape(),
            mod_sum.shape()
        );
    }
    let s = x.elem_count() / (g * k);
    let m = g * s;
    let x = x.contiguous()?;
    let mod_sum = mod_sum.contiguous()?;

    let (sx, lx) = x.storage_and_layout();
    let (sm, lm) = mod_sum.storage_and_layout();
    let (ws_s, ws_l) = w_fp4.storage_and_layout();
    let (wss_s, wss_l) = w_scale_blocked.storage_and_layout();
    let (Storage::Cuda(s_x), Storage::Cuda(s_m), Storage::Cuda(wc), Storage::Cuda(wsc)) =
        (&*sx, &*sm, &*ws_s, &*wss_s)
    else {
        bail!("adaln_nvfp4_linear_packed requires CUDA tensors");
    };
    let n = ws_l.dims()[0];
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (mp, _gm) = bf16_ptr(s_m, lm, &stream)?;
    let (wp, _gw) = u8_ptr(wc, ws_l, &stream)?;
    let (wsp, _gws) = u8_ptr(wsc, wss_l, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_adaln_nvfp4_linear_packed_bf16(
                xp as *const c_void,
                mp as *const c_void,
                wp as *const c_void,
                wsp as *const c_void,
                w_scale_2,
                op as *mut c_void,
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
        bail!("anima_adaln_nvfp4_linear_packed_bf16 failed with error code {rc}");
    }
    let mut out_dims = leading_dims.to_vec();
    out_dims.push(n);
    Ok(bf16_out_tensor(out_slice, dev, Shape::from_dims(&out_dims)))
}

#[allow(clippy::too_many_arguments)]
pub fn residual_gate_adaln_nvfp4_linear_packed(
    x: &Tensor,
    y: &Tensor,
    mod_prev: &Tensor,
    mod_next: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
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
            "residual_gate_adaln_nvfp4_linear_packed shape mismatch: x={:?}, y={:?}, mp={:?}, mn={:?}",
            x.shape(),
            y.shape(),
            mod_prev.shape(),
            mod_next.shape()
        );
    }
    let s = total / (g * k);
    let m = g * s;
    let n = w_fp4.dims()[0];
    let x = x.contiguous()?;
    let y = y.contiguous()?;
    let mod_prev = mod_prev.contiguous()?;
    let mod_next = mod_next.contiguous()?;

    let (sx, lx) = x.storage_and_layout();
    let (sy, ly) = y.storage_and_layout();
    let (smp, lmp) = mod_prev.storage_and_layout();
    let (smn, lmn) = mod_next.storage_and_layout();
    let (ws_s, ws_l) = w_fp4.storage_and_layout();
    let (wss_s, wss_l) = w_scale_blocked.storage_and_layout();
    let (
        Storage::Cuda(s_x),
        Storage::Cuda(s_y),
        Storage::Cuda(s_mp),
        Storage::Cuda(mnc),
        Storage::Cuda(wc),
        Storage::Cuda(wsc),
    ) = (&*sx, &*sy, &*smp, &*smn, &*ws_s, &*wss_s)
    else {
        bail!("residual_gate_adaln_nvfp4_linear_packed requires CUDA tensors");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(m * (k + n)) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (yp, _gy) = bf16_ptr(s_y, ly, &stream)?;
    let (mpp, _gmp) = bf16_ptr(s_mp, lmp, &stream)?;
    let (mnp, _gmn) = bf16_ptr(mnc, lmn, &stream)?;
    let (wp, _gw) = u8_ptr(wc, ws_l, &stream)?;
    let (wsp, _gws) = u8_ptr(wsc, wss_l, &stream)?;
    let rc = {
        let (op_base, _go) = out_slice.device_ptr(&stream);
        let x_bytes = (m * k * 2) as u64;
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_residual_gate_adaln_nvfp4_linear_packed_bf16(
                xp as *const c_void,
                yp as *const c_void,
                mpp as *const c_void,
                mnp as *const c_void,
                wp as *const c_void,
                wsp as *const c_void,
                w_scale_2,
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
        bail!("anima_residual_gate_adaln_nvfp4_linear_packed_bf16 failed with error code {rc}");
    }
    let packed = bf16_out_tensor(out_slice, dev, Shape::from_dims(&[m * (k + n)]));
    let out_x = packed.narrow(0, 0, m * k)?.reshape(orig_shape)?;
    let mut out_dims = leading_dims.to_vec();
    out_dims.push(n);
    let out_lin = packed.narrow(0, m * k, m * n)?.reshape(out_dims)?;
    Ok((out_x, out_lin))
}
