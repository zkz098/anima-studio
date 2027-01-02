use std::ffi::c_void;

use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{DType, Result, Shape, Storage, Tensor, bail};
use half::bf16;

use super::ffi::*;
use super::{bf16_out_tensor, bf16_ptr, u8_out_tensor, u8_ptr};

#[allow(clippy::too_many_arguments)]
pub fn adaln_nvfp4_qkv(
    x: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    wq: &Tensor,
    wqs: &Tensor,
    s2q: f32,
    wk: &Tensor,
    wks: &Tensor,
    s2k: f32,
    wv: &Tensor,
    wvs: &Tensor,
    s2v: f32,
    eps: f32,
    b: usize,
    sq: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    let (g, k) = scale.dims2()?;
    let s = x.elem_count() / (g * k);
    let m = g * s;
    let x = x.contiguous()?;
    let scale = scale.contiguous()?;
    let shift = shift.contiguous()?;

    let (sx, lx) = x.storage_and_layout();
    let (ssc, lsc) = scale.storage_and_layout();
    let (ssh, lsh) = shift.storage_and_layout();
    let (wq_s, wq_l) = wq.storage_and_layout();
    let (wqs_s, wqs_l) = wqs.storage_and_layout();
    let (wk_s, wk_l) = wk.storage_and_layout();
    let (wks_s, wks_l) = wks.storage_and_layout();
    let (wv_s, wv_l) = wv.storage_and_layout();
    let (wvs_s, wvs_l) = wvs.storage_and_layout();
    let (
        Storage::Cuda(s_x),
        Storage::Cuda(s_sc),
        Storage::Cuda(s_sh),
        Storage::Cuda(wqc),
        Storage::Cuda(wqsc),
        Storage::Cuda(wkc),
        Storage::Cuda(wksc),
        Storage::Cuda(wvc),
        Storage::Cuda(wvsc),
    ) = (
        &*sx, &*ssc, &*ssh, &*wq_s, &*wqs_s, &*wk_s, &*wks_s, &*wv_s, &*wvs_s,
    )
    else {
        bail!("adaln_nvfp4_qkv requires CUDA tensors");
    };
    let n = wq_l.dims()[0];
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(3 * m * n) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (scp, _gsc) = bf16_ptr(s_sc, lsc, &stream)?;
    let (shp, _gsh) = bf16_ptr(s_sh, lsh, &stream)?;
    let (wqp, _gwq) = u8_ptr(wqc, wq_l, &stream)?;
    let (wqsp, _gwqs) = u8_ptr(wqsc, wqs_l, &stream)?;
    let (wkp, _gwk) = u8_ptr(wkc, wk_l, &stream)?;
    let (wksp, _gwks) = u8_ptr(wksc, wks_l, &stream)?;
    let (wvp, _gwv) = u8_ptr(wvc, wv_l, &stream)?;
    let (wvsp, _gwvs) = u8_ptr(wvsc, wvs_l, &stream)?;
    let rc = {
        let (op_base, _go) = out_slice.device_ptr(&stream);
        let plane_bytes = (m * n * 2) as u64;
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_adaln_nvfp4_qkv_bf16(
                xp as *const c_void,
                scp as *const c_void,
                shp as *const c_void,
                wqp as *const c_void,
                wqsp as *const c_void,
                s2q,
                wkp as *const c_void,
                wksp as *const c_void,
                s2k,
                wvp as *const c_void,
                wvsp as *const c_void,
                s2v,
                op_base as *mut c_void,
                (op_base + plane_bytes) as *mut c_void,
                (op_base + 2 * plane_bytes) as *mut c_void,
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
        bail!("anima_adaln_nvfp4_qkv_bf16 failed with error code {rc}");
    }
    let packed = bf16_out_tensor(out_slice, dev, Shape::from_dims(&[3, m, n]));
    let q = packed.narrow(0, 0, 1)?.reshape((b, sq, n))?;
    let k_t = packed.narrow(0, 1, 1)?.reshape((b, sq, n))?;
    let v = packed.narrow(0, 2, 1)?.reshape((b, sq, n))?;
    Ok((q, k_t, v))
}

#[allow(clippy::too_many_arguments)]
pub fn adaln_nvfp4_qkv_packed(
    x: &Tensor,
    mod_sum: &Tensor,
    wq: &Tensor,
    wqs: &Tensor,
    s2q: f32,
    wk: &Tensor,
    wks: &Tensor,
    s2k: f32,
    wv: &Tensor,
    wvs: &Tensor,
    s2v: f32,
    eps: f32,
    b: usize,
    sq: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    let x_dims = x.dims();
    let k = x_dims[x_dims.len() - 1];
    let (g, mod_stride) = mod_sum.dims2()?;
    if g == 0 || k == 0 || mod_stride < 2 * k {
        bail!(
            "adaln_nvfp4_qkv_packed shape mismatch: x={:?}, mod_sum={:?}",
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
    let (wq_s, wq_l) = wq.storage_and_layout();
    let (wqs_s, wqs_l) = wqs.storage_and_layout();
    let (wk_s, wk_l) = wk.storage_and_layout();
    let (wks_s, wks_l) = wks.storage_and_layout();
    let (wv_s, wv_l) = wv.storage_and_layout();
    let (wvs_s, wvs_l) = wvs.storage_and_layout();
    let (
        Storage::Cuda(s_x),
        Storage::Cuda(s_m),
        Storage::Cuda(wqc),
        Storage::Cuda(wqsc),
        Storage::Cuda(wkc),
        Storage::Cuda(wksc),
        Storage::Cuda(wvc),
        Storage::Cuda(wvsc),
    ) = (
        &*sx, &*sm, &*wq_s, &*wqs_s, &*wk_s, &*wks_s, &*wv_s, &*wvs_s,
    )
    else {
        bail!("adaln_nvfp4_qkv_packed requires CUDA tensors");
    };
    let n = wq_l.dims()[0];
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(3 * m * n) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (mp, _gm) = bf16_ptr(s_m, lm, &stream)?;
    let (wqp, _gwq) = u8_ptr(wqc, wq_l, &stream)?;
    let (wqsp, _gwqs) = u8_ptr(wqsc, wqs_l, &stream)?;
    let (wkp, _gwk) = u8_ptr(wkc, wk_l, &stream)?;
    let (wksp, _gwks) = u8_ptr(wksc, wks_l, &stream)?;
    let (wvp, _gwv) = u8_ptr(wvc, wv_l, &stream)?;
    let (wvsp, _gwvs) = u8_ptr(wvsc, wvs_l, &stream)?;
    let rc = {
        let (op_base, _go) = out_slice.device_ptr(&stream);
        let plane_bytes = (m * n * 2) as u64;
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_adaln_nvfp4_qkv_packed_bf16(
                xp as *const c_void,
                mp as *const c_void,
                wqp as *const c_void,
                wqsp as *const c_void,
                s2q,
                wkp as *const c_void,
                wksp as *const c_void,
                s2k,
                wvp as *const c_void,
                wvsp as *const c_void,
                s2v,
                op_base as *mut c_void,
                (op_base + plane_bytes) as *mut c_void,
                (op_base + 2 * plane_bytes) as *mut c_void,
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
        bail!("anima_adaln_nvfp4_qkv_packed_bf16 failed with error code {rc}");
    }
    let packed = bf16_out_tensor(out_slice, dev, Shape::from_dims(&[3, m, n]));
    let q = packed.narrow(0, 0, 1)?.reshape((b, sq, n))?;
    let k_t = packed.narrow(0, 1, 1)?.reshape((b, sq, n))?;
    let v = packed.narrow(0, 2, 1)?.reshape((b, sq, n))?;
    Ok((q, k_t, v))
}

pub fn rescale_fp8_e4m3_u8(x: &Tensor, ratio: f32) -> Result<Tensor> {
    if x.dtype() != DType::U8 {
        bail!(
            "rescale_fp8_e4m3_u8 expected U8 tensor, got {:?}",
            x.dtype()
        );
    }
    let x = x.contiguous()?;
    let n = x.elem_count();
    let (sx, lx) = x.storage_and_layout();
    let Storage::Cuda(s_in) = &*sx else {
        bail!("anima_rescale_fp8_e4m3_u8 is CUDA-only");
    };
    let dev = s_in.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<u8>(n) }?;
    let (ip, _gi) = u8_ptr(s_in, lx, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_rescale_fp8_e4m3_u8(
                ip as *const c_void,
                op as *mut c_void,
                ratio,
                n,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_rescale_fp8_e4m3_u8 failed with error code {rc}");
    }
    Ok(u8_out_tensor(out_slice, dev, lx.shape().clone()))
}
