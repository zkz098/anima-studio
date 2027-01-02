use std::ffi::c_void;

use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{CudaStorage, DType, Result, Shape, Storage, Tensor, bail};
use half::bf16;

use super::ffi::*;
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

pub fn mxfp8_linear(x: &Tensor, w_fp8: &Tensor, w_scale_blocked: &Tensor) -> Result<Tensor> {
    let dims = x.dims();
    let k = dims[dims.len() - 1];
    let m: usize = dims[..dims.len() - 1].iter().product();
    let (n, kw) = w_fp8.dims2()?;
    if k != kw {
        bail!("mxfp8_linear shape mismatch: x has K={k}, w has K={kw}");
    }
    let x2 = x.to_dtype(DType::BF16)?.contiguous()?.reshape((m, k))?;
    let (sx, lx) = x2.storage_and_layout();
    let (sw, lw) = w_fp8.storage_and_layout();
    let (ss, ls) = w_scale_blocked.storage_and_layout();
    let (Storage::Cuda(s_x), Storage::Cuda(s_w), Storage::Cuda(s_s)) = (&*sx, &*sw, &*ss) else {
        bail!("anima_mxfp8_linear is CUDA-only");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (wp, _gw) = u8_ptr(s_w, lw, &stream)?;
    let (sp, _gs) = u8_ptr(s_s, ls, &stream)?;
    let rc = {
        let (yp, _gy) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_mxfp8_linear_bf16(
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
        bail!("anima_mxfp8_linear_bf16 failed with error code {rc}");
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

pub fn nvfp4_linear(
    x: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
) -> Result<Tensor> {
    let dims = x.dims();
    let k = dims[dims.len() - 1];
    let m: usize = dims[..dims.len() - 1].iter().product();
    let (n, kw_packed) = w_fp4.dims2()?;
    if k != kw_packed * 2 {
        bail!("nvfp4_linear shape mismatch: x has K={k}, w_packed has {kw_packed}");
    }
    let x2 = x.to_dtype(DType::BF16)?.contiguous()?.reshape((m, k))?;
    let (sx, lx) = x2.storage_and_layout();
    let (sw, lw) = w_fp4.storage_and_layout();
    let (ss, ls) = w_scale_blocked.storage_and_layout();
    let (Storage::Cuda(s_x), Storage::Cuda(s_w), Storage::Cuda(s_s)) = (&*sx, &*sw, &*ss) else {
        bail!("anima_nvfp4_linear is CUDA-only");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (wp, _gw) = u8_ptr(s_w, lw, &stream)?;
    let (sp, _gs) = u8_ptr(s_s, ls, &stream)?;
    let rc = {
        let (yp, _gy) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_nvfp4_linear_bf16(
                xp as *const c_void,
                wp as *const c_void,
                sp as *const c_void,
                w_scale_2,
                yp as *mut c_void,
                m as i32,
                n as i32,
                k as i32,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_nvfp4_linear_bf16 failed with error code {rc}");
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

pub fn dequant_int8_rowwise_bf16(w_u8: &Tensor, scale_f32: &Tensor) -> Result<Tensor> {
    if w_u8.dtype() != DType::U8 {
        bail!(
            "dequant_int8_rowwise_bf16 expects U8 weight (raw i8 bytes), got {:?}",
            w_u8.dtype()
        );
    }
    let w = w_u8.contiguous()?;
    let s = scale_f32.to_dtype(DType::F32)?.contiguous()?;
    let (n, k) = w.dims2()?;
    let s_elems = s.elem_count();
    if s_elems != n {
        bail!("dequant_int8_rowwise shape mismatch: w has N={n}, scale has {s_elems} elements");
    }
    let (sw, lw) = w.storage_and_layout();
    let (ss, ls) = s.storage_and_layout();
    let (Storage::Cuda(s_w), Storage::Cuda(s_s)) = (&*sw, &*ss) else {
        bail!("anima_dequant_int8_rowwise_bf16 is CUDA-only");
    };
    let dev = s_w.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(n * k) }?;
    let (wp, _gw) = u8_ptr(s_w, lw, &stream)?;
    let (sp, _gs) = f32_ptr(s_s, ls, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_dequant_int8_rowwise_bf16(
                wp as *const c_void,
                sp as *const c_void,
                op as *mut c_void,
                n as i32,
                k as i32,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_dequant_int8_rowwise_bf16 failed with error code {rc}");
    }
    Ok(bf16_out_tensor(out_slice, dev, Shape::from_dims(&[n, k])))
}
