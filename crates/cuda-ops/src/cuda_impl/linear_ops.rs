use std::ffi::c_void;

use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{
    CpuStorage, CudaStorage, CustomOp2, CustomOp3, DType, Layout, Result, Shape, Tensor, bail,
};
use half::bf16;

use super::ffi::*;
use super::{bf16_ptr, u8_ptr};

struct Mxfp8LinearOp;

impl CustomOp3 for Mxfp8LinearOp {
    fn name(&self) -> &'static str {
        "anima_mxfp8_linear"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        bail!("anima_mxfp8_linear is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x: &CudaStorage,
        l_x: &Layout,
        s_w: &CudaStorage,
        l_w: &Layout,
        s_s: &CudaStorage,
        l_s: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let (m, k) = l_x.shape().dims2()?;
        let (n, kw) = l_w.shape().dims2()?;
        if k != kw {
            bail!("mxfp8_linear shape mismatch: x has K={k}, w has K={kw}");
        }
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;

        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (wp, _gw) = u8_ptr(s_w, l_w, &stream)?;
        let (sp, _gs) = u8_ptr(s_s, l_s, &stream)?;
        let rc = {
            let (yp, _gy) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers passed to `anima_mxfp8_linear_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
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

        let out_storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: dev,
        };
        Ok((out_storage, Shape::from_dims(&[m, n])))
    }
}

struct Nvfp4LinearOp {
    scale_2: f32,
}

impl CustomOp3 for Nvfp4LinearOp {
    fn name(&self) -> &'static str {
        "anima_nvfp4_linear"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        bail!("anima_nvfp4_linear is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x: &CudaStorage,
        l_x: &Layout,
        s_w: &CudaStorage,
        l_w: &Layout,
        s_s: &CudaStorage,
        l_s: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let (m, k) = l_x.shape().dims2()?;
        let (n, kw_packed) = l_w.shape().dims2()?;
        if k != kw_packed * 2 {
            bail!("nvfp4_linear shape mismatch: x has K={k}, w_packed has {kw_packed}");
        }
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;

        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (wp, _gw) = u8_ptr(s_w, l_w, &stream)?;
        let (sp, _gs) = u8_ptr(s_s, l_s, &stream)?;
        let rc = {
            let (yp, _gy) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers passed to `anima_nvfp4_linear_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_nvfp4_linear_bf16(
                    xp as *const c_void,
                    wp as *const c_void,
                    sp as *const c_void,
                    self.scale_2,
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

        let out_storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: dev,
        };
        Ok((out_storage, Shape::from_dims(&[m, n])))
    }
}

pub fn mxfp8_linear(x: &Tensor, w_fp8: &Tensor, w_scale_blocked: &Tensor) -> Result<Tensor> {
    let dims = x.dims();
    let k = dims[dims.len() - 1];
    let m: usize = dims[..dims.len() - 1].iter().product();
    let x2 = x.to_dtype(DType::BF16)?.contiguous()?.reshape((m, k))?;
    let y2 = x2.apply_op3_no_bwd(w_fp8, w_scale_blocked, &Mxfp8LinearOp)?;
    let n = y2.dims()[1];
    let mut out_dims = dims[..dims.len() - 1].to_vec();
    out_dims.push(n);
    let out = y2.reshape(out_dims)?;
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
    let x2 = x.to_dtype(DType::BF16)?.contiguous()?.reshape((m, k))?;
    let y2 = x2.apply_op3_no_bwd(
        w_fp4,
        w_scale_blocked,
        &Nvfp4LinearOp { scale_2: w_scale_2 },
    )?;
    let n = y2.dims()[1];
    let mut out_dims = dims[..dims.len() - 1].to_vec();
    out_dims.push(n);
    let out = y2.reshape(out_dims)?;
    if out.dtype() != x.dtype() {
        out.to_dtype(x.dtype())
    } else {
        Ok(out)
    }
}

struct DequantInt8RowwiseOp;

impl CustomOp2 for DequantInt8RowwiseOp {
    fn name(&self) -> &'static str {
        "anima_dequant_int8_rowwise_bf16"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        bail!("anima_dequant_int8_rowwise_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_w: &CudaStorage,
        l_w: &Layout,
        s_s: &CudaStorage,
        l_s: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let (n, k) = l_w.shape().dims2()?;
        let s_elems = l_s.shape().elem_count();
        if s_elems != n {
            bail!("dequant_int8_rowwise shape mismatch: w has N={n}, scale has {s_elems} elements");
        }
        let dev = s_w.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(n * k) }?;

        let (wp, _gw) = u8_ptr(s_w, l_w, &stream)?;
        let (sp, _gs) = super::f32_ptr(s_s, l_s, &stream)?;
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

        let out_storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: dev,
        };
        Ok((out_storage, Shape::from_dims(&[n, k])))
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
    w.apply_op2_no_bwd(&s, &DequantInt8RowwiseOp)
}
