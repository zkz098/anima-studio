use std::ffi::c_void;

use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{
    CpuStorage, CudaStorage, CustomOp1, CustomOp2, CustomOp3, DType, Layout, Result, Shape,
    Storage, Tensor, bail,
};
use half::bf16;

use super::ffi::*;
use super::{bf16_ptr, u8_ptr};

struct AdalnNvfp4QkvOp<'a> {
    wq: &'a Tensor,
    wqs: &'a Tensor,
    s2q: f32,
    wk: &'a Tensor,
    wks: &'a Tensor,
    s2k: f32,
    wv: &'a Tensor,
    wvs: &'a Tensor,
    s2v: f32,
    g: usize,
    s: usize,
    k: usize,
    eps: f32,
}

impl CustomOp3 for AdalnNvfp4QkvOp<'_> {
    fn name(&self) -> &'static str {
        "anima_adaln_nvfp4_qkv_bf16"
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
        bail!("anima_adaln_nvfp4_qkv_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x: &CudaStorage,
        l_x: &Layout,
        s_sc: &CudaStorage,
        l_sc: &Layout,
        s_sh: &CudaStorage,
        l_sh: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let m = self.g * self.s;
        let (wq_s, wq_l) = self.wq.storage_and_layout();
        let (wqs_s, wqs_l) = self.wqs.storage_and_layout();
        let (wk_s, wk_l) = self.wk.storage_and_layout();
        let (wks_s, wks_l) = self.wks.storage_and_layout();
        let (wv_s, wv_l) = self.wv.storage_and_layout();
        let (wvs_s, wvs_l) = self.wvs.storage_and_layout();
        let (
            Storage::Cuda(wqc),
            Storage::Cuda(wqsc),
            Storage::Cuda(wkc),
            Storage::Cuda(wksc),
            Storage::Cuda(wvc),
            Storage::Cuda(wvsc),
        ) = (&*wq_s, &*wqs_s, &*wk_s, &*wks_s, &*wv_s, &*wvs_s)
        else {
            bail!("adaln_nvfp4_qkv requires CUDA weights");
        };
        let n = wq_l.dims()[0];
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(3 * m * n) }?;

        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (scp, _gsc) = bf16_ptr(s_sc, l_sc, &stream)?;
        let (shp, _gsh) = bf16_ptr(s_sh, l_sh, &stream)?;
        let (wqp, _gwq) = u8_ptr(wqc, wq_l, &stream)?;
        let (wqsp, _gwqs) = u8_ptr(wqsc, wqs_l, &stream)?;
        let (wkp, _gwk) = u8_ptr(wkc, wk_l, &stream)?;
        let (wksp, _gwks) = u8_ptr(wksc, wks_l, &stream)?;
        let (wvp, _gwv) = u8_ptr(wvc, wv_l, &stream)?;
        let (wvsp, _gwvs) = u8_ptr(wvsc, wvs_l, &stream)?;

        let rc = {
            let (op_base, _go) = out_slice.device_ptr(&stream);
            let plane_bytes = (m * n * 2) as u64;
            // SAFETY: All device pointers passed to `anima_adaln_nvfp4_qkv_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_adaln_nvfp4_qkv_bf16(
                    xp as *const c_void,
                    scp as *const c_void,
                    shp as *const c_void,
                    wqp as *const c_void,
                    wqsp as *const c_void,
                    self.s2q,
                    wkp as *const c_void,
                    wksp as *const c_void,
                    self.s2k,
                    wvp as *const c_void,
                    wvsp as *const c_void,
                    self.s2v,
                    op_base as *mut c_void,
                    (op_base + plane_bytes) as *mut c_void,
                    (op_base + 2 * plane_bytes) as *mut c_void,
                    self.g as i32,
                    self.s as i32,
                    n as i32,
                    self.k as i32,
                    self.eps,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_adaln_nvfp4_qkv_bf16 failed with error code {rc}");
        }

        let out_storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: dev,
        };
        Ok((out_storage, Shape::from_dims(&[3, m, n])))
    }
}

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
    let x = x.contiguous()?;
    let scale = scale.contiguous()?;
    let shift = shift.contiguous()?;
    let packed = x.apply_op3_no_bwd(
        &scale,
        &shift,
        &AdalnNvfp4QkvOp {
            wq,
            wqs,
            s2q,
            wk,
            wks,
            s2k,
            wv,
            wvs,
            s2v,
            g,
            s,
            k,
            eps,
        },
    )?;
    let n = packed.dims()[2];
    let q = packed.narrow(0, 0, 1)?.reshape((b, sq, n))?;
    let k_t = packed.narrow(0, 1, 1)?.reshape((b, sq, n))?;
    let v = packed.narrow(0, 2, 1)?.reshape((b, sq, n))?;
    Ok((q, k_t, v))
}

struct AdalnNvfp4QkvPackedOp<'a> {
    wq: &'a Tensor,
    wqs: &'a Tensor,
    s2q: f32,
    wk: &'a Tensor,
    wks: &'a Tensor,
    s2k: f32,
    wv: &'a Tensor,
    wvs: &'a Tensor,
    s2v: f32,
    g: usize,
    s: usize,
    k: usize,
    mod_stride: usize,
    eps: f32,
}

impl CustomOp2 for AdalnNvfp4QkvPackedOp<'_> {
    fn name(&self) -> &'static str {
        "anima_adaln_nvfp4_qkv_packed_bf16"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        bail!("anima_adaln_nvfp4_qkv_packed_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x: &CudaStorage,
        l_x: &Layout,
        s_m: &CudaStorage,
        l_m: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let m = self.g * self.s;
        let (wq_s, wq_l) = self.wq.storage_and_layout();
        let (wqs_s, wqs_l) = self.wqs.storage_and_layout();
        let (wk_s, wk_l) = self.wk.storage_and_layout();
        let (wks_s, wks_l) = self.wks.storage_and_layout();
        let (wv_s, wv_l) = self.wv.storage_and_layout();
        let (wvs_s, wvs_l) = self.wvs.storage_and_layout();
        let (
            Storage::Cuda(wqc),
            Storage::Cuda(wqsc),
            Storage::Cuda(wkc),
            Storage::Cuda(wksc),
            Storage::Cuda(wvc),
            Storage::Cuda(wvsc),
        ) = (&*wq_s, &*wqs_s, &*wk_s, &*wks_s, &*wv_s, &*wvs_s)
        else {
            bail!("adaln_nvfp4_qkv_packed requires CUDA weights");
        };
        let n = wq_l.dims()[0];
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(3 * m * n) }?;

        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (mp, _gm) = bf16_ptr(s_m, l_m, &stream)?;
        let (wqp, _gwq) = u8_ptr(wqc, wq_l, &stream)?;
        let (wqsp, _gwqs) = u8_ptr(wqsc, wqs_l, &stream)?;
        let (wkp, _gwk) = u8_ptr(wkc, wk_l, &stream)?;
        let (wksp, _gwks) = u8_ptr(wksc, wks_l, &stream)?;
        let (wvp, _gwv) = u8_ptr(wvc, wv_l, &stream)?;
        let (wvsp, _gwvs) = u8_ptr(wvsc, wvs_l, &stream)?;

        let rc = {
            let (op_base, _go) = out_slice.device_ptr(&stream);
            let plane_bytes = (m * n * 2) as u64;
            // SAFETY: All device pointers passed to `anima_adaln_nvfp4_qkv_packed_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_adaln_nvfp4_qkv_packed_bf16(
                    xp as *const c_void,
                    mp as *const c_void,
                    wqp as *const c_void,
                    wqsp as *const c_void,
                    self.s2q,
                    wkp as *const c_void,
                    wksp as *const c_void,
                    self.s2k,
                    wvp as *const c_void,
                    wvsp as *const c_void,
                    self.s2v,
                    op_base as *mut c_void,
                    (op_base + plane_bytes) as *mut c_void,
                    (op_base + 2 * plane_bytes) as *mut c_void,
                    self.g as i32,
                    self.s as i32,
                    n as i32,
                    self.k as i32,
                    self.mod_stride as i32,
                    self.eps,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_adaln_nvfp4_qkv_packed_bf16 failed with error code {rc}");
        }

        let out_storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: dev,
        };
        Ok((out_storage, Shape::from_dims(&[3, m, n])))
    }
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
    let x = x.contiguous()?;
    let mod_sum = mod_sum.contiguous()?;
    let packed = x.apply_op2_no_bwd(
        &mod_sum,
        &AdalnNvfp4QkvPackedOp {
            wq,
            wqs,
            s2q,
            wk,
            wks,
            s2k,
            wv,
            wvs,
            s2v,
            g,
            s,
            k,
            mod_stride,
            eps,
        },
    )?;
    let n = packed.dims()[2];
    let q = packed.narrow(0, 0, 1)?.reshape((b, sq, n))?;
    let k_t = packed.narrow(0, 1, 1)?.reshape((b, sq, n))?;
    let v = packed.narrow(0, 2, 1)?.reshape((b, sq, n))?;
    Ok((q, k_t, v))
}

struct RescaleFp8E4m3Op {
    ratio: f32,
}

impl CustomOp1 for RescaleFp8E4m3Op {
    fn name(&self) -> &'static str {
        "anima_rescale_fp8_e4m3_u8"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        bail!("anima_rescale_fp8_e4m3_u8 is CUDA-only")
    }

    fn cuda_fwd(&self, s_in: &CudaStorage, l_in: &Layout) -> Result<(CudaStorage, Shape)> {
        let n = l_in.shape().elem_count();
        let dev = s_in.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<u8>(n) }?;
        let (ip, _gi) = u8_ptr(s_in, l_in, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers passed to `anima_rescale_fp8_e4m3_u8` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_rescale_fp8_e4m3_u8(
                    ip as *const c_void,
                    op as *mut c_void,
                    self.ratio,
                    n,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_rescale_fp8_e4m3_u8 failed with error code {rc}");
        }
        let out_storage = CudaStorage {
            slice: CudaStorageSlice::U8(out_slice),
            device: dev,
        };
        Ok((out_storage, l_in.shape().clone()))
    }
}

pub fn rescale_fp8_e4m3_u8(x: &Tensor, ratio: f32) -> Result<Tensor> {
    if x.dtype() != DType::U8 {
        bail!(
            "rescale_fp8_e4m3_u8 expected U8 tensor, got {:?}",
            x.dtype()
        );
    }
    let x = x.contiguous()?;
    x.apply_op1_no_bwd(&RescaleFp8E4m3Op { ratio })
}
