#[cfg(feature = "cuda")]
use std::ffi::c_void;

#[cfg(feature = "cuda")]
use anima_tensor::{CudaContext, Error};
use anima_tensor::{DType, Device, Result, Tensor};

#[cfg(feature = "cuda")]
use super::check_rc;
use super::{require_contig, require_dtype, require_same_device};
#[cfg(feature = "cuda")]
use crate::cuda_impl::ffi::{
    anima_copy_f32_to_bf16, anima_cuda_graph_abort_capture, anima_cuda_graph_begin_capture,
    anima_cuda_graph_destroy, anima_cuda_graph_end_capture, anima_cuda_graph_launch,
    anima_cuda_memcpy_dtod_async, anima_fill_scalar_bf16, anima_fill_scalar_f32,
};

#[cfg(feature = "cuda")]
pub struct NativeCudaGraphExec {
    raw: *mut c_void,
}

#[cfg(not(feature = "cuda"))]
pub struct NativeCudaGraphExec;

#[cfg(feature = "cuda")]
// SAFETY: CUDA graph exec handles are opaque driver objects safe to send between threads.
unsafe impl Send for NativeCudaGraphExec {}

#[cfg(feature = "cuda")]
impl Drop for NativeCudaGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` is a valid non-null CUDA graph exec handle owned exclusively by `self`.
            unsafe { anima_cuda_graph_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Capture GPU work submitted to `ctx.compute_stream()` inside `f` into a reusable CUDA Graph.
#[cfg(feature = "cuda")]
pub fn capture_cuda_graph<F: FnOnce() -> Result<()>>(
    ctx: &CudaContext,
    f: F,
) -> Result<NativeCudaGraphExec> {
    ctx.sync_compute()?;
    ctx.mempool_trim(0)?;
    let stream = ctx.compute_stream();

    // SAFETY: `stream` is a valid live CUDA stream owned by `ctx`.
    let rc = unsafe { anima_cuda_graph_begin_capture(stream) };
    check_rc("anima_cuda_graph_begin_capture", rc)?;

    if let Err(e) = f() {
        // SAFETY: Aborting an active capture on `stream` clears sticky runtime errors.
        let _ = unsafe { anima_cuda_graph_abort_capture(stream) };
        return Err(e);
    }

    let mut raw_exec: *mut c_void = std::ptr::null_mut();
    // SAFETY: `stream` is currently capturing and `raw_exec` is a valid stack out-pointer.
    let rc = unsafe { anima_cuda_graph_end_capture(stream, &mut raw_exec) };
    check_rc("anima_cuda_graph_end_capture", rc)?;
    if raw_exec.is_null() {
        return Err(Error::Cuda {
            op: "anima_cuda_graph_end_capture",
            code: -1,
            msg: "returned null graph exec handle".to_string(),
        });
    }
    Ok(NativeCudaGraphExec { raw: raw_exec })
}

#[cfg(feature = "cuda")]
pub fn launch_cuda_graph(ctx: &CudaContext, exec: &NativeCudaGraphExec) -> Result<()> {
    // SAFETY: `exec.raw` is a valid instantiated graph and `ctx.compute_stream()` is live.
    let rc = unsafe { anima_cuda_graph_launch(exec.raw, ctx.compute_stream()) };
    check_rc("anima_cuda_graph_launch", rc)
}

pub fn copy_tensor_inplace(dst: &Tensor, src: &Tensor) -> Result<()> {
    if dst.dtype() != src.dtype() {
        return Err(anima_tensor::Error::DTypeMismatch {
            expected: dst.dtype(),
            actual: src.dtype(),
        });
    }
    if dst.nbytes() != src.nbytes() {
        return Err(anima_tensor::Error::ShapeMismatch(format!(
            "copy_tensor_inplace byte mismatch: dst={}, src={}",
            dst.nbytes(),
            src.nbytes()
        )));
    }
    let dev = dst.device();
    require_contig(dst, "dst")?;
    require_contig(src, "src")?;
    require_same_device(&dev, src, "src")?;

    match dev {
        Device::Cpu => crate::cpu_ops::runtime::copy_tensor_inplace(dst, src),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            // SAFETY: Both pointers come from validated contiguous CUDA tensors of equal byte length.
            let rc = unsafe {
                anima_cuda_memcpy_dtod_async(
                    dst.cuda_mut_ptr()?,
                    src.cuda_ptr()?,
                    dst.nbytes(),
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_cuda_memcpy_dtod_async", rc)
        }
    }
}

pub fn copy_f32_to_bf16(dst_bf16: &Tensor, src_f32: &Tensor) -> Result<()> {
    require_dtype(dst_bf16, DType::BF16, "dst_bf16")?;
    require_dtype(src_f32, DType::F32, "src_f32")?;
    require_contig(dst_bf16, "dst_bf16")?;
    require_contig(src_f32, "src_f32")?;
    if dst_bf16.elem_count() != src_f32.elem_count() {
        return Err(anima_tensor::Error::ShapeMismatch(format!(
            "copy_f32_to_bf16 elem mismatch: dst={}, src={}",
            dst_bf16.elem_count(),
            src_f32.elem_count()
        )));
    }
    let dev = dst_bf16.device();
    require_same_device(&dev, src_f32, "src_f32")?;

    match dev {
        Device::Cpu => crate::cpu_ops::runtime::copy_f32_to_bf16(dst_bf16, src_f32),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            // SAFETY: Both pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_copy_f32_to_bf16(
                    dst_bf16.cuda_mut_ptr()?,
                    src_f32.cuda_ptr()?,
                    dst_bf16.elem_count(),
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_copy_f32_to_bf16", rc)
        }
    }
}

pub fn fill_scalar_bf16(dst: &Tensor, val: f32) -> Result<()> {
    require_dtype(dst, DType::BF16, "dst")?;
    require_contig(dst, "dst")?;
    match dst.device() {
        Device::Cpu => crate::cpu_ops::runtime::fill_scalar_bf16(dst, val),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            // SAFETY: `dst` is a validated contiguous BF16 CUDA tensor on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_fill_scalar_bf16(
                    dst.cuda_mut_ptr()?,
                    val,
                    dst.elem_count() as i32,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_fill_scalar_bf16", rc)
        }
    }
}

pub fn fill_scalar_f32(dst: &Tensor, val: f32) -> Result<()> {
    require_dtype(dst, DType::F32, "dst")?;
    require_contig(dst, "dst")?;
    match dst.device() {
        Device::Cpu => crate::cpu_ops::runtime::fill_scalar_f32(dst, val),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            // SAFETY: `dst` is a validated contiguous F32 CUDA tensor on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_fill_scalar_f32(
                    dst.cuda_mut_ptr()?,
                    val,
                    dst.elem_count() as i32,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_fill_scalar_f32", rc)
        }
    }
}
