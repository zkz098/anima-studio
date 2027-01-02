pub mod attention;
pub mod dit_fused;
pub mod linear;
pub mod norm_gate;
pub mod quantize;
pub mod runtime;
pub mod sampler;
pub mod vae_nhwc;

#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use anima_tensor::{CudaContext, Shape};
use anima_tensor::{DType, Device, Error, Result, Tensor};

pub use self::attention::*;
pub use self::dit_fused::*;
pub use self::linear::*;
pub use self::norm_gate::*;
pub use self::quantize::*;
pub use self::runtime::*;
pub use self::sampler::*;
pub use self::vae_nhwc::*;

pub(super) fn require_dtype(t: &Tensor, expected: DType, name: &str) -> Result<()> {
    if t.dtype() != expected {
        return Err(Error::InvalidArg(format!(
            "{name} expected dtype {}, got {}",
            expected.name(),
            t.dtype().name()
        )));
    }
    Ok(())
}

pub(super) fn require_contig(t: &Tensor, name: &str) -> Result<()> {
    if !t.is_contiguous() {
        return Err(Error::InvalidArg(format!(
            "{name} must be contiguous for native op"
        )));
    }
    Ok(())
}

pub(super) fn require_same_device(a: &Device, t: &Tensor, name: &str) -> Result<()> {
    if !a.same_device(&t.device()) {
        return Err(Error::DeviceMismatch(format!(
            "{name} is on {:?}, expected {a:?}",
            t.device()
        )));
    }
    Ok(())
}

#[cfg(feature = "cuda")]
pub(super) fn cuda_ctx_of(t: &Tensor) -> Result<&Arc<CudaContext>> {
    match t.storage() {
        anima_tensor::Storage::Cuda(buf) => Ok(buf.ctx()),
        anima_tensor::Storage::Cpu(_) => Err(Error::DeviceMismatch(
            "expected CUDA tensor in anima_cuda_ops::native".to_string(),
        )),
    }
}

#[cfg(feature = "cuda")]
pub(super) fn require_same_ctx(a: &Arc<CudaContext>, t: &Tensor, name: &str) -> Result<()> {
    let b = cuda_ctx_of(t)?;
    if a.ordinal() != b.ordinal() {
        return Err(Error::DeviceMismatch(format!(
            "{name} is on CUDA {}, expected CUDA {}",
            b.ordinal(),
            a.ordinal()
        )));
    }
    Ok(())
}

#[cfg(feature = "cuda")]
pub(super) fn require_cuda_contig<'a>(
    t: &'a Tensor,
    expected: DType,
    name: &str,
) -> Result<&'a Arc<CudaContext>> {
    require_dtype(t, expected, name)?;
    require_contig(t, name)?;
    cuda_ctx_of(t)
}

#[cfg(feature = "cuda")]
pub(super) fn alloc_uninit<S: Into<Shape>>(
    ctx: &Arc<CudaContext>,
    shape: S,
    dtype: DType,
) -> Result<Tensor> {
    let shape = shape.into();
    let nbytes = dtype.byte_len(shape.elem_count());
    let ptr = ctx.alloc_async(nbytes)?;
    // SAFETY: `ptr` is freshly allocated on `ctx.compute_stream()` for `nbytes` bytes and owned by the returned `Tensor`.
    Ok(unsafe { Tensor::from_raw_cuda_owned(Arc::clone(ctx), ptr, shape, dtype) })
}

#[cfg(feature = "cuda")]
pub(super) fn alloc_uninit_padded<S: Into<Shape>>(
    ctx: &Arc<CudaContext>,
    shape: S,
    dtype: DType,
    min_bytes: usize,
) -> Result<Tensor> {
    let shape = shape.into();
    let nbytes = dtype.byte_len(shape.elem_count()).max(min_bytes);
    let ptr = ctx.alloc_async(nbytes)?;
    // SAFETY: `ptr` is freshly allocated on `ctx.compute_stream()` for `nbytes` bytes and owned by the returned `Tensor`.
    Ok(unsafe {
        Tensor::from_raw_cuda_owned_with_capacity(Arc::clone(ctx), ptr, shape, dtype, nbytes)
    })
}

#[cfg(feature = "cuda")]
pub(super) fn check_rc(op: &'static str, rc: i32) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(Error::Cuda {
            op,
            code: rc,
            msg: format!("{op} failed with status {rc}"),
        })
    }
}
