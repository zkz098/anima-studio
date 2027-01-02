mod attention;
#[cfg(feature = "cutile")]
mod cutile_aot;
#[cfg(feature = "cutile")]
mod cutile_ext;
mod cutile_fa_aot;
mod cutile_fa_cubins;
#[cfg(feature = "cutile")]
mod cutile_poc;
mod dit_fused_ops;
pub(crate) mod ffi;
mod fused_gate;
mod fused_norm;
mod linear_ops;
mod moss_fused_ops;
mod moss_ops;
mod mxfp8;
mod nvfp4;
mod nvfp4_qkv;
mod quantize;
mod runtime;
mod sampler_ops;
mod sampler_steps;
mod vae;
mod vae_nhwc_ops;

use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{CudaStorage, Layout, Result};
use half::bf16;

pub use self::attention::*;
#[cfg(feature = "cutile")]
pub use self::cutile_aot::*;
#[cfg(feature = "cutile")]
pub use self::cutile_ext::*;
pub use self::cutile_fa_aot::*;
#[cfg(feature = "cutile")]
pub use self::cutile_poc::*;
pub use self::dit_fused_ops::*;
pub use self::ffi::{clear_nvfp4_delayed_amax_cache, release_cuda_scratch};
pub use self::fused_gate::*;
pub use self::fused_norm::*;
pub use self::linear_ops::*;
pub use self::moss_fused_ops::*;
pub use self::moss_ops::*;
pub use self::mxfp8::*;
pub use self::nvfp4::*;
pub use self::nvfp4_qkv::*;
pub use self::quantize::*;
pub use self::runtime::*;
pub use self::sampler_ops::*;
pub use self::sampler_steps::*;
pub use self::vae::*;
pub use self::vae_nhwc_ops::*;

pub(super) fn bf16_ptr<'a>(
    s: &'a CudaStorage,
    l: &Layout,
    stream: &'a candle_core::cuda_backend::cudarc::driver::CudaStream,
) -> Result<(
    u64,
    candle_core::cuda_backend::cudarc::driver::SyncOnDrop<'a>,
)> {
    let slice = s.as_cuda_slice::<bf16>()?;
    let offset = l.start_offset();
    let (_, guard) = slice.device_ptr(stream);
    let (ptr, _) = slice.slice(offset..).device_ptr(stream);
    Ok((ptr, guard))
}

pub(super) fn u8_ptr<'a>(
    s: &'a CudaStorage,
    l: &Layout,
    stream: &'a candle_core::cuda_backend::cudarc::driver::CudaStream,
) -> Result<(
    u64,
    candle_core::cuda_backend::cudarc::driver::SyncOnDrop<'a>,
)> {
    let slice = s.as_cuda_slice::<u8>()?;
    let offset = l.start_offset();
    let (_, guard) = slice.device_ptr(stream);
    let (ptr, _) = slice.slice(offset..).device_ptr(stream);
    Ok((ptr, guard))
}

pub(super) fn f32_ptr<'a>(
    s: &'a CudaStorage,
    l: &Layout,
    stream: &'a candle_core::cuda_backend::cudarc::driver::CudaStream,
) -> Result<(
    u64,
    candle_core::cuda_backend::cudarc::driver::SyncOnDrop<'a>,
)> {
    let slice = s.as_cuda_slice::<f32>()?;
    let offset = l.start_offset();
    let (_, guard) = slice.device_ptr(stream);
    let (ptr, _) = slice.slice(offset..).device_ptr(stream);
    Ok((ptr, guard))
}

pub(super) fn f64_ptr<'a>(
    s: &'a CudaStorage,
    l: &Layout,
    stream: &'a candle_core::cuda_backend::cudarc::driver::CudaStream,
) -> Result<(
    u64,
    candle_core::cuda_backend::cudarc::driver::SyncOnDrop<'a>,
)> {
    let slice = s.as_cuda_slice::<f64>()?;
    let offset = l.start_offset();
    let (_, guard) = slice.device_ptr(stream);
    let (ptr, _) = slice.slice(offset..).device_ptr(stream);
    Ok((ptr, guard))
}

pub(super) fn bf16_out_tensor(
    slice: candle_core::cuda_backend::cudarc::driver::CudaSlice<bf16>,
    device: candle_core::cuda_backend::CudaDevice,
    shape: candle_core::Shape,
) -> candle_core::Tensor {
    candle_core::Tensor::from_storage(
        candle_core::Storage::Cuda(CudaStorage {
            slice: candle_core::cuda_backend::CudaStorageSlice::BF16(slice),
            device,
        }),
        shape,
        candle_core::op::BackpropOp::none(),
        false,
    )
}

pub(super) fn u8_out_tensor(
    slice: candle_core::cuda_backend::cudarc::driver::CudaSlice<u8>,
    device: candle_core::cuda_backend::CudaDevice,
    shape: candle_core::Shape,
) -> candle_core::Tensor {
    candle_core::Tensor::from_storage(
        candle_core::Storage::Cuda(CudaStorage {
            slice: candle_core::cuda_backend::CudaStorageSlice::U8(slice),
            device,
        }),
        shape,
        candle_core::op::BackpropOp::none(),
        false,
    )
}
