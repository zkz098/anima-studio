#[cfg(feature = "candle-cuda")]
use std::ffi::c_void;
use std::sync::Arc;

#[cfg(feature = "candle-cuda")]
use candle_core::backend::BackendDevice;
use candle_core::backend::BackendStorage;
#[cfg(feature = "candle-cuda")]
use candle_core::cuda_backend::CudaStorageSlice;
#[cfg(feature = "candle-cuda")]
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{CpuStorage, Storage};

#[cfg(feature = "candle-cuda")]
use crate::cuda_rt::{CudaContext, CudaEvent};
use crate::device::Device;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::shape::{Layout, Shape};
use crate::tensor::Tensor;

pub fn from_candle_dtype(dt: candle_core::DType) -> Result<DType> {
    match dt {
        candle_core::DType::F32 => Ok(DType::F32),
        candle_core::DType::F16 => Ok(DType::F16),
        candle_core::DType::BF16 => Ok(DType::BF16),
        candle_core::DType::U8 => Ok(DType::U8),
        candle_core::DType::U32 => Ok(DType::U32),
        candle_core::DType::I32 => Ok(DType::I32),
        candle_core::DType::I64 => Ok(DType::I64),
        candle_core::DType::F8E4M3 => Ok(DType::FP8E4M3),
        other => Err(Error::Interop(format!(
            "unsupported candle dtype for anima-tensor: {other:?}"
        ))),
    }
}

pub fn to_candle_dtype(dt: DType) -> Result<candle_core::DType> {
    match dt {
        DType::F32 => Ok(candle_core::DType::F32),
        DType::F16 => Ok(candle_core::DType::F16),
        DType::BF16 => Ok(candle_core::DType::BF16),
        DType::U8 => Ok(candle_core::DType::U8),
        DType::U32 => Ok(candle_core::DType::U32),
        DType::I32 => Ok(candle_core::DType::I32),
        DType::I64 => Ok(candle_core::DType::I64),
        DType::FP8E4M3 => Ok(candle_core::DType::F8E4M3),
        other => Err(Error::Interop(format!(
            "unsupported anima-tensor dtype for candle: {}",
            other.name()
        ))),
    }
}

fn slice_to_bytes<T: Copy>(src: &[T]) -> Vec<u8> {
    let byte_len = std::mem::size_of_val(src);
    // SAFETY: Primitive numeric/half types are Copy with no drop glue; reading raw bytes is valid.
    unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, byte_len) }.to_vec()
}

fn cpu_storage_to_bytes(cs: &CpuStorage) -> Result<(Vec<u8>, DType)> {
    match cs {
        CpuStorage::F32(v) => Ok((slice_to_bytes(v), DType::F32)),
        CpuStorage::F16(v) => Ok((slice_to_bytes(v), DType::F16)),
        CpuStorage::BF16(v) => Ok((slice_to_bytes(v), DType::BF16)),
        CpuStorage::U8(v) => Ok((v.clone(), DType::U8)),
        CpuStorage::U32(v) => Ok((slice_to_bytes(v), DType::U32)),
        CpuStorage::I32(v) => Ok((slice_to_bytes(v), DType::I32)),
        CpuStorage::I64(v) => Ok((slice_to_bytes(v), DType::I64)),
        CpuStorage::F8E4M3(v) => Ok((slice_to_bytes(v), DType::FP8E4M3)),
        other => Err(Error::Interop(format!(
            "unsupported candle CPU storage dtype: {:?}",
            other.dtype()
        ))),
    }
}

fn bytes_to_typed_vec<T: Copy>(bytes: &[u8]) -> Result<Vec<T>> {
    let elem_size = std::mem::size_of::<T>();
    if !bytes.len().is_multiple_of(elem_size) {
        return Err(Error::Interop(format!(
            "byte length {} not divisible by element size {elem_size}",
            bytes.len()
        )));
    }
    let count = bytes.len() / elem_size;
    let mut out = Vec::<T>::with_capacity(count);
    // SAFETY: `bytes` spans `count * size_of::<T>()` initialized bytes for a plain Copy element type.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr() as *mut u8, bytes.len());
        out.set_len(count);
    }
    Ok(out)
}

#[cfg(feature = "candle-cuda")]
fn cuda_slice_ptr_and_len(
    slice: &CudaStorageSlice,
    stream: &candle_core::cuda_backend::cudarc::driver::CudaStream,
) -> Result<(u64, usize, DType)> {
    let res = match slice {
        CudaStorageSlice::F32(s) => {
            let (p, _g) = s.device_ptr(stream);
            (p, s.len() * std::mem::size_of::<f32>(), DType::F32)
        }
        CudaStorageSlice::F16(s) => {
            let (p, _g) = s.device_ptr(stream);
            (p, s.len() * std::mem::size_of::<half::f16>(), DType::F16)
        }
        CudaStorageSlice::BF16(s) => {
            let (p, _g) = s.device_ptr(stream);
            (p, s.len() * std::mem::size_of::<half::bf16>(), DType::BF16)
        }
        CudaStorageSlice::U8(s) => {
            let (p, _g) = s.device_ptr(stream);
            (p, s.len(), DType::U8)
        }
        CudaStorageSlice::U32(s) => {
            let (p, _g) = s.device_ptr(stream);
            (p, s.len() * std::mem::size_of::<u32>(), DType::U32)
        }
        CudaStorageSlice::I32(s) => {
            let (p, _g) = s.device_ptr(stream);
            (p, s.len() * std::mem::size_of::<i32>(), DType::I32)
        }
        CudaStorageSlice::I64(s) => {
            let (p, _g) = s.device_ptr(stream);
            (p, s.len() * std::mem::size_of::<i64>(), DType::I64)
        }
        CudaStorageSlice::F8E4M3(s) => {
            let (p, _g) = s.device_ptr(stream);
            (p, s.len(), DType::FP8E4M3)
        }
        _ => {
            return Err(Error::Interop(
                "unsupported candle CUDA storage dtype".to_string(),
            ));
        }
    };
    Ok(res)
}

#[cfg(feature = "candle-cuda")]
fn alloc_candle_cuda_slice(
    dev: &candle_core::cuda_backend::CudaDevice,
    dtype: DType,
    elem_count: usize,
) -> Result<(CudaStorageSlice, u64)> {
    let stream = dev.cuda_stream();
    let res = match dtype {
        DType::F32 => {
            // SAFETY: Output buffer is completely overwritten by `memcpy_dtod_on_stream` immediately after.
            let s = unsafe { dev.alloc::<f32>(elem_count) }
                .map_err(|e| Error::Interop(e.to_string()))?;
            let p = { s.device_ptr(&stream).0 };
            (CudaStorageSlice::F32(s), p)
        }
        DType::F16 => {
            // SAFETY: Output buffer is completely overwritten by `memcpy_dtod_on_stream` immediately after.
            let s = unsafe { dev.alloc::<half::f16>(elem_count) }
                .map_err(|e| Error::Interop(e.to_string()))?;
            let p = { s.device_ptr(&stream).0 };
            (CudaStorageSlice::F16(s), p)
        }
        DType::BF16 => {
            // SAFETY: Output buffer is completely overwritten by `memcpy_dtod_on_stream` immediately after.
            let s = unsafe { dev.alloc::<half::bf16>(elem_count) }
                .map_err(|e| Error::Interop(e.to_string()))?;
            let p = { s.device_ptr(&stream).0 };
            (CudaStorageSlice::BF16(s), p)
        }
        DType::U8 => {
            // SAFETY: Output buffer is completely overwritten by `memcpy_dtod_on_stream` immediately after.
            let s = unsafe { dev.alloc::<u8>(elem_count) }
                .map_err(|e| Error::Interop(e.to_string()))?;
            let p = { s.device_ptr(&stream).0 };
            (CudaStorageSlice::U8(s), p)
        }
        DType::U32 => {
            // SAFETY: Output buffer is completely overwritten by `memcpy_dtod_on_stream` immediately after.
            let s = unsafe { dev.alloc::<u32>(elem_count) }
                .map_err(|e| Error::Interop(e.to_string()))?;
            let p = { s.device_ptr(&stream).0 };
            (CudaStorageSlice::U32(s), p)
        }
        DType::I32 => {
            // SAFETY: Output buffer is completely overwritten by `memcpy_dtod_on_stream` immediately after.
            let s = unsafe { dev.alloc::<i32>(elem_count) }
                .map_err(|e| Error::Interop(e.to_string()))?;
            let p = { s.device_ptr(&stream).0 };
            (CudaStorageSlice::I32(s), p)
        }
        DType::I64 => {
            // SAFETY: Output buffer is completely overwritten by `memcpy_dtod_on_stream` immediately after.
            let s = unsafe { dev.alloc::<i64>(elem_count) }
                .map_err(|e| Error::Interop(e.to_string()))?;
            let p = { s.device_ptr(&stream).0 };
            (CudaStorageSlice::I64(s), p)
        }
        other => {
            return Err(Error::Interop(format!(
                "to_candle on CUDA unsupported for dtype {}",
                other.name()
            )));
        }
    };
    Ok(res)
}

impl Tensor {
    /// Import a `candle_core::Tensor`.
    /// On CUDA (with `candle-cuda`), this is **zero-copy**: it borrows the underlying
    /// `CUdeviceptr`, orders streams via a GPU-side event (no host sync), and keeps the
    /// Candle tensor alive via `Arc`.
    pub fn from_candle(
        t: &candle_core::Tensor,
        #[cfg(feature = "cuda")] ctx: Option<&Arc<CudaContext>>,
    ) -> Result<Self> {
        let (storage, layout) = t.storage_and_layout();
        let shape = Shape::from_dims(layout.dims());
        let anima_layout = Layout::new(shape, layout.stride().to_vec(), layout.start_offset())?;
        match &*storage {
            Storage::Cpu(cs) => {
                let (bytes, dtype) = cpu_storage_to_bytes(cs)?;
                let owner = Arc::new(bytes);
                let ptr = owner.as_ptr();
                let len = owner.len();
                // SAFETY: `owner` is an immutable `Arc<Vec<u8>>` kept alive for the lifetime of the tensor.
                Ok(unsafe { Self::from_raw_cpu_borrowed(ptr, len, anima_layout, dtype, owner) })
            }
            #[cfg(feature = "candle-cuda")]
            Storage::Cuda(cs) => {
                let cuda_ctx = ctx.ok_or_else(|| {
                    Error::Interop(
                        "CudaContext is required to import a CUDA candle tensor".to_string(),
                    )
                })?;
                let candle_stream = cs.device.cuda_stream();
                let (raw_ptr, total_bytes, dtype) =
                    cuda_slice_ptr_and_len(&cs.slice, &candle_stream)?;
                // GPU-side stream ordering: ensure `cuda_ctx.compute_stream()` waits for pending Candle work.
                let ev = CudaEvent::new()?;
                // SAFETY: `candle_stream.cu_stream()` and `cuda_ctx.compute_stream()` are valid streams on the device.
                unsafe {
                    ev.record(candle_stream.cu_stream() as *mut c_void)?;
                    ev.wait_on(cuda_ctx.compute_stream())?;
                }
                let owner = Arc::new(t.clone());
                drop(storage);
                // SAFETY: `raw_ptr` belongs to `t`'s `CudaStorage`, kept alive by `owner`, and ordered via `ev`.
                Ok(unsafe {
                    Self::from_raw_cuda_borrowed(
                        Arc::clone(cuda_ctx),
                        raw_ptr as *mut c_void,
                        anima_layout,
                        dtype,
                        total_bytes,
                        owner,
                    )
                })
            }
            #[cfg(feature = "candle-cuda")]
            Storage::Metal(_) => Err(Error::Interop(
                "Metal candle tensors are not supported by anima-tensor".to_string(),
            )),
            #[cfg(not(feature = "candle-cuda"))]
            _ => {
                let _ = &anima_layout;
                Err(Error::Interop(
                    "importing non-CPU candle tensors requires the candle-cuda feature".to_string(),
                ))
            }
        }
    }

    /// Export this tensor to a `candle_core::Tensor` on `candle_dev`.
    pub fn to_candle(&self, candle_dev: &candle_core::Device) -> Result<candle_core::Tensor> {
        let dims = self.dims().to_vec();
        match candle_dev {
            candle_core::Device::Cpu => {
                let cpu = self.to_device(&Device::Cpu)?;
                let bytes = cpu.cpu_contiguous_bytes()?;
                let cs = match self.dtype() {
                    DType::F32 => CpuStorage::F32(bytes_to_typed_vec(&bytes)?),
                    DType::F16 => CpuStorage::F16(bytes_to_typed_vec(&bytes)?),
                    DType::BF16 => CpuStorage::BF16(bytes_to_typed_vec(&bytes)?),
                    DType::U8 => CpuStorage::U8(bytes),
                    DType::U32 => CpuStorage::U32(bytes_to_typed_vec(&bytes)?),
                    DType::I32 => CpuStorage::I32(bytes_to_typed_vec(&bytes)?),
                    DType::I64 => CpuStorage::I64(bytes_to_typed_vec(&bytes)?),
                    other => {
                        return Err(Error::Interop(format!(
                            "to_candle on CPU unsupported for dtype {}",
                            other.name()
                        )));
                    }
                };
                Ok(candle_core::Tensor::from_storage(
                    Storage::Cpu(cs),
                    dims,
                    candle_core::op::BackpropOp::none(),
                    false,
                ))
            }
            #[cfg(feature = "candle-cuda")]
            candle_core::Device::Cuda(cdev) => {
                if !self.is_contiguous() {
                    return Err(Error::InvalidArg(
                        "to_candle on CUDA requires a contiguous tensor".to_string(),
                    ));
                }
                let src_on_gpu = match self.device() {
                    Device::Cuda(_) => self.clone(),
                    Device::Cpu => {
                        let ordinal = match cdev.location() {
                            candle_core::DeviceLocation::Cuda { gpu_id } => gpu_id,
                            other => {
                                return Err(Error::Interop(format!(
                                    "expected CUDA device location, got {other:?}"
                                )));
                            }
                        };
                        let ctx = CudaContext::new(ordinal)?;
                        self.to_device(&Device::Cuda(ctx))?
                    }
                };
                let src_ctx = src_on_gpu.device().cuda_context().cloned().ok_or_else(|| {
                    Error::DeviceMismatch("expected CUDA storage for to_candle".to_string())
                })?;
                let (slice, dst_ptr) =
                    alloc_candle_cuda_slice(cdev, src_on_gpu.dtype(), src_on_gpu.elem_count())?;
                let candle_stream = cdev.cuda_stream();
                let nbytes = src_on_gpu.nbytes();
                if nbytes > 0 {
                    let ev = CudaEvent::new()?;
                    let src_ptr = src_on_gpu.cuda_ptr()?;
                    // SAFETY: Streams are valid; GPU event ensures `src_ptr` writes finish before D2D copy on Candle's stream.
                    unsafe {
                        ev.record(src_ctx.compute_stream())?;
                        ev.wait_on(candle_stream.cu_stream() as *mut c_void)?;
                        CudaContext::memcpy_dtod_on_stream(
                            dst_ptr as *mut c_void,
                            src_ptr,
                            nbytes,
                            candle_stream.cu_stream() as *mut c_void,
                        )?;
                    }
                }
                let cs = candle_core::cuda_backend::CudaStorage {
                    slice,
                    device: cdev.clone(),
                };
                Ok(candle_core::Tensor::from_storage(
                    Storage::Cuda(cs),
                    dims,
                    candle_core::op::BackpropOp::none(),
                    false,
                ))
            }
            #[cfg(feature = "candle-cuda")]
            candle_core::Device::Metal(_) => Err(Error::Interop(
                "Metal candle target device is not supported by anima-tensor".to_string(),
            )),
            #[cfg(not(feature = "candle-cuda"))]
            other => Err(Error::Interop(format!(
                "to_candle target device {other:?} requires the candle-cuda feature"
            ))),
        }
    }
}
