use std::any::Any;
use std::cell::UnsafeCell;
use std::sync::Arc;

#[cfg(feature = "cuda")]
use crate::cuda_rt::{CudaBuffer, PinnedHostBuffer};
use crate::device::Device;
use crate::error::{Error, Result};

pub enum CpuBuffer {
    /// Heap-owned host bytes boxed behind `UnsafeCell` so the backing slice never
    /// reallocates and callers with exclusive logical ownership can mutate in-place.
    Owned(UnsafeCell<Box<[u8]>>),
    #[cfg(feature = "cuda")]
    Pinned(PinnedHostBuffer),
    Borrowed {
        ptr: *const u8,
        len: usize,
        _owner: Arc<dyn Any + Send + Sync>,
    },
}

// SAFETY: `Owned` holds a uniquely owned heap allocation whose address is stable;
// `Borrowed` stores an immutable host pointer kept alive by `_owner: Arc<dyn Any + Send + Sync>`.
unsafe impl Send for CpuBuffer {}
// SAFETY: Shared immutable access to `CpuBuffer` bytes is safe across threads; mutable access
// via `Tensor::host_bytes_mut` is `unsafe` and requires callers to guarantee exclusivity.
unsafe impl Sync for CpuBuffer {}

impl CpuBuffer {
    pub fn from_vec(v: Vec<u8>) -> Self {
        Self::Owned(UnsafeCell::new(v.into_boxed_slice()))
    }

    pub fn as_slice(&self) -> &[u8] {
        match self {
            // SAFETY: Shared reads are valid unless a caller concurrently invokes `host_bytes_mut`,
            // whose safety contract forbids overlapping reads and writes.
            CpuBuffer::Owned(cell) => unsafe { &*cell.get() },
            #[cfg(feature = "cuda")]
            CpuBuffer::Pinned(p) => p.as_slice(),
            CpuBuffer::Borrowed { ptr, len, .. } => {
                if *len == 0 || ptr.is_null() {
                    return &[];
                }
                // SAFETY: Caller of `from_borrowed` guaranteed `ptr` is valid for `len` bytes while `_owner` lives.
                unsafe { std::slice::from_raw_parts(*ptr, *len) }
            }
        }
    }

    pub fn as_mut_ptr(&self) -> Result<*mut u8> {
        match self {
            // SAFETY: Returns a raw pointer without forming a `&mut` reference; callers must
            // uphold exclusivity before dereferencing or converting to `&mut [u8]`.
            CpuBuffer::Owned(cell) => Ok(unsafe { (*cell.get()).as_mut_ptr() }),
            #[cfg(feature = "cuda")]
            CpuBuffer::Pinned(_) => Err(Error::InvalidArg(
                "cannot mutably borrow pinned CPU buffer in-place".to_string(),
            )),
            CpuBuffer::Borrowed { .. } => Err(Error::InvalidArg(
                "cannot mutate borrowed CPU buffer".to_string(),
            )),
        }
    }

    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_pinned(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            matches!(self, CpuBuffer::Pinned(_))
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }
}

#[derive(Clone)]
pub enum Storage {
    Cpu(Arc<CpuBuffer>),
    #[cfg(feature = "cuda")]
    Cuda(Arc<CudaBuffer>),
}

impl Storage {
    pub fn device(&self) -> Device {
        match self {
            Storage::Cpu(_) => Device::Cpu,
            #[cfg(feature = "cuda")]
            Storage::Cuda(buf) => Device::Cuda(Arc::clone(buf.ctx())),
        }
    }
}
