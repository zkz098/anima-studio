use std::any::Any;
use std::sync::Arc;

#[cfg(feature = "cuda")]
use crate::cuda_rt::{CudaBuffer, PinnedHostBuffer};
use crate::device::Device;

pub enum CpuBuffer {
    Owned(Vec<u8>),
    #[cfg(feature = "cuda")]
    Pinned(PinnedHostBuffer),
    Borrowed {
        ptr: *const u8,
        len: usize,
        _owner: Arc<dyn Any + Send + Sync>,
    },
}

// SAFETY: `CpuBuffer::Borrowed` stores an immutable host pointer kept alive by `_owner: Arc<dyn Any + Send + Sync>`.
unsafe impl Send for CpuBuffer {}
// SAFETY: Shared immutable access to `CpuBuffer` bytes is safe across threads.
unsafe impl Sync for CpuBuffer {}

impl CpuBuffer {
    pub fn as_slice(&self) -> &[u8] {
        match self {
            CpuBuffer::Owned(v) => v.as_slice(),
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
