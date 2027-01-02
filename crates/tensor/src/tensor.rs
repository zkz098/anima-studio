use std::any::Any;
#[cfg(feature = "cuda")]
use std::ffi::c_void;
use std::sync::Arc;

#[cfg(feature = "cuda")]
use crate::cuda_rt::{CudaBuffer, CudaContext, PinnedHostBuffer};
use crate::device::Device;
use crate::dtype::{DType, PodElement};
use crate::error::{Error, Result};
use crate::shape::{Layout, Shape};
use crate::storage::{CpuBuffer, Storage};

#[derive(Clone)]
pub struct Tensor {
    pub(crate) storage: Storage,
    pub(crate) layout: Layout,
    pub(crate) dtype: DType,
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Tensor(dims={:?}, dtype={}, device={:?})",
            self.dims(),
            self.dtype.name(),
            self.device()
        )
    }
}

impl Tensor {
    pub fn from_parts(storage: Storage, layout: Layout, dtype: DType) -> Self {
        Self {
            storage,
            layout,
            dtype,
        }
    }

    pub fn zeros<S: Into<Shape>>(shape: S, dtype: DType, device: &Device) -> Result<Self> {
        let shape = shape.into();
        let nbytes = dtype.byte_len(shape.elem_count());
        let layout = Layout::contiguous(shape);
        match device {
            Device::Cpu => Ok(Self {
                storage: Storage::Cpu(Arc::new(CpuBuffer::from_vec(vec![0u8; nbytes]))),
                layout,
                dtype,
            }),
            #[cfg(feature = "cuda")]
            Device::Cuda(ctx) => {
                let buf = CudaBuffer::alloc(ctx, nbytes)?;
                if nbytes > 0 {
                    // SAFETY: `buf` is a freshly allocated writable device buffer of `nbytes` bytes.
                    unsafe { ctx.memset_async(buf.as_mut_ptr()?, 0, nbytes)? };
                }
                Ok(Self {
                    storage: Storage::Cuda(Arc::new(buf)),
                    layout,
                    dtype,
                })
            }
        }
    }

    #[cfg(feature = "cuda")]
    pub fn zeros_pinned<S: Into<Shape>>(shape: S, dtype: DType) -> Result<Self> {
        let shape = shape.into();
        let nbytes = dtype.byte_len(shape.elem_count());
        let layout = Layout::contiguous(shape);
        let pinned = PinnedHostBuffer::new_zeroed(nbytes)?;
        Ok(Self {
            storage: Storage::Cpu(Arc::new(CpuBuffer::Pinned(pinned))),
            layout,
            dtype,
        })
    }

    pub fn from_bytes<S: Into<Shape>>(
        data: Vec<u8>,
        shape: S,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let shape = shape.into();
        let expected = dtype.byte_len(shape.elem_count());
        if data.len() != expected {
            return Err(Error::InvalidArg(format!(
                "byte length mismatch: got {}, expected {expected} for shape {:?} ({})",
                data.len(),
                shape.dims(),
                dtype.name()
            )));
        }
        let cpu = Self {
            storage: Storage::Cpu(Arc::new(CpuBuffer::from_vec(data))),
            layout: Layout::contiguous(shape),
            dtype,
        };
        match device {
            Device::Cpu => Ok(cpu),
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => cpu.to_device(device),
        }
    }

    pub fn from_slice<T: PodElement, S: Into<Shape>>(
        data: &[T],
        shape: S,
        device: &Device,
    ) -> Result<Self> {
        let shape = shape.into();
        if data.len() != shape.elem_count() {
            return Err(Error::ShapeMismatch(format!(
                "slice len {} != shape {:?} elem_count {}",
                data.len(),
                shape.dims(),
                shape.elem_count()
            )));
        }
        let byte_len = std::mem::size_of_val(data);
        // SAFETY: `T: PodElement` is Copy + 'static with no padding invariants violated by reading raw bytes.
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, byte_len) };
        Self::from_bytes(bytes.to_vec(), shape, T::DTYPE, device)
    }

    /// # Safety
    /// `ptr` must be null (if `capacity_bytes == 0`) or an owned CUDA allocation covering at least
    /// `capacity_bytes.max(dtype.byte_len(shape.elem_count()))` bytes on `ctx`'s device that can be
    /// freed with `cudaFreeAsync`.
    // SAFETY: Enforced by caller preconditions documented in `# Safety`.
    #[cfg(feature = "cuda")]
    pub unsafe fn from_raw_cuda_owned_with_capacity<S: Into<Shape>>(
        ctx: Arc<CudaContext>,
        ptr: *mut c_void,
        shape: S,
        dtype: DType,
        capacity_bytes: usize,
    ) -> Self {
        let shape = shape.into();
        let nbytes = capacity_bytes.max(dtype.byte_len(shape.elem_count()));
        // SAFETY: Caller guarantees `ptr` is an owned device allocation of at least `nbytes` bytes on `ctx`.
        let buf = unsafe { CudaBuffer::from_raw_owned(ctx, ptr, nbytes) };
        Self {
            storage: Storage::Cuda(Arc::new(buf)),
            layout: Layout::contiguous(shape),
            dtype,
        }
    }

    /// # Safety
    /// `ptr` must be null (if `elem_count == 0`) or an owned CUDA allocation covering the tensor's
    /// byte length on `ctx`'s device that can be freed with `cudaFreeAsync`.
    // SAFETY: Enforced by caller preconditions documented in `# Safety`.
    #[cfg(feature = "cuda")]
    pub unsafe fn from_raw_cuda_owned<S: Into<Shape>>(
        ctx: Arc<CudaContext>,
        ptr: *mut c_void,
        shape: S,
        dtype: DType,
    ) -> Self {
        let shape = shape.into();
        let nbytes = dtype.byte_len(shape.elem_count());
        // SAFETY: Caller guarantees `ptr` is an owned device allocation of `nbytes` bytes on `ctx`.
        unsafe { Self::from_raw_cuda_owned_with_capacity(ctx, ptr, shape, dtype, nbytes) }
    }

    /// # Safety
    /// `ptr` must remain valid on `ctx`'s device for the layout's full span while `owner` lives.
    // SAFETY: Enforced by caller preconditions documented in `# Safety`.
    #[cfg(feature = "cuda")]
    pub unsafe fn from_raw_cuda_borrowed(
        ctx: Arc<CudaContext>,
        ptr: *mut c_void,
        layout: Layout,
        dtype: DType,
        bytes: usize,
        owner: Arc<dyn Any + Send + Sync>,
    ) -> Self {
        // SAFETY: Caller guarantees `ptr` stays valid for `bytes` while `owner` lives.
        let buf = unsafe { CudaBuffer::from_raw_borrowed(ctx, ptr, bytes, owner) };
        Self {
            storage: Storage::Cuda(Arc::new(buf)),
            layout,
            dtype,
        }
    }

    /// # Safety
    /// `ptr` must remain valid on the host for `len` bytes while `owner` lives.
    // SAFETY: Enforced by caller preconditions documented in `# Safety`.
    pub unsafe fn from_raw_cpu_borrowed(
        ptr: *const u8,
        len: usize,
        layout: Layout,
        dtype: DType,
        owner: Arc<dyn Any + Send + Sync>,
    ) -> Self {
        Self {
            storage: Storage::Cpu(Arc::new(CpuBuffer::Borrowed {
                ptr,
                len,
                _owner: owner,
            })),
            layout,
            dtype,
        }
    }

    pub fn shape(&self) -> &Shape {
        self.layout.shape()
    }

    pub fn dims(&self) -> &[usize] {
        self.layout.dims()
    }

    pub fn rank(&self) -> usize {
        self.layout.shape().rank()
    }

    pub fn elem_count(&self) -> usize {
        self.layout.shape().elem_count()
    }

    pub fn nbytes(&self) -> usize {
        self.dtype.byte_len(self.elem_count())
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn device(&self) -> Device {
        self.storage.device()
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn storage(&self) -> &Storage {
        &self.storage
    }

    pub fn is_contiguous(&self) -> bool {
        self.layout.is_contiguous()
    }

    pub fn is_pinned(&self) -> bool {
        match &self.storage {
            Storage::Cpu(buf) => buf.is_pinned(),
            #[cfg(feature = "cuda")]
            Storage::Cuda(_) => false,
        }
    }

    pub fn dims1(&self) -> Result<usize> {
        self.layout.shape().dims1()
    }

    pub fn dims2(&self) -> Result<(usize, usize)> {
        self.layout.shape().dims2()
    }

    pub fn dims3(&self) -> Result<(usize, usize, usize)> {
        self.layout.shape().dims3()
    }

    pub fn dims4(&self) -> Result<(usize, usize, usize, usize)> {
        self.layout.shape().dims4()
    }

    pub fn dims5(&self) -> Result<(usize, usize, usize, usize, usize)> {
        self.layout.shape().dims5()
    }

    pub fn reshape<S: Into<Shape>>(&self, new_shape: S) -> Result<Self> {
        Ok(Self {
            storage: self.storage.clone(),
            layout: self.layout.reshape(new_shape.into())?,
            dtype: self.dtype,
        })
    }

    pub fn transpose(&self, d1: usize, d2: usize) -> Result<Self> {
        Ok(Self {
            storage: self.storage.clone(),
            layout: self.layout.transpose(d1, d2)?,
            dtype: self.dtype,
        })
    }

    pub fn permute(&self, order: &[usize]) -> Result<Self> {
        Ok(Self {
            storage: self.storage.clone(),
            layout: self.layout.permute(order)?,
            dtype: self.dtype,
        })
    }

    pub fn narrow(&self, dim: usize, start: usize, len: usize) -> Result<Self> {
        Ok(Self {
            storage: self.storage.clone(),
            layout: self.layout.narrow(dim, start, len)?,
            dtype: self.dtype,
        })
    }

    pub fn unsqueeze(&self, dim: usize) -> Result<Self> {
        Ok(Self {
            storage: self.storage.clone(),
            layout: self.layout.unsqueeze(dim)?,
            dtype: self.dtype,
        })
    }

    pub fn squeeze(&self, dim: usize) -> Result<Self> {
        Ok(Self {
            storage: self.storage.clone(),
            layout: self.layout.squeeze(dim)?,
            dtype: self.dtype,
        })
    }

    pub fn flatten_all(&self) -> Result<Self> {
        Ok(Self {
            storage: self.storage.clone(),
            layout: self.layout.flatten_all()?,
            dtype: self.dtype,
        })
    }

    pub fn offset_bytes(&self) -> Result<usize> {
        let elem_bytes = self.dtype.size_in_bytes().ok_or_else(|| {
            Error::Unsupported(format!(
                "sub-byte dtype {} cannot compute byte offset directly",
                self.dtype.name()
            ))
        })?;
        Ok(self.layout.offset_elems() * elem_bytes)
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_ptr(&self) -> Result<*const c_void> {
        let Storage::Cuda(buf) = &self.storage else {
            return Err(Error::DeviceMismatch("tensor is not on CUDA".to_string()));
        };
        let off = self.offset_bytes()?;
        let base = buf.as_ptr() as *const u8;
        if base.is_null() {
            return Ok(std::ptr::null());
        }
        // SAFETY: `off` is within the bounds of `buf` as enforced by `Layout::narrow` / constructors.
        Ok(unsafe { base.add(off) } as *const c_void)
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_mut_ptr(&self) -> Result<*mut c_void> {
        let Storage::Cuda(buf) = &self.storage else {
            return Err(Error::DeviceMismatch("tensor is not on CUDA".to_string()));
        };
        let off = self.offset_bytes()?;
        let base = buf.as_mut_ptr()? as *mut u8;
        if base.is_null() {
            return Ok(std::ptr::null_mut());
        }
        // SAFETY: `off` is within the bounds of `buf` as enforced by `Layout::narrow` / constructors.
        Ok(unsafe { base.add(off) } as *mut c_void)
    }

    pub fn host_bytes(&self) -> Result<&[u8]> {
        #[cfg(feature = "cuda")]
        let Storage::Cpu(buf) = &self.storage else {
            return Err(Error::DeviceMismatch("tensor is not on CPU".to_string()));
        };
        #[cfg(not(feature = "cuda"))]
        let Storage::Cpu(buf) = &self.storage;
        if !self.is_contiguous() {
            return Err(Error::InvalidArg(
                "host_bytes requires a contiguous tensor".to_string(),
            ));
        }
        let off = if self.layout.offset_elems() == 0 {
            0
        } else {
            self.offset_bytes()?
        };
        let len = self.nbytes();
        let all = buf.as_slice();
        if off.saturating_add(len) > all.len() {
            return Err(Error::InvalidArg(format!(
                "view [{off}..{}] exceeds CPU storage len {}",
                off.saturating_add(len),
                all.len()
            )));
        }
        Ok(&all[off..off + len])
    }

    pub fn host_ptr(&self) -> Result<*const u8> {
        Ok(self.host_bytes()?.as_ptr())
    }

    /// Returns a mutable byte slice over a contiguous owned CPU tensor view.
    ///
    /// # Safety
    /// Caller must ensure no other reference or thread concurrently reads or writes the
    /// underlying storage bytes for the lifetime of the returned slice.
    // SAFETY: Enforced by caller preconditions documented in `# Safety`.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn host_bytes_mut(&self) -> Result<&mut [u8]> {
        #[cfg(feature = "cuda")]
        let Storage::Cpu(buf) = &self.storage else {
            return Err(Error::DeviceMismatch("tensor is not on CPU".to_string()));
        };
        #[cfg(not(feature = "cuda"))]
        let Storage::Cpu(buf) = &self.storage;
        if !self.is_contiguous() {
            return Err(Error::InvalidArg(
                "host_bytes_mut requires a contiguous tensor".to_string(),
            ));
        }
        let off = if self.layout.offset_elems() == 0 {
            0
        } else {
            self.offset_bytes()?
        };
        let len = self.nbytes();
        let all_len = buf.len();
        if off.saturating_add(len) > all_len {
            return Err(Error::InvalidArg(format!(
                "view [{off}..{}] exceeds CPU storage len {all_len}",
                off.saturating_add(len),
            )));
        }
        let base = buf.as_mut_ptr()?;
        if len == 0 {
            return Ok(&mut []);
        }
        // SAFETY: Bounds `[off..off + len]` are validated against `all_len`, `base` points to
        // an owned writable heap allocation, and caller guarantees exclusive access.
        Ok(unsafe { std::slice::from_raw_parts_mut(base.add(off), len) })
    }

    pub fn cpu_contiguous_bytes(&self) -> Result<Vec<u8>> {
        #[cfg(feature = "cuda")]
        let Storage::Cpu(buf) = &self.storage else {
            return Err(Error::DeviceMismatch("tensor is not on CPU".to_string()));
        };
        #[cfg(not(feature = "cuda"))]
        let Storage::Cpu(buf) = &self.storage;
        if self.is_contiguous() {
            return Ok(self.host_bytes()?.to_vec());
        }
        let elem_bytes = self.dtype.size_in_bytes().ok_or_else(|| {
            Error::Unsupported(format!(
                "non-contiguous materialization unsupported for {}",
                self.dtype.name()
            ))
        })?;
        let src = buf.as_slice();
        let dims = self.layout.dims();
        let strides = self.layout.strides();
        let total = self.elem_count();
        let mut out = vec![0u8; total * elem_bytes];
        let mut idx = vec![0usize; dims.len()];
        for out_i in 0..total {
            let mut src_elem = self.layout.offset_elems();
            for (d, &c) in idx.iter().enumerate() {
                src_elem += c * strides[d];
            }
            let s = src_elem * elem_bytes;
            let d = out_i * elem_bytes;
            out[d..d + elem_bytes].copy_from_slice(&src[s..s + elem_bytes]);
            for dim in (0..dims.len()).rev() {
                idx[dim] += 1;
                if idx[dim] < dims[dim] {
                    break;
                }
                idx[dim] = 0;
            }
        }
        Ok(out)
    }

    pub fn to_pinned(&self) -> Result<Self> {
        #[cfg(not(feature = "cuda"))]
        {
            Err(Error::Unsupported(
                "to_pinned requires the cuda feature".to_string(),
            ))
        }
        #[cfg(feature = "cuda")]
        {
            if self.is_pinned() && self.is_contiguous() {
                return Ok(self.clone());
            }
            let bytes = match &self.storage {
                Storage::Cpu(_) => self.cpu_contiguous_bytes()?,
                Storage::Cuda(buf) => {
                    if !self.is_contiguous() {
                        return Err(Error::InvalidArg(
                            "to_pinned on CUDA requires a contiguous tensor".to_string(),
                        ));
                    }
                    let nbytes = self.nbytes();
                    let mut pinned = PinnedHostBuffer::new(nbytes)?;
                    if nbytes > 0 {
                        let ctx = buf.ctx();
                        let src_ptr = self.cuda_ptr()?;
                        // SAFETY: `pinned` is writable for `nbytes` and `src_ptr` spans `nbytes`; synced immediately below.
                        unsafe {
                            ctx.memcpy_d2h_async(
                                pinned.as_mut_ptr() as *mut c_void,
                                src_ptr,
                                nbytes,
                            )?;
                        }
                        ctx.sync_compute()?;
                    }
                    return Ok(Self {
                        storage: Storage::Cpu(Arc::new(CpuBuffer::Pinned(pinned))),
                        layout: Layout::contiguous(self.shape().clone()),
                        dtype: self.dtype,
                    });
                }
            };
            let pinned = PinnedHostBuffer::from_slice(&bytes)?;
            Ok(Self {
                storage: Storage::Cpu(Arc::new(CpuBuffer::Pinned(pinned))),
                layout: Layout::contiguous(self.shape().clone()),
                dtype: self.dtype,
            })
        }
    }

    pub fn to_device(&self, target: &Device) -> Result<Self> {
        if self.device().same_device(target) {
            return Ok(self.clone());
        }
        match (&self.storage, target) {
            (Storage::Cpu(_), Device::Cpu) => Ok(self.clone()),
            #[cfg(feature = "cuda")]
            (Storage::Cpu(cpu_buf), Device::Cuda(ctx)) => {
                let bytes = self.cpu_contiguous_bytes()?;
                let nbytes = bytes.len();
                let dst = CudaBuffer::alloc(ctx, nbytes)?;
                if nbytes > 0 {
                    // SAFETY: `dst` and `bytes` span `nbytes`. Pinned host memory requires syncing before
                    // host bytes may be reused/dropped; for pageable host memory CUDA Runtime guarantees
                    // `cudaMemcpyAsync` completes staging into its internal buffer before returning.
                    unsafe {
                        ctx.memcpy_h2d_async(
                            dst.as_mut_ptr()?,
                            bytes.as_ptr() as *const c_void,
                            nbytes,
                            false,
                        )?;
                    }
                    if cpu_buf.is_pinned() {
                        ctx.sync_compute()?;
                    }
                }
                Ok(Self {
                    storage: Storage::Cuda(Arc::new(dst)),
                    layout: Layout::contiguous(self.shape().clone()),
                    dtype: self.dtype,
                })
            }
            #[cfg(feature = "cuda")]
            (Storage::Cuda(buf), Device::Cpu) => {
                if !self.is_contiguous() {
                    return Err(Error::InvalidArg(
                        "CUDA to CPU transfer requires a contiguous tensor".to_string(),
                    ));
                }
                let nbytes = self.nbytes();
                let mut host = vec![0u8; nbytes];
                if nbytes > 0 {
                    let ctx = buf.ctx();
                    let src_ptr = self.cuda_ptr()?;
                    // SAFETY: `host` is writable for `nbytes` and `src_ptr` spans `nbytes`; synced immediately below.
                    unsafe {
                        ctx.memcpy_d2h_async(host.as_mut_ptr() as *mut c_void, src_ptr, nbytes)?;
                    }
                    ctx.sync_compute()?;
                }
                Ok(Self {
                    storage: Storage::Cpu(Arc::new(CpuBuffer::from_vec(host))),
                    layout: Layout::contiguous(self.shape().clone()),
                    dtype: self.dtype,
                })
            }
            #[cfg(feature = "cuda")]
            (Storage::Cuda(buf), Device::Cuda(target_ctx)) => {
                if !self.is_contiguous() {
                    return Err(Error::InvalidArg(
                        "CUDA D2D transfer requires a contiguous tensor".to_string(),
                    ));
                }
                let nbytes = self.nbytes();
                let dst = CudaBuffer::alloc(target_ctx, nbytes)?;
                if nbytes > 0 {
                    let src_ptr = self.cuda_ptr()?;
                    // SAFETY: Both `dst` and `src_ptr` span `nbytes` valid device bytes.
                    unsafe {
                        target_ctx.memcpy_dtod_async(dst.as_mut_ptr()?, src_ptr, nbytes)?;
                    }
                    let _ = buf;
                }
                Ok(Self {
                    storage: Storage::Cuda(Arc::new(dst)),
                    layout: Layout::contiguous(self.shape().clone()),
                    dtype: self.dtype,
                })
            }
        }
    }

    pub fn to_device_async(&self, target: &Device) -> Result<Self> {
        #[cfg(not(feature = "cuda"))]
        {
            self.to_device(target)
        }
        #[cfg(feature = "cuda")]
        {
            let Device::Cuda(ctx) = target else {
                return self.to_device(target);
            };
            let Storage::Cpu(cpu_buf) = &self.storage else {
                return self.to_device(target);
            };
            if !self.is_contiguous() {
                return Err(Error::InvalidArg(
                    "to_device_async requires a contiguous tensor".to_string(),
                ));
            }
            if !cpu_buf.is_pinned() {
                return Err(Error::InvalidArg(
                    "to_device_async requires pinned CPU storage (use to_pinned first)".to_string(),
                ));
            }
            let src_bytes = self.host_bytes()?;
            let nbytes = src_bytes.len();
            let dst = CudaBuffer::alloc(ctx, nbytes)?;
            if nbytes > 0 {
                // SAFETY: `src_bytes` is pinned and `dst` is allocated for `nbytes`.
                // Wait for caller to call `ctx.copy_commit()` and `ctx.compute_wait_copy()`.
                unsafe {
                    ctx.memcpy_h2d_async(
                        dst.as_mut_ptr()?,
                        src_bytes.as_ptr() as *const c_void,
                        nbytes,
                        true,
                    )?;
                }
            }
            Ok(Self {
                storage: Storage::Cuda(Arc::new(dst)),
                layout: Layout::contiguous(self.shape().clone()),
                dtype: self.dtype,
            })
        }
    }

    pub fn to_vec1<T: PodElement>(&self) -> Result<Vec<T>> {
        if self.dtype != T::DTYPE {
            return Err(Error::DTypeMismatch {
                expected: T::DTYPE,
                actual: self.dtype,
            });
        }
        let cpu = self.to_device(&Device::Cpu)?;
        let bytes = cpu.cpu_contiguous_bytes()?;
        let elem_size = std::mem::size_of::<T>();
        if !bytes.len().is_multiple_of(elem_size) {
            return Err(Error::InvalidArg(format!(
                "byte len {} not divisible by elem size {elem_size}",
                bytes.len()
            )));
        }
        let count = bytes.len() / elem_size;
        let mut out = Vec::<T>::with_capacity(count);
        // SAFETY: `bytes` contains `count` elements of `T: PodElement` (Copy + 'static); copying raw bytes initializes `out`.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr() as *mut u8, bytes.len());
            out.set_len(count);
        }
        Ok(out)
    }
}
