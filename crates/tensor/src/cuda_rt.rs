use std::any::Any;
use std::ffi::{CStr, c_char, c_void};
use std::sync::Arc;

use crate::error::{Error, Result};

unsafe extern "C" {
    fn anima_rt_device_count(out_count: *mut i32) -> i32;
    fn anima_rt_set_device(ordinal: i32) -> i32;

    fn anima_rt_stream_create(out_stream: *mut *mut c_void) -> i32;
    fn anima_rt_stream_destroy(stream: *mut c_void) -> i32;
    fn anima_rt_stream_sync(stream: *mut c_void) -> i32;

    fn anima_rt_event_create(out_event: *mut *mut c_void) -> i32;
    fn anima_rt_event_destroy(event: *mut c_void) -> i32;
    fn anima_rt_event_record(event: *mut c_void, stream: *mut c_void) -> i32;
    fn anima_rt_stream_wait_event(stream: *mut c_void, event: *mut c_void) -> i32;

    fn anima_rt_malloc_async(out_ptr: *mut *mut c_void, bytes: usize, stream: *mut c_void) -> i32;
    fn anima_rt_free_async(ptr: *mut c_void, stream: *mut c_void) -> i32;
    fn anima_rt_memset_async(
        dst_dev: *mut c_void,
        value: i32,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;

    fn anima_rt_malloc_host(out_ptr: *mut *mut c_void, bytes: usize) -> i32;
    fn anima_rt_free_host(ptr: *mut c_void) -> i32;

    fn anima_rt_memcpy_h2d_async(
        dst_dev: *mut c_void,
        src_host: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    fn anima_rt_memcpy_d2h_async(
        dst_host: *mut c_void,
        src_dev: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    fn anima_rt_memcpy_dtod_async(
        dst_dev: *mut c_void,
        src_dev: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;

    fn anima_rt_mem_info(free_bytes: *mut usize, total_bytes: *mut usize) -> i32;
    fn anima_rt_mempool_trim(ordinal: i32, min_bytes_to_keep: usize) -> i32;
    fn anima_rt_mempool_set_threshold(ordinal: i32, threshold: u64) -> i32;
    fn anima_rt_mempool_stats(ordinal: i32, out_used: *mut u64, out_reserved: *mut u64) -> i32;

    fn anima_rt_error_string(code: i32) -> *const c_char;
}

fn cuda_err(op: &'static str, code: i32) -> Error {
    // SAFETY: `anima_rt_error_string` forwards to `cudaGetErrorString`, which returns a static NUL-terminated string.
    let ptr = unsafe { anima_rt_error_string(code) };
    let msg = if ptr.is_null() {
        "unknown CUDA error".to_string()
    } else {
        // SAFETY: `ptr` is non-null and points to a valid static C string from CUDA runtime.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    };
    Error::Cuda { op, code, msg }
}

fn check_cuda(op: &'static str, code: i32) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(cuda_err(op, code))
    }
}

pub struct CudaEvent {
    raw: *mut c_void,
}

// SAFETY: CUDA event handles are opaque driver objects safe to transfer between threads.
unsafe impl Send for CudaEvent {}
// SAFETY: Concurrent use of a CUDA event across streams/threads is synchronized by the CUDA driver.
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    pub fn new() -> Result<Self> {
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: `raw` is a valid stack out-pointer for `cudaEventCreateWithFlags`.
        let rc = unsafe { anima_rt_event_create(&mut raw) };
        check_cuda("anima_rt_event_create", rc)?;
        Ok(Self { raw })
    }

    pub fn raw(&self) -> *mut c_void {
        self.raw
    }

    /// # Safety
    /// `stream` must be a valid CUDA stream handle (or null for default stream) on the current device.
    pub unsafe fn record(&self, stream: *mut c_void) -> Result<()> {
        // SAFETY: Caller guarantees `stream` is valid; `self.raw` is a live event owned by `self`.
        let rc = unsafe { anima_rt_event_record(self.raw, stream) };
        check_cuda("anima_rt_event_record", rc)
    }

    /// # Safety
    /// `stream` must be a valid CUDA stream handle (or null for default stream) on the current device.
    pub unsafe fn wait_on(&self, stream: *mut c_void) -> Result<()> {
        // SAFETY: Caller guarantees `stream` is valid; `self.raw` is a live event owned by `self`.
        let rc = unsafe { anima_rt_stream_wait_event(stream, self.raw) };
        check_cuda("anima_rt_stream_wait_event", rc)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` is a live event exclusively owned by `self` and destroyed once.
            let _ = unsafe { anima_rt_event_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

pub struct CudaContext {
    ordinal: i32,
    compute_stream: *mut c_void,
    copy_stream: *mut c_void,
    copy_done_event: CudaEvent,
}

// SAFETY: CUDA stream/event handles are opaque pointers valid across threads once created for a device.
unsafe impl Send for CudaContext {}
// SAFETY: Operations submitted to CUDA streams are thread-safe in the CUDA runtime API.
unsafe impl Sync for CudaContext {}

impl CudaContext {
    pub fn device_count() -> Result<usize> {
        let mut count: i32 = 0;
        // SAFETY: `count` is a valid stack out-pointer.
        let rc = unsafe { anima_rt_device_count(&mut count) };
        check_cuda("anima_rt_device_count", rc)?;
        Ok(count.max(0) as usize)
    }

    pub fn new(ordinal: usize) -> Result<Arc<Self>> {
        let ordinal_i32 = i32::try_from(ordinal)
            .map_err(|_| Error::InvalidArg(format!("CUDA device ordinal overflow: {ordinal}")))?;
        // SAFETY: `ordinal_i32` is validated to fit in `i32`; CUDA validates device range.
        let rc = unsafe { anima_rt_set_device(ordinal_i32) };
        check_cuda("anima_rt_set_device", rc)?;

        let mut compute_stream: *mut c_void = std::ptr::null_mut();
        // SAFETY: `compute_stream` is a valid stack out-pointer.
        let rc = unsafe { anima_rt_stream_create(&mut compute_stream) };
        check_cuda("anima_rt_stream_create(compute)", rc)?;

        let mut copy_stream: *mut c_void = std::ptr::null_mut();
        // SAFETY: `copy_stream` is a valid stack out-pointer.
        let rc = unsafe { anima_rt_stream_create(&mut copy_stream) };
        if rc != 0 {
            // SAFETY: `compute_stream` was just created above and has no pending references.
            let _ = unsafe { anima_rt_stream_destroy(compute_stream) };
            return Err(cuda_err("anima_rt_stream_create(copy)", rc));
        }

        let copy_done_event = match CudaEvent::new() {
            Ok(ev) => ev,
            Err(e) => {
                // SAFETY: Both streams were created in this function and are destroyed before returning error.
                unsafe {
                    let _ = anima_rt_stream_destroy(copy_stream);
                    let _ = anima_rt_stream_destroy(compute_stream);
                }
                return Err(e);
            }
        };

        Ok(Arc::new(Self {
            ordinal: ordinal_i32,
            compute_stream,
            copy_stream,
            copy_done_event,
        }))
    }

    pub fn ordinal(&self) -> usize {
        self.ordinal as usize
    }

    pub fn compute_stream(&self) -> *mut c_void {
        self.compute_stream
    }

    pub fn copy_stream(&self) -> *mut c_void {
        self.copy_stream
    }

    pub fn sync_compute(&self) -> Result<()> {
        // SAFETY: `self.compute_stream` is a live stream owned by `self`.
        let rc = unsafe { anima_rt_stream_sync(self.compute_stream) };
        check_cuda("anima_rt_stream_sync(compute)", rc)
    }

    pub fn sync_copy(&self) -> Result<()> {
        // SAFETY: `self.copy_stream` is a live stream owned by `self`.
        let rc = unsafe { anima_rt_stream_sync(self.copy_stream) };
        check_cuda("anima_rt_stream_sync(copy)", rc)
    }

    pub fn copy_commit(&self) -> Result<()> {
        // SAFETY: `self.copy_stream` is owned by `self` and valid on `self.ordinal`.
        unsafe { self.copy_done_event.record(self.copy_stream) }
    }

    pub fn compute_wait_copy(&self) -> Result<()> {
        // SAFETY: `self.compute_stream` is owned by `self` and valid on `self.ordinal`.
        unsafe { self.copy_done_event.wait_on(self.compute_stream) }
    }

    pub fn alloc_async(&self, bytes: usize) -> Result<*mut c_void> {
        if bytes == 0 {
            return Ok(std::ptr::null_mut());
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `ptr` is a valid out-pointer and `self.compute_stream` is live.
        let rc = unsafe { anima_rt_malloc_async(&mut ptr, bytes, self.compute_stream) };
        check_cuda("anima_rt_malloc_async", rc)?;
        Ok(ptr)
    }

    /// # Safety
    /// `ptr` must be null or a device pointer previously allocated by `alloc_async` on this device
    /// that will no longer be accessed after stream ordering.
    // SAFETY: Enforced by caller preconditions documented in `# Safety`.
    pub unsafe fn free_async(&self, ptr: *mut c_void) -> Result<()> {
        if ptr.is_null() {
            return Ok(());
        }
        // SAFETY: Caller guarantees `ptr` is an owned device allocation; `self.compute_stream` is live.
        let rc = unsafe { anima_rt_free_async(ptr, self.compute_stream) };
        check_cuda("anima_rt_free_async", rc)
    }

    /// # Safety
    /// `dst_dev` must point to at least `bytes` writable device memory on this device.
    // SAFETY: Enforced by caller preconditions documented in `# Safety`.
    pub unsafe fn memset_async(
        &self,
        dst_dev: *mut c_void,
        value: i32,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees `dst_dev` spans `bytes` valid writable device bytes.
        let rc = unsafe { anima_rt_memset_async(dst_dev, value, bytes, self.compute_stream) };
        check_cuda("anima_rt_memset_async", rc)
    }

    /// # Safety
    /// `dst_dev` must span `bytes` writable device bytes and `src_host` must span `bytes` readable
    /// host bytes that remain valid until the transfer completes.
    // SAFETY: Enforced by caller preconditions documented in `# Safety`.
    pub unsafe fn memcpy_h2d_async(
        &self,
        dst_dev: *mut c_void,
        src_host: *const c_void,
        bytes: usize,
        on_copy_stream: bool,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let stream = if on_copy_stream {
            self.copy_stream
        } else {
            self.compute_stream
        };
        // SAFETY: Caller guarantees buffer validity and lifetime; `stream` is owned by `self`.
        let rc = unsafe { anima_rt_memcpy_h2d_async(dst_dev, src_host, bytes, stream) };
        check_cuda("anima_rt_memcpy_h2d_async", rc)
    }

    /// # Safety
    /// `dst_host` must span `bytes` writable host bytes and `src_dev` must span `bytes` readable
    /// device bytes that remain valid until the transfer completes.
    // SAFETY: Enforced by caller preconditions documented in `# Safety`.
    pub unsafe fn memcpy_d2h_async(
        &self,
        dst_host: *mut c_void,
        src_dev: *const c_void,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let rc = {
            // SAFETY: Caller guarantees buffer validity and lifetime; `self.compute_stream` is owned by `self`.
            unsafe { anima_rt_memcpy_d2h_async(dst_host, src_dev, bytes, self.compute_stream) }
        };
        check_cuda("anima_rt_memcpy_d2h_async", rc)
    }

    /// # Safety
    /// `dst_dev` and `src_dev` must each span at least `bytes` valid device bytes.
    // SAFETY: Enforced by caller preconditions documented in `# Safety`.
    pub unsafe fn memcpy_dtod_async(
        &self,
        dst_dev: *mut c_void,
        src_dev: *const c_void,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let rc = {
            // SAFETY: Caller guarantees both device ranges are valid for `bytes`; `self.compute_stream` is live.
            unsafe { anima_rt_memcpy_dtod_async(dst_dev, src_dev, bytes, self.compute_stream) }
        };
        check_cuda("anima_rt_memcpy_dtod_async", rc)
    }

    /// # Safety
    /// `dst_dev` and `src_dev` must each span at least `bytes` valid device bytes,
    /// and `stream` must be a valid CUDA stream handle.
    // SAFETY: Enforced by caller preconditions documented in `# Safety`.
    #[cfg(feature = "candle-cuda")]
    pub(crate) unsafe fn memcpy_dtod_on_stream(
        dst_dev: *mut c_void,
        src_dev: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: Caller guarantees both device ranges are valid for `bytes` and `stream` is valid.
        let rc = unsafe { anima_rt_memcpy_dtod_async(dst_dev, src_dev, bytes, stream) };
        check_cuda("anima_rt_memcpy_dtod_async", rc)
    }

    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let mut free_bytes: usize = 0;
        let mut total_bytes: usize = 0;
        // SAFETY: Both output pointers are valid stack locations.
        let rc = unsafe { anima_rt_mem_info(&mut free_bytes, &mut total_bytes) };
        check_cuda("anima_rt_mem_info", rc)?;
        Ok((free_bytes, total_bytes))
    }

    pub fn mempool_trim(&self, min_bytes_to_keep: usize) -> Result<()> {
        // SAFETY: `self.ordinal` is a valid device ordinal initialized by `CudaContext::new`.
        let rc = unsafe { anima_rt_mempool_trim(self.ordinal, min_bytes_to_keep) };
        check_cuda("anima_rt_mempool_trim", rc)
    }

    pub fn mempool_set_threshold(&self, threshold: u64) -> Result<()> {
        // SAFETY: `self.ordinal` is a valid device ordinal initialized by `CudaContext::new`.
        let rc = unsafe { anima_rt_mempool_set_threshold(self.ordinal, threshold) };
        check_cuda("anima_rt_mempool_set_threshold", rc)
    }

    pub fn mempool_stats(&self) -> Result<(u64, u64)> {
        let mut used: u64 = 0;
        let mut reserved: u64 = 0;
        // SAFETY: Both output pointers are valid stack locations and `self.ordinal` is valid.
        let rc = unsafe { anima_rt_mempool_stats(self.ordinal, &mut used, &mut reserved) };
        check_cuda("anima_rt_mempool_stats", rc)?;
        Ok((used, reserved))
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        // SAFETY: Both streams are exclusively owned by `self` and destroyed once after synchronization.
        unsafe {
            if !self.copy_stream.is_null() {
                let _ = anima_rt_stream_sync(self.copy_stream);
                let _ = anima_rt_stream_destroy(self.copy_stream);
                self.copy_stream = std::ptr::null_mut();
            }
            if !self.compute_stream.is_null() {
                let _ = anima_rt_stream_sync(self.compute_stream);
                let _ = anima_rt_stream_destroy(self.compute_stream);
                self.compute_stream = std::ptr::null_mut();
            }
        }
    }
}

pub enum CudaBuffer {
    Owned {
        ptr: *mut c_void,
        bytes: usize,
        ctx: Arc<CudaContext>,
    },
    Borrowed {
        ptr: *mut c_void,
        bytes: usize,
        ctx: Arc<CudaContext>,
        _owner: Arc<dyn Any + Send + Sync>,
    },
}

// SAFETY: Device pointers in `CudaBuffer` represent GPU memory not tied to a single host thread.
unsafe impl Send for CudaBuffer {}
// SAFETY: Shared read access to an immutable `CudaBuffer` is thread-safe; mutable access is validated uniquely.
unsafe impl Sync for CudaBuffer {}

impl CudaBuffer {
    pub fn alloc(ctx: &Arc<CudaContext>, bytes: usize) -> Result<Self> {
        let ptr = ctx.alloc_async(bytes)?;
        Ok(Self::Owned {
            ptr,
            bytes,
            ctx: Arc::clone(ctx),
        })
    }

    /// # Safety
    /// `ptr` must be null (if `bytes == 0`) or an owned CUDA allocation of at least `bytes` bytes
    /// on `ctx`'s device that can be freed via `cudaFreeAsync` on `ctx.compute_stream()`.
    // SAFETY: Enforced by caller preconditions documented in `# Safety`.
    pub unsafe fn from_raw_owned(ctx: Arc<CudaContext>, ptr: *mut c_void, bytes: usize) -> Self {
        Self::Owned { ptr, bytes, ctx }
    }

    /// # Safety
    /// `ptr` must remain valid for at least `bytes` bytes on `ctx`'s device for as long as `owner` lives.
    // SAFETY: Enforced by caller preconditions documented in `# Safety`.
    pub unsafe fn from_raw_borrowed(
        ctx: Arc<CudaContext>,
        ptr: *mut c_void,
        bytes: usize,
        owner: Arc<dyn Any + Send + Sync>,
    ) -> Self {
        Self::Borrowed {
            ptr,
            bytes,
            ctx,
            _owner: owner,
        }
    }

    pub fn as_ptr(&self) -> *const c_void {
        match self {
            Self::Owned { ptr, .. } | Self::Borrowed { ptr, .. } => *ptr as *const c_void,
        }
    }

    pub fn as_mut_ptr(&self) -> Result<*mut c_void> {
        match self {
            Self::Owned { ptr, .. } | Self::Borrowed { ptr, .. } => Ok(*ptr),
        }
    }

    pub fn bytes(&self) -> usize {
        match self {
            Self::Owned { bytes, .. } | Self::Borrowed { bytes, .. } => *bytes,
        }
    }

    pub fn ctx(&self) -> &Arc<CudaContext> {
        match self {
            Self::Owned { ctx, .. } | Self::Borrowed { ctx, .. } => ctx,
        }
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if let Self::Owned { ptr, ctx, .. } = self
            && !ptr.is_null()
        {
            // SAFETY: `ptr` was allocated via `ctx.alloc_async` or passed via `from_raw_owned` and is freed once.
            let _ = unsafe { ctx.free_async(*ptr) };
            *ptr = std::ptr::null_mut();
        }
    }
}

pub struct PinnedHostBuffer {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: Page-locked host allocations from `cudaMallocHost` are safe to send between threads.
unsafe impl Send for PinnedHostBuffer {}
// SAFETY: Shared immutable references to pinned host memory are safe across threads.
unsafe impl Sync for PinnedHostBuffer {}

impl PinnedHostBuffer {
    pub fn new(len: usize) -> Result<Self> {
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len: 0,
            });
        }
        let mut raw: *mut c_void = std::ptr::null_mut();
        // SAFETY: `raw` is a valid stack out-pointer for `cudaMallocHost`.
        let rc = unsafe { anima_rt_malloc_host(&mut raw, len) };
        check_cuda("anima_rt_malloc_host", rc)?;
        Ok(Self {
            ptr: raw as *mut u8,
            len,
        })
    }

    pub fn new_zeroed(len: usize) -> Result<Self> {
        let mut buf = Self::new(len)?;
        if !buf.ptr.is_null() && buf.len > 0 {
            // SAFETY: `buf.ptr` is a freshly allocated writable buffer of `buf.len` bytes.
            unsafe { std::ptr::write_bytes(buf.ptr, 0, buf.len) };
        }
        buf.len = len;
        Ok(buf)
    }

    pub fn from_slice(src: &[u8]) -> Result<Self> {
        let mut buf = Self::new(src.len())?;
        if !src.is_empty() {
            // SAFETY: Both pointers are valid, non-overlapping, and span `src.len()` bytes.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), buf.as_mut_ptr(), src.len()) };
        }
        Ok(buf)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr as *const u8
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 || self.ptr.is_null() {
            return &[];
        }
        // SAFETY: `self.ptr` points to `self.len` initialized readable bytes (zeroed or copied on creation).
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 || self.ptr.is_null() {
            return &mut [];
        }
        // SAFETY: `&mut self` grants unique access to `self.len` writable bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was returned by `anima_rt_malloc_host` and is freed once.
            let _ = unsafe { anima_rt_free_host(self.ptr as *mut c_void) };
            self.ptr = std::ptr::null_mut();
        }
    }
}
