use std::ffi::c_void;

use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{CpuStorage, CudaStorage, DType, Device, Result, Shape, Storage, Tensor, bail};
use half::bf16;

use super::ffi::*;
use super::{bf16_ptr, u8_ptr};

pub struct FbCacheCondGraph {
    raw: *mut c_void,
}

// SAFETY: owns CUDA graph handles + device pointers, only used from owning thread.
unsafe impl Send for FbCacheCondGraph {}

impl Drop for FbCacheCondGraph {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` is a valid non-null conditional graph handle owned exclusively by this guard and destroyed once.
            unsafe { anima_fbcache_cond_graph_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

impl FbCacheCondGraph {
    pub fn build<FHead, FBody, FSkip, FTail>(
        device: &Device,
        s_r0: &Tensor,
        prev_r0: &Tensor,
        f_head: FHead,
        f_body: FBody,
        f_skip: FSkip,
        f_tail: FTail,
    ) -> Result<Self>
    where
        FHead: FnOnce() -> Result<()>,
        FBody: FnOnce() -> Result<()>,
        FSkip: FnOnce() -> Result<()>,
        FTail: FnOnce() -> Result<()>,
    {
        let cuda_dev = device.as_cuda_device()?;
        let _htod_guard = cuda_dev.enable_cuda_graph_htod_cache();
        let stream = cuda_dev.cuda_stream();
        let raw_stream = stream.cu_stream() as *mut c_void;

        // SAFETY: `raw_stream` is a valid CUDA stream obtained from the active `CudaDevice`.
        let rc = unsafe { anima_cuda_stream_sync(raw_stream) };
        if rc != 0 {
            bail!("anima_cuda_stream_sync failed before cond graph capture: {rc}");
        }
        let _ = cuda_mempool_trim(0);

        let mut raw_ctx: *mut c_void = std::ptr::null_mut();
        let mut head_g: *mut c_void = std::ptr::null_mut();
        let mut tail_g: *mut c_void = std::ptr::null_mut();
        let (r, h, t) = (&mut raw_ctx, &mut head_g, &mut tail_g);
        // SAFETY: Valid stack output pointers are passed to initialize a fresh conditional graph root.
        let rc = unsafe { anima_fbcache_cond_graph_create_root(r, h, t) };
        if rc != 0 || raw_ctx.is_null() {
            bail!("anima_fbcache_cond_graph_create_root failed: {rc}");
        }
        let guard = Self { raw: raw_ctx };

        let capture_into = |child: *mut c_void, f: Box<dyn FnOnce() -> Result<()>>| -> Result<()> {
            // SAFETY: `raw_stream` is a live CUDA stream and `child` is a valid graph handle created by `anima_fbcache_cond_graph_create_root`.
            let rc = unsafe { anima_fbcache_cond_graph_begin_child(raw_stream, child) };
            if rc != 0 {
                bail!("anima_fbcache_cond_graph_begin_child failed: {rc}");
            }
            let res = f();
            // SAFETY: `raw_stream` is a live CUDA stream and `child` is a valid graph handle created by `anima_fbcache_cond_graph_create_root`.
            let end_rc = unsafe { anima_fbcache_cond_graph_end_child(raw_stream) };
            if res.is_err() || end_rc != 0 {
                // Drain deferred cudarc errors (e.g. from CudaSlice::drop during invalidated capture).
                let _ = stream.context().check_err();
            }
            res?;
            if end_rc != 0 {
                bail!("anima_fbcache_cond_graph_end_child failed: {end_rc}");
            }
            Ok(())
        };

        capture_into(head_g, Box::new(f_head))?;
        capture_into(tail_g, Box::new(f_tail))?;

        let (r0_s, r0_l) = s_r0.storage_and_layout();
        let Storage::Cuda(r0_cs) = &*r0_s else {
            bail!("s_r0 must be CUDA")
        };
        let (r0_ptr, _g0) = bf16_ptr(r0_cs, r0_l, &stream)?;
        let (pr0_s, pr0_l) = prev_r0.storage_and_layout();
        let Storage::Cuda(pr0_cs) = &*pr0_s else {
            bail!("prev_r0 must be CUDA")
        };
        let (pr0_ptr, _g1) = bf16_ptr(pr0_cs, pr0_l, &stream)?;
        let r0_elems = s_r0.elem_count();

        let mut body_g: *mut c_void = std::ptr::null_mut();
        let mut skip_g: *mut c_void = std::ptr::null_mut();
        // SAFETY: `guard.raw` and child graph handles are valid and exclusively owned during topology setup and instantiation.
        let rc = unsafe {
            anima_fbcache_cond_graph_add_topology(
                guard.raw,
                head_g,
                tail_g,
                &mut body_g,
                &mut skip_g,
                r0_ptr as *const c_void,
                pr0_ptr as *const c_void,
                r0_elems,
            )
        };
        if rc != 0 {
            bail!("anima_fbcache_cond_graph_add_topology failed: {rc}");
        }

        capture_into(body_g, Box::new(f_body))?;
        capture_into(skip_g, Box::new(f_skip))?;

        // SAFETY: `guard.raw` and child graph handles are valid and exclusively owned during topology setup and instantiation.
        let rc = unsafe { anima_fbcache_cond_graph_instantiate(guard.raw) };
        if rc != 0 {
            bail!("anima_fbcache_cond_graph_instantiate failed: {rc}");
        }
        Ok(guard)
    }

    pub fn set_params(
        &self,
        device: &Device,
        eligible: bool,
        max_skips: usize,
        threshold: f32,
        reset_state: bool,
        seed_has_cache: bool,
    ) -> Result<()> {
        let cuda_dev = device.as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        // SAFETY: `self.raw` is a valid conditional graph handle and all pointer arguments are live for the duration of the call.
        let rc = unsafe {
            anima_fbcache_cond_graph_set_params(
                self.raw,
                i32::from(eligible),
                max_skips as i32,
                threshold,
                i32::from(reset_state),
                i32::from(seed_has_cache),
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_fbcache_cond_graph_set_params failed: {rc}");
        }
        Ok(())
    }

    pub fn launch(&self, device: &Device) -> Result<()> {
        let cuda_dev = device.as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        let stream_ptr = stream.cu_stream() as *mut c_void;
        // SAFETY: `self.raw` is an instantiated conditional graph handle launched on the valid owning CUDA stream.
        let rc = unsafe { anima_fbcache_cond_graph_launch(self.raw, stream_ptr) };
        if rc != 0 {
            bail!("anima_fbcache_cond_graph_launch failed: {rc}");
        }
        Ok(())
    }

    pub fn read_stats(&self, device: &Device) -> Result<(usize, usize)> {
        let cuda_dev = device.as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        let mut hits: i32 = 0;
        let mut evals: i32 = 0;
        // SAFETY: `self.raw` is a valid conditional graph handle and all pointer arguments are live for the duration of the call.
        let rc = unsafe {
            anima_fbcache_cond_graph_read_stats(
                self.raw,
                &mut hits,
                &mut evals,
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_fbcache_cond_graph_read_stats failed: {rc}");
        }
        Ok((hits.max(0) as usize, evals.max(0) as usize))
    }
}

pub struct RelL1Probe {
    raw: *mut c_void,
}

// SAFETY: Owns device + pinned-host 2-float probe buffers accessed only from owning execution thread.
unsafe impl Send for RelL1Probe {}

impl Drop for RelL1Probe {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` is a valid non-null probe handle owned exclusively by this guard and destroyed once.
            unsafe { anima_rel_l1_probe_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

impl RelL1Probe {
    pub fn new() -> Result<Self> {
        // SAFETY: Allocates a fresh device+pinned-host probe struct with no borrowed pointers.
        let raw = unsafe { anima_rel_l1_probe_create() };
        if raw.is_null() {
            bail!("anima_rel_l1_probe_create failed");
        }
        Ok(Self { raw })
    }

    pub fn record(&self, a: &Tensor, b: &Tensor) -> Result<()> {
        if a.shape() != b.shape() || a.dtype() != DType::BF16 || b.dtype() != DType::BF16 {
            bail!(
                "RelL1Probe::record requires matching BF16 shapes, got {:?}/{:?} vs {:?}/{:?}",
                a.shape(),
                a.dtype(),
                b.shape(),
                b.dtype()
            );
        }
        let n = a.elem_count();
        let (a_s, a_l) = a.storage_and_layout();
        let (b_s, b_l) = b.storage_and_layout();
        if !a_l.is_contiguous() || !b_l.is_contiguous() {
            bail!("RelL1Probe::record requires contiguous tensors");
        }
        let (Storage::Cuda(a_cs), Storage::Cuda(b_cs)) = (&*a_s, &*b_s) else {
            bail!("RelL1Probe::record requires CUDA tensors");
        };
        let stream = a_cs.device.cuda_stream();
        let (ap, _ga) = bf16_ptr(a_cs, a_l, &stream)?;
        let (bp, _gb) = bf16_ptr(b_cs, b_l, &stream)?;
        // SAFETY: `self.raw` is valid and `ap`/`bp` come from live contiguous CUDA BF16 tensors on `stream`.
        let rc = unsafe {
            anima_rel_l1_probe_record(
                self.raw,
                ap as *const c_void,
                bp as *const c_void,
                n,
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_rel_l1_probe_record failed with error code {rc}");
        }
        Ok(())
    }

    pub fn read_after_sync(&self, device: &Device) -> Result<f32> {
        let cuda_dev = device.as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        let mut pair = [0.0f32; 2];
        // SAFETY: `self.raw` is valid, `pair` is a writable 2-float stack buffer, and `stream` is valid.
        let rc = unsafe {
            anima_rel_l1_probe_read(
                self.raw,
                pair.as_mut_ptr(),
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_rel_l1_probe_read failed with error code {rc}");
        }
        Ok(if pair[1] > 1e-6 {
            pair[0] / pair[1]
        } else if pair[0] > 0.0 {
            1e30
        } else {
            0.0
        })
    }
}

pub struct CudaGraphExec {
    raw: *mut c_void,
}

// SAFETY: `cudaGraphExec_t` handles are safe to transfer across threads.
unsafe impl Send for CudaGraphExec {}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` is a valid non-null CUDA graph executable handle owned exclusively by this guard and destroyed once.
            unsafe {
                let _ = anima_cuda_graph_destroy(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}

pub fn capture_cuda_graph<F: FnOnce() -> Result<()>>(
    device: &Device,
    f: F,
) -> Result<CudaGraphExec> {
    let cuda_dev = device.as_cuda_device()?;
    let _htod_guard = cuda_dev.enable_cuda_graph_htod_cache();
    let stream = cuda_dev.cuda_stream();
    let raw_stream = stream.cu_stream() as *mut c_void;

    // SAFETY: `raw_stream` is a valid CUDA stream obtained from the active `CudaDevice`.
    let rc = unsafe { anima_cuda_stream_sync(raw_stream) };
    if rc != 0 {
        bail!("anima_cuda_stream_sync failed before capture: {rc}");
    }
    let _ = cuda_mempool_trim(0);
    // SAFETY: `raw_stream` is a valid synchronized CUDA stream owned by the caller.
    let rc = unsafe { anima_cuda_graph_begin_capture(raw_stream) };
    if rc != 0 {
        bail!("anima_cuda_graph_begin_capture failed: {rc}");
    }

    if let Err(err) = f() {
        // SAFETY: `raw_stream` is a valid synchronized CUDA stream owned by the caller.
        unsafe {
            let _ = anima_cuda_graph_abort_capture(raw_stream);
        }
        // Drain deferred cudarc errors (e.g. STREAM_CAPTURE_INVALIDATED recorded by CudaSlice::drop)
        // so the caller's eager fallback starts from a clean context state.
        let _ = stream.context().check_err();
        return Err(err);
    }

    let mut exec: *mut c_void = std::ptr::null_mut();
    // SAFETY: `raw_stream` is actively capturing and `&mut exec` is a valid writable output pointer.
    let rc = unsafe { anima_cuda_graph_end_capture(raw_stream, &mut exec) };
    if rc != 0 || exec.is_null() {
        let _ = stream.context().check_err();
        bail!("anima_cuda_graph_end_capture failed: {rc}");
    }
    Ok(CudaGraphExec { raw: exec })
}

pub fn launch_cuda_graph(graph: &CudaGraphExec, device: &Device) -> Result<()> {
    let cuda_dev = device.as_cuda_device()?;
    let stream = cuda_dev.cuda_stream();
    // SAFETY: `graph.raw` is an instantiated CUDA graph executable launched on the valid owning CUDA stream.
    let rc = unsafe { anima_cuda_graph_launch(graph.raw, stream.cu_stream() as *mut c_void) };
    if rc != 0 {
        bail!("anima_cuda_graph_launch failed: {rc}");
    }
    Ok(())
}

pub fn cuda_mem_info() -> Result<(usize, usize)> {
    let mut free: usize = 0;
    let mut total: usize = 0;
    // SAFETY: `free` and `total` are valid writable stack pointers for CUDA memory query output.
    let rc = unsafe { anima_cuda_mem_info(&mut free, &mut total) };
    if rc != 0 {
        bail!("anima_cuda_mem_info failed with error code {rc}");
    }
    Ok((free, total))
}

pub fn cuda_mempool_set_threshold(threshold: u64) -> Result<()> {
    // SAFETY: Calls CUDA mempool runtime configuration on the active device context.
    let rc = unsafe { anima_cuda_mempool_set_threshold(threshold) };
    if rc != 0 {
        bail!("anima_cuda_mempool_set_threshold failed with error code {rc}");
    }
    Ok(())
}

pub fn cuda_mempool_trim(min_bytes_to_keep: usize) -> Result<()> {
    // SAFETY: Calls CUDA mempool runtime configuration on the active device context.
    let rc = unsafe { anima_cuda_mempool_trim(min_bytes_to_keep) };
    if rc != 0 {
        bail!("anima_cuda_mempool_trim failed with error code {rc}");
    }
    Ok(())
}

pub fn madvise_willneed(bytes: &[u8]) {
    if !bytes.is_empty() {
        // SAFETY: `bytes.as_ptr()` is valid for `bytes.len()` bytes for the duration of the advisory hint.
        unsafe {
            let _ = anima_madvise_willneed(bytes.as_ptr() as *const c_void, bytes.len());
        }
    }
}

pub struct ParallelUploadPool {
    raw: *mut c_void,
    n_workers: usize,
}

// SAFETY: Each worker thread accesses only its own `worker_id` pinned buffer and stream.
unsafe impl Send for ParallelUploadPool {}
// SAFETY: Each worker thread accesses only its own `worker_id` pinned buffer and stream; shared handle is read-only after creation.
unsafe impl Sync for ParallelUploadPool {}

impl Drop for ParallelUploadPool {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` is a valid non-null upload pool handle owned exclusively by this guard and destroyed once.
            unsafe { anima_upload_pool_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

impl ParallelUploadPool {
    pub fn new(n_workers: usize, stage_bytes: usize) -> Result<Self> {
        let n = n_workers.max(1);
        // SAFETY: Initializes a new CUDA upload pool with validated worker count and staging buffer size.
        let raw = unsafe { anima_upload_pool_create(n as i32, stage_bytes) };
        if raw.is_null() {
            bail!("anima_upload_pool_create failed (workers={n}, stage={stage_bytes})");
        }
        Ok(Self { raw, n_workers: n })
    }

    pub fn worker_count(&self) -> usize {
        self.n_workers
    }

    pub fn alloc_uninit_tensor(
        dtype: DType,
        shape: &[usize],
        gpu: &Device,
    ) -> Result<(Tensor, u64)> {
        let cuda_dev = gpu.as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        let elems: usize = shape.iter().product();
        let (slice, ptr) = match dtype {
            DType::U8 => {
                // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
                let s = unsafe { cuda_dev.alloc::<u8>(elems) }?;
                let p = {
                    let (p, _g) = s.device_ptr(&stream);
                    p
                };
                (CudaStorageSlice::U8(s), p)
            }
            DType::BF16 => {
                // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
                let s = unsafe { cuda_dev.alloc::<bf16>(elems) }?;
                let p = {
                    let (p, _g) = s.device_ptr(&stream);
                    p
                };
                (CudaStorageSlice::BF16(s), p)
            }
            DType::F16 => {
                // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
                let s = unsafe { cuda_dev.alloc::<half::f16>(elems) }?;
                let p = {
                    let (p, _g) = s.device_ptr(&stream);
                    p
                };
                (CudaStorageSlice::F16(s), p)
            }
            DType::F32 => {
                // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
                let s = unsafe { cuda_dev.alloc::<f32>(elems) }?;
                let p = {
                    let (p, _g) = s.device_ptr(&stream);
                    p
                };
                (CudaStorageSlice::F32(s), p)
            }
            other => bail!("alloc_uninit_tensor unsupported dtype {other:?}"),
        };
        let storage = CudaStorage {
            slice,
            device: cuda_dev.clone(),
        };
        let tensor = Tensor::from_storage(
            Storage::Cuda(storage),
            Shape::from_dims(shape),
            candle_core::op::BackpropOp::none(),
            false,
        );
        Ok((tensor, ptr))
    }

    pub fn mark_allocs(&self, gpu: &Device) -> Result<()> {
        let cuda_dev = gpu.as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        let stream_ptr = stream.cu_stream() as *mut c_void;
        // SAFETY: `self.raw` is a live upload pool handle and stream pointer is valid for the owning `CudaDevice`.
        let rc = unsafe { anima_upload_pool_mark_allocs(self.raw, stream_ptr) };
        if rc != 0 {
            bail!("anima_upload_pool_mark_allocs failed with error code {rc}");
        }
        Ok(())
    }

    pub fn upload_raw(&self, worker_id: usize, dst_dev_ptr: u64, src: &[u8]) -> Result<()> {
        // SAFETY: `self.raw` is live, `worker_id` is in bounds, and source/destination buffers are valid for the copy byte count.
        let rc = unsafe {
            anima_upload_pool_copy_h2d(
                self.raw,
                worker_id as i32,
                dst_dev_ptr as *mut c_void,
                src.as_ptr() as *const c_void,
                src.len(),
            )
        };
        if rc != 0 {
            bail!("anima_upload_pool_copy_h2d failed with error code {rc}");
        }
        Ok(())
    }

    pub fn finish(&self) -> Result<()> {
        // SAFETY: `self.raw` is a live upload pool handle and stream pointer is valid for the owning `CudaDevice`.
        let rc = unsafe { anima_upload_pool_sync(self.raw) };
        if rc != 0 {
            bail!("anima_upload_pool_sync failed with error code {rc}");
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct PinnedHostGuard {
    ptr: usize,
}

// SAFETY: `cudaHostUnregister` is thread-safe for a registered host address.
unsafe impl Send for PinnedHostGuard {}
// SAFETY: `PinnedHostGuard` only stores a registered host pointer/length and unregisters it exclusively on `Drop`.
unsafe impl Sync for PinnedHostGuard {}

impl Drop for PinnedHostGuard {
    fn drop(&mut self) {
        if self.ptr != 0 {
            // SAFETY: `self.ptr` was previously registered with `anima_cuda_host_register` and is unregistered once on `Drop`.
            unsafe {
                let _ = anima_cuda_host_unregister(self.ptr as *mut c_void);
            }
            self.ptr = 0;
        }
    }
}

fn cpu_tensor_host_range(t: &Tensor) -> Option<(*const u8, usize)> {
    if !t.device().is_cpu() || !t.is_contiguous() {
        return None;
    }
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cpu(cs) = &*storage else {
        return None;
    };
    let off = layout.start_offset();
    let n = layout.shape().elem_count();
    if n == 0 {
        return None;
    }
    match cs {
        CpuStorage::U8(v) => v.get(off..off + n).map(|s| (s.as_ptr(), s.len())),
        CpuStorage::BF16(v) => v
            .get(off..off + n)
            .map(|s| (s.as_ptr() as *const u8, s.len() * 2)),
        CpuStorage::F16(v) => v
            .get(off..off + n)
            .map(|s| (s.as_ptr() as *const u8, s.len() * 2)),
        CpuStorage::F32(v) => v
            .get(off..off + n)
            .map(|s| (s.as_ptr() as *const u8, s.len() * 4)),
        _ => None,
    }
}

pub fn pin_cpu_tensor(t: &Tensor) -> Option<PinnedHostGuard> {
    let (ptr, bytes) = cpu_tensor_host_range(t)?;
    // Only pin meaningfully sized tensors (>= 64 KiB) to avoid driver overhead on tiny norm weights.
    if bytes < 64 * 1024 {
        return None;
    }
    // SAFETY: `ptr` is valid and live for `bytes` bytes from the caller-owned CPU tensor storage.
    let rc = unsafe { anima_cuda_host_register(ptr as *mut c_void, bytes) };
    if rc == 0 {
        Some(PinnedHostGuard { ptr: ptr as usize })
    } else {
        None
    }
}

pub fn copy_h2d_async_tensor(t: &Tensor, gpu: &Device) -> Result<Tensor> {
    if !t.device().is_cpu() || !gpu.is_cuda() || !t.is_contiguous() {
        return t.to_device(gpu);
    }
    let Some((src_ptr, bytes)) = cpu_tensor_host_range(t) else {
        return t.to_device(gpu);
    };
    let cuda_dev = gpu.as_cuda_device()?;
    let stream = cuda_dev.cuda_stream();
    let elem_count = t.elem_count();
    let slice = match t.dtype() {
        DType::U8 => {
            // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
            let s = unsafe { cuda_dev.alloc::<u8>(elem_count) }?;
            let rc = {
                let (dst, _gd) = s.device_ptr(&stream);
                // SAFETY: Source host slice and destination device slice are live and sized for the requested element count on the copy stream.
                unsafe {
                    anima_cuda_copy_h2d_async(
                        dst as *mut c_void,
                        src_ptr as *const c_void,
                        bytes,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_cuda_copy_h2d_async (u8) failed: {rc}");
            }
            CudaStorageSlice::U8(s)
        }
        DType::BF16 => {
            // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
            let s = unsafe { cuda_dev.alloc::<bf16>(elem_count) }?;
            let rc = {
                let (dst, _gd) = s.device_ptr(&stream);
                // SAFETY: Source host slice and destination device slice are live and sized for the requested element count on the copy stream.
                unsafe {
                    anima_cuda_copy_h2d_async(
                        dst as *mut c_void,
                        src_ptr as *const c_void,
                        bytes,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_cuda_copy_h2d_async (bf16) failed: {rc}");
            }
            CudaStorageSlice::BF16(s)
        }
        DType::F16 => {
            // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
            let s = unsafe { cuda_dev.alloc::<half::f16>(elem_count) }?;
            let rc = {
                let (dst, _gd) = s.device_ptr(&stream);
                // SAFETY: Source host slice and destination device slice are live and sized for the requested element count on the copy stream.
                unsafe {
                    anima_cuda_copy_h2d_async(
                        dst as *mut c_void,
                        src_ptr as *const c_void,
                        bytes,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_cuda_copy_h2d_async (f16) failed: {rc}");
            }
            CudaStorageSlice::F16(s)
        }
        DType::F32 => {
            // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
            let s = unsafe { cuda_dev.alloc::<f32>(elem_count) }?;
            let rc = {
                let (dst, _gd) = s.device_ptr(&stream);
                // SAFETY: Source host slice and destination device slice are live and sized for the requested element count on the copy stream.
                unsafe {
                    anima_cuda_copy_h2d_async(
                        dst as *mut c_void,
                        src_ptr as *const c_void,
                        bytes,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_cuda_copy_h2d_async (f32) failed: {rc}");
            }
            CudaStorageSlice::F32(s)
        }
        _ => return t.to_device(gpu),
    };
    let storage = CudaStorage {
        slice,
        device: cuda_dev.clone(),
    };
    Ok(Tensor::from_storage(
        Storage::Cuda(storage),
        t.shape().clone(),
        candle_core::op::BackpropOp::none(),
        false,
    ))
}

pub fn copy_stream_commit() -> Result<()> {
    // SAFETY: Synchronizes the global H2D copy stream/slot event with a valid CUDA stream handle.
    let rc = unsafe { anima_cuda_copy_stream_commit() };
    if rc != 0 {
        bail!("anima_cuda_copy_stream_commit failed with error code {rc}");
    }
    Ok(())
}

pub fn copy_stream_wait(gpu: &Device) -> Result<()> {
    if !gpu.is_cuda() {
        return Ok(());
    }
    let cuda_dev = gpu.as_cuda_device()?;
    let stream = cuda_dev.cuda_stream();
    // SAFETY: Synchronizes the global H2D copy stream/slot event with a valid CUDA stream handle.
    let rc = unsafe { anima_cuda_copy_stream_wait(stream.cu_stream() as *mut c_void) };
    if rc != 0 {
        bail!("anima_cuda_copy_stream_wait failed with error code {rc}");
    }
    Ok(())
}

pub fn slot_mark_done(slot: usize, gpu: &Device) -> Result<()> {
    if !gpu.is_cuda() {
        return Ok(());
    }
    let cuda_dev = gpu.as_cuda_device()?;
    let stream = cuda_dev.cuda_stream();
    // SAFETY: Synchronizes the global H2D copy stream/slot event with a valid CUDA stream handle.
    let rc = unsafe { anima_cuda_slot_mark_done(slot as i32, stream.cu_stream() as *mut c_void) };
    if rc != 0 {
        bail!("anima_cuda_slot_mark_done failed with error code {rc}");
    }
    Ok(())
}

pub fn copy_h2d_slot_async_into(
    slot: usize,
    wait_slot_event: bool,
    dst_gpu: &Tensor,
    src_cpu: &Tensor,
) -> Result<()> {
    if src_cpu.elem_count() == 0 {
        if wait_slot_event {
            // SAFETY: When `bytes == 0`, `anima_cuda_copy_h2d_slot_async` only enqueues `cudaStreamWaitEvent` on `copy_stream` for `slot`.
            let rc = unsafe {
                anima_cuda_copy_h2d_slot_async(
                    slot as i32,
                    1,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    0,
                )
            };
            if rc != 0 {
                bail!("anima_cuda_copy_h2d_slot_async(wait-only) failed with error code {rc}");
            }
        }
        return Ok(());
    }
    let Some((src_ptr, bytes)) = cpu_tensor_host_range(src_cpu) else {
        bail!("copy_h2d_slot_async_into: src_cpu must be contiguous CPU tensor");
    };
    let (dst_s, dst_l) = dst_gpu.storage_and_layout();
    let Storage::Cuda(dst_cs) = &*dst_s else {
        bail!("copy_h2d_slot_async_into: dst_gpu must be CUDA tensor");
    };
    let stream = dst_cs.device.cuda_stream();
    let (dst_ptr, _gd) = match dst_gpu.dtype() {
        DType::U8 => u8_ptr(dst_cs, dst_l, &stream)?,
        DType::BF16 => bf16_ptr(dst_cs, dst_l, &stream)?,
        other => bail!("copy_h2d_slot_async_into: unsupported dtype {other:?}"),
    };
    // SAFETY: Slot index, pinned host source, and destination device buffer are valid and sized for the async copy.
    let rc = unsafe {
        anima_cuda_copy_h2d_slot_async(
            slot as i32,
            i32::from(wait_slot_event),
            dst_ptr as *mut c_void,
            src_ptr as *const c_void,
            bytes,
        )
    };
    if rc != 0 {
        bail!("anima_cuda_copy_h2d_slot_async failed with error code {rc}");
    }
    Ok(())
}
