use candle_core::{DType, Result, Tensor};

#[cfg(feature = "cuda")]
mod cuda_impl {
    use std::ffi::c_void;

    use candle_core::cuda_backend::CudaStorageSlice;
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;
    use candle_core::{
        CpuStorage, CudaStorage, CustomOp3, DType, Device, Layout, Result, Shape, Storage, Tensor,
        bail,
    };
    use half::bf16;

    unsafe extern "C" {
        fn anima_mxfp8_linear_bf16(
            x_bf16: *const c_void,
            w_fp8: *const c_void,
            w_scale_blocked: *const c_void,
            y_bf16: *mut c_void,
            m: i32,
            n: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_nvfp4_linear_bf16(
            x_bf16: *const c_void,
            w_fp4: *const c_void,
            w_scale_blocked: *const c_void,
            w_scale_2: f32,
            y_bf16: *mut c_void,
            m: i32,
            n: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_flash_attn_bf16(
            q: *const c_void,
            k: *const c_void,
            v: *const c_void,
            out: *mut c_void,
            b: i32,
            h: i32,
            sq: i32,
            sk: i32,
            d: i32,
            scale: f32,
            is_causal: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_fa2_bf16(
            q: *const c_void,
            k: *const c_void,
            v: *const c_void,
            out: *mut c_void,
            b: i32,
            h: i32,
            h_k: i32,
            seqlen_q: i32,
            seqlen_k: i32,
            d: i32,
            q_batch_stride: u32,
            k_batch_stride: u32,
            v_batch_stride: u32,
            o_batch_stride: u32,
            q_row_stride: u32,
            k_row_stride: u32,
            v_row_stride: u32,
            o_row_stride: u32,
            q_head_stride: u32,
            k_head_stride: u32,
            v_head_stride: u32,
            o_head_stride: u32,
            scale: f32,
            is_causal: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_cuda_graph_begin_capture(stream: *mut c_void) -> i32;
        fn anima_cuda_graph_end_capture(stream: *mut c_void, out_exec: *mut *mut c_void) -> i32;
        fn anima_cuda_graph_abort_capture(stream: *mut c_void) -> i32;
        fn anima_cuda_graph_launch(exec: *mut c_void, stream: *mut c_void) -> i32;
        fn anima_cuda_graph_destroy(exec: *mut c_void) -> i32;
        fn anima_cuda_memcpy_dtod_async(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        fn anima_cuda_stream_sync(stream: *mut c_void) -> i32;
    }

    pub struct CudaGraphExec {
        raw: *mut c_void,
    }

    // SAFETY: `cudaGraphExec_t` handles are safe to transfer across threads.
    unsafe impl Send for CudaGraphExec {}

    impl Drop for CudaGraphExec {
        fn drop(&mut self) {
            if !self.raw.is_null() {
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
        let stream = cuda_dev.cuda_stream();
        let raw_stream = stream.cu_stream() as *mut c_void;

        let rc = unsafe { anima_cuda_stream_sync(raw_stream) };
        if rc != 0 {
            bail!("anima_cuda_stream_sync failed before capture: {rc}");
        }
        let rc = unsafe { anima_cuda_graph_begin_capture(raw_stream) };
        if rc != 0 {
            bail!("anima_cuda_graph_begin_capture failed: {rc}");
        }

        if let Err(err) = f() {
            unsafe {
                let _ = anima_cuda_graph_abort_capture(raw_stream);
            }
            return Err(err);
        }

        let mut exec: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { anima_cuda_graph_end_capture(raw_stream, &mut exec) };
        if rc != 0 || exec.is_null() {
            bail!("anima_cuda_graph_end_capture failed: {rc}");
        }
        Ok(CudaGraphExec { raw: exec })
    }

    pub fn launch_cuda_graph(graph: &CudaGraphExec, device: &Device) -> Result<()> {
        let cuda_dev = device.as_cuda_device()?;
        let stream = cuda_dev.cuda_stream();
        let rc = unsafe { anima_cuda_graph_launch(graph.raw, stream.cu_stream() as *mut c_void) };
        if rc != 0 {
            bail!("anima_cuda_graph_launch failed: {rc}");
        }
        Ok(())
    }

    fn bf16_ptr<'a>(
        s: &'a CudaStorage,
        l: &Layout,
        stream: &'a candle_core::cuda_backend::cudarc::driver::CudaStream,
    ) -> Result<(u64, candle_core::cuda_backend::cudarc::driver::SyncOnDrop<'a>)> {
        let slice = s.as_cuda_slice::<bf16>()?;
        let offset = l.start_offset();
        let (_, guard) = slice.device_ptr(stream);
        let (ptr, _) = slice.slice(offset..).device_ptr(stream);
        Ok((ptr, guard))
    }

    fn u8_ptr<'a>(
        s: &'a CudaStorage,
        l: &Layout,
        stream: &'a candle_core::cuda_backend::cudarc::driver::CudaStream,
    ) -> Result<(u64, candle_core::cuda_backend::cudarc::driver::SyncOnDrop<'a>)> {
        let slice = s.as_cuda_slice::<u8>()?;
        let offset = l.start_offset();
        let (_, guard) = slice.device_ptr(stream);
        let (ptr, _) = slice.slice(offset..).device_ptr(stream);
        Ok((ptr, guard))
    }

    pub fn copy_tensor_inplace(dst: &Tensor, src: &Tensor) -> Result<()> {
        if dst.shape() != src.shape() || dst.dtype() != src.dtype() {
            bail!(
                "copy_tensor_inplace mismatch: dst {:?}/{:?} vs src {:?}/{:?}",
                dst.shape(),
                dst.dtype(),
                src.shape(),
                src.dtype()
            );
        }
        let byte_len = src.elem_count() * src.dtype().size_in_bytes();
        let (dst_s, dst_l) = dst.storage_and_layout();
        let (src_s, src_l) = src.storage_and_layout();
        if !dst_l.is_contiguous() || !src_l.is_contiguous() {
            bail!("copy_tensor_inplace requires contiguous tensors");
        }
        let (Storage::Cuda(dst_cs), Storage::Cuda(src_cs)) = (&*dst_s, &*src_s) else {
            bail!("copy_tensor_inplace requires CUDA tensors");
        };
        let stream = dst_cs.device.cuda_stream();

        let (dst_ptr, _gd) = match dst.dtype() {
            DType::BF16 => bf16_ptr(dst_cs, dst_l, &stream)?,
            DType::U8 => u8_ptr(dst_cs, dst_l, &stream)?,
            DType::F32 => {
                let s = dst_cs.as_cuda_slice::<f32>()?;
                let (_, g) = s.device_ptr(&stream);
                let (p, _) = s.slice(dst_l.start_offset()..).device_ptr(&stream);
                (p, g)
            }
            dt => bail!("copy_tensor_inplace unsupported dtype {dt:?}"),
        };
        let (src_ptr, _gs) = match src.dtype() {
            DType::BF16 => bf16_ptr(src_cs, src_l, &stream)?,
            DType::U8 => u8_ptr(src_cs, src_l, &stream)?,
            DType::F32 => {
                let s = src_cs.as_cuda_slice::<f32>()?;
                let (_, g) = s.device_ptr(&stream);
                let (p, _) = s.slice(src_l.start_offset()..).device_ptr(&stream);
                (p, g)
            }
            dt => bail!("copy_tensor_inplace unsupported dtype {dt:?}"),
        };

        let rc = unsafe {
            anima_cuda_memcpy_dtod_async(
                dst_ptr as *mut c_void,
                src_ptr as *const c_void,
                byte_len,
                stream.cu_stream() as *mut c_void,
            )
        };
        if rc != 0 {
            bail!("anima_cuda_memcpy_dtod_async failed: {rc}");
        }
        Ok(())
    }

    struct Mxfp8LinearOp;

    impl CustomOp3 for Mxfp8LinearOp {
        fn name(&self) -> &'static str {
            "anima_mxfp8_linear"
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
            bail!("anima_mxfp8_linear is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_w: &CudaStorage,
            l_w: &Layout,
            s_s: &CudaStorage,
            l_s: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (m, k) = l_x.shape().dims2()?;
            let (n, kw) = l_w.shape().dims2()?;
            if k != kw {
                bail!("mxfp8_linear shape mismatch: x has K={k}, w has K={kw}");
            }
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;

            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (wp, _gw) = u8_ptr(s_w, l_w, &stream)?;
            let (sp, _gs) = u8_ptr(s_s, l_s, &stream)?;
            let rc = {
                let (yp, _gy) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_mxfp8_linear_bf16(
                        xp as *const c_void,
                        wp as *const c_void,
                        sp as *const c_void,
                        yp as *mut c_void,
                        m as i32,
                        n as i32,
                        k as i32,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_mxfp8_linear_bf16 failed with error code {rc}");
            }

            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[m, n])))
        }
    }

    struct Nvfp4LinearOp {
        scale_2: f32,
    }

    impl CustomOp3 for Nvfp4LinearOp {
        fn name(&self) -> &'static str {
            "anima_nvfp4_linear"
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
            bail!("anima_nvfp4_linear is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_w: &CudaStorage,
            l_w: &Layout,
            s_s: &CudaStorage,
            l_s: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (m, k) = l_x.shape().dims2()?;
            let (n, kw_packed) = l_w.shape().dims2()?;
            if k != kw_packed * 2 {
                bail!("nvfp4_linear shape mismatch: x has K={k}, w_packed has {kw_packed}");
            }
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;

            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (wp, _gw) = u8_ptr(s_w, l_w, &stream)?;
            let (sp, _gs) = u8_ptr(s_s, l_s, &stream)?;
            let rc = {
                let (yp, _gy) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_nvfp4_linear_bf16(
                        xp as *const c_void,
                        wp as *const c_void,
                        sp as *const c_void,
                        self.scale_2,
                        yp as *mut c_void,
                        m as i32,
                        n as i32,
                        k as i32,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_nvfp4_linear_bf16 failed with error code {rc}");
            }

            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[m, n])))
        }
    }

    struct FlashAttnOp {
        scale: f32,
        is_causal: bool,
    }

    impl CustomOp3 for FlashAttnOp {
        fn name(&self) -> &'static str {
            "anima_flash_attn_bf16"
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
            bail!("anima_flash_attn_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_q: &CudaStorage,
            l_q: &Layout,
            s_k: &CudaStorage,
            l_k: &Layout,
            s_v: &CudaStorage,
            l_v: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (b, h, sq, d) = l_q.shape().dims4()?;
            let (_bk, _hk, sk, _dk) = l_k.shape().dims4()?;
            let dev = s_q.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(b * h * sq * d) }?;

            let (qp, _gq) = bf16_ptr(s_q, l_q, &stream)?;
            let (kp, _gk) = bf16_ptr(s_k, l_k, &stream)?;
            let (vp, _gv) = bf16_ptr(s_v, l_v, &stream)?;
            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_flash_attn_bf16(
                        qp as *const c_void,
                        kp as *const c_void,
                        vp as *const c_void,
                        op as *mut c_void,
                        b as i32,
                        h as i32,
                        sq as i32,
                        sk as i32,
                        d as i32,
                        self.scale,
                        i32::from(self.is_causal),
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_flash_attn_bf16 failed with error code {rc} (D={d})");
            }

            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[b, h, sq, d])))
        }
    }

    struct Fa2AttnOp {
        scale: f32,
        is_causal: bool,
    }

    impl CustomOp3 for Fa2AttnOp {
        fn name(&self) -> &'static str {
            "anima_fa2_bf16"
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
            bail!("anima_fa2_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_q: &CudaStorage,
            l_q: &Layout,
            s_k: &CudaStorage,
            l_k: &Layout,
            s_v: &CudaStorage,
            l_v: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (b, h, sq, d) = l_q.shape().dims4()?;
            let (bk, h_k, sk, dk) = l_k.shape().dims4()?;
            let (bv, h_v, sv, dv) = l_v.shape().dims4()?;
            if bk != b || bv != b || sv != sk || h_v != h_k || dk != d || dv != d {
                bail!(
                    "anima_fa2_bf16 shape mismatch: q={:?}, k={:?}, v={:?}",
                    l_q.shape(),
                    l_k.shape(),
                    l_v.shape()
                );
            }
            if h_k == 0 || h % h_k != 0 {
                bail!("anima_fa2_bf16 invalid head counts: h={h}, h_k={h_k}");
            }
            if d != 64 && d != 128 {
                bail!("anima_fa2_bf16 supports only D=64 or D=128, got D={d}");
            }

            let dev = s_q.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(b * h * sq * d) }?;

            let (qp, _gq) = bf16_ptr(s_q, l_q, &stream)?;
            let (kp, _gk) = bf16_ptr(s_k, l_k, &stream)?;
            let (vp, _gv) = bf16_ptr(s_v, l_v, &stream)?;

            let q_batch_stride = (h * sq * d) as u32;
            let k_batch_stride = (h_k * sk * d) as u32;
            let v_batch_stride = (h_k * sk * d) as u32;
            let o_batch_stride = (h * sq * d) as u32;

            let q_row_stride = d as u32;
            let k_row_stride = d as u32;
            let v_row_stride = d as u32;
            let o_row_stride = d as u32;

            let q_head_stride = (sq * d) as u32;
            let k_head_stride = (sk * d) as u32;
            let v_head_stride = (sk * d) as u32;
            let o_head_stride = (sq * d) as u32;

            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_fa2_bf16(
                        qp as *const c_void,
                        kp as *const c_void,
                        vp as *const c_void,
                        op as *mut c_void,
                        b as i32,
                        h as i32,
                        h_k as i32,
                        sq as i32,
                        sk as i32,
                        d as i32,
                        q_batch_stride,
                        k_batch_stride,
                        v_batch_stride,
                        o_batch_stride,
                        q_row_stride,
                        k_row_stride,
                        v_row_stride,
                        o_row_stride,
                        q_head_stride,
                        k_head_stride,
                        v_head_stride,
                        o_head_stride,
                        self.scale,
                        i32::from(self.is_causal),
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_fa2_bf16 failed with error code {rc} (D={d}, causal={})", self.is_causal);
            }

            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[b, h, sq, d])))
        }
    }

    pub fn flash_attn_fa2_bf16(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
        is_causal: bool,
    ) -> Result<Tensor> {
        let q = q.contiguous()?;
        let k = k.contiguous()?;
        let v = v.contiguous()?;
        q.apply_op3_no_bwd(&k, &v, &Fa2AttnOp { scale, is_causal })
    }

    pub fn mxfp8_linear(x: &Tensor, w_fp8: &Tensor, w_scale_blocked: &Tensor) -> Result<Tensor> {
        let dims = x.dims();
        let k = dims[dims.len() - 1];
        let m: usize = dims[..dims.len() - 1].iter().product();
        let x2 = x.to_dtype(DType::BF16)?.contiguous()?.reshape((m, k))?;
        let y2 = x2.apply_op3_no_bwd(w_fp8, w_scale_blocked, &Mxfp8LinearOp)?;
        let n = y2.dims()[1];
        let mut out_dims = dims[..dims.len() - 1].to_vec();
        out_dims.push(n);
        let out = y2.reshape(out_dims)?;
        if out.dtype() != x.dtype() {
            out.to_dtype(x.dtype())
        } else {
            Ok(out)
        }
    }

    pub fn nvfp4_linear(
        x: &Tensor,
        w_fp4: &Tensor,
        w_scale_blocked: &Tensor,
        w_scale_2: f32,
    ) -> Result<Tensor> {
        let dims = x.dims();
        let k = dims[dims.len() - 1];
        let m: usize = dims[..dims.len() - 1].iter().product();
        let x2 = x.to_dtype(DType::BF16)?.contiguous()?.reshape((m, k))?;
        let y2 =
            x2.apply_op3_no_bwd(w_fp4, w_scale_blocked, &Nvfp4LinearOp { scale_2: w_scale_2 })?;
        let n = y2.dims()[1];
        let mut out_dims = dims[..dims.len() - 1].to_vec();
        out_dims.push(n);
        let out = y2.reshape(out_dims)?;
        if out.dtype() != x.dtype() {
            out.to_dtype(x.dtype())
        } else {
            Ok(out)
        }
    }

    pub fn flash_attn_bf16(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
        is_causal: bool,
    ) -> Result<Tensor> {
        let q = q.contiguous()?;
        let k = k.contiguous()?;
        let v = v.contiguous()?;
        q.apply_op3_no_bwd(&k, &v, &FlashAttnOp { scale, is_causal })
    }
}

#[cfg(feature = "cuda")]
pub use cuda_impl::{CudaGraphExec, capture_cuda_graph, copy_tensor_inplace, launch_cuda_graph};

pub fn cuda_available() -> bool {
    cfg!(feature = "cuda")
}

pub fn mxfp8_linear(x: &Tensor, w_fp8: &Tensor, w_scale_blocked: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::mxfp8_linear(x, w_fp8, w_scale_blocked);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, w_fp8, w_scale_blocked);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn nvfp4_linear(
    x: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::nvfp4_linear(x, w_fp4, w_scale_blocked, w_scale_2);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, w_fp4, w_scale_blocked, w_scale_2);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

/// Selectable BF16 attention backend controlled via `ANIMA_ATTN=fa2|wmma|sdpa`
/// (or legacy `ANIMA_DISABLE_FLASH_ATTN=1` -> `Sdpa`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnBackend {
    Fa2,
    Wmma,
    Sdpa,
}

pub fn selected_attn_backend() -> AttnBackend {
    if std::env::var_os("ANIMA_DISABLE_FLASH_ATTN").is_some() {
        return AttnBackend::Sdpa;
    }
    match std::env::var("ANIMA_ATTN")
        .unwrap_or_else(|_| "fa2".to_string())
        .to_ascii_lowercase()
        .as_str()
    {
        "fa2" | "flash" | "flash2" => AttnBackend::Fa2,
        "wmma" => AttnBackend::Wmma,
        "sdpa" | "cublas" | "off" => AttnBackend::Sdpa,
        _ => AttnBackend::Fa2,
    }
}

pub fn flash_attn_wmma_bf16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::flash_attn_bf16(q, k, v, scale, is_causal);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, scale, is_causal);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

/// Official Dao-AILab FlashAttention-2 (4 vendored BF16 kernels: D=64/128, causal/non-causal)
/// accepting contiguous `[B, H, S, D]` tensors directly with zero transpose copies.
pub fn flash_attn_fa2(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::flash_attn_fa2_bf16(q, k, v, scale, is_causal);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, scale, is_causal);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn flash_attn_bf16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    match selected_attn_backend() {
        AttnBackend::Fa2 => flash_attn_fa2(q, k, v, scale, is_causal),
        AttnBackend::Wmma => flash_attn_wmma_bf16(q, k, v, scale, is_causal),
        AttnBackend::Sdpa => {
            candle_core::bail!("flash_attn_bf16 called while ANIMA_ATTN=sdpa")
        }
    }
}

/// Returns true when a fused FlashAttention backend (`fa2` or `wmma`) should be dispatched.
pub fn supports_flash_attn(q: &Tensor) -> bool {
    cfg!(feature = "cuda")
        && selected_attn_backend() != AttnBackend::Sdpa
        && q.device().is_cuda()
        && q.dtype() == DType::BF16
        && q.rank() == 4
        && matches!(q.dims()[3], 64 | 128)
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use memmap2::MmapOptions;
    use safetensors::SafeTensors;
    use std::fs::File;
    use std::path::Path;
    use std::time::Instant;

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    fn candle_softmax_last_dim(x: &Tensor) -> Result<Tensor> {
        let xf = x.to_dtype(DType::F32)?;
        let max = xf.max_keepdim(xf.rank() - 1)?;
        let exp = xf.broadcast_sub(&max)?.exp()?;
        let sum = exp.sum_keepdim(xf.rank() - 1)?;
        exp.broadcast_div(&sum)?.to_dtype(x.dtype())
    }

    #[test]
    fn wmma_flash_attn_matches_sdpa_and_bench_4096() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        for &(d, is_causal) in &[(128usize, false), (128, true), (64, false), (64, true)] {
            let (b, h, sq, sk) = (2usize, 4usize, 137usize, if is_causal { 137 } else { 193 });
            let q = Tensor::randn(0.0f32, 0.5, (b, h, sq, d), &dev)?.to_dtype(DType::BF16)?;
            let k = Tensor::randn(0.0f32, 0.5, (b, h, sk, d), &dev)?.to_dtype(DType::BF16)?;
            let v = Tensor::randn(0.0f32, 0.5, (b, h, sk, d), &dev)?.to_dtype(DType::BF16)?;
            let scale = (d as f64).powf(-0.5) as f32;

            let fa = flash_attn_bf16(&q, &k, &v, scale, is_causal)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let mut scores = (q.matmul(&k.transpose(2, 3)?)? * scale as f64)?;
            if is_causal {
                let mut mask = vec![0.0f32; sq * sk];
                for i in 0..sq {
                    for j in (i + 1)..sk {
                        mask[i * sk + j] = f32::NEG_INFINITY;
                    }
                }
                let mt = Tensor::from_vec(mask, (1, 1, sq, sk), &dev)?.to_dtype(DType::BF16)?;
                scores = scores.broadcast_add(&mt)?;
            }
            let attn = candle_softmax_last_dim(&scores)?;
            let ref_out = attn
                .matmul(&v)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let cos = cosine_sim(&fa, &ref_out);
            let max_err = fa
                .iter()
                .zip(ref_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("WMMA FlashAttn D={d} causal={is_causal}: cos={cos:.6} max_err={max_err:.5}");
            assert!(cos > 0.9995, "D={d} causal={is_causal} cos={cos}");
            assert!(max_err < 0.05, "D={d} causal={is_causal} max_err={max_err}");
        }

        // Micro-benchmark at 1024x1024 self-attention shape: [B=2, H=16, S=4096, D=128]
        let (b, h, s, d) = (2usize, 16usize, 4096usize, 128usize);
        let q = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let k = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let v = Tensor::randn(0.0f32, 0.5, (b, h, s, d), &dev)?.to_dtype(DType::BF16)?;
        let scale = (d as f64).powf(-0.5) as f32;

        // Verify official candle-flash-attn FA2 accuracy against WMMA & SDPA
        let fa2_out = flash_attn_fa2(&q, &k, &v, scale, false)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let wmma_out = flash_attn_wmma_bf16(&q, &k, &v, scale, false)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos_fa2_wmma = cosine_sim(&fa2_out, &wmma_out);
        println!("Official FA2 vs WMMA [2, 16, 4096, 128]: cos={cos_fa2_wmma:.6}");
        assert!(cos_fa2_wmma > 0.9999, "FA2 vs WMMA mismatch: {cos_fa2_wmma}");

        // Warmup Official FA2
        let _ = flash_attn_fa2(&q, &k, &v, scale, false)?;
        dev.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..10 {
            let _ = flash_attn_fa2(&q, &k, &v, scale, false)?;
        }
        dev.synchronize()?;
        let fa2_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;

        // Warmup WMMA
        let _ = flash_attn_wmma_bf16(&q, &k, &v, scale, false)?;
        dev.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..5 {
            let _ = flash_attn_wmma_bf16(&q, &k, &v, scale, false)?;
        }
        dev.synchronize()?;
        let wmma_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;

        // Warmup real candle_nn-style SDPA (BF16 matmul + native softmax)
        let ref_fn = |q: &Tensor, k: &Tensor, v: &Tensor| -> Result<Tensor> {
            let scores = (q.matmul(&k.transpose(2, 3)?)? * scale as f64)?;
            let max = scores.max_keepdim(3)?;
            let exp = scores.broadcast_sub(&max)?.exp()?;
            let sum = exp.sum_keepdim(3)?;
            exp.broadcast_div(&sum)?.matmul(v)
        };
        let _ = ref_fn(&q, &k, &v)?;
        dev.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..5 {
            let _ = ref_fn(&q, &k, &v)?;
        }
        dev.synchronize()?;
        let sdpa_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
        println!(
            "Attn bench [2, 16, 4096, 128]: FA2 = {fa2_ms:.2} ms | WMMA (reg-O) = {wmma_ms:.2} ms | BF16 SDPA = {sdpa_ms:.2} ms | FA2 speedup = {:.2}x vs SDPA, {:.2}x vs WMMA",
            sdpa_ms / fa2_ms,
            wmma_ms / fa2_ms
        );
        Ok(())
    }

    #[test]
    fn cuda_graph_capture_and_replay() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let x_in = Tensor::zeros((2, 64), DType::BF16, &dev)?;
        let w = Tensor::randn(0.0f32, 0.5, (64, 64), &dev)?.to_dtype(DType::BF16)?;
        let y_out = Tensor::zeros((2, 64), DType::BF16, &dev)?;

        // Warmup
        let tmp = x_in.matmul(&w)?;
        copy_tensor_inplace(&y_out, &tmp)?;
        dev.synchronize()?;

        let graph = capture_cuda_graph(&dev, || {
            let y = x_in.matmul(&w)?;
            copy_tensor_inplace(&y_out, &y)?;
            Ok(())
        })?;

        let new_x = Tensor::randn(0.0f32, 1.0, (2, 64), &dev)?.to_dtype(DType::BF16)?;
        copy_tensor_inplace(&x_in, &new_x)?;
        launch_cuda_graph(&graph, &dev)?;
        dev.synchronize()?;

        let got = y_out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let expected = new_x
            .matmul(&w)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let cos = cosine_sim(&got, &expected);
        println!("CUDA Graph capture+replay test: cos={cos:.6}");
        assert!(cos > 0.99999);
        Ok(())
    }

    #[test]
    fn real_blackwell_mxfp8_and_nvfp4_linear_accuracy() -> Result<()> {
        let bf_path = Path::new("/home/zkz098/ComfyUI/models/diffusion_models/MiaoMiao RealSkin _Anima2.9b_v1_n.safetensors");
        let mx_path = Path::new("/home/zkz098/ComfyUI/models/diffusion_models/MiaoMiao_RealSkin_Anima_mxfp8.safetensors");
        let fp4_path = Path::new("/home/zkz098/ComfyUI/models/diffusion_models/MiaoMiao RealSkin _Anima2.9b_v1_n_nvfp4.safetensors");
        if !bf_path.exists() || !mx_path.exists() || !fp4_path.exists() {
            return Ok(());
        }

        let dev = Device::new_cuda(0)?;
        let key = "net.blocks.2.self_attn.q_proj.weight";

        let bf_file = File::open(bf_path)?;
        let bf_mmap = unsafe { MmapOptions::new().map(&bf_file)? };
        let bf_st = SafeTensors::deserialize(&bf_mmap).unwrap();
        let w_bf_v = bf_st.tensor(key).unwrap();
        let w_bf = Tensor::from_raw_buffer(w_bf_v.data(), DType::BF16, w_bf_v.shape(), &dev)?;

        let x = Tensor::randn(0.0f32, 1.0, (300, 2048), &dev)?.to_dtype(DType::BF16)?;
        let y_ref = x
            .matmul(&w_bf.t()?)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let mx_file = File::open(mx_path)?;
        let mx_mmap = unsafe { MmapOptions::new().map(&mx_file)? };
        let mx_st = SafeTensors::deserialize(&mx_mmap).unwrap();
        let mx_wv = mx_st.tensor(key).unwrap();
        let mx_sv = mx_st.tensor(&format!("{key}_scale")).unwrap();
        let mx_w = Tensor::from_raw_buffer(mx_wv.data(), DType::U8, mx_wv.shape(), &dev)?;
        let mx_s = Tensor::from_raw_buffer(mx_sv.data(), DType::U8, mx_sv.shape(), &dev)?;
        let y_mx = mxfp8_linear(&x, &mx_w, &mx_s)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mx_cos = cosine_sim(&y_mx, &y_ref);
        println!("Blackwell MXFP8 cuBLASLt linear vs BF16: cos={mx_cos:.6}");
        assert!(mx_cos > 0.995, "MXFP8 cos too low: {mx_cos}");

        let f4_file = File::open(fp4_path)?;
        let f4_mmap = unsafe { MmapOptions::new().map(&f4_file)? };
        let f4_st = SafeTensors::deserialize(&f4_mmap).unwrap();
        let f4_wv = f4_st.tensor(key).unwrap();
        let f4_sv = f4_st.tensor(&format!("{key}_scale")).unwrap();
        let f4_s2v = f4_st.tensor(&format!("{key}_scale_2")).unwrap();
        let s2 = f32::from_le_bytes(f4_s2v.data().try_into().unwrap());
        let f4_w = Tensor::from_raw_buffer(f4_wv.data(), DType::U8, f4_wv.shape(), &dev)?;
        let f4_s = Tensor::from_raw_buffer(f4_sv.data(), DType::U8, f4_sv.shape(), &dev)?;
        let y_f4 = nvfp4_linear(&x, &f4_w, &f4_s, s2)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let f4_cos = cosine_sim(&y_f4, &y_ref);
        println!("Blackwell NVFP4 cuBLASLt linear vs BF16: cos={f4_cos:.6}");
        assert!(f4_cos > 0.98, "NVFP4 cos too low: {f4_cos}");
        Ok(())
    }
}
