use candle_core::{DType, Result, Tensor};

#[cfg(feature = "cuda")]
mod cuda_impl {
    use std::ffi::c_void;

    use candle_core::cuda_backend::CudaStorageSlice;
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;
    use candle_core::{
        CpuStorage, CudaStorage, CustomOp2, CustomOp3, DType, Device, Layout, Result, Shape,
        Storage, Tensor, bail,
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

        fn anima_fused_rmsnorm_bf16(
            x: *const c_void,
            w: *const c_void,
            out: *mut c_void,
            rows: i32,
            d: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_fused_adaln_layernorm_bf16(
            x: *const c_void,
            scale: *const c_void,
            shift: *const c_void,
            out: *mut c_void,
            g: i32,
            s: i32,
            d: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_fused_rope_3d_bshd_bf16(
            x: *const c_void,
            cos_ptr: *const c_void,
            sin_ptr: *const c_void,
            out: *mut c_void,
            b: i32,
            s: i32,
            h: i32,
            d: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_fused_residual_gate_bf16(
            x: *const c_void,
            y: *const c_void,
            gate: *const c_void,
            out: *mut c_void,
            g: i32,
            s: i32,
            d: i32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_adaln_quantize_nvfp4_bf16(
            x: *const c_void,
            scale: *const c_void,
            shift: *const c_void,
            out_q: *mut c_void,
            out_scale: *mut c_void,
            out_amax: *mut c_void,
            g: i32,
            s: i32,
            d: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;

        fn anima_nvfp4_linear_prequant_bf16(
            x_q: *const c_void,
            x_scale: *const c_void,
            x_amax: *const c_void,
            w_fp4: *const c_void,
            w_scale_blocked: *const c_void,
            w_scale_2: f32,
            y_bf16: *mut c_void,
            m: i32,
            n: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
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

    fn f32_ptr<'a>(
        s: &'a CudaStorage,
        l: &Layout,
        stream: &'a candle_core::cuda_backend::cudarc::driver::CudaStream,
    ) -> Result<(u64, candle_core::cuda_backend::cudarc::driver::SyncOnDrop<'a>)> {
        let slice = s.as_cuda_slice::<f32>()?;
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

    struct Fa2BshdAttnOp {
        scale: f32,
        is_causal: bool,
    }

    impl CustomOp3 for Fa2BshdAttnOp {
        fn name(&self) -> &'static str {
            "anima_fa2_bshd_bf16"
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
            bail!("anima_fa2_bshd_bf16 is CUDA-only")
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
            let (b, sq, h, d) = l_q.shape().dims4()?;
            let (bk, sk, h_k, dk) = l_k.shape().dims4()?;
            let (bv, sv, h_v, dv) = l_v.shape().dims4()?;
            if bk != b || bv != b || sv != sk || h_v != h_k || dk != d || dv != d {
                bail!(
                    "anima_fa2_bshd_bf16 shape mismatch: q={:?}, k={:?}, v={:?}",
                    l_q.shape(),
                    l_k.shape(),
                    l_v.shape()
                );
            }
            if h_k == 0 || h % h_k != 0 {
                bail!("anima_fa2_bshd_bf16 invalid head counts: h={h}, h_k={h_k}");
            }
            if d != 64 && d != 128 {
                bail!("anima_fa2_bshd_bf16 supports only D=64 or D=128, got D={d}");
            }

            let dev = s_q.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(b * sq * h * d) }?;

            let (qp, _gq) = bf16_ptr(s_q, l_q, &stream)?;
            let (kp, _gk) = bf16_ptr(s_k, l_k, &stream)?;
            let (vp, _gv) = bf16_ptr(s_v, l_v, &stream)?;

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
                        (sq * h * d) as u32,
                        (sk * h_k * d) as u32,
                        (sk * h_k * d) as u32,
                        (sq * h * d) as u32,
                        (h * d) as u32,
                        (h_k * d) as u32,
                        (h_k * d) as u32,
                        (h * d) as u32,
                        d as u32,
                        d as u32,
                        d as u32,
                        d as u32,
                        self.scale,
                        i32::from(self.is_causal),
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_fa2_bshd_bf16 failed with error code {rc}");
            }

            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[b, sq, h, d])))
        }
    }

    pub fn flash_attn_fa2_bshd(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
        is_causal: bool,
    ) -> Result<Tensor> {
        let q = q.contiguous()?;
        let k = k.contiguous()?;
        let v = v.contiguous()?;
        q.apply_op3_no_bwd(&k, &v, &Fa2BshdAttnOp { scale, is_causal })
    }

    struct FusedRmsNormOp {
        eps: f32,
    }

    impl CustomOp2 for FusedRmsNormOp {
        fn name(&self) -> &'static str {
            "anima_fused_rmsnorm_bf16"
        }

        fn cpu_fwd(
            &self,
            _s1: &CpuStorage,
            _l1: &Layout,
            _s2: &CpuStorage,
            _l2: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            bail!("anima_fused_rmsnorm_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_w: &CudaStorage,
            l_w: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let dims = l_x.dims();
            let d = dims[dims.len() - 1];
            let rows: usize = dims[..dims.len() - 1].iter().product();
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(rows * d) }?;
            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (wp, _gw) = bf16_ptr(s_w, l_w, &stream)?;
            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_fused_rmsnorm_bf16(
                        xp as *const c_void,
                        wp as *const c_void,
                        op as *mut c_void,
                        rows as i32,
                        d as i32,
                        self.eps,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_fused_rmsnorm_bf16 failed with error code {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, l_x.shape().clone()))
        }
    }

    pub fn fused_rmsnorm_bf16(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
        let x = x.contiguous()?;
        let w = weight.contiguous()?;
        x.apply_op2_no_bwd(&w, &FusedRmsNormOp { eps })
    }

    struct FusedAdalnLayerNormOp {
        g: usize,
        s: usize,
        d: usize,
        eps: f32,
    }

    impl CustomOp3 for FusedAdalnLayerNormOp {
        fn name(&self) -> &'static str {
            "anima_fused_adaln_layernorm_bf16"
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
            bail!("anima_fused_adaln_layernorm_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_scale: &CudaStorage,
            l_scale: &Layout,
            s_shift: &CudaStorage,
            l_shift: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(self.g * self.s * self.d) }?;
            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (scp, _gsc) = bf16_ptr(s_scale, l_scale, &stream)?;
            let (shp, _gsh) = bf16_ptr(s_shift, l_shift, &stream)?;
            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_fused_adaln_layernorm_bf16(
                        xp as *const c_void,
                        scp as *const c_void,
                        shp as *const c_void,
                        op as *mut c_void,
                        self.g as i32,
                        self.s as i32,
                        self.d as i32,
                        self.eps,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_fused_adaln_layernorm_bf16 failed with error code {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, l_x.shape().clone()))
        }
    }

    pub fn fused_adaln_layernorm_bf16(
        x: &Tensor,
        scale: &Tensor,
        shift: &Tensor,
        eps: f32,
    ) -> Result<Tensor> {
        let orig_shape = x.shape().clone();
        let (g, d) = scale.dims2()?;
        let total = x.elem_count();
        if g == 0 || d == 0 || total % (g * d) != 0 {
            bail!(
                "fused_adaln_layernorm_bf16 shape mismatch: x={:?}, scale={:?}",
                x.shape(),
                scale.shape()
            );
        }
        let s = total / (g * d);
        let x = x.contiguous()?;
        let scale = scale.contiguous()?;
        let shift = shift.contiguous()?;
        let out = x.apply_op3_no_bwd(&scale, &shift, &FusedAdalnLayerNormOp { g, s, d, eps })?;
        if out.shape() != &orig_shape {
            out.reshape(orig_shape)
        } else {
            Ok(out)
        }
    }

    struct FusedRope3dBshdOp;

    impl CustomOp3 for FusedRope3dBshdOp {
        fn name(&self) -> &'static str {
            "anima_fused_rope_3d_bshd_bf16"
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
            bail!("anima_fused_rope_3d_bshd_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_cos: &CudaStorage,
            l_cos: &Layout,
            s_sin: &CudaStorage,
            l_sin: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (b, s, h, d) = l_x.shape().dims4()?;
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(b * s * h * d) }?;
            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (cp, _gc) = bf16_ptr(s_cos, l_cos, &stream)?;
            let (sp, _gs) = bf16_ptr(s_sin, l_sin, &stream)?;
            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_fused_rope_3d_bshd_bf16(
                        xp as *const c_void,
                        cp as *const c_void,
                        sp as *const c_void,
                        op as *mut c_void,
                        b as i32,
                        s as i32,
                        h as i32,
                        d as i32,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_fused_rope_3d_bshd_bf16 failed with error code {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[b, s, h, d])))
        }
    }

    pub fn fused_rope_3d_bshd_bf16(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let (_b, s, _h, d) = x.dims4()?;
        let x = x.contiguous()?;
        let cos = cos.reshape((s, d))?.contiguous()?;
        let sin = sin.reshape((s, d))?.contiguous()?;
        x.apply_op3_no_bwd(&cos, &sin, &FusedRope3dBshdOp)
    }

    struct FusedResidualGateOp {
        g: usize,
        s: usize,
        d: usize,
    }

    impl CustomOp3 for FusedResidualGateOp {
        fn name(&self) -> &'static str {
            "anima_fused_residual_gate_bf16"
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
            bail!("anima_fused_residual_gate_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_x: &CudaStorage,
            l_x: &Layout,
            s_y: &CudaStorage,
            l_y: &Layout,
            s_g: &CudaStorage,
            l_g: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let dev = s_x.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(self.g * self.s * self.d) }?;
            let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
            let (yp, _gy) = bf16_ptr(s_y, l_y, &stream)?;
            let (gp, _gg) = bf16_ptr(s_g, l_g, &stream)?;
            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_fused_residual_gate_bf16(
                        xp as *const c_void,
                        yp as *const c_void,
                        gp as *const c_void,
                        op as *mut c_void,
                        self.g as i32,
                        self.s as i32,
                        self.d as i32,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_fused_residual_gate_bf16 failed with error code {rc}");
            }
            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, l_x.shape().clone()))
        }
    }

    pub fn fused_residual_gate_bf16(x: &Tensor, y: &Tensor, gate: &Tensor) -> Result<Tensor> {
        let (g, d) = gate.dims2()?;
        let total = x.elem_count();
        if g == 0 || d == 0 || total % (g * d) != 0 || y.shape() != x.shape() {
            bail!(
                "fused_residual_gate_bf16 shape mismatch: x={:?}, y={:?}, gate={:?}",
                x.shape(),
                y.shape(),
                gate.shape()
            );
        }
        let s = total / (g * d);
        let x = x.contiguous()?;
        let y = y.contiguous()?;
        let gate = gate.contiguous()?;
        x.apply_op3_no_bwd(&y, &gate, &FusedResidualGateOp { g, s, d })
    }

    pub fn adaln_quantize_nvfp4_bf16(
        x: &Tensor,
        scale: &Tensor,
        shift: &Tensor,
        eps: f32,
    ) -> Result<super::Nvfp4Quantized> {
        let (g, d) = scale.dims2()?;
        let total = x.elem_count();
        if g == 0 || d == 0 || (d % 16) != 0 || total % (g * d) != 0 {
            bail!(
                "adaln_quantize_nvfp4_bf16 shape mismatch: x={:?}, scale={:?}",
                x.shape(),
                scale.shape()
            );
        }
        let s = total / (g * d);
        let m = g * s;
        let m_pad = m.div_ceil(128) * 128;
        let scale_cols = d / 16;
        let n_cb = scale_cols.div_ceil(4);
        let scale_cols_pad = n_cb * 4;
        let packed_cols = d / 2;

        let x = x.contiguous()?;
        let scale = scale.contiguous()?;
        let shift = shift.contiguous()?;
        let dev = x.device();

        let q = Tensor::zeros((m_pad, packed_cols), DType::U8, dev)?;
        let q_scale = Tensor::zeros((m_pad, scale_cols_pad), DType::U8, dev)?;
        let amax = Tensor::zeros((1,), DType::F32, dev)?;

        {
            let (xs, xl) = x.storage_and_layout();
            let (scs, scl) = scale.storage_and_layout();
            let (shs, shl) = shift.storage_and_layout();
            let (qs, ql) = q.storage_and_layout();
            let (qss, qsl) = q_scale.storage_and_layout();
            let (ams, aml) = amax.storage_and_layout();
            let (
                Storage::Cuda(xc),
                Storage::Cuda(scc),
                Storage::Cuda(shc),
                Storage::Cuda(qc),
                Storage::Cuda(qsc),
                Storage::Cuda(amc),
            ) = (&*xs, &*scs, &*shs, &*qs, &*qss, &*ams)
            else {
                bail!("adaln_quantize_nvfp4_bf16 requires CUDA tensors");
            };
            let stream = xc.device.cuda_stream();
            let (xp, _gx) = bf16_ptr(xc, xl, &stream)?;
            let (scp, _gsc) = bf16_ptr(scc, scl, &stream)?;
            let (shp, _gsh) = bf16_ptr(shc, shl, &stream)?;
            let (qp, _gq) = u8_ptr(qc, ql, &stream)?;
            let (qsp, _gqs) = u8_ptr(qsc, qsl, &stream)?;
            let (amp, _gam) = f32_ptr(amc, aml, &stream)?;
            let rc = unsafe {
                anima_adaln_quantize_nvfp4_bf16(
                    xp as *const c_void,
                    scp as *const c_void,
                    shp as *const c_void,
                    qp as *mut c_void,
                    qsp as *mut c_void,
                    amp as *mut c_void,
                    g as i32,
                    s as i32,
                    d as i32,
                    eps,
                    stream.cu_stream() as *mut c_void,
                )
            };
            if rc != 0 {
                bail!("anima_adaln_quantize_nvfp4_bf16 failed with error code {rc}");
            }
        }

        Ok(super::Nvfp4Quantized {
            q,
            scale: q_scale,
            amax,
            m,
            k: d,
        })
    }

    struct Nvfp4LinearPrequantOp<'a> {
        x_scale: &'a Tensor,
        x_amax: &'a Tensor,
        m: usize,
        k: usize,
        scale_2: f32,
    }

    impl CustomOp3 for Nvfp4LinearPrequantOp<'_> {
        fn name(&self) -> &'static str {
            "anima_nvfp4_linear_prequant_bf16"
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
            bail!("anima_nvfp4_linear_prequant_bf16 is CUDA-only")
        }

        fn cuda_fwd(
            &self,
            s_xq: &CudaStorage,
            l_xq: &Layout,
            s_w: &CudaStorage,
            l_w: &Layout,
            s_ws: &CudaStorage,
            l_ws: &Layout,
        ) -> Result<(CudaStorage, Shape)> {
            let (n, _packed_k) = l_w.shape().dims2()?;
            let dev = s_xq.device.clone();
            let stream = dev.cuda_stream();
            let out_slice = unsafe { dev.alloc::<bf16>(self.m * n) }?;

            let (xss, xsl) = self.x_scale.storage_and_layout();
            let (ams, aml) = self.x_amax.storage_and_layout();
            let (Storage::Cuda(xsc), Storage::Cuda(amc)) = (&*xss, &*ams) else {
                bail!("nvfp4_linear_prequant requires CUDA scale/amax tensors");
            };

            let (xqp, _gxq) = u8_ptr(s_xq, l_xq, &stream)?;
            let (xsp, _gxs) = u8_ptr(xsc, xsl, &stream)?;
            let (amp, _gam) = f32_ptr(amc, aml, &stream)?;
            let (wp, _gw) = u8_ptr(s_w, l_w, &stream)?;
            let (wsp, _gws) = u8_ptr(s_ws, l_ws, &stream)?;

            let rc = {
                let (op, _go) = out_slice.device_ptr(&stream);
                unsafe {
                    anima_nvfp4_linear_prequant_bf16(
                        xqp as *const c_void,
                        xsp as *const c_void,
                        amp as *const c_void,
                        wp as *const c_void,
                        wsp as *const c_void,
                        self.scale_2,
                        op as *mut c_void,
                        self.m as i32,
                        n as i32,
                        self.k as i32,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            };
            if rc != 0 {
                bail!("anima_nvfp4_linear_prequant_bf16 failed with error code {rc}");
            }

            let out_storage = CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            };
            Ok((out_storage, Shape::from_dims(&[self.m, n])))
        }
    }

    pub fn nvfp4_linear_prequant(
        xq: &super::Nvfp4Quantized,
        w_fp4: &Tensor,
        w_scale_blocked: &Tensor,
        w_scale_2: f32,
        leading_dims: &[usize],
    ) -> Result<Tensor> {
        let y2 = xq.q.apply_op3_no_bwd(
            w_fp4,
            w_scale_blocked,
            &Nvfp4LinearPrequantOp {
                x_scale: &xq.scale,
                x_amax: &xq.amax,
                m: xq.m,
                k: xq.k,
                scale_2: w_scale_2,
            },
        )?;
        let n = y2.dims()[1];
        let mut out_dims = leading_dims.to_vec();
        out_dims.push(n);
        y2.reshape(out_dims)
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

/// Returns true when a `[B, S, H, D]` tensor should dispatch to zero-transpose BSHD FA2.
pub fn supports_flash_attn_bshd(q: &Tensor) -> bool {
    cfg!(feature = "cuda")
        && selected_attn_backend() == AttnBackend::Fa2
        && q.device().is_cuda()
        && q.dtype() == DType::BF16
        && q.rank() == 4
        && matches!(q.dims()[3], 64 | 128)
}

/// Pre-quantized NVFP4 activation produced by `adaln_quantize_nvfp4_bf16`
/// and shared across Q/K/V (or fed directly into MLP layer1) without BF16 roundtrip.
#[derive(Debug, Clone)]
pub struct Nvfp4Quantized {
    pub q: Tensor,
    pub scale: Tensor,
    pub amax: Tensor,
    pub m: usize,
    pub k: usize,
}

/// Zero-transpose Official FlashAttention-2 operating directly on `[B, S, H, D]` BF16 tensors.
pub fn flash_attn_fa2_bshd(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::flash_attn_fa2_bshd(q, k, v, scale, is_causal);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, scale, is_causal);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fused_rmsnorm_bf16(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::fused_rmsnorm_bf16(x, weight, eps);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, weight, eps);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fused_adaln_layernorm_bf16(
    x: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::fused_adaln_layernorm_bf16(x, scale, shift, eps);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, scale, shift, eps);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fused_rope_3d_bshd_bf16(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::fused_rope_3d_bshd_bf16(x, cos, sin);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, cos, sin);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fused_residual_gate_bf16(x: &Tensor, y: &Tensor, gate: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::fused_residual_gate_bf16(x, y, gate);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, y, gate);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn adaln_quantize_nvfp4_bf16(
    x: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    eps: f32,
) -> Result<Nvfp4Quantized> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::adaln_quantize_nvfp4_bf16(x, scale, shift, eps);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, scale, shift, eps);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn nvfp4_linear_prequant(
    xq: &Nvfp4Quantized,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
    leading_dims: &[usize],
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        return cuda_impl::nvfp4_linear_prequant(xq, w_fp4, w_scale_blocked, w_scale_2, leading_dims);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (xq, w_fp4, w_scale_blocked, w_scale_2, leading_dims);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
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

    #[test]
    fn fused_bf16_ops_and_adaln_nvfp4_prequant_accuracy() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let eps = 1e-6f32;

        // 1. fused_rmsnorm_bf16 (D=128 warp path & D=2048 block path)
        for &d in &[128usize, 2048usize] {
            let x = Tensor::randn(0.0f32, 1.0, (2, 17, 4, d), &dev)?.to_dtype(DType::BF16)?;
            let w = Tensor::randn(1.0f32, 0.2, (d,), &dev)?.to_dtype(DType::BF16)?;
            let got = fused_rmsnorm_bf16(&x, &w, eps)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let xf = x.to_dtype(DType::F32)?;
            let wf = w.to_dtype(DType::F32)?;
            let rms = (xf.sqr()?.mean_keepdim(xf.rank() - 1)? + eps as f64)?.sqrt()?;
            let ref_out = xf
                .broadcast_div(&rms)?
                .broadcast_mul(&wf)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let cos = cosine_sim(&got, &ref_out);
            let max_err = got
                .iter()
                .zip(ref_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("fused_rmsnorm_bf16 D={d}: cos={cos:.6} max_err={max_err:.5}");
            assert!(cos > 0.9999 && max_err < 0.05);
        }

        // 2. fused_adaln_layernorm_bf16 (D=2048 register-resident & D=1280 general)
        for &d in &[2048usize, 1280usize] {
            let (g, s) = (2usize, 64usize);
            let x = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
            let scale = Tensor::randn(0.0f32, 0.3, (g, d), &dev)?.to_dtype(DType::BF16)?;
            let shift = Tensor::randn(0.0f32, 0.3, (g, d), &dev)?.to_dtype(DType::BF16)?;
            let got = fused_adaln_layernorm_bf16(&x, &scale, &shift, eps)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let xf = x.to_dtype(DType::F32)?;
            let mean = xf.mean_keepdim(2)?;
            let centered = xf.broadcast_sub(&mean)?;
            let var = centered.sqr()?.mean_keepdim(2)?;
            let norm = centered.broadcast_div(&(var + eps as f64)?.sqrt()?)?;
            let scf = (scale.to_dtype(DType::F32)?.unsqueeze(1)? + 1.0)?;
            let shf = shift.to_dtype(DType::F32)?.unsqueeze(1)?;
            let ref_out = norm
                .broadcast_mul(&scf)?
                .broadcast_add(&shf)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let cos = cosine_sim(&got, &ref_out);
            let max_err = got
                .iter()
                .zip(ref_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("fused_adaln_layernorm_bf16 D={d}: cos={cos:.6} max_err={max_err:.5}");
            assert!(cos > 0.9999 && max_err < 0.05);
        }

        // 3. fused_rope_3d_bshd_bf16 vs split-half RoPE
        {
            let (b, s, h, d) = (2usize, 64usize, 16usize, 128usize);
            let x_bshd = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
            let ang = Tensor::randn(0.0f32, 1.0, (1, 1, s, d / 2), &dev)?;
            let cos_half = ang.cos()?;
            let sin_half = ang.sin()?;
            let cos_t = Tensor::cat(&[&cos_half, &cos_half], 3)?.to_dtype(DType::BF16)?;
            let sin_t = Tensor::cat(&[&sin_half, &sin_half], 3)?.to_dtype(DType::BF16)?;

            let got = fused_rope_3d_bshd_bf16(&x_bshd, &cos_t, &sin_t)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let x_bhsd = x_bshd.transpose(1, 2)?.contiguous()?;
            let x1 = x_bhsd.narrow(3, 0, d / 2)?;
            let x2 = x_bhsd.narrow(3, d / 2, d / 2)?;
            let rot = Tensor::cat(&[&x2.neg()?, &x1], 3)?;
            let ref_out = x_bhsd
                .broadcast_mul(&cos_t)?
                .broadcast_add(&rot.broadcast_mul(&sin_t)?)?
                .transpose(1, 2)?
                .contiguous()?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let cos = cosine_sim(&got, &ref_out);
            let max_err = got
                .iter()
                .zip(ref_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("fused_rope_3d_bshd_bf16: cos={cos:.6} max_err={max_err:.5}");
            assert!(cos > 0.9999 && max_err < 0.03);
        }

        // 4. fused_residual_gate_bf16
        {
            let (g, s, d) = (2usize, 64usize, 2048usize);
            let x = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
            let y = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
            let gate = Tensor::randn(0.0f32, 0.5, (g, d), &dev)?.to_dtype(DType::BF16)?;
            let got = fused_residual_gate_bf16(&x, &y, &gate)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let ref_out = (x.to_dtype(DType::F32)?
                + y.to_dtype(DType::F32)?
                    .broadcast_mul(&gate.to_dtype(DType::F32)?.unsqueeze(1)?)?)?
            .flatten_all()?
            .to_vec1::<f32>()?;
            let cos = cosine_sim(&got, &ref_out);
            let max_err = got
                .iter()
                .zip(ref_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("fused_residual_gate_bf16: cos={cos:.6} max_err={max_err:.5}");
            assert!(cos > 0.9999 && max_err < 0.03);
        }

        // 5. flash_attn_fa2_bshd vs flash_attn_fa2 (BHSD)
        {
            let (b, s, h, d) = (2usize, 256usize, 16usize, 128usize);
            let q_bshd = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
            let k_bshd = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
            let v_bshd = Tensor::randn(0.0f32, 0.5, (b, s, h, d), &dev)?.to_dtype(DType::BF16)?;
            let scale = (d as f64).powf(-0.5) as f32;
            let got = flash_attn_fa2_bshd(&q_bshd, &k_bshd, &v_bshd, scale, false)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let ref_out = flash_attn_fa2(
                &q_bshd.transpose(1, 2)?,
                &k_bshd.transpose(1, 2)?,
                &v_bshd.transpose(1, 2)?,
                scale,
                false,
            )?
            .transpose(1, 2)?
            .contiguous()?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
            let cos = cosine_sim(&got, &ref_out);
            println!("flash_attn_fa2_bshd vs BHSD: cos={cos:.6}");
            assert!(cos > 0.99999);
        }

        // 6. adaln_quantize_nvfp4_bf16 + nvfp4_linear_prequant vs fused_adaln + nvfp4_linear
        let fp4_path = Path::new("/home/zkz098/ComfyUI/models/diffusion_models/MiaoMiao RealSkin _Anima2.9b_v1_n_nvfp4.safetensors");
        if fp4_path.exists() {
            let key = "net.blocks.2.self_attn.q_proj.weight";
            let f4_file = File::open(fp4_path)?;
            let f4_mmap = unsafe { MmapOptions::new().map(&f4_file)? };
            let f4_st = SafeTensors::deserialize(&f4_mmap).unwrap();
            let f4_wv = f4_st.tensor(key).unwrap();
            let f4_sv = f4_st.tensor(&format!("{key}_scale")).unwrap();
            let f4_s2v = f4_st.tensor(&format!("{key}_scale_2")).unwrap();
            let s2 = f32::from_le_bytes(f4_s2v.data().try_into().unwrap());
            let f4_w = Tensor::from_raw_buffer(f4_wv.data(), DType::U8, f4_wv.shape(), &dev)?;
            let f4_s = Tensor::from_raw_buffer(f4_sv.data(), DType::U8, f4_sv.shape(), &dev)?;

            let (g, s, d) = (2usize, 150usize, 2048usize);
            let x = Tensor::randn(0.0f32, 1.0, (g, s, d), &dev)?.to_dtype(DType::BF16)?;
            let scale = Tensor::randn(0.0f32, 0.3, (g, d), &dev)?.to_dtype(DType::BF16)?;
            let shift = Tensor::randn(0.0f32, 0.3, (g, d), &dev)?.to_dtype(DType::BF16)?;

            let xq = adaln_quantize_nvfp4_bf16(&x, &scale, &shift, eps)?;
            let got = nvfp4_linear_prequant(&xq, &f4_w, &f4_s, s2, &[g, s])?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let mod_bf16 = fused_adaln_layernorm_bf16(&x, &scale, &shift, eps)?;
            let ref_out = nvfp4_linear(&mod_bf16, &f4_w, &f4_s, s2)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let cos = cosine_sim(&got, &ref_out);
            println!("adaln_quantize_nvfp4_bf16 + prequant vs fused_adaln + nvfp4_linear: cos={cos:.6}");
            assert!(cos > 0.999, "AdaLN NVFP4 prequant cos too low: {cos}");
        }
        Ok(())
    }
}
