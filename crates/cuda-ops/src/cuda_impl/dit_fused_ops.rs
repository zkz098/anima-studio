use std::ffi::c_void;

use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{
    CpuStorage, CudaStorage, CustomOp1, CustomOp2, CustomOp3, DType, Layout, Result, Shape,
    Storage, Tensor, bail,
};
use half::bf16;

use super::ffi::{
    anima_fused_rmsnorm_rope_interleaved_bshd_bf16, anima_fused_rmsnorm_tanh_gate_res_bf16,
    anima_fused_swiglu_bf16, anima_fused_swiglu_split_bf16, anima_swiglu_nvfp4_linear_bf16,
    anima_swiglu_split_nvfp4_linear_bf16,
};
use super::{bf16_ptr, f32_ptr, u8_ptr};

struct FusedRmsNormRopeInterleavedOp<'a> {
    weight: &'a Tensor,
    b: usize,
    s: usize,
    h: usize,
    d: usize,
    x_row_stride: usize,
    x_col_offset: usize,
    eps: f32,
}

impl CustomOp3 for FusedRmsNormRopeInterleavedOp<'_> {
    fn name(&self) -> &'static str {
        "anima_fused_rmsnorm_rope_interleaved_bshd_bf16"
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
        bail!("anima_fused_rmsnorm_rope_interleaved_bshd_bf16 is CUDA-only")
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
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        let (ws, wl) = self.weight.storage_and_layout();
        let Storage::Cuda(s_w) = &*ws else {
            bail!("weight must be on CUDA");
        };
        let out_shape = Shape::from_dims(&[self.b, self.s, self.h, self.d]);
        // SAFETY: Output buffer is completely written by the CUDA kernel immediately below.
        let out_slice = unsafe { dev.alloc::<bf16>(self.b * self.s * self.h * self.d) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (wp, _gw) = bf16_ptr(s_w, wl, &stream)?;
        let (cp, _gc) = f32_ptr(s_cos, l_cos, &stream)?;
        let (sp, _gs) = f32_ptr(s_sin, l_sin, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: Device pointers originate from live validated CUDA allocations on the active stream.
            unsafe {
                anima_fused_rmsnorm_rope_interleaved_bshd_bf16(
                    xp as *const c_void,
                    wp as *const c_void,
                    cp as *const c_void,
                    sp as *const c_void,
                    op as *mut c_void,
                    self.b as i32,
                    self.s as i32,
                    self.h as i32,
                    self.d as i32,
                    self.x_row_stride as i32,
                    self.x_col_offset as i32,
                    self.eps,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_fused_rmsnorm_rope_interleaved_bshd_bf16 failed with code {rc}");
        }
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            },
            out_shape,
        ))
    }
}

/// Fused RMSNorm + interleaved 2×2 RoPE on BF16 `[B, S, x_row_stride]` with F32 `cos`/`sin` `[S, D/2]`.
#[allow(clippy::too_many_arguments)]
pub fn fused_rmsnorm_rope_interleaved_bshd_bf16(
    x: &Tensor,
    weight: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    h: usize,
    d: usize,
    x_row_stride: usize,
    x_col_offset: usize,
    eps: f32,
) -> Result<Tensor> {
    let (b, s, _) = x.dims3()?;
    if x.dtype() != DType::BF16 {
        bail!("fused_rmsnorm_rope_interleaved_bshd_bf16 expects BF16 x");
    }
    let x = x.contiguous()?;
    let w = weight.reshape((d,))?.contiguous()?;
    let cos_c = cos.reshape((s, d / 2))?.contiguous()?;
    let sin_c = sin.reshape((s, d / 2))?.contiguous()?;
    x.apply_op3_no_bwd(
        &cos_c,
        &sin_c,
        &FusedRmsNormRopeInterleavedOp {
            weight: &w,
            b,
            s,
            h,
            d,
            x_row_stride,
            x_col_offset,
            eps,
        },
    )
}

struct FusedRmsNormTanhGateResOp<'a> {
    norm_w: &'a Tensor,
    b: usize,
    s: usize,
    d: usize,
    eps: f32,
}

impl CustomOp3 for FusedRmsNormTanhGateResOp<'_> {
    fn name(&self) -> &'static str {
        "anima_fused_rmsnorm_tanh_gate_res_bf16"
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
        bail!("anima_fused_rmsnorm_tanh_gate_res_bf16 is CUDA-only")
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
        let (ws, wl) = self.norm_w.storage_and_layout();
        let Storage::Cuda(s_w) = &*ws else {
            bail!("norm_w must be on CUDA");
        };
        // SAFETY: Output buffer is completely written by the CUDA kernel immediately below.
        let out_slice = unsafe { dev.alloc::<bf16>(self.b * self.s * self.d) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (yp, _gy) = bf16_ptr(s_y, l_y, &stream)?;
        let (wp, _gw) = bf16_ptr(s_w, wl, &stream)?;
        let (gp, _gg) = bf16_ptr(s_g, l_g, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All pointers come from live validated CUDA allocations on the active stream.
            unsafe {
                anima_fused_rmsnorm_tanh_gate_res_bf16(
                    xp as *const c_void,
                    yp as *const c_void,
                    wp as *const c_void,
                    gp as *const c_void,
                    op as *mut c_void,
                    self.b as i32,
                    self.s as i32,
                    self.d as i32,
                    self.eps,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_fused_rmsnorm_tanh_gate_res_bf16 failed with code {rc}");
        }
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            },
            l_x.shape().clone(),
        ))
    }
}

/// Fused `out = x + tanh(gate) * rms_norm(y, norm_w, eps)` on BF16 CUDA tensors.
pub fn fused_rmsnorm_tanh_gate_res_bf16(
    x: &Tensor,
    y: &Tensor,
    norm_w: &Tensor,
    gate: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let (b, s, d) = x.dims3()?;
    let x_c = x.contiguous()?;
    let y_c = y.contiguous()?;
    let w_c = norm_w.reshape((d,))?.contiguous()?;
    let g_c = gate.reshape((b, d))?.contiguous()?;
    x_c.apply_op3_no_bwd(
        &y_c,
        &g_c,
        &FusedRmsNormTanhGateResOp {
            norm_w: &w_c,
            b,
            s,
            d,
            eps,
        },
    )
}

struct FusedSwigluOp {
    m: usize,
    k: usize,
}

impl CustomOp1 for FusedSwigluOp {
    fn name(&self) -> &'static str {
        "anima_fused_swiglu_bf16"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        bail!("anima_fused_swiglu_bf16 is CUDA-only")
    }

    fn cuda_fwd(&self, s_in: &CudaStorage, l_in: &Layout) -> Result<(CudaStorage, Shape)> {
        let dev = s_in.device.clone();
        let stream = dev.cuda_stream();
        let mut out_dims = l_in.dims().to_vec();
        let last = out_dims.len() - 1;
        out_dims[last] = self.k;
        // SAFETY: Output buffer is completely written by the CUDA kernel immediately below.
        let out_slice = unsafe { dev.alloc::<bf16>(self.m * self.k) }?;
        let (ip, _gi) = bf16_ptr(s_in, l_in, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: Pointers come from live validated CUDA allocations on the active stream.
            unsafe {
                anima_fused_swiglu_bf16(
                    ip as *const c_void,
                    op as *mut c_void,
                    self.m as i32,
                    self.k as i32,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_fused_swiglu_bf16 failed with code {rc}");
        }
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            },
            Shape::from_dims(&out_dims),
        ))
    }
}

pub fn fused_swiglu_bf16(up_gate: &Tensor) -> Result<Tensor> {
    let dims = up_gate.dims();
    let k2 = dims[dims.len() - 1];
    let k = k2 / 2;
    let m: usize = dims[..dims.len() - 1].iter().product();
    up_gate
        .contiguous()?
        .apply_op1_no_bwd(&FusedSwigluOp { m, k })
}

struct FusedSwigluSplitOp {
    n_elems: usize,
}

impl CustomOp2 for FusedSwigluSplitOp {
    fn name(&self) -> &'static str {
        "anima_fused_swiglu_split_bf16"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        bail!("anima_fused_swiglu_split_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s1: &CudaStorage,
        l1: &Layout,
        s2: &CudaStorage,
        l2: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let dev = s1.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is completely written by the CUDA kernel immediately below.
        let out_slice = unsafe { dev.alloc::<bf16>(self.n_elems) }?;
        let (p1, _g1) = bf16_ptr(s1, l1, &stream)?;
        let (p2, _g2) = bf16_ptr(s2, l2, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: Pointers come from live validated CUDA allocations on the active stream.
            unsafe {
                anima_fused_swiglu_split_bf16(
                    p1 as *const c_void,
                    p2 as *const c_void,
                    op as *mut c_void,
                    self.n_elems,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_fused_swiglu_split_bf16 failed with code {rc}");
        }
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            },
            l1.shape().clone(),
        ))
    }
}

pub fn fused_swiglu_split_bf16(x1: &Tensor, x3: &Tensor) -> Result<Tensor> {
    let x1_c = x1.contiguous()?;
    let x3_c = x3.contiguous()?;
    let n_elems = x1_c.elem_count();
    x1_c.apply_op2_no_bwd(&x3_c, &FusedSwigluSplitOp { n_elems })
}

struct SwigluNvfp4LinearOp {
    m: usize,
    n: usize,
    k: usize,
    scale_2: f32,
}

impl CustomOp3 for SwigluNvfp4LinearOp {
    fn name(&self) -> &'static str {
        "anima_swiglu_nvfp4_linear_bf16"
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
        bail!("anima_swiglu_nvfp4_linear_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x: &CudaStorage,
        l_x: &Layout,
        s_w: &CudaStorage,
        l_w: &Layout,
        s_ws: &CudaStorage,
        l_ws: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is completely written by cuBLASLt GEMM immediately below.
        let out_slice = unsafe { dev.alloc::<bf16>(self.m * self.n) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (wp, _gw) = u8_ptr(s_w, l_w, &stream)?;
        let (wsp, _gws) = u8_ptr(s_ws, l_ws, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: Pointers come from live validated CUDA allocations on the active stream.
            unsafe {
                anima_swiglu_nvfp4_linear_bf16(
                    xp as *const c_void,
                    wp as *const c_void,
                    wsp as *const c_void,
                    self.scale_2,
                    op as *mut c_void,
                    self.m as i32,
                    self.n as i32,
                    self.k as i32,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_swiglu_nvfp4_linear_bf16 failed with code {rc}");
        }
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            },
            Shape::from_dims(&[self.m, self.n]),
        ))
    }
}

pub fn swiglu_nvfp4_linear(
    up_gate: &Tensor,
    w_fp4: &Tensor,
    w_scale: &Tensor,
    scale_2: f32,
) -> Result<Tensor> {
    let dims = up_gate.dims();
    let k = dims[dims.len() - 1] / 2;
    let m: usize = dims[..dims.len() - 1].iter().product();
    let n = w_fp4.dims()[0];
    let x_c = up_gate.contiguous()?;
    let out = x_c.apply_op3_no_bwd(w_fp4, w_scale, &SwigluNvfp4LinearOp { m, n, k, scale_2 })?;
    let mut out_dims = dims[..dims.len() - 1].to_vec();
    out_dims.push(n);
    out.reshape(out_dims)
}

struct SwigluSplitNvfp4LinearOp<'a> {
    x3: &'a Tensor,
    m: usize,
    n: usize,
    k: usize,
    scale_2: f32,
}

impl CustomOp3 for SwigluSplitNvfp4LinearOp<'_> {
    fn name(&self) -> &'static str {
        "anima_swiglu_split_nvfp4_linear_bf16"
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
        bail!("anima_swiglu_split_nvfp4_linear_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x1: &CudaStorage,
        l_x1: &Layout,
        s_w: &CudaStorage,
        l_w: &Layout,
        s_ws: &CudaStorage,
        l_ws: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let dev = s_x1.device.clone();
        let stream = dev.cuda_stream();
        let (x3s, x3l) = self.x3.storage_and_layout();
        let Storage::Cuda(s_x3) = &*x3s else {
            bail!("x3 must be on CUDA");
        };
        // SAFETY: Output buffer is completely written by cuBLASLt GEMM immediately below.
        let out_slice = unsafe { dev.alloc::<bf16>(self.m * self.n) }?;
        let (x1p, _gx1) = bf16_ptr(s_x1, l_x1, &stream)?;
        let (x3p, _gx3) = bf16_ptr(s_x3, x3l, &stream)?;
        let (wp, _gw) = u8_ptr(s_w, l_w, &stream)?;
        let (wsp, _gws) = u8_ptr(s_ws, l_ws, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: Pointers come from live validated CUDA allocations on the active stream.
            unsafe {
                anima_swiglu_split_nvfp4_linear_bf16(
                    x1p as *const c_void,
                    x3p as *const c_void,
                    wp as *const c_void,
                    wsp as *const c_void,
                    self.scale_2,
                    op as *mut c_void,
                    self.m as i32,
                    self.n as i32,
                    self.k as i32,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_swiglu_split_nvfp4_linear_bf16 failed with code {rc}");
        }
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            },
            Shape::from_dims(&[self.m, self.n]),
        ))
    }
}

pub fn swiglu_split_nvfp4_linear(
    x1: &Tensor,
    x3: &Tensor,
    w_fp4: &Tensor,
    w_scale: &Tensor,
    scale_2: f32,
) -> Result<Tensor> {
    let dims = x1.dims();
    let k = dims[dims.len() - 1];
    let m: usize = dims[..dims.len() - 1].iter().product();
    let n = w_fp4.dims()[0];
    let x1_c = x1.contiguous()?;
    let x3_c = x3.contiguous()?;
    let out = x1_c.apply_op3_no_bwd(
        w_fp4,
        w_scale,
        &SwigluSplitNvfp4LinearOp {
            x3: &x3_c,
            m,
            n,
            k,
            scale_2,
        },
    )?;
    let mut out_dims = dims[..dims.len() - 1].to_vec();
    out_dims.push(n);
    out.reshape(out_dims)
}
