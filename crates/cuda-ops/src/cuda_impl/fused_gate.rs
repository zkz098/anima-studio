use std::ffi::c_void;

use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{
    CpuStorage, CudaStorage, CustomOp2, CustomOp3, DType, Layout, Result, Shape, Storage, Tensor,
    bail,
};
use half::bf16;

use super::bf16_ptr;
use super::ffi::*;

struct FusedRmsNormRope3dOp<'a> {
    weight: &'a Tensor,
    b: usize,
    s: usize,
    h: usize,
    d: usize,
    x_row_stride: usize,
    x_col_offset: usize,
    eps: f32,
}

impl CustomOp3 for FusedRmsNormRope3dOp<'_> {
    fn name(&self) -> &'static str {
        "anima_fused_rmsnorm_rope_3d_bshd_bf16"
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
        bail!("anima_fused_rmsnorm_rope_3d_bshd_bf16 is CUDA-only")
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
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(self.b * self.s * self.h * self.d) }?;
        let (ws, wl) = self.weight.storage_and_layout();
        let Storage::Cuda(wc) = &*ws else {
            bail!("fused_rmsnorm_rope_3d_bshd_bf16 requires CUDA weight");
        };
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (wp, _gw) = bf16_ptr(wc, wl, &stream)?;
        let (cp, _gc) = bf16_ptr(s_cos, l_cos, &stream)?;
        let (sp, _gs) = bf16_ptr(s_sin, l_sin, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers passed to `anima_fused_rmsnorm_rope_3d_bshd_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_fused_rmsnorm_rope_3d_bshd_bf16(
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
            bail!("anima_fused_rmsnorm_rope_3d_bshd_bf16 failed with error code {rc}");
        }
        let out_storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: dev,
        };
        Ok((
            out_storage,
            Shape::from_dims(&[self.b, self.s, self.h, self.d]),
        ))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn fused_rmsnorm_rope_3d_bshd_bf16(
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
    let dims = x.dims();
    let (b, s) = (dims[0], dims[1]);
    let x = x.contiguous()?;
    let w = weight.contiguous()?;
    let cos = cos.reshape((s, d))?.contiguous()?;
    let sin = sin.reshape((s, d))?.contiguous()?;
    x.apply_op3_no_bwd(
        &cos,
        &sin,
        &FusedRmsNormRope3dOp {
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

struct FusedChannelRmsNormOp {
    b: usize,
    c: usize,
    hw: usize,
    apply_silu: bool,
}

impl CustomOp2 for FusedChannelRmsNormOp {
    fn name(&self) -> &'static str {
        "anima_fused_channel_rmsnorm_bf16"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        bail!("anima_fused_channel_rmsnorm_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x: &CudaStorage,
        l_x: &Layout,
        s_g: &CudaStorage,
        l_g: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(self.b * self.c * self.hw) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (gp, _gg) = bf16_ptr(s_g, l_g, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers passed to `anima_fused_channel_rmsnorm_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_fused_channel_rmsnorm_bf16(
                    xp as *const c_void,
                    gp as *const c_void,
                    op as *mut c_void,
                    self.b as i32,
                    self.c as i32,
                    self.hw as i32,
                    i32::from(self.apply_silu),
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_fused_channel_rmsnorm_bf16 failed with error code {rc}");
        }
        let out_storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: dev,
        };
        Ok((out_storage, l_x.shape().clone()))
    }
}

pub fn fused_channel_rmsnorm_bf16(x: &Tensor, gamma: &Tensor, apply_silu: bool) -> Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    let hw = h * w;
    if gamma.elem_count() != c {
        bail!(
            "fused_channel_rmsnorm_bf16 gamma mismatch: x={:?}, gamma={:?}",
            x.shape(),
            gamma.shape()
        );
    }
    let x = x.contiguous()?;
    let g = gamma.reshape((c,))?.contiguous()?;
    x.apply_op2_no_bwd(
        &g,
        &FusedChannelRmsNormOp {
            b,
            c,
            hw,
            apply_silu,
        },
    )
}

struct ResidualGateAdalnPackedOp<'a> {
    mod_next: &'a Tensor,
    g: usize,
    s: usize,
    d: usize,
    mod_prev_stride: usize,
    mod_next_stride: usize,
    eps: f32,
}

impl CustomOp3 for ResidualGateAdalnPackedOp<'_> {
    fn name(&self) -> &'static str {
        "anima_residual_gate_adaln_layernorm_packed_bf16"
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
        bail!("anima_residual_gate_adaln_layernorm_packed_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x: &CudaStorage,
        l_x: &Layout,
        s_y: &CudaStorage,
        l_y: &Layout,
        s_mp: &CudaStorage,
        l_mp: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let m = self.g * self.s;
        let (mn_s, mn_l) = self.mod_next.storage_and_layout();
        let Storage::Cuda(mnc) = &*mn_s else {
            bail!("residual_gate_adaln_layernorm_packed requires CUDA mod_next");
        };
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(2 * m * self.d) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (yp, _gy) = bf16_ptr(s_y, l_y, &stream)?;
        let (mpp, _gmp) = bf16_ptr(s_mp, l_mp, &stream)?;
        let (mnp, _gmn) = bf16_ptr(mnc, mn_l, &stream)?;
        let rc = {
            let (op_base, _go) = out_slice.device_ptr(&stream);
            let plane_bytes = (m * self.d * 2) as u64;
            // SAFETY: All device pointers passed to `anima_residual_gate_adaln_layernorm_packed_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_residual_gate_adaln_layernorm_packed_bf16(
                    xp as *const c_void,
                    yp as *const c_void,
                    mpp as *const c_void,
                    mnp as *const c_void,
                    op_base as *mut c_void,
                    (op_base + plane_bytes) as *mut c_void,
                    self.g as i32,
                    self.s as i32,
                    self.d as i32,
                    self.mod_prev_stride as i32,
                    self.mod_next_stride as i32,
                    self.eps,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_residual_gate_adaln_layernorm_packed_bf16 failed with error code {rc}");
        }
        let out_storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: dev,
        };
        Ok((out_storage, Shape::from_dims(&[2, m, self.d])))
    }
}

pub fn residual_gate_adaln_layernorm_packed_bf16(
    x: &Tensor,
    y: &Tensor,
    mod_prev: &Tensor,
    mod_next: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    let orig_shape = x.shape().clone();
    let x_dims = x.dims();
    let d = x_dims[x_dims.len() - 1];
    let (g, mod_prev_stride) = mod_prev.dims2()?;
    let (g2, mod_next_stride) = mod_next.dims2()?;
    let total = x.elem_count();
    if g == 0
        || g != g2
        || d == 0
        || mod_prev_stride < 3 * d
        || mod_next_stride < 2 * d
        || !total.is_multiple_of(g * d)
        || y.shape() != x.shape()
    {
        bail!(
            "residual_gate_adaln_layernorm_packed_bf16 shape mismatch: x={:?}, y={:?}, mp={:?}, mn={:?}",
            x.shape(),
            y.shape(),
            mod_prev.shape(),
            mod_next.shape()
        );
    }
    let s = total / (g * d);
    let x = x.contiguous()?;
    let y = y.contiguous()?;
    let mod_prev = mod_prev.contiguous()?;
    let mod_next = mod_next.contiguous()?;
    let packed = x.apply_op3_no_bwd(
        &y,
        &mod_prev,
        &ResidualGateAdalnPackedOp {
            mod_next: &mod_next,
            g,
            s,
            d,
            mod_prev_stride,
            mod_next_stride,
            eps,
        },
    )?;
    let out_x = packed.narrow(0, 0, 1)?.reshape(orig_shape.clone())?;
    let out_norm = packed.narrow(0, 1, 1)?.reshape(orig_shape)?;
    Ok((out_x, out_norm))
}

pub fn rel_l1_diff_bf16(a: &Tensor, b: &Tensor) -> Result<f32> {
    if a.shape() != b.shape() || a.dtype() != DType::BF16 || b.dtype() != DType::BF16 {
        bail!(
            "rel_l1_diff_bf16 requires matching BF16 shapes, got {:?}/{:?} vs {:?}/{:?}",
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
        bail!("rel_l1_diff_bf16 requires contiguous tensors");
    }
    let (Storage::Cuda(a_cs), Storage::Cuda(b_cs)) = (&*a_s, &*b_s) else {
        bail!("rel_l1_diff_bf16 CUDA path requires CUDA tensors");
    };
    let stream = a_cs.device.cuda_stream();
    let (ap, _ga) = bf16_ptr(a_cs, a_l, &stream)?;
    let (bp, _gb) = bf16_ptr(b_cs, b_l, &stream)?;
    let mut pair = [0.0f32; 2];
    // SAFETY: All device pointers passed to `anima_rel_l1_diff_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
    let rc = unsafe {
        anima_rel_l1_diff_bf16(
            ap as *const c_void,
            bp as *const c_void,
            pair.as_mut_ptr(),
            n,
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_rel_l1_diff_bf16 failed with error code {rc}");
    }
    Ok(pair[0] / pair[1].max(1e-6))
}

fn elemwise_into_bf16(a: &Tensor, b: &Tensor, out: &Tensor, is_add: bool) -> Result<()> {
    if a.shape() != b.shape()
        || a.shape() != out.shape()
        || a.dtype() != DType::BF16
        || b.dtype() != DType::BF16
        || out.dtype() != DType::BF16
    {
        bail!(
            "elemwise_into_bf16 shape/dtype mismatch: a={:?}/{:?} b={:?}/{:?} out={:?}/{:?}",
            a.shape(),
            a.dtype(),
            b.shape(),
            b.dtype(),
            out.shape(),
            out.dtype()
        );
    }
    let n = a.elem_count();
    let (a_s, a_l) = a.storage_and_layout();
    let (b_s, b_l) = b.storage_and_layout();
    let (o_s, o_l) = out.storage_and_layout();
    if !a_l.is_contiguous() || !b_l.is_contiguous() || !o_l.is_contiguous() {
        bail!("elemwise_into_bf16 requires contiguous tensors");
    }
    let (Storage::Cuda(a_cs), Storage::Cuda(b_cs), Storage::Cuda(o_cs)) = (&*a_s, &*b_s, &*o_s)
    else {
        bail!("elemwise_into_bf16 CUDA path requires CUDA tensors");
    };
    let stream = a_cs.device.cuda_stream();
    let (ap, _ga) = bf16_ptr(a_cs, a_l, &stream)?;
    let (bp, _gb) = bf16_ptr(b_cs, b_l, &stream)?;
    let (op, _go) = bf16_ptr(o_cs, o_l, &stream)?;
    // SAFETY: All device pointers passed to `anima_add_into_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
    let rc = unsafe {
        if is_add {
            anima_add_into_bf16(
                ap as *const c_void,
                bp as *const c_void,
                op as *mut c_void,
                n,
                stream.cu_stream() as *mut c_void,
            )
        } else {
            anima_sub_into_bf16(
                ap as *const c_void,
                bp as *const c_void,
                op as *mut c_void,
                n,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!(
            "anima_{}_into_bf16 failed with error code {rc}",
            if is_add { "add" } else { "sub" }
        );
    }
    Ok(())
}

pub fn sub_into_bf16(a: &Tensor, b: &Tensor, out: &Tensor) -> Result<()> {
    elemwise_into_bf16(a, b, out, false)
}

pub fn add_into_bf16(a: &Tensor, b: &Tensor, out: &Tensor) -> Result<()> {
    elemwise_into_bf16(a, b, out, true)
}
