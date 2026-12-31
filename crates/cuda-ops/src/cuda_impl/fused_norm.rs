use std::ffi::c_void;

use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{
    CpuStorage, CudaStorage, CustomOp2, CustomOp3, Layout, Result,
    Shape, Tensor, bail,
};
use half::bf16;

use super::ffi::*;
use super::bf16_ptr;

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
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(rows * d) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (wp, _gw) = bf16_ptr(s_w, l_w, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers passed to `anima_fused_rmsnorm_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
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
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(self.g * self.s * self.d) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (scp, _gsc) = bf16_ptr(s_scale, l_scale, &stream)?;
        let (shp, _gsh) = bf16_ptr(s_shift, l_shift, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers passed to `anima_fused_adaln_layernorm_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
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
    if g == 0 || d == 0 || !total.is_multiple_of(g * d) {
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

struct FusedAdalnLayerNormPackedOp {
    g: usize,
    s: usize,
    d: usize,
    mod_stride: usize,
    eps: f32,
}

impl CustomOp2 for FusedAdalnLayerNormPackedOp {
    fn name(&self) -> &'static str {
        "anima_fused_adaln_layernorm_packed_bf16"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        bail!("anima_fused_adaln_layernorm_packed_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x: &CudaStorage,
        l_x: &Layout,
        s_mod: &CudaStorage,
        l_mod: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(self.g * self.s * self.d) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (mp, _gm) = bf16_ptr(s_mod, l_mod, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers passed to `anima_fused_adaln_layernorm_packed_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_fused_adaln_layernorm_packed_bf16(
                    xp as *const c_void,
                    mp as *const c_void,
                    op as *mut c_void,
                    self.g as i32,
                    self.s as i32,
                    self.d as i32,
                    self.mod_stride as i32,
                    self.eps,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_fused_adaln_layernorm_packed_bf16 failed with error code {rc}");
        }
        let out_storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: dev,
        };
        Ok((out_storage, l_x.shape().clone()))
    }
}

pub fn fused_adaln_layernorm_packed_bf16(
    x: &Tensor,
    mod_sum: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let orig_shape = x.shape().clone();
    let x_dims = x.dims();
    let d = x_dims[x_dims.len() - 1];
    let (g, mod_stride) = mod_sum.dims2()?;
    let total = x.elem_count();
    if g == 0 || d == 0 || mod_stride < 2 * d || !total.is_multiple_of(g * d) {
        bail!(
            "fused_adaln_layernorm_packed_bf16 shape mismatch: x={:?}, mod_sum={:?}",
            x.shape(),
            mod_sum.shape()
        );
    }
    let s = total / (g * d);
    let x = x.contiguous()?;
    let mod_sum = mod_sum.contiguous()?;
    let out = x.apply_op2_no_bwd(
        &mod_sum,
        &FusedAdalnLayerNormPackedOp {
            g,
            s,
            d,
            mod_stride,
            eps,
        },
    )?;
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
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(b * s * h * d) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (cp, _gc) = bf16_ptr(s_cos, l_cos, &stream)?;
        let (sp, _gs) = bf16_ptr(s_sin, l_sin, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers passed to `anima_fused_rope_3d_bshd_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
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
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(self.g * self.s * self.d) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (yp, _gy) = bf16_ptr(s_y, l_y, &stream)?;
        let (gp, _gg) = bf16_ptr(s_g, l_g, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers passed to `anima_fused_residual_gate_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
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
    if g == 0 || d == 0 || !total.is_multiple_of(g * d) || y.shape() != x.shape() {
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

struct FusedResidualGatePackedOp {
    g: usize,
    s: usize,
    d: usize,
    mod_stride: usize,
}

impl CustomOp3 for FusedResidualGatePackedOp {
    fn name(&self) -> &'static str {
        "anima_fused_residual_gate_packed_bf16"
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
        bail!("anima_fused_residual_gate_packed_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x: &CudaStorage,
        l_x: &Layout,
        s_y: &CudaStorage,
        l_y: &Layout,
        s_m: &CudaStorage,
        l_m: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(self.g * self.s * self.d) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (yp, _gy) = bf16_ptr(s_y, l_y, &stream)?;
        let (mp, _gm) = bf16_ptr(s_m, l_m, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers passed to `anima_fused_residual_gate_packed_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_fused_residual_gate_packed_bf16(
                    xp as *const c_void,
                    yp as *const c_void,
                    mp as *const c_void,
                    op as *mut c_void,
                    self.g as i32,
                    self.s as i32,
                    self.d as i32,
                    self.mod_stride as i32,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_fused_residual_gate_packed_bf16 failed with error code {rc}");
        }
        let out_storage = CudaStorage {
            slice: CudaStorageSlice::BF16(out_slice),
            device: dev,
        };
        Ok((out_storage, l_x.shape().clone()))
    }
}

pub fn fused_residual_gate_packed_bf16(
    x: &Tensor,
    y: &Tensor,
    mod_sum: &Tensor,
) -> Result<Tensor> {
    let x_dims = x.dims();
    let d = x_dims[x_dims.len() - 1];
    let (g, mod_stride) = mod_sum.dims2()?;
    let total = x.elem_count();
    if g == 0 || d == 0 || mod_stride < 3 * d || !total.is_multiple_of(g * d) || y.shape() != x.shape()
    {
        bail!(
            "fused_residual_gate_packed_bf16 shape mismatch: x={:?}, y={:?}, mod_sum={:?}",
            x.shape(),
            y.shape(),
            mod_sum.shape()
        );
    }
    let s = total / (g * d);
    let x = x.contiguous()?;
    let y = y.contiguous()?;
    let mod_sum = mod_sum.contiguous()?;
    x.apply_op3_no_bwd(
        &y,
        &mod_sum,
        &FusedResidualGatePackedOp {
            g,
            s,
            d,
            mod_stride,
        },
    )
}
