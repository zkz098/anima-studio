use std::ffi::c_void;

use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{
    CpuStorage, CudaStorage, CustomOp1, CustomOp2, CustomOp3, DType, Layout, Result, Shape,
    Storage, Tensor, bail,
};
use half::bf16;

use super::ffi::*;
use super::{bf16_ptr, f32_ptr, u8_ptr};

struct FusedRmsNormPlainOp {
    b: usize,
    s: usize,
    d: usize,
    eps: f32,
}

impl CustomOp2 for FusedRmsNormPlainOp {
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
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(self.b * self.s * self.d) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (wp, _gw) = bf16_ptr(s_w, l_w, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_fused_modulated_rmsnorm_bf16(
                    xp as *const c_void,
                    wp as *const c_void,
                    std::ptr::null(),
                    std::ptr::null(),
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
            bail!("anima_fused_modulated_rmsnorm_bf16 (plain) failed with error code {rc}");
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

struct FusedScaleOnlyRmsNormOp {
    b: usize,
    s: usize,
    d: usize,
    eps: f32,
}

impl CustomOp3 for FusedScaleOnlyRmsNormOp {
    fn name(&self) -> &'static str {
        "anima_fused_scale_rmsnorm_bf16"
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
        bail!("anima_fused_scale_rmsnorm_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x: &CudaStorage,
        l_x: &Layout,
        s_w: &CudaStorage,
        l_w: &Layout,
        s_sc: &CudaStorage,
        l_sc: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(self.b * self.s * self.d) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (wp, _gw) = bf16_ptr(s_w, l_w, &stream)?;
        let (scp, _gsc) = bf16_ptr(s_sc, l_sc, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_fused_modulated_rmsnorm_bf16(
                    xp as *const c_void,
                    wp as *const c_void,
                    scp as *const c_void,
                    std::ptr::null(),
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
            bail!("anima_fused_modulated_rmsnorm_bf16 (scale-only) failed with error code {rc}");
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

struct FusedModulatedRmsNormOp<'a> {
    weight: &'a Tensor,
    b: usize,
    s: usize,
    d: usize,
    eps: f32,
}

impl CustomOp3 for FusedModulatedRmsNormOp<'_> {
    fn name(&self) -> &'static str {
        "anima_fused_modulated_rmsnorm_bf16"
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
        bail!("anima_fused_modulated_rmsnorm_bf16 is CUDA-only")
    }

    fn cuda_fwd(
        &self,
        s_x: &CudaStorage,
        l_x: &Layout,
        s_sc: &CudaStorage,
        l_sc: &Layout,
        s_sh: &CudaStorage,
        l_sh: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let (ws, wl) = self.weight.storage_and_layout();
        let Storage::Cuda(wc) = &*ws else {
            bail!("fused_modulated_rmsnorm_bf16 requires CUDA weight");
        };
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(self.b * self.s * self.d) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (wp, _gw) = bf16_ptr(wc, wl, &stream)?;
        let (scp, _gsc) = bf16_ptr(s_sc, l_sc, &stream)?;
        let (shp, _gsh) = bf16_ptr(s_sh, l_sh, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_fused_modulated_rmsnorm_bf16(
                    xp as *const c_void,
                    wp as *const c_void,
                    scp as *const c_void,
                    shp as *const c_void,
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
            bail!("anima_fused_modulated_rmsnorm_bf16 failed with error code {rc}");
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

/// Fused RMSNorm (`scale = None, shift = None`) or modulated RMSNorm
/// `rms_norm(x, weight, eps) * (1 + scale) + shift` on BF16 CUDA tensors.
pub fn fused_modulated_rmsnorm_bf16(
    x: &Tensor,
    weight: &Tensor,
    scale: Option<&Tensor>,
    shift: Option<&Tensor>,
    eps: f32,
) -> Result<Tensor> {
    let dims = x.dims();
    if dims.len() < 2 {
        bail!(
            "fused_modulated_rmsnorm_bf16 expects rank >= 2, got {:?}",
            dims
        );
    }
    let d = dims[dims.len() - 1];
    let (b, s) = if dims.len() == 2 {
        (1usize, dims[0])
    } else if dims.len() == 3 {
        (dims[0], dims[1])
    } else {
        (dims[0], dims[1..dims.len() - 1].iter().product())
    };
    let x = x.contiguous()?;
    let w = weight.reshape((d,))?.contiguous()?;
    match (scale, shift) {
        (None, None) => x.apply_op2_no_bwd(&w, &FusedRmsNormPlainOp { b, s, d, eps }),
        (Some(sc), Some(sh)) => {
            let sc_c = sc.reshape((b, d))?.contiguous()?;
            let sh_c = sh.reshape((b, d))?.contiguous()?;
            x.apply_op3_no_bwd(
                &sc_c,
                &sh_c,
                &FusedModulatedRmsNormOp {
                    weight: &w,
                    b,
                    s,
                    d,
                    eps,
                },
            )
        }
        (Some(sc), None) => {
            let sc_c = sc.reshape((b, d))?.contiguous()?;
            x.apply_op3_no_bwd(&w, &sc_c, &FusedScaleOnlyRmsNormOp { b, s, d, eps })
        }
        _ => bail!("fused_modulated_rmsnorm_bf16 requires scale when shift is provided"),
    }
}

struct FusedRmsNormRopeSplitHalfOp<'a> {
    weight: &'a Tensor,
    b: usize,
    s: usize,
    h: usize,
    d: usize,
    x_row_stride: usize,
    x_col_offset: usize,
    eps: f32,
}

impl CustomOp3 for FusedRmsNormRopeSplitHalfOp<'_> {
    fn name(&self) -> &'static str {
        "anima_fused_rmsnorm_rope_split_half_bshd_bf16"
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
        bail!("anima_fused_rmsnorm_rope_split_half_bshd_bf16 is CUDA-only")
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
        let (ws, wl) = self.weight.storage_and_layout();
        let Storage::Cuda(wc) = &*ws else {
            bail!("fused_rmsnorm_rope_split_half_bshd_bf16 requires CUDA weight");
        };
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(self.b * self.s * self.h * self.d) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (wp, _gw) = bf16_ptr(wc, wl, &stream)?;
        let (cp, _gc) = f32_ptr(s_cos, l_cos, &stream)?;
        let (sp, _gs) = f32_ptr(s_sin, l_sin, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_fused_rmsnorm_rope_split_half_bshd_bf16(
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
            bail!("anima_fused_rmsnorm_rope_split_half_bshd_bf16 failed with error code {rc}");
        }
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            },
            Shape::from_dims(&[self.b, self.s, self.h, self.d]),
        ))
    }
}

/// Fused RMSNorm + split-half RoPE operating on BF16 `[B, S, x_row_stride]` with F32 `cos`/`sin`
/// `[1, S, 1, D/2]` (or `[S, D/2]`), returning contiguous BSHD BF16 `[B, S, H, D]`.
#[allow(clippy::too_many_arguments)]
pub fn fused_rmsnorm_rope_split_half_bshd_bf16(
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
    if dims.len() < 3 {
        bail!(
            "fused_rmsnorm_rope_split_half_bshd_bf16 expects rank >= 3, got {:?}",
            dims
        );
    }
    let (b, s) = (dims[0], dims[1]);
    let x = x.contiguous()?;
    let w = weight.reshape((d,))?.contiguous()?;
    let half = d / 2;
    let cos_c = cos.reshape((s, half))?.contiguous()?;
    let sin_c = sin.reshape((s, half))?.contiguous()?;
    x.apply_op3_no_bwd(
        &cos_c,
        &sin_c,
        &FusedRmsNormRopeSplitHalfOp {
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

struct FusedSituOp {
    rows: usize,
    ffn_dim: usize,
}

impl CustomOp1 for FusedSituOp {
    fn name(&self) -> &'static str {
        "anima_fused_situ_bf16"
    }

    fn cpu_fwd(&self, _s: &CpuStorage, _l: &Layout) -> Result<(CpuStorage, Shape)> {
        bail!("anima_fused_situ_bf16 is CUDA-only")
    }

    fn cuda_fwd(&self, s: &CudaStorage, l: &Layout) -> Result<(CudaStorage, Shape)> {
        let dev = s.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(self.rows * self.ffn_dim) }?;
        let (xp, _gx) = bf16_ptr(s, l, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_fused_situ_bf16(
                    xp as *const c_void,
                    op as *mut c_void,
                    self.rows as i32,
                    self.ffn_dim as i32,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_fused_situ_bf16 failed with error code {rc}");
        }
        let mut out_dims = l.dims().to_vec();
        if let Some(last) = out_dims.last_mut() {
            *last = self.ffn_dim;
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

/// Fused SiTU activation on packed BF16 `[..., 2 * ffn_dim]` (`[hidden | gate]`) → `[..., ffn_dim]`.
pub fn fused_situ_bf16(up_gate: &Tensor) -> Result<Tensor> {
    let dims = up_gate.dims();
    let last = *dims
        .last()
        .ok_or_else(|| candle_core::Error::Msg("fused_situ_bf16 expects rank >= 1".to_string()))?;
    if !last.is_multiple_of(2) {
        bail!("fused_situ_bf16 last dim must be even, got {last}");
    }
    let ffn_dim = last / 2;
    let rows: usize = dims[..dims.len() - 1].iter().product();
    let ug = up_gate.contiguous()?;
    ug.apply_op1_no_bwd(&FusedSituOp { rows, ffn_dim })
}

struct MossResidualGateOp {
    b: usize,
    s: usize,
    d: usize,
}

impl CustomOp3 for MossResidualGateOp {
    fn name(&self) -> &'static str {
        "anima_moss_residual_gate_bf16"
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
        bail!("anima_moss_residual_gate_bf16 is CUDA-only")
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
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(self.b * self.s * self.d) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (yp, _gy) = bf16_ptr(s_y, l_y, &stream)?;
        let (gp, _gg) = bf16_ptr(s_g, l_g, &stream)?;
        let rc = {
            let (op, _go) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                anima_moss_residual_gate_bf16(
                    xp as *const c_void,
                    yp as *const c_void,
                    gp as *const c_void,
                    op as *mut c_void,
                    self.b as i32,
                    self.s as i32,
                    self.d as i32,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if rc != 0 {
            bail!("anima_moss_residual_gate_bf16 failed with error code {rc}");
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

/// Fused MOSS residual gate: `out[b, s, d] = x[b, s, d] + y[b, s, d] * gate[b, d]`.
pub fn moss_residual_gate_bf16(x: &Tensor, y: &Tensor, gate: &Tensor) -> Result<Tensor> {
    let (b, s, d) = x.dims3()?;
    if y.dims() != [b, s, d] {
        bail!(
            "moss_residual_gate_bf16 shape mismatch: x={:?}, y={:?}",
            x.dims(),
            y.dims()
        );
    }
    let xc = x.contiguous()?;
    let yc = y.contiguous()?;
    let gc = gate.reshape((b, d))?.contiguous()?;
    xc.apply_op3_no_bwd(&yc, &gc, &MossResidualGateOp { b, s, d })
}

struct Int8ConvrotLinearOp {
    fuse_situ: bool,
    convrot_groupsize: usize,
}

impl CustomOp3 for Int8ConvrotLinearOp {
    fn name(&self) -> &'static str {
        if self.fuse_situ {
            "anima_situ_int8_convrot_linear_bf16"
        } else {
            "anima_int8_convrot_linear_bf16"
        }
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
        bail!("int8_convrot_linear_bf16 is CUDA-only")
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
        let (m, x_last) = l_x.shape().dims2()?;
        let (n, k) = l_w.shape().dims2()?;
        let expected_x_last = if self.fuse_situ { k * 2 } else { k };
        if x_last != expected_x_last {
            bail!(
                "int8_convrot_linear_bf16 shape mismatch: x_last={x_last}, expected={expected_x_last}"
            );
        }
        let w_scale_len = l_s.shape().elem_count();
        let dev = s_x.device.clone();
        let stream = dev.cuda_stream();
        // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
        let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;
        let (xp, _gx) = bf16_ptr(s_x, l_x, &stream)?;
        let (wp, _gw) = u8_ptr(s_w, l_w, &stream)?;
        let (sp, _gs) = f32_ptr(s_s, l_s, &stream)?;
        let rc = {
            let (yp, _gy) = out_slice.device_ptr(&stream);
            // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
            unsafe {
                if self.fuse_situ {
                    anima_situ_int8_convrot_linear_bf16(
                        xp as *const c_void,
                        wp as *const c_void,
                        sp as *const c_void,
                        yp as *mut c_void,
                        m as i32,
                        n as i32,
                        k as i32,
                        w_scale_len as i32,
                        self.convrot_groupsize as i32,
                        stream.cu_stream() as *mut c_void,
                    )
                } else {
                    anima_int8_convrot_linear_bf16(
                        xp as *const c_void,
                        wp as *const c_void,
                        sp as *const c_void,
                        yp as *mut c_void,
                        m as i32,
                        n as i32,
                        k as i32,
                        w_scale_len as i32,
                        self.convrot_groupsize as i32,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            }
        };
        if rc != 0 {
            bail!(
                "{} failed with error code {rc}",
                if self.fuse_situ {
                    "anima_situ_int8_convrot_linear_bf16"
                } else {
                    "anima_int8_convrot_linear_bf16"
                }
            );
        }
        Ok((
            CudaStorage {
                slice: CudaStorageSlice::BF16(out_slice),
                device: dev,
            },
            Shape::from_dims(&[m, n]),
        ))
    }
}

fn run_int8_convrot_linear(
    x: &Tensor,
    w_u8: &Tensor,
    w_scale: &Tensor,
    convrot_groupsize: usize,
    fuse_situ: bool,
) -> Result<Tensor> {
    let dims = x.dims();
    let x_last = *dims
        .last()
        .ok_or_else(|| candle_core::Error::Msg("expected rank >= 2".to_string()))?;
    let leading: usize = dims[..dims.len() - 1].iter().product();
    let x2 = x.reshape((leading, x_last))?.contiguous()?;
    let wc = w_u8.contiguous()?;
    let sc = if w_scale.dtype() == DType::F32 {
        w_scale.contiguous()?
    } else {
        w_scale.to_dtype(DType::F32)?.contiguous()?
    };
    let out2 = x2.apply_op3_no_bwd(
        &wc,
        &sc,
        &Int8ConvrotLinearOp {
            fuse_situ,
            convrot_groupsize,
        },
    )?;
    let n = out2.dims()[1];
    let mut new_dims = dims[..dims.len() - 1].to_vec();
    new_dims.push(n);
    out2.reshape(new_dims)
}

/// Fused ConvRot (radix-4 FWHT-256) + dynamic per-row INT8 quantization +
/// native `cublasLt` INT8×INT8→INT32 GEMM + dual-scale BF16 epilogue.
pub fn int8_convrot_linear_bf16(
    x: &Tensor,
    w_u8: &Tensor,
    w_scale: &Tensor,
    convrot_groupsize: usize,
) -> Result<Tensor> {
    run_int8_convrot_linear(x, w_u8, w_scale, convrot_groupsize, false)
}

/// Fused SiTU + ConvRot (radix-4 FWHT-256) + dynamic per-row INT8 quantization +
/// native `cublasLt` INT8×INT8→INT32 GEMM + dual-scale BF16 epilogue.
pub fn situ_int8_convrot_linear_bf16(
    up_gate: &Tensor,
    w_u8: &Tensor,
    w_scale: &Tensor,
    convrot_groupsize: usize,
) -> Result<Tensor> {
    run_int8_convrot_linear(up_gate, w_u8, w_scale, convrot_groupsize, true)
}
