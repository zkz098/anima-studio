use std::ffi::c_void;

use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{DType, Result, Shape, Storage, Tensor, bail};
use half::bf16;

use super::ffi::*;
use super::{bf16_out_tensor, bf16_ptr, f32_ptr, u8_ptr};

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
    if shift.is_some() && scale.is_none() {
        bail!("fused_modulated_rmsnorm_bf16 requires scale when shift is provided");
    }
    let x_c = x.contiguous()?;
    let w_c = weight.reshape((d,))?.contiguous()?;
    let sc_c = scale
        .map(|t| t.reshape((b, d)).and_then(|u| u.contiguous()))
        .transpose()?;
    let sh_c = shift
        .map(|t| t.reshape((b, d)).and_then(|u| u.contiguous()))
        .transpose()?;

    let (sx, lx) = x_c.storage_and_layout();
    let (sw, lw) = w_c.storage_and_layout();
    let (Storage::Cuda(s_x), Storage::Cuda(s_w)) = (&*sx, &*sw) else {
        bail!("fused_modulated_rmsnorm_bf16 requires CUDA tensors");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(b * s * d) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (wp, _gw) = bf16_ptr(s_w, lw, &stream)?;
    let sc_pair = sc_c.as_ref().map(Tensor::storage_and_layout);
    let (scp, _gsc) = if let Some((ss, sl)) = &sc_pair {
        let Storage::Cuda(sc) = &**ss else {
            bail!("scale must be on CUDA");
        };
        let (p, g) = bf16_ptr(sc, sl, &stream)?;
        (p as *const c_void, Some(g))
    } else {
        (std::ptr::null(), None)
    };
    let sh_pair = sh_c.as_ref().map(Tensor::storage_and_layout);
    let (shp, _gsh) = if let Some((ss, sl)) = &sh_pair {
        let Storage::Cuda(sc) = &**ss else {
            bail!("shift must be on CUDA");
        };
        let (p, g) = bf16_ptr(sc, sl, &stream)?;
        (p as *const c_void, Some(g))
    } else {
        (std::ptr::null(), None)
    };
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_fused_modulated_rmsnorm_bf16(
                xp as *const c_void,
                wp as *const c_void,
                scp,
                shp,
                op as *mut c_void,
                b as i32,
                s as i32,
                d as i32,
                eps,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_fused_modulated_rmsnorm_bf16 failed with error code {rc}");
    }
    Ok(bf16_out_tensor(out_slice, dev, lx.shape().clone()))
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

    let (sx, lx) = x.storage_and_layout();
    let (sw, lw) = w.storage_and_layout();
    let (sc, lc) = cos_c.storage_and_layout();
    let (ss, ls) = sin_c.storage_and_layout();
    let (Storage::Cuda(s_x), Storage::Cuda(wc), Storage::Cuda(s_cos), Storage::Cuda(s_sin)) =
        (&*sx, &*sw, &*sc, &*ss)
    else {
        bail!("fused_rmsnorm_rope_split_half_bshd_bf16 requires CUDA tensors");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(b * s * h * d) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (wp, _gw) = bf16_ptr(wc, lw, &stream)?;
    let (cp, _gc) = f32_ptr(s_cos, lc, &stream)?;
    let (sp, _gs) = f32_ptr(s_sin, ls, &stream)?;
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
                b as i32,
                s as i32,
                h as i32,
                d as i32,
                x_row_stride as i32,
                x_col_offset as i32,
                eps,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_fused_rmsnorm_rope_split_half_bshd_bf16 failed with error code {rc}");
    }
    Ok(bf16_out_tensor(
        out_slice,
        dev,
        Shape::from_dims(&[b, s, h, d]),
    ))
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
    let (sx, lx) = ug.storage_and_layout();
    let Storage::Cuda(s) = &*sx else {
        bail!("anima_fused_situ_bf16 is CUDA-only");
    };
    let dev = s.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(rows * ffn_dim) }?;
    let (xp, _gx) = bf16_ptr(s, lx, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_fused_situ_bf16(
                xp as *const c_void,
                op as *mut c_void,
                rows as i32,
                ffn_dim as i32,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_fused_situ_bf16 failed with error code {rc}");
    }
    let mut out_dims = dims.to_vec();
    if let Some(last_out) = out_dims.last_mut() {
        *last_out = ffn_dim;
    }
    Ok(bf16_out_tensor(out_slice, dev, Shape::from_dims(&out_dims)))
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
    let (sx, lx) = xc.storage_and_layout();
    let (sy, ly) = yc.storage_and_layout();
    let (sg, lg) = gc.storage_and_layout();
    let (Storage::Cuda(s_x), Storage::Cuda(s_y), Storage::Cuda(s_g)) = (&*sx, &*sy, &*sg) else {
        bail!("anima_moss_residual_gate_bf16 is CUDA-only");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(b * s * d) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (yp, _gy) = bf16_ptr(s_y, ly, &stream)?;
    let (gp, _gg) = bf16_ptr(s_g, lg, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_moss_residual_gate_bf16(
                xp as *const c_void,
                yp as *const c_void,
                gp as *const c_void,
                op as *mut c_void,
                b as i32,
                s as i32,
                d as i32,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_moss_residual_gate_bf16 failed with error code {rc}");
    }
    Ok(bf16_out_tensor(out_slice, dev, lx.shape().clone()))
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
    let m: usize = dims[..dims.len() - 1].iter().product();
    let (n, k) = w_u8.dims2()?;
    let expected_x_last = if fuse_situ { k * 2 } else { k };
    if x_last != expected_x_last {
        bail!(
            "int8_convrot_linear_bf16 shape mismatch: x_last={x_last}, expected={expected_x_last}"
        );
    }
    let x2 = x.reshape((m, x_last))?.contiguous()?;
    let wc = w_u8.contiguous()?;
    let sc = if w_scale.dtype() == DType::F32 {
        w_scale.contiguous()?
    } else {
        w_scale.to_dtype(DType::F32)?.contiguous()?
    };

    let (sx, lx) = x2.storage_and_layout();
    let (sw, lw) = wc.storage_and_layout();
    let (ss, ls) = sc.storage_and_layout();
    let (Storage::Cuda(s_x), Storage::Cuda(s_w), Storage::Cuda(s_s)) = (&*sx, &*sw, &*ss) else {
        bail!("int8_convrot_linear_bf16 is CUDA-only");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(m * n) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (wp, _gw) = u8_ptr(s_w, lw, &stream)?;
    let (sp, _gs) = f32_ptr(s_s, ls, &stream)?;
    let w_scale_len = ls.shape().elem_count();
    let rc = {
        let (yp, _gy) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            if fuse_situ {
                anima_situ_int8_convrot_linear_bf16(
                    xp as *const c_void,
                    wp as *const c_void,
                    sp as *const c_void,
                    yp as *mut c_void,
                    m as i32,
                    n as i32,
                    k as i32,
                    w_scale_len as i32,
                    convrot_groupsize as i32,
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
                    convrot_groupsize as i32,
                    stream.cu_stream() as *mut c_void,
                )
            }
        }
    };
    if rc != 0 {
        bail!(
            "{} failed with error code {rc}",
            if fuse_situ {
                "anima_situ_int8_convrot_linear_bf16"
            } else {
                "anima_int8_convrot_linear_bf16"
            }
        );
    }
    let mut new_dims = dims[..dims.len() - 1].to_vec();
    new_dims.push(n);
    Ok(bf16_out_tensor(out_slice, dev, Shape::from_dims(&new_dims)))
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
