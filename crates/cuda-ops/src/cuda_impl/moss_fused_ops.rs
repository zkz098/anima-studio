use std::ffi::c_void;

use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{DType, Result, Shape, Storage, Tensor, bail};
use half::bf16;

use super::ffi::*;
use super::{bf16_out_tensor, bf16_ptr, f32_ptr, u8_ptr};

fn ensure_f32_contig(t: &Tensor) -> Result<Tensor> {
    if t.dtype() == DType::F32 {
        t.contiguous()
    } else {
        t.to_dtype(DType::F32)?.contiguous()
    }
}

/// Fused Modulated RMSNorm + ConvRot-256 + INT8 quant + `cublasLt` INT8 GEMM + dual-scale BF16.
#[allow(clippy::too_many_arguments)]
pub fn moss_adaln_int8_convrot_linear_bf16(
    x: &Tensor,
    norm_w: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    w_u8: &Tensor,
    w_scale: &Tensor,
    convrot_groupsize: usize,
    eps: f32,
) -> Result<Tensor> {
    let (b, s, d) = x.dims3()?;
    let (n, kw) = w_u8.dims2()?;
    if d != kw {
        bail!("moss_adaln_int8_convrot_linear_bf16 K mismatch: x={d}, w={kw}");
    }
    let xc = x.contiguous()?;
    let nwc = norm_w.reshape((d,))?.contiguous()?;
    let sc_c = scale.reshape((b, d))?.contiguous()?;
    let sh_c = shift.reshape((b, d))?.contiguous()?;
    let wc = w_u8.contiguous()?;
    let wsc = ensure_f32_contig(w_scale)?;

    let (sx, lx) = xc.storage_and_layout();
    let (nws, nwl) = nwc.storage_and_layout();
    let (scs, scl) = sc_c.storage_and_layout();
    let (shs, shl) = sh_c.storage_and_layout();
    let (ws, wl) = wc.storage_and_layout();
    let (ss, sl) = wsc.storage_and_layout();
    let (
        Storage::Cuda(s_x),
        Storage::Cuda(nwc_c),
        Storage::Cuda(s_sc),
        Storage::Cuda(s_sh),
        Storage::Cuda(w_c),
        Storage::Cuda(s_c),
    ) = (&*sx, &*nws, &*scs, &*shs, &*ws, &*ss)
    else {
        bail!("moss_adaln_int8_convrot_linear_bf16 requires CUDA tensors");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel sequence before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(b * s * n) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (nwp, _gnw) = bf16_ptr(nwc_c, nwl, &stream)?;
    let (scp, _gsc) = bf16_ptr(s_sc, scl, &stream)?;
    let (shp, _gsh) = bf16_ptr(s_sh, shl, &stream)?;
    let (wp, _gw) = u8_ptr(w_c, wl, &stream)?;
    let (wsp, _gws) = f32_ptr(s_c, sl, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_moss_adaln_int8_convrot_linear_bf16(
                xp as *const c_void,
                nwp as *const c_void,
                scp as *const c_void,
                shp as *const c_void,
                wp as *const c_void,
                wsp as *const c_void,
                op as *mut c_void,
                b as i32,
                s as i32,
                d as i32,
                n as i32,
                sl.shape().elem_count() as i32,
                convrot_groupsize as i32,
                eps,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_moss_adaln_int8_convrot_linear_bf16 failed with error code {rc}");
    }
    Ok(bf16_out_tensor(
        out_slice,
        dev,
        Shape::from_dims(&[b, s, n]),
    ))
}

/// Fused ConvRot-256 + INT8 quant + `cublasLt` INT8 GEMM + dual-scale + residual gate add.
#[allow(clippy::too_many_arguments)]
pub fn moss_int8_convrot_linear_res_gate_bf16(
    x_in: &Tensor,
    res: &Tensor,
    gate: &Tensor,
    w_u8: &Tensor,
    w_scale: &Tensor,
    convrot_groupsize: usize,
) -> Result<Tensor> {
    let (b, s, k) = x_in.dims3()?;
    let (n, kw) = w_u8.dims2()?;
    if k != kw || res.dims() != [b, s, n] {
        bail!(
            "moss_int8_convrot_linear_res_gate_bf16 shape mismatch: x_in={:?}, res={:?}, w={:?}",
            x_in.dims(),
            res.dims(),
            w_u8.dims()
        );
    }
    let xc = x_in.contiguous()?;
    let rc_t = res.contiguous()?;
    let gc = gate.reshape((b, n))?.contiguous()?;
    let wc = w_u8.contiguous()?;
    let wsc = ensure_f32_contig(w_scale)?;

    let (sx, lx) = xc.storage_and_layout();
    let (sr, lr) = rc_t.storage_and_layout();
    let (sg, lg) = gc.storage_and_layout();
    let (ws, wl) = wc.storage_and_layout();
    let (ss, sl) = wsc.storage_and_layout();
    let (
        Storage::Cuda(s_x),
        Storage::Cuda(s_res),
        Storage::Cuda(s_gate),
        Storage::Cuda(w_c),
        Storage::Cuda(s_c),
    ) = (&*sx, &*sr, &*sg, &*ws, &*ss)
    else {
        bail!("moss_int8_convrot_linear_res_gate_bf16 requires CUDA tensors");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel sequence before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(b * s * n) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (rp, _gr) = bf16_ptr(s_res, lr, &stream)?;
    let (gp, _gg) = bf16_ptr(s_gate, lg, &stream)?;
    let (wp, _gw) = u8_ptr(w_c, wl, &stream)?;
    let (wsp, _gws) = f32_ptr(s_c, sl, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_moss_int8_convrot_linear_res_gate_bf16(
                xp as *const c_void,
                rp as *const c_void,
                gp as *const c_void,
                wp as *const c_void,
                wsp as *const c_void,
                op as *mut c_void,
                b as i32,
                s as i32,
                k as i32,
                n as i32,
                sl.shape().elem_count() as i32,
                convrot_groupsize as i32,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_moss_int8_convrot_linear_res_gate_bf16 failed with error code {rc}");
    }
    Ok(bf16_out_tensor(
        out_slice,
        dev,
        Shape::from_dims(&[b, s, n]),
    ))
}

/// Full fused MOSS FFN super-op:
/// `norm2 -> ConvRot -> INT8 -> ffn_up_gate(INT32) -> SiTU -> ConvRot -> INT8 -> ffn_down(INT32) -> res_gate`.
#[allow(clippy::too_many_arguments)]
pub fn moss_ffn_int8_res_gate_bf16(
    x: &Tensor,
    norm_w: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    gate: &Tensor,
    w_up_u8: &Tensor,
    w_up_scale: &Tensor,
    up_convrot_groupsize: usize,
    w_down_u8: &Tensor,
    w_down_scale: &Tensor,
    down_convrot_groupsize: usize,
    eps: f32,
) -> Result<Tensor> {
    let (b, s, d) = x.dims3()?;
    let (two_ffn, d_up) = w_up_u8.dims2()?;
    let (d_dn, ffn_dim) = w_down_u8.dims2()?;
    if d_up != d || d_dn != d || two_ffn != 2 * ffn_dim {
        bail!(
            "moss_ffn_int8_res_gate_bf16 shape mismatch: x={:?}, w_up={:?}, w_down={:?}",
            x.dims(),
            w_up_u8.dims(),
            w_down_u8.dims()
        );
    }
    let xc = x.contiguous()?;
    let nwc = norm_w.reshape((d,))?.contiguous()?;
    let sc_c = scale.reshape((b, d))?.contiguous()?;
    let sh_c = shift.reshape((b, d))?.contiguous()?;
    let gc = gate.reshape((b, d))?.contiguous()?;
    let wuc = w_up_u8.contiguous()?;
    let wusc = ensure_f32_contig(w_up_scale)?;
    let wdc = w_down_u8.contiguous()?;
    let wdsc = ensure_f32_contig(w_down_scale)?;

    let (sx, lx) = xc.storage_and_layout();
    let (nws, nwl) = nwc.storage_and_layout();
    let (scs, scl) = sc_c.storage_and_layout();
    let (shs, shl) = sh_c.storage_and_layout();
    let (gs, gl) = gc.storage_and_layout();
    let (wus, wul) = wuc.storage_and_layout();
    let (wuss, wusl) = wusc.storage_and_layout();
    let (wds, wdl) = wdc.storage_and_layout();
    let (wdss, wdsl) = wdsc.storage_and_layout();
    let (
        Storage::Cuda(s_x),
        Storage::Cuda(nwc_c),
        Storage::Cuda(s_sc),
        Storage::Cuda(s_sh),
        Storage::Cuda(gc_c),
        Storage::Cuda(wuc_c),
        Storage::Cuda(wusc_c),
        Storage::Cuda(wdc_c),
        Storage::Cuda(wdsc_c),
    ) = (
        &*sx, &*nws, &*scs, &*shs, &*gs, &*wus, &*wuss, &*wds, &*wdss,
    )
    else {
        bail!("moss_ffn_int8_res_gate_bf16 requires CUDA tensors");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel sequence before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(b * s * d) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (nwp, _gnw) = bf16_ptr(nwc_c, nwl, &stream)?;
    let (scp, _gsc) = bf16_ptr(s_sc, scl, &stream)?;
    let (shp, _gsh) = bf16_ptr(s_sh, shl, &stream)?;
    let (gp, _gg) = bf16_ptr(gc_c, gl, &stream)?;
    let (wup, _gwu) = u8_ptr(wuc_c, wul, &stream)?;
    let (wusp, _gwus) = f32_ptr(wusc_c, wusl, &stream)?;
    let (wdp, _gwd) = u8_ptr(wdc_c, wdl, &stream)?;
    let (wdsp, _gwds) = f32_ptr(wdsc_c, wdsl, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_moss_ffn_int8_res_gate_bf16(
                xp as *const c_void,
                nwp as *const c_void,
                scp as *const c_void,
                shp as *const c_void,
                gp as *const c_void,
                wup as *const c_void,
                wusp as *const c_void,
                wusl.shape().elem_count() as i32,
                up_convrot_groupsize as i32,
                wdp as *const c_void,
                wdsp as *const c_void,
                wdsl.shape().elem_count() as i32,
                down_convrot_groupsize as i32,
                op as *mut c_void,
                b as i32,
                s as i32,
                d as i32,
                ffn_dim as i32,
                eps,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_moss_ffn_int8_res_gate_bf16 failed with error code {rc}");
    }
    Ok(bf16_out_tensor(
        out_slice,
        dev,
        Shape::from_dims(&[b, s, d]),
    ))
}
