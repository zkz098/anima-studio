use std::ffi::c_void;

use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{DType, Result, Shape, Storage, Tensor, bail};
use half::bf16;

use super::ffi::*;
use super::{bf16_out_tensor, bf16_ptr, f32_ptr};

pub fn vae_nchw_to_rgb_u8(x_nchw_bf16: &Tensor) -> Result<(usize, usize, Vec<u8>)> {
    let (b, c, h, w) = x_nchw_bf16.dims4()?;
    if c != 3 {
        bail!("vae_nchw_to_rgb_u8 expected 3 channels, got {c}");
    }
    let x = x_nchw_bf16.to_dtype(DType::BF16)?.contiguous()?;
    let (xs, xl) = x.storage_and_layout();
    let Storage::Cuda(xc) = &*xs else {
        bail!("vae_nchw_to_rgb_u8 requires CUDA tensor");
    };
    let dev = xc.device.clone();
    let stream = dev.cuda_stream();
    let out_len = b * h * w * 3;
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<u8>(out_len) }?;
    let (xp, _gx) = bf16_ptr(xc, xl, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_vae_nchw_to_rgb_u8(
                xp as *const c_void,
                op as *mut c_void,
                b as i32,
                h as i32,
                w as i32,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_vae_nchw_to_rgb_u8 failed with error code {rc}");
    }
    let bytes = stream
        .clone_dtoh(&out_slice)
        .map_err(|e| candle_core::Error::Msg(format!("clone_dtoh failed: {e}")))?;
    Ok((w, h, bytes))
}

pub fn cudnn_available() -> bool {
    // SAFETY: Queries whether cuDNN runtime support is linked and initialized.
    unsafe { anima_cudnn_available() != 0 }
}

pub fn cudnn_conv2d_nhwc_bf16(
    x: &Tensor,
    w_nhwc: &Tensor,
    bias: &Tensor,
    skip: Option<&Tensor>,
    pad: usize,
) -> Result<Tensor> {
    let x = x.contiguous()?;
    let w_nhwc = w_nhwc.contiguous()?;
    let bias = bias.contiguous()?;
    let skip_c = skip.map(Tensor::contiguous).transpose()?;

    let (b, h, w, c_in) = x.dims4()?;
    let (c_out, kh, kw, w_cin) = w_nhwc.dims4()?;
    if kh != kw || w_cin != c_in || bias.dims1()? != c_out {
        bail!(
            "cudnn_conv2d_nhwc_bf16 shape mismatch: x={:?} w={:?} bias={:?}",
            x.shape(),
            w_nhwc.shape(),
            bias.shape()
        );
    }
    let h_out = h + 2 * pad - kh + 1;
    let w_out = w + 2 * pad - kh + 1;
    if let Some(ref st) = skip_c
        && st.dims4()? != (b, h_out, w_out, c_out)
    {
        bail!(
            "cudnn_conv2d_nhwc_bf16 skip mismatch: expected ({b},{h_out},{w_out},{c_out}), got {:?}",
            st.shape()
        );
    }
    let (xs, xl) = x.storage_and_layout();
    let (ws, wl) = w_nhwc.storage_and_layout();
    let (bs, bl) = bias.storage_and_layout();
    let (Storage::Cuda(xc), Storage::Cuda(wc), Storage::Cuda(bc)) = (&*xs, &*ws, &*bs) else {
        bail!("cudnn_conv2d_nhwc_bf16 requires CUDA tensors");
    };
    let dev = xc.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(b * h_out * w_out * c_out) }?;
    let (xp, _gx) = bf16_ptr(xc, xl, &stream)?;
    let (wp, _gw) = bf16_ptr(wc, wl, &stream)?;
    let (bp, _gb) = bf16_ptr(bc, bl, &stream)?;
    let s_pair = skip_c.as_ref().map(Tensor::storage_and_layout);
    let (sp, _gs) = if let Some((ss, sl)) = &s_pair {
        let Storage::Cuda(sc) = &**ss else {
            bail!("cudnn_conv2d_nhwc_bf16 skip must be on CUDA");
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
            anima_cudnn_conv2d_nhwc_bf16(
                xp as *const c_void,
                wp as *const c_void,
                bp as *const c_void,
                sp,
                op as *mut c_void,
                b as i32,
                h as i32,
                w as i32,
                c_in as i32,
                c_out as i32,
                kh as i32,
                pad as i32,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_cudnn_conv2d_nhwc_bf16 failed with status {rc}");
    }
    Ok(bf16_out_tensor(
        out_slice,
        dev,
        Shape::from_dims(&[b, h_out, w_out, c_out]),
    ))
}

pub fn fused_nhwc_rmsnorm_bf16(x: &Tensor, gamma: &Tensor, apply_silu: bool) -> Result<Tensor> {
    let x = x.contiguous()?;
    let gamma = gamma.contiguous()?;
    let (b, h, w, c) = x.dims4()?;
    if gamma.elem_count() != c {
        bail!(
            "fused_nhwc_rmsnorm_bf16 gamma size mismatch: expected {c}, got {:?}",
            gamma.shape()
        );
    }
    let b_hw = b * h * w;
    let (sx, lx) = x.storage_and_layout();
    let (sg, lg) = gamma.storage_and_layout();
    let (Storage::Cuda(s_x), Storage::Cuda(s_g)) = (&*sx, &*sg) else {
        bail!("anima_fused_nhwc_rmsnorm_bf16 is CUDA-only");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(b_hw * c) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let (gp, _gg) = bf16_ptr(s_g, lg, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_fused_nhwc_rmsnorm_bf16(
                xp as *const c_void,
                gp as *const c_void,
                op as *mut c_void,
                b_hw as i32,
                c as i32,
                i32::from(apply_silu),
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_fused_nhwc_rmsnorm_bf16 failed with error code {rc}");
    }
    Ok(bf16_out_tensor(out_slice, dev, lx.shape().clone()))
}

pub fn upsample_nearest2d_nhwc_bf16(x: &Tensor) -> Result<Tensor> {
    let x = x.contiguous()?;
    let (b, h, w, c) = x.dims4()?;
    let (sx, lx) = x.storage_and_layout();
    let Storage::Cuda(s_x) = &*sx else {
        bail!("anima_upsample_nearest2d_nhwc_bf16 is CUDA-only");
    };
    let dev = s_x.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(b * h * 2 * w * 2 * c) }?;
    let (xp, _gx) = bf16_ptr(s_x, lx, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_upsample_nearest2d_nhwc_bf16(
                xp as *const c_void,
                op as *mut c_void,
                b as i32,
                h as i32,
                w as i32,
                c as i32,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_upsample_nearest2d_nhwc_bf16 failed with error code {rc}");
    }
    Ok(bf16_out_tensor(
        out_slice,
        dev,
        Shape::from_dims(&[b, h * 2, w * 2, c]),
    ))
}

pub fn vae_nhwc_to_rgb_u8(x_nhwc_bf16: &Tensor) -> Result<(usize, usize, Vec<u8>)> {
    let (b, h, w, c) = x_nhwc_bf16.dims4()?;
    if c != 3 {
        bail!("vae_nhwc_to_rgb_u8 expected 3 channels, got {c}");
    }
    let x = x_nhwc_bf16.to_dtype(DType::BF16)?.contiguous()?;
    let (xs, xl) = x.storage_and_layout();
    let Storage::Cuda(xc) = &*xs else {
        bail!("vae_nhwc_to_rgb_u8 requires CUDA tensor");
    };
    let dev = xc.device.clone();
    let stream = dev.cuda_stream();
    let out_len = b * h * w * 3;
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<u8>(out_len) }?;
    let (xp, _gx) = bf16_ptr(xc, xl, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_vae_nhwc_to_rgb_u8(
                xp as *const c_void,
                op as *mut c_void,
                b as i32,
                h as i32,
                w as i32,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_vae_nhwc_to_rgb_u8 failed with error code {rc}");
    }
    let bytes = stream
        .clone_dtoh(&out_slice)
        .map_err(|e| candle_core::Error::Msg(format!("clone_dtoh failed: {e}")))?;
    Ok((w, h, bytes))
}

#[allow(clippy::too_many_arguments)]
pub fn vae_tile_scatter_add_nhwc_bf16(
    tile_nhwc: &Tensor,
    accum_nhwc: &Tensor,
    weight_sum: &Tensor,
    gy: usize,
    gx: usize,
    feather: usize,
    has_top: bool,
    has_bottom: bool,
    has_left: bool,
    has_right: bool,
) -> Result<()> {
    let (b, oh, ow, c) = tile_nhwc.dims4()?;
    let (ab, out_h, out_w, ac) = accum_nhwc.dims4()?;
    if c != 3 || ac != 3 || ab != b {
        bail!("vae_tile_scatter_add_nhwc_bf16 shape mismatch");
    }
    let tile = tile_nhwc.to_dtype(DType::BF16)?.contiguous()?;
    let (ts, tl) = tile.storage_and_layout();
    let (acs, acl) = accum_nhwc.storage_and_layout();
    let (ws, wl) = weight_sum.storage_and_layout();
    let (Storage::Cuda(tc), Storage::Cuda(acc), Storage::Cuda(wc)) = (&*ts, &*acs, &*ws) else {
        bail!("vae_tile_scatter_add_nhwc_bf16 requires CUDA tensors");
    };
    let stream = tc.device.cuda_stream();
    let (tp, _gt) = bf16_ptr(tc, tl, &stream)?;
    let (ap, _ga) = f32_ptr(acc, acl, &stream)?;
    let (wp, _gw) = f32_ptr(wc, wl, &stream)?;
    // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
    let rc = unsafe {
        anima_vae_tile_scatter_add_nhwc_bf16(
            tp as *const c_void,
            ap as *mut c_void,
            wp as *mut c_void,
            b as i32,
            oh as i32,
            ow as i32,
            out_h as i32,
            out_w as i32,
            gy as i32,
            gx as i32,
            feather as i32,
            i32::from(has_top),
            i32::from(has_bottom),
            i32::from(has_left),
            i32::from(has_right),
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_vae_tile_scatter_add_nhwc_bf16 failed with error code {rc}");
    }
    Ok(())
}

pub fn vae_accum_nhwc_f32_to_rgb_u8(
    accum_nhwc: &Tensor,
    weight_sum: &Tensor,
) -> Result<(usize, usize, Vec<u8>)> {
    let (b, h, w, c) = accum_nhwc.dims4()?;
    if b != 1 || c != 3 {
        bail!(
            "vae_accum_nhwc_f32_to_rgb_u8 expected [1, H, W, 3], got {:?}",
            accum_nhwc.shape()
        );
    }
    let (acs, acl) = accum_nhwc.storage_and_layout();
    let (ws, wl) = weight_sum.storage_and_layout();
    let (Storage::Cuda(acc), Storage::Cuda(wc)) = (&*acs, &*ws) else {
        bail!("vae_accum_nhwc_f32_to_rgb_u8 requires CUDA tensors");
    };
    let dev = acc.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<u8>(h * w * 3) }?;
    let (ap, _ga) = f32_ptr(acc, acl, &stream)?;
    let (wp, _gw) = f32_ptr(wc, wl, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_vae_accum_nhwc_f32_to_rgb_u8(
                ap as *const c_void,
                wp as *const c_void,
                op as *mut c_void,
                h as i32,
                w as i32,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_vae_accum_nhwc_f32_to_rgb_u8 failed with error code {rc}");
    }
    let bytes = stream
        .clone_dtoh(&out_slice)
        .map_err(|e| candle_core::Error::Msg(format!("clone_dtoh failed: {e}")))?;
    Ok((w, h, bytes))
}

pub fn vae_accum_nhwc_f32_to_image_f32_inplace(
    accum_nhwc: &Tensor,
    weight_sum: &Tensor,
) -> Result<()> {
    let (b, h, w, c) = accum_nhwc.dims4()?;
    if c != 3 {
        bail!("vae_accum_nhwc_f32_to_image_f32_inplace expected 3 channels, got {c}");
    }
    let (acs, acl) = accum_nhwc.storage_and_layout();
    let (ws, wl) = weight_sum.storage_and_layout();
    let (Storage::Cuda(acc), Storage::Cuda(wc)) = (&*acs, &*ws) else {
        bail!("vae_accum_nhwc_f32_to_image_f32_inplace requires CUDA tensors");
    };
    let stream = acc.device.cuda_stream();
    let (ap, _ga) = f32_ptr(acc, acl, &stream)?;
    let (wp, _gw) = f32_ptr(wc, wl, &stream)?;
    // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
    let rc = unsafe {
        anima_vae_accum_nhwc_f32_to_image_f32(
            ap as *mut c_void,
            wp as *const c_void,
            b as i32,
            h as i32,
            w as i32,
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_vae_accum_nhwc_f32_to_image_f32 failed with error code {rc}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn vae_tile_scatter_add_nchw_bf16(
    tile_nchw: &Tensor,
    accum_nchw: &Tensor,
    weight_sum: &Tensor,
    gy: usize,
    gx: usize,
    feather: usize,
    has_top: bool,
    has_bottom: bool,
    has_left: bool,
    has_right: bool,
) -> Result<()> {
    let (b, c, oh, ow) = tile_nchw.dims4()?;
    let (ab, ac, out_h, out_w) = accum_nchw.dims4()?;
    if ac != c || ab != b {
        bail!("vae_tile_scatter_add_nchw_bf16 shape mismatch");
    }
    let tile = tile_nchw.to_dtype(DType::BF16)?.contiguous()?;
    let (ts, tl) = tile.storage_and_layout();
    let (acs, acl) = accum_nchw.storage_and_layout();
    let (ws, wl) = weight_sum.storage_and_layout();
    let (Storage::Cuda(tc), Storage::Cuda(acc), Storage::Cuda(wc)) = (&*ts, &*acs, &*ws) else {
        bail!("vae_tile_scatter_add_nchw_bf16 requires CUDA tensors");
    };
    let stream = tc.device.cuda_stream();
    let (tp, _gt) = bf16_ptr(tc, tl, &stream)?;
    let (ap, _ga) = f32_ptr(acc, acl, &stream)?;
    let (wp, _gw) = f32_ptr(wc, wl, &stream)?;
    // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
    let rc = unsafe {
        anima_vae_tile_scatter_add_nchw_bf16(
            tp as *const c_void,
            ap as *mut c_void,
            wp as *mut c_void,
            b as i32,
            c as i32,
            oh as i32,
            ow as i32,
            out_h as i32,
            out_w as i32,
            gy as i32,
            gx as i32,
            feather as i32,
            i32::from(has_top),
            i32::from(has_bottom),
            i32::from(has_left),
            i32::from(has_right),
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_vae_tile_scatter_add_nchw_bf16 failed with error code {rc}");
    }
    Ok(())
}

pub fn vae_accum_nchw_f32_normalize_inplace(
    accum_nchw: &Tensor,
    weight_sum: &Tensor,
) -> Result<()> {
    let (b, c, h, w) = accum_nchw.dims4()?;
    let (acs, acl) = accum_nchw.storage_and_layout();
    let (ws, wl) = weight_sum.storage_and_layout();
    let (Storage::Cuda(acc), Storage::Cuda(wc)) = (&*acs, &*ws) else {
        bail!("vae_accum_nchw_f32_normalize_inplace requires CUDA tensors");
    };
    let stream = acc.device.cuda_stream();
    let (ap, _ga) = f32_ptr(acc, acl, &stream)?;
    let (wp, _gw) = f32_ptr(wc, wl, &stream)?;
    // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
    let rc = unsafe {
        anima_vae_accum_nchw_f32_normalize(
            ap as *mut c_void,
            wp as *const c_void,
            b as i32,
            c as i32,
            h as i32,
            w as i32,
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_vae_accum_nchw_f32_normalize failed with error code {rc}");
    }
    Ok(())
}

pub fn vae_attn_d384_qkv_bf16(qkv: &Tensor, scale: f32) -> Result<Tensor> {
    let qkv = qkv.contiguous()?;
    let (b, hw, c3) = qkv.dims3()?;
    if c3 != 3 * 384 {
        bail!("vae_attn_d384_qkv_bf16 expected last dim 1152, got {c3}");
    }
    let (sq, lq) = qkv.storage_and_layout();
    let Storage::Cuda(s) = &*sq else {
        bail!("anima_vae_attn_d384_qkv_bf16 is CUDA-only");
    };
    let dev = s.device.clone();
    let stream = dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel before any read.
    let out_slice = unsafe { dev.alloc::<bf16>(b * hw * 384) }?;
    let (qp, _gq) = bf16_ptr(s, lq, &stream)?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_vae_attn_d384_qkv_bf16(
                qp as *const c_void,
                op as *mut c_void,
                b as i32,
                hw as i32,
                scale,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_vae_attn_d384_qkv_bf16 failed with error code {rc}");
    }
    Ok(bf16_out_tensor(
        out_slice,
        dev,
        Shape::from_dims(&[b, hw, 384]),
    ))
}
