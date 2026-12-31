use std::ffi::c_void;

use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{CudaStorage, DType, Result, Shape, Storage, Tensor, bail};
use half::bf16;

use super::ffi::*;
use super::{bf16_ptr, f32_ptr, u8_ptr};

pub fn copy_broadcast_b2_bf16(dst_b2: &Tensor, src_b1: &Tensor) -> Result<()> {
    let n_elems = src_b1.elem_count();
    if dst_b2.elem_count() != 2 * n_elems
        || dst_b2.dtype() != DType::BF16
        || src_b1.dtype() != DType::BF16
    {
        bail!("copy_broadcast_b2_bf16 shape/dtype mismatch");
    }
    let src = src_b1.contiguous()?;
    let (sd, ld) = dst_b2.storage_and_layout();
    let (ss, ls) = src.storage_and_layout();
    let (Storage::Cuda(sd), Storage::Cuda(ss)) = (&*sd, &*ss) else {
        bail!("copy_broadcast_b2_bf16 requires CUDA tensors");
    };
    let stream = sd.device.cuda_stream();
    let (dp, _gd) = bf16_ptr(sd, ld, &stream)?;
    let (sp, _gs) = bf16_ptr(ss, ls, &stream)?;
    // SAFETY: Source and destination device pointers come from live `CudaStorage` allocations with validated byte counts on the active stream.
    let rc = unsafe {
        anima_copy_broadcast_b2_bf16(
            dp as *mut c_void,
            sp as *const c_void,
            n_elems,
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_copy_broadcast_b2_bf16 failed: {rc}");
    }
    Ok(())
}

pub fn fill_scalar_bf16(dst: &Tensor, val: f32) -> Result<()> {
    let count = dst.elem_count();
    if dst.dtype() != DType::BF16 || !dst.is_contiguous() {
        bail!("fill_scalar_bf16 requires contiguous BF16 tensor");
    }
    let (sd, ld) = dst.storage_and_layout();
    let Storage::Cuda(sd) = &*sd else {
        bail!("fill_scalar_bf16 requires CUDA tensor");
    };
    let stream = sd.device.cuda_stream();
    let (dp, _gd) = bf16_ptr(sd, ld, &stream)?;
    // SAFETY: All device pointers passed to `anima_fill_scalar_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
    let rc = unsafe {
        anima_fill_scalar_bf16(
            dp as *mut c_void,
            val,
            count as i32,
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_fill_scalar_bf16 failed: {rc}");
    }
    Ok(())
}

pub fn cfg_euler_step_bf16(
    x_inout: &Tensor,
    v_b: &Tensor,
    batch: usize,
    cfg: f32,
    dt: f32,
) -> Result<()> {
    let n_elems = x_inout.elem_count();
    let (sx, lx) = x_inout.storage_and_layout();
    let (sv, lv) = v_b.storage_and_layout();
    let (Storage::Cuda(sx), Storage::Cuda(sv)) = (&*sx, &*sv) else {
        bail!("cfg_euler_step_bf16 requires CUDA tensors");
    };
    let stream = sx.device.cuda_stream();
    let (xp, _gx) = bf16_ptr(sx, lx, &stream)?;
    let (vp, _gv) = bf16_ptr(sv, lv, &stream)?;
    // SAFETY: All device pointers passed to `anima_cfg_euler_step_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
    let rc = unsafe {
        anima_cfg_euler_step_bf16(
            xp as *mut c_void,
            vp as *const c_void,
            batch as i32,
            cfg,
            dt,
            n_elems,
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_cfg_euler_step_bf16 failed: {rc}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cfg_dpmpp2m_step_bf16(
    x_inout: &Tensor,
    v_b: &Tensor,
    prev_x0_inout: &Tensor,
    has_prev: bool,
    batch: usize,
    cfg: f32,
    sigma: f32,
    ratio: f32,
    corr_coeff: f32,
) -> Result<()> {
    let n_elems = x_inout.elem_count();
    let (sx, lx) = x_inout.storage_and_layout();
    let (sv, lv) = v_b.storage_and_layout();
    let (sp, lp) = prev_x0_inout.storage_and_layout();
    let (Storage::Cuda(sx), Storage::Cuda(sv), Storage::Cuda(sp)) = (&*sx, &*sv, &*sp) else {
        bail!("cfg_dpmpp2m_step_bf16 requires CUDA tensors");
    };
    let stream = sx.device.cuda_stream();
    let (xp, _gx) = bf16_ptr(sx, lx, &stream)?;
    let (vp, _gv) = bf16_ptr(sv, lv, &stream)?;
    let (pp, _gp) = bf16_ptr(sp, lp, &stream)?;
    // SAFETY: All device pointers passed to `anima_cfg_dpmpp2m_step_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
    let rc = unsafe {
        anima_cfg_dpmpp2m_step_bf16(
            xp as *mut c_void,
            vp as *const c_void,
            pp as *mut c_void,
            i32::from(has_prev),
            batch as i32,
            cfg,
            sigma,
            ratio,
            corr_coeff,
            n_elems,
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_cfg_dpmpp2m_step_bf16 failed: {rc}");
    }
    Ok(())
}

pub fn fill_scalar_f32(dst: &Tensor, val: f32) -> Result<()> {
    let count = dst.elem_count();
    if dst.dtype() != DType::F32 || !dst.is_contiguous() {
        bail!("fill_scalar_f32 requires contiguous F32 tensor");
    }
    let (sd, ld) = dst.storage_and_layout();
    let Storage::Cuda(sd) = &*sd else {
        bail!("fill_scalar_f32 requires CUDA tensor");
    };
    let stream = sd.device.cuda_stream();
    let (dp, _gd) = f32_ptr(sd, ld, &stream)?;
    // SAFETY: Device pointer comes from a live contiguous F32 `CudaStorage` allocation with validated length on the active stream.
    let rc = unsafe {
        anima_fill_scalar_f32(
            dp as *mut c_void,
            val,
            count as i32,
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_fill_scalar_f32 failed: {rc}");
    }
    Ok(())
}

pub fn copy_f32_to_bf16(dst_bf16: &Tensor, src_f32: &Tensor) -> Result<()> {
    let n_elems = src_f32.elem_count();
    if dst_bf16.elem_count() != n_elems
        || dst_bf16.dtype() != DType::BF16
        || src_f32.dtype() != DType::F32
        || !dst_bf16.is_contiguous()
    {
        bail!("copy_f32_to_bf16 shape/dtype mismatch");
    }
    let src = src_f32.contiguous()?;
    let (sd, ld) = dst_bf16.storage_and_layout();
    let (ss, ls) = src.storage_and_layout();
    let (Storage::Cuda(sd), Storage::Cuda(ss)) = (&*sd, &*ss) else {
        bail!("copy_f32_to_bf16 requires CUDA tensors");
    };
    let stream = sd.device.cuda_stream();
    let (dp, _gd) = bf16_ptr(sd, ld, &stream)?;
    let (sp, _gs) = f32_ptr(ss, ls, &stream)?;
    // SAFETY: Source and destination device pointers come from live contiguous `CudaStorage` allocations with validated element counts on the active stream.
    let rc = unsafe {
        anima_copy_f32_to_bf16(
            dp as *mut c_void,
            sp as *const c_void,
            n_elems,
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_copy_f32_to_bf16 failed: {rc}");
    }
    Ok(())
}

pub fn copy_f32_to_b2_bf16(dst_b2_bf16: &Tensor, src_b1_f32: &Tensor) -> Result<()> {
    let n_elems = src_b1_f32.elem_count();
    if dst_b2_bf16.elem_count() != 2 * n_elems
        || dst_b2_bf16.dtype() != DType::BF16
        || src_b1_f32.dtype() != DType::F32
        || !dst_b2_bf16.is_contiguous()
    {
        bail!("copy_f32_to_b2_bf16 shape/dtype mismatch");
    }
    let src = src_b1_f32.contiguous()?;
    let (sd, ld) = dst_b2_bf16.storage_and_layout();
    let (ss, ls) = src.storage_and_layout();
    let (Storage::Cuda(sd), Storage::Cuda(ss)) = (&*sd, &*ss) else {
        bail!("copy_f32_to_b2_bf16 requires CUDA tensors");
    };
    let stream = sd.device.cuda_stream();
    let (dp, _gd) = bf16_ptr(sd, ld, &stream)?;
    let (sp, _gs) = f32_ptr(ss, ls, &stream)?;
    // SAFETY: Source and destination device pointers come from live contiguous `CudaStorage` allocations with validated element counts on the active stream.
    let rc = unsafe {
        anima_copy_f32_to_b2_bf16(
            dp as *mut c_void,
            sp as *const c_void,
            n_elems,
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_copy_f32_to_b2_bf16 failed: {rc}");
    }
    Ok(())
}

pub fn cfg_euler_step_f32(
    x_f32_inout: &Tensor,
    v_b_bf16: &Tensor,
    batch: usize,
    cfg: f32,
    dt: f32,
) -> Result<()> {
    let n_elems = x_f32_inout.elem_count();
    if x_f32_inout.dtype() != DType::F32
        || v_b_bf16.dtype() != DType::BF16
        || v_b_bf16.elem_count() != batch * n_elems
        || !x_f32_inout.is_contiguous()
        || !v_b_bf16.is_contiguous()
    {
        bail!("cfg_euler_step_f32 shape/dtype mismatch");
    }
    let (sx, lx) = x_f32_inout.storage_and_layout();
    let (sv, lv) = v_b_bf16.storage_and_layout();
    let (Storage::Cuda(sx), Storage::Cuda(sv)) = (&*sx, &*sv) else {
        bail!("cfg_euler_step_f32 requires CUDA tensors");
    };
    let stream = sx.device.cuda_stream();
    let (xp, _gx) = f32_ptr(sx, lx, &stream)?;
    let (vp, _gv) = bf16_ptr(sv, lv, &stream)?;
    // SAFETY: All device pointers come from live contiguous `CudaStorage` allocations with validated shapes/dtypes on the active stream.
    let rc = unsafe {
        anima_cfg_euler_step_f32(
            xp as *mut c_void,
            vp as *const c_void,
            batch as i32,
            cfg,
            dt,
            n_elems,
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_cfg_euler_step_f32 failed: {rc}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cfg_dpmpp2m_step_f32(
    x_f32_inout: &Tensor,
    v_b_bf16: &Tensor,
    prev_x0_f32_inout: &Tensor,
    has_prev: bool,
    batch: usize,
    cfg: f32,
    sigma: f32,
    ratio: f32,
    corr_coeff: f32,
) -> Result<()> {
    let n_elems = x_f32_inout.elem_count();
    if x_f32_inout.dtype() != DType::F32
        || prev_x0_f32_inout.dtype() != DType::F32
        || v_b_bf16.dtype() != DType::BF16
        || prev_x0_f32_inout.elem_count() != n_elems
        || v_b_bf16.elem_count() != batch * n_elems
        || !x_f32_inout.is_contiguous()
        || !prev_x0_f32_inout.is_contiguous()
        || !v_b_bf16.is_contiguous()
    {
        bail!("cfg_dpmpp2m_step_f32 shape/dtype mismatch");
    }
    let (sx, lx) = x_f32_inout.storage_and_layout();
    let (sv, lv) = v_b_bf16.storage_and_layout();
    let (sp, lp) = prev_x0_f32_inout.storage_and_layout();
    let (Storage::Cuda(sx), Storage::Cuda(sv), Storage::Cuda(sp)) = (&*sx, &*sv, &*sp) else {
        bail!("cfg_dpmpp2m_step_f32 requires CUDA tensors");
    };
    let stream = sx.device.cuda_stream();
    let (xp, _gx) = f32_ptr(sx, lx, &stream)?;
    let (vp, _gv) = bf16_ptr(sv, lv, &stream)?;
    let (pp, _gp) = f32_ptr(sp, lp, &stream)?;
    // SAFETY: All device pointers come from live contiguous `CudaStorage` allocations with validated shapes/dtypes on the active stream.
    let rc = unsafe {
        anima_cfg_dpmpp2m_step_f32(
            xp as *mut c_void,
            vp as *const c_void,
            pp as *mut c_void,
            i32::from(has_prev),
            batch as i32,
            cfg,
            sigma,
            ratio,
            corr_coeff,
            n_elems,
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_cfg_dpmpp2m_step_f32 failed: {rc}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn sage2pp_qkv_rope_bshd_bf16(
    qkv: &Tensor,
    q_norm_w: &Tensor,
    k_norm_w: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    b: usize,
    s: usize,
    h: usize,
    d: usize,
    eps: f32,
    sm_scale: f32,
) -> Result<Tensor> {
    let qkv = qkv.contiguous()?;
    let q_norm_w = q_norm_w.contiguous()?;
    let k_norm_w = k_norm_w.contiguous()?;
    let cos = cos.contiguous()?;
    let sin = sin.contiguous()?;
    let out_shape = Shape::from_dims(&[b, s, h, d]);
    let (sq, lq) = qkv.storage_and_layout();
    let (sqn, lqn) = q_norm_w.storage_and_layout();
    let (skn, lkn) = k_norm_w.storage_and_layout();
    let (sc, lc) = cos.storage_and_layout();
    let (ss, ls) = sin.storage_and_layout();
    let (
        Storage::Cuda(sq),
        Storage::Cuda(sqn),
        Storage::Cuda(skn),
        Storage::Cuda(sc),
        Storage::Cuda(ss),
    ) = (&*sq, &*sqn, &*skn, &*sc, &*ss)
    else {
        bail!("sage2pp_qkv_rope_bshd_bf16 requires CUDA tensors");
    };
    let cuda_dev = &sq.device;
    let stream = cuda_dev.cuda_stream();
    // SAFETY: Output buffer is fully written by the immediately following CUDA kernel/memcpy before any read.
    let out_slice = unsafe { cuda_dev.alloc::<bf16>(b * s * h * d) }?;
    let rc = {
        let (qkvp, _g0) = bf16_ptr(sq, lq, &stream)?;
        let (qnwp, _g1) = bf16_ptr(sqn, lqn, &stream)?;
        let (knwp, _g2) = bf16_ptr(skn, lkn, &stream)?;
        let (cp, _g3) = bf16_ptr(sc, lc, &stream)?;
        let (sp, _g4) = bf16_ptr(ss, ls, &stream)?;
        let (op, _g5) = out_slice.device_ptr(&stream);
        // SAFETY: All device pointers passed to `anima_sage2pp_qkv_rope_bshd_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
        unsafe {
            anima_sage2pp_qkv_rope_bshd_bf16(
                qkvp as *const c_void,
                qnwp as *const c_void,
                knwp as *const c_void,
                cp as *const c_void,
                sp as *const c_void,
                op as *mut c_void,
                b as i32,
                s as i32,
                h as i32,
                d as i32,
                eps,
                sm_scale,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_sage2pp_qkv_rope_bshd_bf16 failed with error code {rc}");
    }
    let storage = CudaStorage {
        slice: CudaStorageSlice::BF16(out_slice),
        device: cuda_dev.clone(),
    };
    Ok(Tensor::from_storage(
        Storage::Cuda(storage),
        out_shape,
        candle_core::op::BackpropOp::none(),
        false,
    ))
}

pub fn mxfp8_linear_add_inplace(
    x: &Tensor,
    w_fp8: &Tensor,
    w_scale_blocked: &Tensor,
    y_inout: &Tensor,
) -> Result<()> {
    let dims = x.dims();
    let k = dims[dims.len() - 1];
    let m: usize = dims[..dims.len() - 1].iter().product();
    let x2 = x.to_dtype(DType::BF16)?.contiguous()?.reshape((m, k))?;
    let (n, kw) = w_fp8.dims2()?;
    if k != kw {
        bail!("mxfp8_linear_add_inplace shape mismatch: x has K={k}, w has K={kw}");
    }
    if !y_inout.is_contiguous() || y_inout.dtype() != DType::BF16 || y_inout.elem_count() != m * n {
        bail!("mxfp8_linear_add_inplace invalid y_inout");
    }
    let (sx, lx) = x2.storage_and_layout();
    let (sw, lw) = w_fp8.storage_and_layout();
    let (ss, ls) = w_scale_blocked.storage_and_layout();
    let (sy, ly) = y_inout.storage_and_layout();
    let (Storage::Cuda(sx), Storage::Cuda(sw), Storage::Cuda(ss), Storage::Cuda(sy)) =
        (&*sx, &*sw, &*ss, &*sy)
    else {
        bail!("mxfp8_linear_add_inplace requires CUDA tensors");
    };
    let stream = sx.device.cuda_stream();
    let (xp, _gx) = bf16_ptr(sx, lx, &stream)?;
    let (wp, _gw) = u8_ptr(sw, lw, &stream)?;
    let (sp, _gs) = u8_ptr(ss, ls, &stream)?;
    let (yp, _gy) = bf16_ptr(sy, ly, &stream)?;
    // SAFETY: All device pointers passed to `anima_mxfp8_linear_add_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
    let rc = unsafe {
        anima_mxfp8_linear_add_bf16(
            xp as *const c_void,
            wp as *const c_void,
            sp as *const c_void,
            yp as *mut c_void,
            m as i32,
            n as i32,
            k as i32,
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_mxfp8_linear_add_bf16 failed with error code {rc}");
    }
    Ok(())
}

pub fn nvfp4_linear_add_inplace(
    x: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
    y_inout: &Tensor,
) -> Result<()> {
    let dims = x.dims();
    let k = dims[dims.len() - 1];
    let m: usize = dims[..dims.len() - 1].iter().product();
    let x2 = x.to_dtype(DType::BF16)?.contiguous()?.reshape((m, k))?;
    let (n, kw_packed) = w_fp4.dims2()?;
    if k != kw_packed * 2 {
        bail!("nvfp4_linear_add_inplace shape mismatch: x has K={k}, w has {kw_packed}");
    }
    if !y_inout.is_contiguous() || y_inout.dtype() != DType::BF16 || y_inout.elem_count() != m * n {
        bail!("nvfp4_linear_add_inplace invalid y_inout");
    }
    let (sx, lx) = x2.storage_and_layout();
    let (sw, lw) = w_fp4.storage_and_layout();
    let (ss, ls) = w_scale_blocked.storage_and_layout();
    let (sy, ly) = y_inout.storage_and_layout();
    let (Storage::Cuda(sx), Storage::Cuda(sw), Storage::Cuda(ss), Storage::Cuda(sy)) =
        (&*sx, &*sw, &*ss, &*sy)
    else {
        bail!("nvfp4_linear_add_inplace requires CUDA tensors");
    };
    let stream = sx.device.cuda_stream();
    let (xp, _gx) = bf16_ptr(sx, lx, &stream)?;
    let (wp, _gw) = u8_ptr(sw, lw, &stream)?;
    let (sp, _gs) = u8_ptr(ss, ls, &stream)?;
    let (yp, _gy) = bf16_ptr(sy, ly, &stream)?;
    // SAFETY: All device pointers passed to `anima_nvfp4_linear_add_bf16` come from live `CudaStorage` allocations with validated shapes/dtypes on the active stream.
    let rc = unsafe {
        anima_nvfp4_linear_add_bf16(
            xp as *const c_void,
            wp as *const c_void,
            sp as *const c_void,
            w_scale_2,
            yp as *mut c_void,
            m as i32,
            n as i32,
            k as i32,
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_nvfp4_linear_add_bf16 failed with error code {rc}");
    }
    Ok(())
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

    // SAFETY: Source and destination device pointers come from live `CudaStorage` allocations with validated byte counts on the active stream.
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
