use std::ffi::c_void;

use candle_core::cuda_backend::CudaStorageSlice;
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::{CudaStorage, DType, Result, Shape, Storage, Tensor, bail};

use super::f32_ptr;
use super::ffi::*;

pub fn philox_randn_f32(
    shape: &[usize],
    seed: u64,
    offset: u64,
    device: &candle_core::Device,
) -> Result<Tensor> {
    let cuda_dev = device.as_cuda_device()?;
    let n_elems: usize = shape.iter().product();
    let stream = cuda_dev.cuda_stream();
    // SAFETY: Output buffer is fully written by `anima_philox_randn_f32` before any read.
    let out_slice = unsafe { cuda_dev.alloc::<f32>(n_elems) }?;
    let rc = {
        let (op, _go) = out_slice.device_ptr(&stream);
        // SAFETY: Device pointer comes from a live `CudaSlice<f32>` of length `n_elems` on the active stream.
        unsafe {
            anima_philox_randn_f32(
                op as *mut c_void,
                n_elems,
                seed,
                offset,
                stream.cu_stream() as *mut c_void,
            )
        }
    };
    if rc != 0 {
        bail!("anima_philox_randn_f32 failed: {rc}");
    }
    let storage = CudaStorage {
        slice: CudaStorageSlice::F32(out_slice),
        device: cuda_dev.clone(),
    };
    Ok(Tensor::from_storage(
        Storage::Cuda(storage),
        Shape::from_dims(shape),
        candle_core::op::BackpropOp::none(),
        false,
    ))
}

pub fn euler_step_f32_v(x_f32_inout: &Tensor, v_f32: &Tensor, dt: f32) -> Result<()> {
    let n_elems = x_f32_inout.elem_count();
    if x_f32_inout.dtype() != DType::F32
        || v_f32.dtype() != DType::F32
        || v_f32.elem_count() != n_elems
        || !x_f32_inout.is_contiguous()
    {
        bail!("euler_step_f32_v shape/dtype mismatch");
    }
    let v = v_f32.contiguous()?;
    let (sx, lx) = x_f32_inout.storage_and_layout();
    let (sv, lv) = v.storage_and_layout();
    let (Storage::Cuda(sx), Storage::Cuda(sv)) = (&*sx, &*sv) else {
        bail!("euler_step_f32_v requires CUDA tensors");
    };
    let stream = sx.device.cuda_stream();
    let (xp, _gx) = f32_ptr(sx, lx, &stream)?;
    let (vp, _gv) = f32_ptr(sv, lv, &stream)?;
    // SAFETY: All device pointers come from live contiguous `CudaStorage` allocations with validated shapes/dtypes on the active stream.
    let rc = unsafe {
        anima_euler_step_f32_v(
            xp as *mut c_void,
            vp as *const c_void,
            dt,
            n_elems,
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_euler_step_f32_v failed: {rc}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn dpmpp2m_step_f32_v(
    x_f32_inout: &Tensor,
    v_f32: &Tensor,
    prev_x0_f32_inout: &Tensor,
    has_prev: bool,
    sigma: f32,
    ratio: f32,
    corr_coeff: f32,
) -> Result<()> {
    let n_elems = x_f32_inout.elem_count();
    if x_f32_inout.dtype() != DType::F32
        || v_f32.dtype() != DType::F32
        || prev_x0_f32_inout.dtype() != DType::F32
        || v_f32.elem_count() != n_elems
        || prev_x0_f32_inout.elem_count() != n_elems
        || !x_f32_inout.is_contiguous()
        || !prev_x0_f32_inout.is_contiguous()
    {
        bail!("dpmpp2m_step_f32_v shape/dtype mismatch");
    }
    let v = v_f32.contiguous()?;
    let (sx, lx) = x_f32_inout.storage_and_layout();
    let (sv, lv) = v.storage_and_layout();
    let (sp, lp) = prev_x0_f32_inout.storage_and_layout();
    let (Storage::Cuda(sx), Storage::Cuda(sv), Storage::Cuda(sp)) = (&*sx, &*sv, &*sp) else {
        bail!("dpmpp2m_step_f32_v requires CUDA tensors");
    };
    let stream = sx.device.cuda_stream();
    let (xp, _gx) = f32_ptr(sx, lx, &stream)?;
    let (vp, _gv) = f32_ptr(sv, lv, &stream)?;
    let (pp, _gp) = f32_ptr(sp, lp, &stream)?;
    // SAFETY: All device pointers come from live contiguous `CudaStorage` allocations with validated shapes/dtypes on the active stream.
    let rc = unsafe {
        anima_dpmpp2m_step_f32_v(
            xp as *mut c_void,
            vp as *const c_void,
            pp as *mut c_void,
            i32::from(has_prev),
            sigma,
            ratio,
            corr_coeff,
            n_elems,
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_dpmpp2m_step_f32_v failed: {rc}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn euler_ancestral_step_f32(
    x_f32_inout: &Tensor,
    v_f32: &Tensor,
    sigma: f32,
    sigma_next: f32,
    s_down: f32,
    s_up: f32,
    seed: u64,
    offset: u64,
) -> Result<()> {
    let n_elems = x_f32_inout.elem_count();
    if x_f32_inout.dtype() != DType::F32
        || v_f32.dtype() != DType::F32
        || v_f32.elem_count() != n_elems
        || !x_f32_inout.is_contiguous()
    {
        bail!("euler_ancestral_step_f32 shape/dtype mismatch");
    }
    let v = v_f32.contiguous()?;
    let (sx, lx) = x_f32_inout.storage_and_layout();
    let (sv, lv) = v.storage_and_layout();
    let (Storage::Cuda(sx), Storage::Cuda(sv)) = (&*sx, &*sv) else {
        bail!("euler_ancestral_step_f32 requires CUDA tensors");
    };
    let stream = sx.device.cuda_stream();
    let (xp, _gx) = f32_ptr(sx, lx, &stream)?;
    let (vp, _gv) = f32_ptr(sv, lv, &stream)?;
    // SAFETY: All device pointers come from live contiguous `CudaStorage` allocations with validated shapes/dtypes on the active stream.
    let rc = unsafe {
        anima_euler_ancestral_step_f32(
            xp as *mut c_void,
            vp as *const c_void,
            sigma,
            sigma_next,
            s_down,
            s_up,
            seed,
            offset,
            n_elems,
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_euler_ancestral_step_f32 failed: {rc}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn dpmpp2m_sde_step_f32(
    x_f32_inout: &Tensor,
    v_f32: &Tensor,
    prev_x0_f32_inout: &Tensor,
    has_prev: bool,
    sigma: f32,
    sigma_next: f32,
    corr_coeff: f32,
    s_down: f32,
    s_up: f32,
    seed: u64,
    offset: u64,
) -> Result<()> {
    let n_elems = x_f32_inout.elem_count();
    if x_f32_inout.dtype() != DType::F32
        || v_f32.dtype() != DType::F32
        || prev_x0_f32_inout.dtype() != DType::F32
        || v_f32.elem_count() != n_elems
        || prev_x0_f32_inout.elem_count() != n_elems
        || !x_f32_inout.is_contiguous()
        || !prev_x0_f32_inout.is_contiguous()
    {
        bail!("dpmpp2m_sde_step_f32 shape/dtype mismatch");
    }
    let v = v_f32.contiguous()?;
    let (sx, lx) = x_f32_inout.storage_and_layout();
    let (sv, lv) = v.storage_and_layout();
    let (sp, lp) = prev_x0_f32_inout.storage_and_layout();
    let (Storage::Cuda(sx), Storage::Cuda(sv), Storage::Cuda(sp)) = (&*sx, &*sv, &*sp) else {
        bail!("dpmpp2m_sde_step_f32 requires CUDA tensors");
    };
    let stream = sx.device.cuda_stream();
    let (xp, _gx) = f32_ptr(sx, lx, &stream)?;
    let (vp, _gv) = f32_ptr(sv, lv, &stream)?;
    let (pp, _gp) = f32_ptr(sp, lp, &stream)?;
    // SAFETY: All device pointers come from live contiguous `CudaStorage` allocations with validated shapes/dtypes on the active stream.
    let rc = unsafe {
        anima_dpmpp2m_sde_step_f32(
            xp as *mut c_void,
            vp as *const c_void,
            pp as *mut c_void,
            i32::from(has_prev),
            sigma,
            sigma_next,
            corr_coeff,
            s_down,
            s_up,
            seed,
            offset,
            n_elems,
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_dpmpp2m_sde_step_f32 failed: {rc}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn unipc_step_f32(
    x_f32_inout: &Tensor,
    v_f32: &Tensor,
    prev_x_f32_inout: &Tensor,
    prev_x0_f32_inout: &Tensor,
    has_prev_corr: bool,
    has_prev_pred: bool,
    sigma: f32,
    ratio: f32,
    prev_ratio: f32,
    pred_corr_coeff: f32,
) -> Result<()> {
    let n_elems = x_f32_inout.elem_count();
    if x_f32_inout.dtype() != DType::F32
        || v_f32.dtype() != DType::F32
        || prev_x_f32_inout.dtype() != DType::F32
        || prev_x0_f32_inout.dtype() != DType::F32
        || v_f32.elem_count() != n_elems
        || prev_x_f32_inout.elem_count() != n_elems
        || prev_x0_f32_inout.elem_count() != n_elems
        || !x_f32_inout.is_contiguous()
        || !prev_x_f32_inout.is_contiguous()
        || !prev_x0_f32_inout.is_contiguous()
    {
        bail!("unipc_step_f32 shape/dtype mismatch");
    }
    let v = v_f32.contiguous()?;
    let (sx, lx) = x_f32_inout.storage_and_layout();
    let (sv, lv) = v.storage_and_layout();
    let (spx, lpx) = prev_x_f32_inout.storage_and_layout();
    let (spx0, lpx0) = prev_x0_f32_inout.storage_and_layout();
    let (Storage::Cuda(sx), Storage::Cuda(sv), Storage::Cuda(spx), Storage::Cuda(spx0)) =
        (&*sx, &*sv, &*spx, &*spx0)
    else {
        bail!("unipc_step_f32 requires CUDA tensors");
    };
    let stream = sx.device.cuda_stream();
    let (xp, _gx) = f32_ptr(sx, lx, &stream)?;
    let (vp, _gv) = f32_ptr(sv, lv, &stream)?;
    let (pxp, _gpx) = f32_ptr(spx, lpx, &stream)?;
    let (px0p, _gpx0) = f32_ptr(spx0, lpx0, &stream)?;
    // SAFETY: All device pointers come from live contiguous `CudaStorage` allocations with validated shapes/dtypes on the active stream.
    let rc = unsafe {
        anima_unipc_step_f32(
            xp as *mut c_void,
            vp as *const c_void,
            pxp as *mut c_void,
            px0p as *mut c_void,
            i32::from(has_prev_corr),
            i32::from(has_prev_pred),
            sigma,
            ratio,
            prev_ratio,
            pred_corr_coeff,
            n_elems,
            stream.cu_stream() as *mut c_void,
        )
    };
    if rc != 0 {
        bail!("anima_unipc_step_f32 failed: {rc}");
    }
    Ok(())
}
