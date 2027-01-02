#[cfg(feature = "cuda")]
use anima_tensor::Shape;
use anima_tensor::{DType, Device, Error, Result, Tensor};

#[cfg(feature = "cuda")]
use super::{alloc_uninit, check_rc};
use super::{require_contig, require_dtype, require_same_device};
#[cfg(feature = "cuda")]
use crate::cuda_impl::ffi::{
    anima_cfg_dpmpp2m_step_f32, anima_cfg_euler_step_f32, anima_dpmpp2m_step_f32_v,
    anima_euler_step_f32_v, anima_philox_randn_f32,
};

pub fn philox_randn_f32(shape: &[usize], seed: u64, offset: u64, dev: &Device) -> Result<Tensor> {
    match dev {
        Device::Cpu => crate::cpu_ops::sampler::philox_randn_f32(shape, seed, offset),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let out = alloc_uninit(ctx, Shape::from_dims(shape), DType::F32)?;
            let n_elems = out.elem_count();
            // SAFETY: `out` is a freshly allocated contiguous F32 CUDA tensor of length `n_elems`.
            let rc = unsafe {
                anima_philox_randn_f32(
                    out.cuda_mut_ptr()?,
                    n_elems,
                    seed,
                    offset,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_philox_randn_f32", rc)?;
            Ok(out)
        }
    }
}

pub fn euler_step_f32_v(x_f32_inout: &Tensor, v_f32: &Tensor, dt: f32) -> Result<()> {
    let n_elems = x_f32_inout.elem_count();
    if v_f32.elem_count() != n_elems {
        return Err(Error::ShapeMismatch(format!(
            "euler_step_f32_v mismatch: x={n_elems}, v={}",
            v_f32.elem_count()
        )));
    }
    let dev = x_f32_inout.device();
    require_dtype(x_f32_inout, DType::F32, "x_f32_inout")?;
    require_dtype(v_f32, DType::F32, "v_f32")?;
    require_contig(x_f32_inout, "x_f32_inout")?;
    require_contig(v_f32, "v_f32")?;
    require_same_device(&dev, v_f32, "v_f32")?;

    match dev {
        Device::Cpu => crate::cpu_ops::sampler::euler_step_f32_v(x_f32_inout, v_f32, dt),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            // SAFETY: Both pointers come from validated contiguous F32 CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_euler_step_f32_v(
                    x_f32_inout.cuda_mut_ptr()?,
                    v_f32.cuda_ptr()?,
                    dt,
                    n_elems,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_euler_step_f32_v", rc)
        }
    }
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
    if v_f32.elem_count() != n_elems || prev_x0_f32_inout.elem_count() != n_elems {
        return Err(Error::ShapeMismatch(
            "dpmpp2m_step_f32_v element count mismatch".to_string(),
        ));
    }
    let dev = x_f32_inout.device();
    require_dtype(x_f32_inout, DType::F32, "x_f32_inout")?;
    require_dtype(v_f32, DType::F32, "v_f32")?;
    require_dtype(prev_x0_f32_inout, DType::F32, "prev_x0_f32_inout")?;
    require_contig(x_f32_inout, "x_f32_inout")?;
    require_contig(v_f32, "v_f32")?;
    require_contig(prev_x0_f32_inout, "prev_x0_f32_inout")?;
    require_same_device(&dev, v_f32, "v_f32")?;
    require_same_device(&dev, prev_x0_f32_inout, "prev_x0_f32_inout")?;

    match dev {
        Device::Cpu => crate::cpu_ops::sampler::dpmpp2m_step_f32_v(
            x_f32_inout,
            v_f32,
            prev_x0_f32_inout,
            has_prev,
            sigma,
            ratio,
            corr_coeff,
        ),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            // SAFETY: All pointers come from validated contiguous F32 CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_dpmpp2m_step_f32_v(
                    x_f32_inout.cuda_mut_ptr()?,
                    v_f32.cuda_ptr()?,
                    prev_x0_f32_inout.cuda_mut_ptr()?,
                    i32::from(has_prev),
                    sigma,
                    ratio,
                    corr_coeff,
                    n_elems,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_dpmpp2m_step_f32_v", rc)
        }
    }
}

pub fn cfg_euler_step_f32(
    x_f32_inout: &Tensor,
    v_b_bf16: &Tensor,
    batch: usize,
    cfg: f32,
    dt: f32,
) -> Result<()> {
    let n_elems = x_f32_inout.elem_count();
    if v_b_bf16.elem_count() != batch * n_elems {
        return Err(Error::ShapeMismatch(format!(
            "cfg_euler_step_f32 mismatch: x={n_elems}, v={}, batch={batch}",
            v_b_bf16.elem_count()
        )));
    }
    let dev = x_f32_inout.device();
    require_dtype(x_f32_inout, DType::F32, "x_f32_inout")?;
    require_dtype(v_b_bf16, DType::BF16, "v_b_bf16")?;
    require_contig(x_f32_inout, "x_f32_inout")?;
    require_contig(v_b_bf16, "v_b_bf16")?;
    require_same_device(&dev, v_b_bf16, "v_b_bf16")?;

    match dev {
        Device::Cpu => {
            crate::cpu_ops::sampler::cfg_euler_step_f32(x_f32_inout, v_b_bf16, batch, cfg, dt)
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            // SAFETY: All pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_cfg_euler_step_f32(
                    x_f32_inout.cuda_mut_ptr()?,
                    v_b_bf16.cuda_ptr()?,
                    batch as i32,
                    cfg,
                    dt,
                    n_elems,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_cfg_euler_step_f32", rc)
        }
    }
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
    if prev_x0_f32_inout.elem_count() != n_elems || v_b_bf16.elem_count() != batch * n_elems {
        return Err(Error::ShapeMismatch(
            "cfg_dpmpp2m_step_f32 element count mismatch".to_string(),
        ));
    }
    let dev = x_f32_inout.device();
    require_dtype(x_f32_inout, DType::F32, "x_f32_inout")?;
    require_dtype(v_b_bf16, DType::BF16, "v_b_bf16")?;
    require_dtype(prev_x0_f32_inout, DType::F32, "prev_x0_f32_inout")?;
    require_contig(x_f32_inout, "x_f32_inout")?;
    require_contig(v_b_bf16, "v_b_bf16")?;
    require_contig(prev_x0_f32_inout, "prev_x0_f32_inout")?;
    require_same_device(&dev, v_b_bf16, "v_b_bf16")?;
    require_same_device(&dev, prev_x0_f32_inout, "prev_x0_f32_inout")?;

    match dev {
        Device::Cpu => crate::cpu_ops::sampler::cfg_dpmpp2m_step_f32(
            x_f32_inout,
            v_b_bf16,
            prev_x0_f32_inout,
            has_prev,
            batch,
            cfg,
            sigma,
            ratio,
            corr_coeff,
        ),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            // SAFETY: All pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_cfg_dpmpp2m_step_f32(
                    x_f32_inout.cuda_mut_ptr()?,
                    v_b_bf16.cuda_ptr()?,
                    prev_x0_f32_inout.cuda_mut_ptr()?,
                    i32::from(has_prev),
                    batch as i32,
                    cfg,
                    sigma,
                    ratio,
                    corr_coeff,
                    n_elems,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_cfg_dpmpp2m_step_f32", rc)
        }
    }
}
