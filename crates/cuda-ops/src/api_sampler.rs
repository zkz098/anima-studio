use candle_core::{Result, Tensor};

#[cfg(feature = "cuda")]
use crate::cuda_impl;

pub fn philox_randn_f32(
    shape: &[usize],
    seed: u64,
    offset: u64,
    device: &candle_core::Device,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::philox_randn_f32(shape, seed, offset, device)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (shape, seed, offset, device);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn euler_step_f32_v(x_f32_inout: &Tensor, v_f32: &Tensor, dt: f32) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::euler_step_f32_v(x_f32_inout, v_f32, dt)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x_f32_inout, v_f32, dt);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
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
    #[cfg(feature = "cuda")]
    {
        cuda_impl::dpmpp2m_step_f32_v(
            x_f32_inout,
            v_f32,
            prev_x0_f32_inout,
            has_prev,
            sigma,
            ratio,
            corr_coeff,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x_f32_inout,
            v_f32,
            prev_x0_f32_inout,
            has_prev,
            sigma,
            ratio,
            corr_coeff,
        );
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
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
    #[cfg(feature = "cuda")]
    {
        cuda_impl::euler_ancestral_step_f32(
            x_f32_inout,
            v_f32,
            sigma,
            sigma_next,
            s_down,
            s_up,
            seed,
            offset,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x_f32_inout,
            v_f32,
            sigma,
            sigma_next,
            s_down,
            s_up,
            seed,
            offset,
        );
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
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
    #[cfg(feature = "cuda")]
    {
        cuda_impl::dpmpp2m_sde_step_f32(
            x_f32_inout,
            v_f32,
            prev_x0_f32_inout,
            has_prev,
            sigma,
            sigma_next,
            corr_coeff,
            s_down,
            s_up,
            seed,
            offset,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x_f32_inout,
            v_f32,
            prev_x0_f32_inout,
            has_prev,
            sigma,
            sigma_next,
            corr_coeff,
            s_down,
            s_up,
            seed,
            offset,
        );
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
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
    #[cfg(feature = "cuda")]
    {
        cuda_impl::unipc_step_f32(
            x_f32_inout,
            v_f32,
            prev_x_f32_inout,
            prev_x0_f32_inout,
            has_prev_corr,
            has_prev_pred,
            sigma,
            ratio,
            prev_ratio,
            pred_corr_coeff,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x_f32_inout,
            v_f32,
            prev_x_f32_inout,
            prev_x0_f32_inout,
            has_prev_corr,
            has_prev_pred,
            sigma,
            ratio,
            prev_ratio,
            pred_corr_coeff,
        );
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}
