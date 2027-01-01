use std::str::FromStr;
use std::time::Instant;

use anyhow::{Result, bail};
use candle_core::{DType, Tensor};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};

/// Supported flow-matching ODE/SDE samplers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SamplerKind {
    Euler,
    EulerAncestral,
    Heun,
    #[default]
    DpmPlusPlus2M,
    DpmPlusPlus2MSde,
    UniPC,
}

impl FromStr for SamplerKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().replace('-', "_").as_str() {
            "euler" => Ok(Self::Euler),
            "euler_a" | "euler_ancestral" => Ok(Self::EulerAncestral),
            "heun" => Ok(Self::Heun),
            "dpmpp_2m" | "dpmpp2m" | "dpm++" | "dpm_2m" => Ok(Self::DpmPlusPlus2M),
            "dpmpp_2m_sde" | "dpmpp2m_sde" => Ok(Self::DpmPlusPlus2MSde),
            "unipc" | "uni_pc" => Ok(Self::UniPC),
            other => bail!(
                "unknown sampler `{other}` (expected euler, euler_a, heun, dpmpp_2m, dpmpp_2m_sde, or unipc)"
            ),
        }
    }
}

pub(crate) fn log_snr_step(sigma: f32, sigma_next: f32) -> f64 {
    if sigma > 1e-6 && sigma_next > 1e-6 {
        ((sigma as f64) / (sigma_next as f64)).ln()
    } else {
        0.0
    }
}

fn randn_like_f32(t: &Tensor, rng: &mut StdRng) -> Result<Tensor> {
    let count = t.elem_count();
    let data: Vec<f32> = (0..count).map(|_| StandardNormal.sample(rng)).collect();
    Ok(Tensor::from_vec(data, t.shape(), t.device())?.to_dtype(DType::F32)?)
}

fn step_heun<V>(
    x: &Tensor,
    v: &Tensor,
    sigma_next: f32,
    dt: f64,
    step_idx: usize,
    eval_v: &mut V,
) -> Result<Tensor>
where
    V: FnMut(&Tensor, f32, usize) -> Result<Tensor>,
{
    let x_pred = (x + (v * dt)?)?;
    if sigma_next > 1e-6 {
        let v2 = eval_v(&x_pred, sigma_next, step_idx)?;
        let v_avg = ((v + &v2)? * 0.5)?;
        Ok((x + (v_avg * dt)?)?)
    } else {
        Ok(x_pred)
    }
}

fn step_euler_ancestral(
    x: &Tensor,
    v: &Tensor,
    sigma: f32,
    sigma_next: f32,
    seed: u64,
    step_idx: usize,
    rng: &mut StdRng,
) -> Result<Tensor> {
    let s = sigma as f64;
    let sn = sigma_next as f64;
    let (s_down, s_up) = if sigma_next <= 1e-6 {
        (0.0, 0.0)
    } else {
        let su = ((sn * sn * (s * s - sn * sn).max(0.0)) / (s * s).max(1e-12))
            .sqrt()
            .min(sn);
        let sd = (sn * sn - su * su).max(0.0).sqrt();
        (sd, su)
    };
    if anima_cuda_ops::cuda_available()
        && x.device().is_cuda()
        && x.dtype() == DType::F32
        && v.dtype() == DType::F32
        && x.is_contiguous()
    {
        anima_cuda_ops::euler_ancestral_step_f32(
            x,
            v,
            sigma,
            sigma_next,
            s_down as f32,
            s_up as f32,
            seed,
            step_idx as u64,
        )?;
        return Ok(x.clone());
    }

    let x0 = (x - (v * s)?)?;
    if sigma_next <= 1e-6 {
        return Ok(x0);
    }
    let eps_hat = (&x0 + v)?;
    // Preserve exact rectified-flow marginal: x_{t_next} = (1 - sn) * x0 + s_down * eps_hat + s_up * noise.
    let x_det = ((&x0 * (1.0 - sn))? + (&eps_hat * s_down)?)?;
    if s_up > 1e-9 {
        let noise = randn_like_f32(x, rng)?;
        Ok((x_det + (&noise * s_up)?)?)
    } else {
        Ok(x_det)
    }
}

fn step_dpmpp2m(
    x: &Tensor,
    v: &Tensor,
    sigma: f32,
    sigma_next: f32,
    prev_x0: &mut Option<Tensor>,
    prev_h: &mut f64,
) -> Result<Tensor> {
    let h = log_snr_step(sigma, sigma_next);
    let ratio = if sigma > 1e-6 {
        (sigma_next / sigma) as f64
    } else {
        0.0
    };
    if anima_cuda_ops::cuda_available()
        && x.device().is_cuda()
        && x.dtype() == DType::F32
        && v.dtype() == DType::F32
        && x.is_contiguous()
    {
        let has_prev = prev_x0.is_some() && prev_h.abs() > 1e-9 && sigma_next > 1e-6;
        let corr_coeff = if has_prev {
            (0.5 * (h / *prev_h)) as f32
        } else {
            0.0
        };
        let prev_buf = match prev_x0 {
            Some(buf) => buf,
            None => prev_x0.insert(Tensor::zeros_like(x)?),
        };
        anima_cuda_ops::dpmpp2m_step_f32_v(
            x,
            v,
            prev_buf,
            has_prev,
            sigma,
            ratio as f32,
            corr_coeff,
        )?;
        *prev_h = h;
        return Ok(x.clone());
    }

    let x0 = (x - (v * sigma as f64)?)?;
    let d_eff = if let Some(ref last_x0) = *prev_x0
        && prev_h.abs() > 1e-9
        && sigma_next > 1e-6
    {
        let r = h / *prev_h;
        (&x0 + ((&x0 - last_x0)? * (0.5 * r))?)?
    } else {
        x0.clone()
    };
    *prev_x0 = Some(x0);
    *prev_h = h;
    Ok(((x * ratio)? + (&d_eff * (1.0 - ratio))?)?)
}

#[allow(clippy::too_many_arguments)]
fn step_dpmpp2m_sde(
    x: &Tensor,
    v: &Tensor,
    sigma: f32,
    sigma_next: f32,
    prev_x0: &mut Option<Tensor>,
    prev_h: &mut f64,
    seed: u64,
    step_idx: usize,
    rng: &mut StdRng,
) -> Result<Tensor> {
    let s = sigma as f64;
    let sn = sigma_next as f64;
    let h = if sigma_next <= 1e-6 {
        0.0
    } else {
        log_snr_step(sigma, sigma_next)
    };
    if anima_cuda_ops::cuda_available()
        && x.device().is_cuda()
        && x.dtype() == DType::F32
        && v.dtype() == DType::F32
        && x.is_contiguous()
    {
        let has_prev = prev_x0.is_some() && prev_h.abs() > 1e-9 && sigma_next > 1e-6;
        let corr_coeff = if has_prev {
            (0.5 * (h / *prev_h).clamp(0.0, 2.0)) as f32
        } else {
            0.0
        };
        let (s_down, s_up) = if sigma_next <= 1e-6 {
            (0.0, 0.0)
        } else {
            let su = (-(-2.0 * h).exp_m1()).max(0.0).sqrt() * sn;
            let sd = (sn * sn - su * su).max(0.0).sqrt();
            (sd, su)
        };
        let prev_buf = match prev_x0 {
            Some(buf) => buf,
            None => prev_x0.insert(Tensor::zeros_like(x)?),
        };
        anima_cuda_ops::dpmpp2m_sde_step_f32(
            x,
            v,
            prev_buf,
            has_prev,
            sigma,
            sigma_next,
            corr_coeff,
            s_down as f32,
            s_up as f32,
            seed,
            step_idx as u64,
        )?;
        *prev_h = h;
        return Ok(x.clone());
    }

    let x0 = (x - (v * s)?)?;
    if sigma_next <= 1e-6 {
        *prev_x0 = Some(x0.clone());
        *prev_h = 0.0;
        return Ok(x0);
    }
    let d_eff = if let Some(ref last_x0) = *prev_x0
        && prev_h.abs() > 1e-9
    {
        let r = (h / *prev_h).clamp(0.0, 2.0);
        (&x0 + ((&x0 - last_x0)? * (0.5 * r))?)?
    } else {
        x0.clone()
    };
    // Preserve exact rectified-flow marginal: x_{t_next} = (1 - sn) * d_eff + s_down * eps_hat + s_up * noise.
    let eps_hat = (&x0 + v)?;
    let s_up = (-(-2.0 * h).exp_m1()).max(0.0).sqrt() * sn;
    let s_down = (sn * sn - s_up * s_up).max(0.0).sqrt();
    let x_det = ((&d_eff * (1.0 - sn))? + (&eps_hat * s_down)?)?;
    let noise = randn_like_f32(x, rng)?;
    *prev_x0 = Some(x0);
    *prev_h = h;
    Ok((x_det + (&noise * s_up)?)?)
}

struct UniPcState {
    prev_x: Option<Tensor>,
    prev_x0: Option<Tensor>,
    prev_h: f64,
    prev_sigma: f64,
    prev_ratio: f64,
}

impl UniPcState {
    fn new() -> Self {
        Self {
            prev_x: None,
            prev_x0: None,
            prev_h: 0.0,
            prev_sigma: 0.0,
            prev_ratio: 0.0,
        }
    }

    /// 2nd-order UniPC (UniP predictor + UniC corrector) using 1 NFE per step in log-SNR space.
    fn step(&mut self, x: &Tensor, v: &Tensor, sigma: f32, sigma_next: f32) -> Result<Tensor> {
        let h = log_snr_step(sigma, sigma_next);
        let ratio = if sigma > 1e-6 {
            (sigma_next / sigma) as f64
        } else {
            0.0
        };
        if anima_cuda_ops::cuda_available()
            && x.device().is_cuda()
            && x.dtype() == DType::F32
            && v.dtype() == DType::F32
            && x.is_contiguous()
        {
            let has_prev_corr = self.prev_x.is_some()
                && self.prev_x0.is_some()
                && self.prev_h.abs() > 1e-9
                && self.prev_sigma > 1e-6;
            let has_prev_pred =
                self.prev_x0.is_some() && self.prev_h.abs() > 1e-9 && sigma_next > 1e-6;
            let pred_corr_coeff = if has_prev_pred {
                (0.5 * (h / self.prev_h)) as f32
            } else {
                0.0
            };
            let px_buf = match &mut self.prev_x {
                Some(buf) => buf,
                None => self.prev_x.insert(Tensor::zeros_like(x)?),
            };
            let px0_buf = match &mut self.prev_x0 {
                Some(buf) => buf,
                None => self.prev_x0.insert(Tensor::zeros_like(x)?),
            };
            anima_cuda_ops::unipc_step_f32(
                x,
                v,
                px_buf,
                px0_buf,
                has_prev_corr,
                has_prev_pred,
                sigma,
                ratio as f32,
                self.prev_ratio as f32,
                pred_corr_coeff,
            )?;
            self.prev_h = h;
            self.prev_sigma = sigma as f64;
            self.prev_ratio = ratio;
            return Ok(x.clone());
        }

        let x0 = (x - (v * sigma as f64)?)?;
        // UniC corrector refinement on the current state using the newly evaluated x0.
        let x_corr = if let (Some(px), Some(px0)) = (&self.prev_x, &self.prev_x0)
            && self.prev_h.abs() > 1e-9
            && self.prev_sigma > 1e-6
        {
            let d_corr = (&x0 - px0)?;
            let x_pred_corr = ((px * self.prev_ratio)? + (px0 * (1.0 - self.prev_ratio))?)?;
            (x_pred_corr + (&d_corr * (0.5 * (1.0 - self.prev_ratio)))?)?
        } else {
            x.clone()
        };

        let d_pred = if let Some(ref px0) = self.prev_x0
            && self.prev_h.abs() > 1e-9
            && sigma_next > 1e-6
        {
            let r = h / self.prev_h;
            (&x0 + ((&x0 - px0)? * (0.5 * r))?)?
        } else {
            x0.clone()
        };
        let x_next = ((&x_corr * ratio)? + (&d_pred * (1.0 - ratio))?)?;

        self.prev_x = Some(x_corr);
        self.prev_x0 = Some(x0);
        self.prev_h = h;
        self.prev_sigma = sigma as f64;
        self.prev_ratio = ratio;
        Ok(x_next)
    }
}

/// Optional inpainting blend state applied after every denoising step:
/// unmasked (`mask == 0`) regions follow the exact forward-noised `clean` latent.
pub struct MaskedBlend {
    pub clean: Tensor,
    pub noise: Tensor,
    pub mask: Tensor,
    pub inv_mask: Tensor,
}

impl MaskedBlend {
    pub fn apply(&self, x_next: &Tensor, sigma_next: f32) -> Result<Tensor> {
        let orig_next = if sigma_next <= 1e-6 {
            self.clean.clone()
        } else {
            let s = sigma_next as f64;
            ((&self.noise * s)? + (&self.clean * (1.0 - s))?)?
        };
        Ok((x_next.broadcast_mul(&self.mask)? + orig_next.broadcast_mul(&self.inv_mask)?)?)
    }
}

#[allow(clippy::too_many_arguments)]
fn integrate_flow_matching_inner<V, F>(
    x: Tensor,
    sigmas: &[f32],
    sampler: SamplerKind,
    seed: u64,
    masked_blend: Option<&MaskedBlend>,
    mut eval_v: V,
    mut on_step: F,
) -> Result<Tensor>
where
    V: FnMut(&Tensor, f32, usize) -> Result<Tensor>,
    F: FnMut(usize, usize, f32, &Tensor) -> bool,
{
    let mut x = if x.dtype() == DType::F32 {
        x.contiguous()?
    } else {
        x.to_dtype(DType::F32)?.contiguous()?
    };
    if anima_cuda_ops::cuda_available() && x.device().is_cuda() {
        // Detach storage so in-place fused CUDA step kernels never mutate caller-held buffers.
        x = x.copy()?;
    }
    let total_steps = sigmas.len().saturating_sub(1);
    let mut prev_x0: Option<Tensor> = None;
    let mut prev_h: f64 = 0.0;
    let mut unipc = UniPcState::new();
    let sde_seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut rng = StdRng::seed_from_u64(sde_seed);

    for i in 0..total_steps {
        let step_start = Instant::now();
        let sigma = sigmas[i];
        let sigma_next = sigmas[i + 1];
        let dt = (sigma_next - sigma) as f64;
        let v_raw = eval_v(&x, sigma, i)?;
        let v = if v_raw.dtype() == DType::F32 {
            v_raw
        } else {
            v_raw.to_dtype(DType::F32)?
        };

        let x_step = match sampler {
            SamplerKind::Euler => {
                if anima_cuda_ops::cuda_available()
                    && x.device().is_cuda()
                    && x.dtype() == DType::F32
                    && v.dtype() == DType::F32
                    && x.is_contiguous()
                {
                    anima_cuda_ops::euler_step_f32_v(&x, &v, dt as f32)?;
                    x.clone()
                } else {
                    (&x + (&v * dt)?)?
                }
            }
            SamplerKind::EulerAncestral => {
                step_euler_ancestral(&x, &v, sigma, sigma_next, sde_seed, i, &mut rng)?
            }
            SamplerKind::Heun => step_heun(&x, &v, sigma_next, dt, i, &mut eval_v)?,
            SamplerKind::DpmPlusPlus2M => {
                step_dpmpp2m(&x, &v, sigma, sigma_next, &mut prev_x0, &mut prev_h)?
            }
            SamplerKind::DpmPlusPlus2MSde => step_dpmpp2m_sde(
                &x,
                &v,
                sigma,
                sigma_next,
                &mut prev_x0,
                &mut prev_h,
                sde_seed,
                i,
                &mut rng,
            )?,
            SamplerKind::UniPC => unipc.step(&x, &v, sigma, sigma_next)?,
        };
        x = match masked_blend {
            Some(blend) => blend.apply(&x_step, sigma_next)?,
            None => x_step,
        };

        let elapsed = step_start.elapsed().as_secs_f32().max(1e-6);
        if !on_step(i + 1, total_steps, 1.0 / elapsed, &x) {
            break;
        }
    }

    Ok(x)
}

/// Core generic flow-matching solver passing `step_idx` to `eval_v` with deterministic `seed`.
/// All ODE/SDE state (`x`, `prev_x0`, `noise`) is kept in FP32.
pub fn integrate_flow_matching_with_seed<V, F>(
    x: Tensor,
    sigmas: &[f32],
    sampler: SamplerKind,
    seed: u64,
    eval_v: V,
    on_step: F,
) -> Result<Tensor>
where
    V: FnMut(&Tensor, f32, usize) -> Result<Tensor>,
    F: FnMut(usize, usize, f32, &Tensor) -> bool,
{
    integrate_flow_matching_inner(x, sigmas, sampler, seed, None, eval_v, on_step)
}

/// Flow-matching solver with per-step inpainting mask preservation.
pub fn integrate_flow_matching_masked<V, F>(
    x: Tensor,
    sigmas: &[f32],
    sampler: SamplerKind,
    seed: u64,
    blend: &MaskedBlend,
    eval_v: V,
    on_step: F,
) -> Result<Tensor>
where
    V: FnMut(&Tensor, f32, usize) -> Result<Tensor>,
    F: FnMut(usize, usize, f32, &Tensor) -> bool,
{
    integrate_flow_matching_inner(x, sigmas, sampler, seed, Some(blend), eval_v, on_step)
}

/// Core generic flow-matching solver passing `step_idx` to `eval_v`.
pub fn integrate_flow_matching_indexed<V, F>(
    x: Tensor,
    sigmas: &[f32],
    sampler: SamplerKind,
    eval_v: V,
    on_step: F,
) -> Result<Tensor>
where
    V: FnMut(&Tensor, f32, usize) -> Result<Tensor>,
    F: FnMut(usize, usize, f32, &Tensor) -> bool,
{
    integrate_flow_matching_with_seed(x, sigmas, sampler, 0, eval_v, on_step)
}

/// Core generic flow-matching solver decoupled from `AnimaDiT` for unit testing.
pub fn integrate_flow_matching<V, F>(
    x: Tensor,
    sigmas: &[f32],
    sampler: SamplerKind,
    mut eval_v: V,
    on_step: F,
) -> Result<Tensor>
where
    V: FnMut(&Tensor, f32) -> Result<Tensor>,
    F: FnMut(usize, usize, f32, &Tensor) -> bool,
{
    integrate_flow_matching_indexed(x, sigmas, sampler, |x, s, _| eval_v(x, s), on_step)
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;
    use crate::common::FlowMatchingSchedule;
    use anima_core::NoiseSchedule;

    #[test]
    fn all_samplers_converge_on_linear_flow() -> Result<()> {
        let sigmas = FlowMatchingSchedule::new(1.0, 3.0).timesteps(12);
        for sampler in [
            SamplerKind::Euler,
            SamplerKind::Heun,
            SamplerKind::DpmPlusPlus2M,
            SamplerKind::UniPC,
        ] {
            let x_init = Tensor::from_vec(vec![2.0f32], (1,), &Device::Cpu)?;
            let out = integrate_flow_matching(
                x_init,
                &sigmas,
                sampler,
                |_x, _sigma| Ok(Tensor::from_vec(vec![3.0f32], (1,), &Device::Cpu)?),
                |_, _, _, _| true,
            )?;
            let val = out.to_vec1::<f32>()?[0];
            assert!(
                (val - (-1.0)).abs() < 1e-3,
                "sampler {sampler:?} expected -1.0, got {val}"
            );
        }
        Ok(())
    }

    #[test]
    fn stochastic_samplers_are_seed_deterministic_and_finite() -> Result<()> {
        let sigmas = FlowMatchingSchedule::new(1.0, 3.0).timesteps(10);
        for sampler in [SamplerKind::EulerAncestral, SamplerKind::DpmPlusPlus2MSde] {
            let x0 = Tensor::from_vec(vec![1.0f32; 4], (4,), &Device::Cpu)?;
            let r1 = integrate_flow_matching_with_seed(
                x0.clone(),
                &sigmas,
                sampler,
                123,
                |_x, _s, _| Ok(Tensor::from_vec(vec![1.0f32; 4], (4,), &Device::Cpu)?),
                |_, _, _, _| true,
            )?
            .to_vec1::<f32>()?;
            let r2 = integrate_flow_matching_with_seed(
                x0,
                &sigmas,
                sampler,
                123,
                |_x, _s, _| Ok(Tensor::from_vec(vec![1.0f32; 4], (4,), &Device::Cpu)?),
                |_, _, _, _| true,
            )?
            .to_vec1::<f32>()?;
            assert_eq!(r1, r2, "{sampler:?} must be deterministic for fixed seed");
            assert!(r1.iter().all(|v| v.is_finite()));
        }
        Ok(())
    }
}
