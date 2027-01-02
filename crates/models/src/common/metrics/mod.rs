pub mod lpips;

use std::path::Path;

use candle_core::{DType, Device, Result, Tensor};

pub use self::lpips::LpipsAlexNet;

/// Self-contained zero-Candle image quality evaluator backed by `anima-tensor`.
pub struct QualityEvaluator {
    device: anima_tensor::Device,
    device_label: String,
    #[cfg(feature = "cuda")]
    lpips: Option<crate::common::native::NativeLpipsAlexNet>,
}

impl QualityEvaluator {
    pub fn new(lpips_path: Option<&Path>, force_cpu: bool) -> anyhow::Result<Self> {
        #[cfg(feature = "cuda")]
        let (device, device_label) =
            if !force_cpu && let Ok(dev) = crate::common::native::default_cuda_device() {
                (dev, "cuda:0".to_string())
            } else {
                (anima_tensor::Device::Cpu, "cpu".to_string())
            };
        #[cfg(not(feature = "cuda"))]
        let (device, device_label) = {
            let _ = (lpips_path, force_cpu);
            (anima_tensor::Device::Cpu, "cpu".to_string())
        };
        #[cfg(feature = "cuda")]
        let lpips = match lpips_path {
            Some(p) if p.exists() && device.is_cuda() => Some(
                crate::common::native::NativeLpipsAlexNet::from_safetensors(p, &device)?,
            ),
            _ => None,
        };
        Ok(Self {
            device,
            device_label,
            #[cfg(feature = "cuda")]
            lpips,
        })
    }

    pub fn device_label(&self) -> &str {
        &self.device_label
    }

    pub fn uses_lpips(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.lpips.is_some()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    pub fn evaluate_rgb_u8(
        &self,
        ref_rgb: &[u8],
        cand_rgb: &[u8],
        ref_h: usize,
        ref_w: usize,
        cand_h: usize,
        cand_w: usize,
    ) -> anyhow::Result<ImageQualityReport> {
        if ref_h != cand_h || ref_w != cand_w {
            anyhow::bail!("image size mismatch: ({ref_w}x{ref_h}) vs ({cand_w}x{cand_h})");
        }
        #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
        let mut report =
            crate::common::native::native_evaluate_rgb_u8(ref_rgb, cand_rgb, ref_h, ref_w)?;
        #[cfg(feature = "cuda")]
        if let Some(lp) = &self.lpips
            && ref_h >= 64
            && ref_w >= 64
        {
            let r_t = crate::common::native::native_rgb_u8_to_nchw_f32(
                ref_rgb,
                ref_h,
                ref_w,
                &self.device,
            )?
            .affine(2.0, -1.0)?;
            let c_t = crate::common::native::native_rgb_u8_to_nchw_f32(
                cand_rgb,
                cand_h,
                cand_w,
                &self.device,
            )?
            .affine(2.0, -1.0)?;
            report.lpips = Some(lp.forward(&r_t, &c_t)?);
            if let Some(ctx) = self.device.cuda_context() {
                ctx.sync_compute()?;
            }
        }
        let _ = &self.device;
        Ok(report)
    }
}

/// Summary of full-reference image quality metrics between a reference and candidate image.
#[derive(Debug, Clone, Copy)]
pub struct ImageQualityReport {
    /// Peak Signal-to-Noise Ratio in dB (`f32::INFINITY` when identical).
    pub psnr_db: f32,
    /// Structural Similarity Index Measure in `[-1.0, 1.0]` (`1.0` when identical).
    pub ssim: f32,
    /// Mean Absolute Error scaled to `[0.0, 255.0]`.
    pub mae_255: f32,
    /// Mean Squared Error in `[0.0, 1.0]`.
    pub mse: f32,
    /// Learned Perceptual Image Patch Similarity (AlexNet backbone; lower is better).
    pub lpips: Option<f32>,
}

/// Convert packed HWC RGB `u8` pixels into a `[1, 3, H, W]` `F32` tensor in `[0.0, 1.0]`.
pub fn rgb_u8_to_nchw_f32(
    rgb: &[u8],
    height: usize,
    width: usize,
    device: &Device,
) -> Result<Tensor> {
    let expected = height * width * 3;
    if rgb.len() != expected {
        candle_core::bail!(
            "RGB buffer length mismatch: expected {expected} ({height}x{width}x3), got {}",
            rgb.len()
        );
    }
    let hw = height * width;
    let mut planar = vec![0.0f32; expected];
    let inv = 1.0f32 / 255.0f32;
    for i in 0..hw {
        let base = i * 3;
        planar[i] = rgb[base] as f32 * inv;
        planar[hw + i] = rgb[base + 1] as f32 * inv;
        planar[2 * hw + i] = rgb[base + 2] as f32 * inv;
    }
    Tensor::from_vec(planar, (1, 3, height, width), device)
}

fn ensure_matching_f32(a: &Tensor, b: &Tensor) -> Result<(Tensor, Tensor)> {
    if a.shape() != b.shape() {
        candle_core::bail!("image shape mismatch: {:?} vs {:?}", a.dims(), b.dims());
    }
    let a = if a.dtype() == DType::F32 {
        a.clone()
    } else {
        a.to_dtype(DType::F32)?
    };
    let b = if b.dtype() == DType::F32 {
        b.clone()
    } else {
        b.to_dtype(DType::F32)?
    };
    Ok((a, b))
}

/// Mean Absolute Error (MAE) in the input tensor's value range (`[0.0, 1.0]`).
pub fn compute_mae(a: &Tensor, b: &Tensor) -> Result<f32> {
    let (a, b) = ensure_matching_f32(a, b)?;
    (a - b)?.abs()?.mean_all()?.to_scalar::<f32>()
}

/// Mean Squared Error (MSE) in the input tensor's value range (`[0.0, 1.0]`).
pub fn compute_mse(a: &Tensor, b: &Tensor) -> Result<f32> {
    let (a, b) = ensure_matching_f32(a, b)?;
    (a - b)?.sqr()?.mean_all()?.to_scalar::<f32>()
}

/// Peak Signal-to-Noise Ratio (PSNR) in dB for tensors in `[0.0, 1.0]`.
pub fn compute_psnr(a: &Tensor, b: &Tensor) -> Result<f32> {
    let mse = compute_mse(a, b)?;
    if mse <= 0.0 {
        Ok(f32::INFINITY)
    } else {
        Ok(10.0 * (1.0 / mse).log10())
    }
}

fn gaussian_kernel_1d(window_size: usize, sigma: f32) -> Vec<f32> {
    let half = (window_size / 2) as f32;
    let denom = 2.0 * sigma * sigma;
    let mut vals: Vec<f32> = (0..window_size)
        .map(|i| {
            let d = i as f32 - half;
            (-(d * d) / denom).exp()
        })
        .collect();
    let sum: f32 = vals.iter().sum();
    for v in &mut vals {
        *v /= sum;
    }
    vals
}

fn separable_blur(x_bc: &Tensor, k_h: &Tensor, k_v: &Tensor) -> Result<Tensor> {
    // x_bc: [B*C, 1, H, W], k_h: [1, 1, 1, K], k_v: [1, 1, K, 1]
    x_bc.conv2d(k_h, 0, 1, 1, 1)?.conv2d(k_v, 0, 1, 1, 1)
}

/// Standard SSIM (Wang et al., 2004) with 11x11 Gaussian window (`sigma = 1.5`)
/// for `[B, C, H, W]` tensors in `[0.0, 1.0]`.
pub fn compute_ssim(a: &Tensor, b: &Tensor) -> Result<f32> {
    const WINDOW_SIZE: usize = 11;
    const SIGMA: f32 = 1.5;
    const C1: f64 = 0.01 * 0.01;
    const C2: f64 = 0.03 * 0.03;

    let (a, b) = ensure_matching_f32(a, b)?;
    let (batch, ch, h, w) = a.dims4()?;
    if h < WINDOW_SIZE || w < WINDOW_SIZE {
        candle_core::bail!(
            "SSIM requires spatial dims >= {WINDOW_SIZE}x{WINDOW_SIZE}, got {h}x{w}"
        );
    }

    let device = a.device();
    let k1d = gaussian_kernel_1d(WINDOW_SIZE, SIGMA);
    let k_h = Tensor::from_vec(k1d.clone(), (1, 1, 1, WINDOW_SIZE), device)?;
    let k_v = Tensor::from_vec(k1d, (1, 1, WINDOW_SIZE, 1), device)?;

    // Fold channels into batch so standard groups=1 conv2d runs identically on CPU & CUDA.
    let x = a.reshape((batch * ch, 1, h, w))?;
    let y = b.reshape((batch * ch, 1, h, w))?;

    let mu_x = separable_blur(&x, &k_h, &k_v)?;
    let mu_y = separable_blur(&y, &k_h, &k_v)?;
    let mu_x2 = mu_x.sqr()?;
    let mu_y2 = mu_y.sqr()?;
    let mu_xy = (&mu_x * &mu_y)?;

    let sigma_x2 = (separable_blur(&x.sqr()?, &k_h, &k_v)? - &mu_x2)?.maximum(0.0)?;
    let sigma_y2 = (separable_blur(&y.sqr()?, &k_h, &k_v)? - &mu_y2)?.maximum(0.0)?;
    let sigma_xy = (separable_blur(&(&x * &y)?, &k_h, &k_v)? - &mu_xy)?;

    let num = ((&mu_xy * 2.0)? + C1)?.mul(&((&sigma_xy * 2.0)? + C2)?)?;
    let den = ((&mu_x2 + &mu_y2)? + C1)?.mul(&((&sigma_x2 + &sigma_y2)? + C2)?)?;
    (num / den)?.mean_all()?.to_scalar::<f32>()
}

/// Evaluate PSNR, SSIM, MAE, MSE, and optional LPIPS (AlexNet) for `[B, 3, H, W]` tensors in `[0.0, 1.0]`.
pub fn evaluate_image_pair(
    reference: &Tensor,
    candidate: &Tensor,
    lpips: Option<&LpipsAlexNet>,
) -> Result<ImageQualityReport> {
    let (r, c) = ensure_matching_f32(reference, candidate)?;
    let (_b, ch, _h, _w) = r.dims4()?;
    if ch != 3 {
        candle_core::bail!("expected 3 RGB channels, got {ch}");
    }
    let mse = compute_mse(&r, &c)?;
    let psnr_db = if mse <= 0.0 {
        f32::INFINITY
    } else {
        10.0 * (1.0 / mse).log10()
    };
    let mae_255 = compute_mae(&r, &c)? * 255.0;
    let ssim = compute_ssim(&r, &c)?;
    let lpips_score = match lpips {
        Some(eval) => {
            let r_m11 = ((&r * 2.0)? - 1.0)?;
            let c_m11 = ((&c * 2.0)? - 1.0)?;
            Some(eval.forward(&r_m11, &c_m11)?)
        }
        None => None,
    };
    Ok(ImageQualityReport {
        psnr_db,
        ssim,
        mae_255,
        mse,
        lpips: lpips_score,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn psnr_and_mae_exact_values() -> Result<()> {
        let device = Device::Cpu;
        let a = Tensor::full(0.5f32, (1, 3, 16, 16), &device)?;
        assert!(compute_psnr(&a, &a)?.is_infinite());
        assert_eq!(compute_mae(&a, &a)?, 0.0);

        let b = Tensor::full(0.6f32, (1, 3, 16, 16), &device)?;
        let psnr = compute_psnr(&a, &b)?;
        let mae = compute_mae(&a, &b)?;
        assert!((psnr - 20.0).abs() < 1e-4, "expected 20 dB, got {psnr}");
        assert!((mae - 0.1).abs() < 1e-5, "expected 0.1, got {mae}");
        Ok(())
    }

    #[test]
    fn ssim_identity_symmetry_and_monotonicity() -> Result<()> {
        let device = Device::Cpu;
        let a = Tensor::randn(0.5f32, 0.15, (1, 3, 64, 64), &device)?.clamp(0.0, 1.0)?;
        let n_small = Tensor::randn(0.0f32, 0.02, (1, 3, 64, 64), &device)?;
        let n_large = Tensor::randn(0.0f32, 0.15, (1, 3, 64, 64), &device)?;
        let b_small = (&a + n_small)?.clamp(0.0, 1.0)?;
        let b_large = (&a + n_large)?.clamp(0.0, 1.0)?;

        let s_id = compute_ssim(&a, &a)?;
        assert!((s_id - 1.0).abs() < 1e-5, "expected 1.0, got {s_id}");

        let s_ab = compute_ssim(&a, &b_small)?;
        let s_ba = compute_ssim(&b_small, &a)?;
        assert!((s_ab - s_ba).abs() < 1e-6, "SSIM must be symmetric");

        let s_large = compute_ssim(&a, &b_large)?;
        assert!(
            s_ab > s_large && s_large > 0.0,
            "expected s_small ({s_ab}) > s_large ({s_large}) > 0"
        );

        let tiny = Tensor::zeros((1, 3, 8, 8), DType::F32, &device)?;
        assert!(compute_ssim(&tiny, &tiny).is_err());
        Ok(())
    }
}
