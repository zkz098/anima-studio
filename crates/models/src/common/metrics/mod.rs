use std::path::Path;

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_evaluator_cpu_exact_values() -> anyhow::Result<()> {
        let eval = QualityEvaluator::new(None, true)?;
        assert_eq!(eval.device_label(), "cpu");
        assert!(!eval.uses_lpips());
        let a = vec![128u8; 16 * 16 * 3];
        let b = vec![153u8; 16 * 16 * 3];
        let id = eval.evaluate_rgb_u8(&a, &a, 16, 16, 16, 16)?;
        assert!(id.psnr_db.is_infinite());
        assert!((id.ssim - 1.0).abs() < 1e-5);
        assert_eq!(id.mae_255, 0.0);

        let diff = eval.evaluate_rgb_u8(&a, &b, 16, 16, 16, 16)?;
        assert!((diff.mae_255 - 25.0).abs() < 1e-4);
        assert!(diff.psnr_db > 19.0 && diff.psnr_db < 21.0);
        Ok(())
    }
}
