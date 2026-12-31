use std::path::Path;

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, VarBuilder, conv2d, conv2d_no_bias};

/// Official LPIPS v0.1 evaluator using the AlexNet backbone (`net='alex'`).
///
/// Expects `[B, 3, H, W]` `F32` inputs scaled to `[-1.0, 1.0]` with `H >= 64` and `W >= 64`.
/// Runs natively on CPU or CUDA/cuDNN via `candle-nn`.
pub struct LpipsAlexNet {
    shift: Tensor,
    scale: Tensor,
    convs: [Conv2d; 5],
    lins: [Conv2d; 5],
}

impl LpipsAlexNet {
    /// Construct from a `VarBuilder` matching the official `lpips` AlexNet tensor keys:
    /// `net.features.{0,3,6,8,10}.{weight,bias}` and `lin{0..4}.model.1.weight`.
    pub fn new(vb: VarBuilder) -> Result<Self> {
        let device = vb.device();
        let shift = Tensor::from_vec(vec![-0.030f32, -0.088, -0.188], (1, 3, 1, 1), device)?;
        let scale = Tensor::from_vec(vec![0.458f32, 0.448, 0.450], (1, 3, 1, 1), device)?;

        let c0_cfg = Conv2dConfig {
            stride: 4,
            padding: 2,
            ..Default::default()
        };
        let c1_cfg = Conv2dConfig {
            padding: 2,
            ..Default::default()
        };
        let c3_cfg = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let lin_cfg = Conv2dConfig::default();

        let convs = [
            conv2d(3, 64, 11, c0_cfg, vb.pp("net.features.0"))?,
            conv2d(64, 192, 5, c1_cfg, vb.pp("net.features.3"))?,
            conv2d(192, 384, 3, c3_cfg, vb.pp("net.features.6"))?,
            conv2d(384, 256, 3, c3_cfg, vb.pp("net.features.8"))?,
            conv2d(256, 256, 3, c3_cfg, vb.pp("net.features.10"))?,
        ];

        let lins = [
            conv2d_no_bias(64, 1, 1, lin_cfg, vb.pp("lin0.model.1"))?,
            conv2d_no_bias(192, 1, 1, lin_cfg, vb.pp("lin1.model.1"))?,
            conv2d_no_bias(384, 1, 1, lin_cfg, vb.pp("lin2.model.1"))?,
            conv2d_no_bias(256, 1, 1, lin_cfg, vb.pp("lin3.model.1"))?,
            conv2d_no_bias(256, 1, 1, lin_cfg, vb.pp("lin4.model.1"))?,
        ];

        Ok(Self {
            shift,
            scale,
            convs,
            lins,
        })
    }

    /// Load exported LPIPS AlexNet weights from a `.safetensors` file onto `device`.
    pub fn from_safetensors(path: &Path, device: &Device) -> Result<Self> {
        // SAFETY: `path` is treated as an immutable read-only safetensors checkpoint for the
        // duration of loading all tensors into `LpipsAlexNet` owned storage.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], DType::F32, device)? };
        Self::new(vb)
    }

    fn extract_features(&self, img_m11: &Tensor) -> Result<[Tensor; 5]> {
        let x = img_m11
            .broadcast_sub(&self.shift)?
            .broadcast_div(&self.scale)?;
        let f0 = self.convs[0].forward(&x)?.relu()?;
        let p1 = f0.max_pool2d_with_stride(3, 2)?;
        let f1 = self.convs[1].forward(&p1)?.relu()?;
        let p2 = f1.max_pool2d_with_stride(3, 2)?;
        let f2 = self.convs[2].forward(&p2)?.relu()?;
        let f3 = self.convs[3].forward(&f2)?.relu()?;
        let f4 = self.convs[4].forward(&f3)?.relu()?;
        Ok([f0, f1, f2, f3, f4])
    }

    fn normalize_channel(f: &Tensor) -> Result<Tensor> {
        let norm = (f.sqr()?.sum_keepdim(1)?.sqrt()? + 1e-10)?;
        f.broadcast_div(&norm)
    }

    /// Compute the LPIPS distance between two `[B, 3, H, W]` tensors in `[-1.0, 1.0]`.
    pub fn forward(&self, img0: &Tensor, img1: &Tensor) -> Result<f32> {
        if img0.shape() != img1.shape() {
            candle_core::bail!(
                "LPIPS image shape mismatch: {:?} vs {:?}",
                img0.dims(),
                img1.dims()
            );
        }
        let (_b, ch, h, w) = img0.dims4()?;
        if ch != 3 || h < 64 || w < 64 {
            candle_core::bail!(
                "LPIPS AlexNet expects [B, 3, H>=64, W>=64], got [{_b}, {ch}, {h}, {w}]"
            );
        }
        let i0 = if img0.dtype() == DType::F32 {
            img0.clone()
        } else {
            img0.to_dtype(DType::F32)?
        };
        let i1 = if img1.dtype() == DType::F32 {
            img1.clone()
        } else {
            img1.to_dtype(DType::F32)?
        };

        let feats0 = self.extract_features(&i0)?;
        let feats1 = self.extract_features(&i1)?;

        let mut total = 0.0f32;
        for (idx, (f0, f1)) in feats0.iter().zip(feats1.iter()).enumerate() {
            let n0 = Self::normalize_channel(f0)?;
            let n1 = Self::normalize_channel(f1)?;
            let diff_sq = (n0 - n1)?.sqr()?;
            let weighted = self.lins[idx].forward(&diff_sq)?;
            total += weighted.mean_all()?.to_scalar::<f32>()?;
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use candle_nn::VarMap;

    use super::*;

    fn build_synthetic_lpips(device: &Device) -> Result<(VarMap, LpipsAlexNet)> {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
        let model = LpipsAlexNet::new(vb)?;

        // Ensure positive linear calibration weights so distance is strictly non-negative.
        let data = varmap.data().lock().expect("varmap lock poisoned");
        for (name, var) in data.iter() {
            if name.starts_with("lin") {
                let pos = Tensor::full(0.1f32, var.shape(), device)?;
                var.set(&pos)?;
            }
        }
        drop(data);
        Ok((varmap, model))
    }

    #[test]
    fn lpips_alexnet_identity_symmetry_and_monotonicity() -> Result<()> {
        let device = Device::Cpu;
        let (_vm, lpips) = build_synthetic_lpips(&device)?;
        let a = Tensor::randn(0.0f32, 0.5, (1, 3, 128, 128), &device)?.clamp(-1.0, 1.0)?;
        let n_small = Tensor::randn(0.0f32, 0.05, (1, 3, 128, 128), &device)?;
        let n_large = Tensor::randn(0.0f32, 0.4, (1, 3, 128, 128), &device)?;
        let b_small = (&a + n_small)?.clamp(-1.0, 1.0)?;
        let b_large = (&a + n_large)?.clamp(-1.0, 1.0)?;

        let d_id = lpips.forward(&a, &a)?;
        assert!(d_id.abs() < 1e-6, "expected 0.0 for identical, got {d_id}");

        let d_ab = lpips.forward(&a, &b_small)?;
        let d_ba = lpips.forward(&b_small, &a)?;
        assert!((d_ab - d_ba).abs() < 1e-5, "LPIPS must be symmetric");

        let d_large = lpips.forward(&a, &b_large)?;
        assert!(
            d_ab > 0.0 && d_large > d_ab,
            "expected 0 < d_small ({d_ab}) < d_large ({d_large})"
        );
        Ok(())
    }

    #[test]
    fn lpips_alexnet_safetensors_roundtrip() -> Result<()> {
        let device = Device::Cpu;
        let (varmap, model) = build_synthetic_lpips(&device)?;

        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        {
            let data = varmap.data().lock().expect("varmap lock poisoned");
            for (k, v) in data.iter() {
                tensors.insert(k.clone(), v.as_tensor().clone());
            }
        }
        let tmp_path = std::env::temp_dir().join("anima_test_lpips_alex.safetensors");
        safetensors::tensor::serialize_to_file(&tensors, None, &tmp_path)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;

        let loaded = LpipsAlexNet::from_safetensors(&tmp_path, &device)?;
        let _ = std::fs::remove_file(&tmp_path);

        let a = Tensor::randn(0.0f32, 0.5, (1, 3, 128, 128), &device)?;
        let b = Tensor::randn(0.0f32, 0.5, (1, 3, 128, 128), &device)?;
        let d_ref = model.forward(&a, &b)?;
        let d_load = loaded.forward(&a, &b)?;
        assert!(
            (d_ref - d_load).abs() < 1e-6,
            "safetensors roundtrip mismatch: {d_ref} vs {d_load}"
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn metrics_cpu_vs_cuda_parity() -> Result<()> {
        let cpu = Device::Cpu;
        let gpu = Device::new_cuda(0)?;
        let (varmap, lpips_cpu) = build_synthetic_lpips(&cpu)?;

        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        {
            let data = varmap.data().lock().expect("varmap lock poisoned");
            for (k, v) in data.iter() {
                tensors.insert(k.clone(), v.as_tensor().clone());
            }
        }
        let tmp_path = std::env::temp_dir().join("anima_test_lpips_cuda.safetensors");
        safetensors::tensor::serialize_to_file(&tensors, None, &tmp_path)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let lpips_gpu = LpipsAlexNet::from_safetensors(&tmp_path, &gpu)?;
        let _ = std::fs::remove_file(&tmp_path);

        let a_cpu = Tensor::randn(0.5f32, 0.15, (1, 3, 128, 128), &cpu)?.clamp(0.0, 1.0)?;
        let b_cpu = Tensor::randn(0.5f32, 0.15, (1, 3, 128, 128), &cpu)?.clamp(0.0, 1.0)?;
        let a_gpu = a_cpu.to_device(&gpu)?;
        let b_gpu = b_cpu.to_device(&gpu)?;

        let r_cpu = crate::common::metrics::evaluate_image_pair(&a_cpu, &b_cpu, Some(&lpips_cpu))?;
        let r_gpu = crate::common::metrics::evaluate_image_pair(&a_gpu, &b_gpu, Some(&lpips_gpu))?;

        assert!((r_cpu.psnr_db - r_gpu.psnr_db).abs() < 1e-4);
        assert!((r_cpu.ssim - r_gpu.ssim).abs() < 1e-4);
        let l_cpu = r_cpu.lpips.expect("lpips cpu score");
        let l_gpu = r_gpu.lpips.expect("lpips gpu score");
        assert!(
            (l_cpu - l_gpu).abs() < 1e-4,
            "LPIPS CPU ({l_cpu}) vs GPU ({l_gpu}) mismatch"
        );
        Ok(())
    }
}
