use anima_tensor::{DType, Device, Tensor};
use anyhow::{Result, bail};

use crate::common::ImageQualityReport;

/// Zero-Candle conversion from packed HWC RGB `u8` pixels to `[1, 3, H, W]` F32 in `[0.0, 1.0]`.
pub fn native_rgb_u8_to_nchw_f32(
    rgb: &[u8],
    height: usize,
    width: usize,
    device: &Device,
) -> Result<Tensor> {
    let expected = height * width * 3;
    if rgb.len() != expected {
        bail!(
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
    Ok(Tensor::from_slice(&planar, (1, 3, height, width), device)?)
}

fn to_f32_vec(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.contiguous()?.to_dtype(DType::F32)?.to_vec1::<f32>()?)
}

fn ensure_matching_vecs(a: &Tensor, b: &Tensor) -> Result<(Vec<f32>, Vec<f32>)> {
    if a.dims() != b.dims() {
        bail!("image shape mismatch: {:?} vs {:?}", a.dims(), b.dims());
    }
    Ok((to_f32_vec(a)?, to_f32_vec(b)?))
}

/// Zero-Candle Mean Squared Error in `[0.0, 1.0]`.
pub fn native_compute_mse(a: &Tensor, b: &Tensor) -> Result<f32> {
    let (av, bv) = ensure_matching_vecs(a, b)?;
    let sum: f64 = av
        .iter()
        .zip(bv.iter())
        .map(|(&x, &y)| {
            let d = (x - y) as f64;
            d * d
        })
        .sum();
    Ok((sum / av.len().max(1) as f64) as f32)
}

/// Zero-Candle Mean Absolute Error in `[0.0, 1.0]`.
pub fn native_compute_mae(a: &Tensor, b: &Tensor) -> Result<f32> {
    let (av, bv) = ensure_matching_vecs(a, b)?;
    let sum: f64 = av
        .iter()
        .zip(bv.iter())
        .map(|(&x, &y)| (x - y).abs() as f64)
        .sum();
    Ok((sum / av.len().max(1) as f64) as f32)
}

/// Zero-Candle Peak Signal-to-Noise Ratio in dB for tensors in `[0.0, 1.0]`.
pub fn native_compute_psnr(a: &Tensor, b: &Tensor) -> Result<f32> {
    let mse = native_compute_mse(a, b)?;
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

fn blur_plane(plane: &[f32], h: usize, w: usize, k: &[f32]) -> Vec<f32> {
    let kw = k.len();
    let oh = h - kw + 1;
    let ow = w - kw + 1;
    let mut tmp = vec![0.0f32; h * ow];
    for y in 0..h {
        let row = &plane[y * w..(y + 1) * w];
        let out_row = &mut tmp[y * ow..(y + 1) * ow];
        for (x, out) in out_row.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for (i, &wt) in k.iter().enumerate() {
                acc += row[x + i] * wt;
            }
            *out = acc;
        }
    }
    let mut out = vec![0.0f32; oh * ow];
    for y in 0..oh {
        for x in 0..ow {
            let mut acc = 0.0f32;
            for (i, &wt) in k.iter().enumerate() {
                acc += tmp[(y + i) * ow + x] * wt;
            }
            out[y * ow + x] = acc;
        }
    }
    out
}

/// Zero-Candle SSIM (11x11 Gaussian window, `sigma = 1.5`) matching `common::metrics::compute_ssim`.
pub fn native_compute_ssim(a: &Tensor, b: &Tensor) -> Result<f32> {
    const WINDOW_SIZE: usize = 11;
    const SIGMA: f32 = 1.5;
    const C1: f64 = 0.01 * 0.01;
    const C2: f64 = 0.03 * 0.03;

    let (batch, ch, h, w) = a.dims4()?;
    if a.dims() != b.dims() {
        bail!("image shape mismatch: {:?} vs {:?}", a.dims(), b.dims());
    }
    if h < WINDOW_SIZE || w < WINDOW_SIZE {
        bail!("SSIM requires spatial dims >= {WINDOW_SIZE}x{WINDOW_SIZE}, got {h}x{w}");
    }
    let av = to_f32_vec(a)?;
    let bv = to_f32_vec(b)?;
    let k = gaussian_kernel_1d(WINDOW_SIZE, SIGMA);
    let plane_len = h * w;
    let n_planes = batch * ch;
    let mut total = 0.0f64;
    let mut count = 0usize;

    for p in 0..n_planes {
        let off = p * plane_len;
        let x = &av[off..off + plane_len];
        let y = &bv[off..off + plane_len];
        let x2: Vec<f32> = x.iter().map(|&v| v * v).collect();
        let y2: Vec<f32> = y.iter().map(|&v| v * v).collect();
        let xy: Vec<f32> = x.iter().zip(y.iter()).map(|(&vx, &vy)| vx * vy).collect();

        let mu_x = blur_plane(x, h, w, &k);
        let mu_y = blur_plane(y, h, w, &k);
        let b_x2 = blur_plane(&x2, h, w, &k);
        let b_y2 = blur_plane(&y2, h, w, &k);
        let b_xy = blur_plane(&xy, h, w, &k);

        for i in 0..mu_x.len() {
            let mx = mu_x[i] as f64;
            let my = mu_y[i] as f64;
            let sx2 = (b_x2[i] as f64 - mx * mx).max(0.0);
            let sy2 = (b_y2[i] as f64 - my * my).max(0.0);
            let sxy = b_xy[i] as f64 - mx * my;
            let num = (2.0 * mx * my + C1) * (2.0 * sxy + C2);
            let den = (mx * mx + my * my + C1) * (sx2 + sy2 + C2);
            total += num / den;
            count += 1;
        }
    }
    Ok((total / count.max(1) as f64) as f32)
}

/// Evaluate PSNR, SSIM, MAE, and MSE directly from packed RGB `u8` slices (zero Candle).
pub fn native_evaluate_rgb_u8(
    ref_rgb: &[u8],
    cand_rgb: &[u8],
    height: usize,
    width: usize,
) -> Result<ImageQualityReport> {
    let r = native_rgb_u8_to_nchw_f32(ref_rgb, height, width, &Device::Cpu)?;
    let c = native_rgb_u8_to_nchw_f32(cand_rgb, height, width, &Device::Cpu)?;
    let mse = native_compute_mse(&r, &c)?;
    let psnr_db = if mse <= 0.0 {
        f32::INFINITY
    } else {
        10.0 * (1.0 / mse).log10()
    };
    let mae_255 = native_compute_mae(&r, &c)? * 255.0;
    let ssim = native_compute_ssim(&r, &c)?;
    Ok(ImageQualityReport {
        psnr_db,
        ssim,
        mae_255,
        mse,
        lpips: None,
    })
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use candle_core::{Device as CDevice, Tensor as CTensor};

    use super::*;
    use crate::common::metrics::{compute_mae, compute_mse, compute_psnr, compute_ssim};

    #[test]
    fn parity_native_metrics_vs_candle() -> Result<()> {
        let (h, w) = (32usize, 32usize);
        let r_u8: Vec<u8> = (0..(h * w * 3))
            .map(|i| ((i * 19 + 7) % 256) as u8)
            .collect();
        let c_u8: Vec<u8> = r_u8
            .iter()
            .enumerate()
            .map(|(i, &v)| v.saturating_add(((i * 3) % 11) as u8).saturating_sub(5))
            .collect();

        let n_report = native_evaluate_rgb_u8(&r_u8, &c_u8, h, w)?;
        let nr = native_rgb_u8_to_nchw_f32(&r_u8, h, w, &Device::Cpu)?;
        let nc = native_rgb_u8_to_nchw_f32(&c_u8, h, w, &Device::Cpu)?;

        let cr = CTensor::from_vec(
            r_u8.iter().map(|&v| v as f32 / 255.0).collect(),
            (1, h, w, 3),
            &CDevice::Cpu,
        )?
        .permute([0, 3, 1, 2])?
        .contiguous()?;
        let cc = CTensor::from_vec(
            c_u8.iter().map(|&v| v as f32 / 255.0).collect(),
            (1, h, w, 3),
            &CDevice::Cpu,
        )?
        .permute([0, 3, 1, 2])?
        .contiguous()?;

        assert!((native_compute_mse(&nr, &nc)? - compute_mse(&cr, &cc)?).abs() < 1e-5);
        assert!((native_compute_mae(&nr, &nc)? - compute_mae(&cr, &cc)?).abs() < 1e-5);
        assert!((native_compute_psnr(&nr, &nc)? - compute_psnr(&cr, &cc)?).abs() < 1e-3);
        assert!((native_compute_ssim(&nr, &nc)? - compute_ssim(&cr, &cc)?).abs() < 1e-4);
        assert!(n_report.psnr_db.is_finite() && n_report.ssim > 0.5);
        Ok(())
    }
}
