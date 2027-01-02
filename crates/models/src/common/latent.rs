use candle_core::{DType, Device, Result, Tensor};

/// Wan2.1 / Qwen-Image 16-channel latent format matching
/// `/home/zkz098/ComfyUI/comfy/latent_formats.py`.
#[derive(Debug, Clone)]
pub struct Wan21LatentFormat {
    pub scale_factor: f32,
}

impl Default for Wan21LatentFormat {
    fn default() -> Self {
        Self { scale_factor: 1.0 }
    }
}

impl Wan21LatentFormat {
    pub const LATENT_CHANNELS: usize = 16;
    pub const SPATIAL_DOWNSCALE: usize = 8;
    pub const TEMPORAL_DOWNSCALE: usize = 4;

    pub const LATENTS_MEAN: [f32; 16] = [
        -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715,
        0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
    ];

    pub const LATENTS_STD: [f32; 16] = [
        2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652,
        1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
    ];

    pub const RGB_FACTORS: [[f32; 3]; 16] = [
        [-0.1299, -0.1692, 0.2932],
        [0.0671, 0.0406, 0.0442],
        [0.3568, 0.2548, 0.1747],
        [0.0372, 0.2344, 0.1420],
        [0.0313, 0.0189, -0.0328],
        [0.0296, -0.0956, -0.0665],
        [-0.3477, -0.4059, -0.2925],
        [0.0166, 0.1902, 0.1975],
        [-0.0412, 0.0267, -0.1364],
        [-0.1293, 0.0740, 0.1636],
        [0.0680, 0.3019, 0.1128],
        [0.0032, 0.0581, 0.0639],
        [-0.1251, 0.0927, 0.1699],
        [0.0060, -0.0633, 0.0005],
        [0.3477, 0.2275, 0.2950],
        [0.1984, 0.0913, 0.1861],
    ];

    pub const RGB_FACTORS_BIAS: [f32; 3] = [-0.1835, -0.0868, -0.3360];

    fn stats_tensors(
        &self,
        device: &Device,
        dtype: DType,
        rank: usize,
    ) -> Result<(Tensor, Tensor)> {
        let shape: Vec<usize> = match rank {
            5 => vec![1, Self::LATENT_CHANNELS, 1, 1, 1],
            _ => vec![1, Self::LATENT_CHANNELS, 1, 1],
        };
        let mean =
            Tensor::from_slice(&Self::LATENTS_MEAN, shape.as_slice(), device)?.to_dtype(dtype)?;
        let std =
            Tensor::from_slice(&Self::LATENTS_STD, shape.as_slice(), device)?.to_dtype(dtype)?;
        Ok((mean, std))
    }

    pub fn process_in(&self, latent: &Tensor) -> Result<Tensor> {
        let (mean, std) = self.stats_tensors(latent.device(), latent.dtype(), latent.rank())?;
        let shifted = latent.broadcast_sub(&mean)?;
        let scaled = (shifted * (self.scale_factor as f64))?;
        scaled.broadcast_div(&std)
    }

    pub fn process_out(&self, latent: &Tensor) -> Result<Tensor> {
        let (mean, std) = self.stats_tensors(latent.device(), latent.dtype(), latent.rank())?;
        let scaled = latent.broadcast_mul(&std)?;
        let unscaled = (scaled / (self.scale_factor as f64))?;
        unscaled.broadcast_add(&mean)
    }

    /// Fast linear projection from a `[16, H, W]` latent frame to `[H, W, 3]` RGB in `[0, 1]`.
    pub fn latent_to_rgb_preview(&self, latent: &Tensor) -> Result<Tensor> {
        let l = match latent.rank() {
            5 => latent.squeeze(0)?.squeeze(1)?, // [1, C, 1, H, W] -> [C, H, W]
            4 => latent.squeeze(0)?,             // [1, C, H, W] -> [C, H, W]
            3 => latent.clone(),
            r => candle_core::bail!("expected latent rank 3, 4, or 5 for preview, got {r}"),
        };
        let (c, h, w) = l.dims3()?;
        if c != Self::LATENT_CHANNELS {
            candle_core::bail!("expected 16 latent channels, got {c}");
        }

        let flat = l.to_dtype(DType::F32)?.reshape((c, h * w))?.t()?; // [H*W, 16]
        let weights_flat: Vec<f32> = Self::RGB_FACTORS.iter().flat_map(|r| *r).collect();
        let factors = Tensor::from_slice(&weights_flat, (16, 3), l.device())?;
        let bias = Tensor::from_slice(&Self::RGB_FACTORS_BIAS, (1, 3), l.device())?;
        let rgb = flat.matmul(&factors)?.broadcast_add(&bias)?;
        let rgb = rgb.reshape((h, w, 3))?;
        rgb.clamp(0.0f32, 1.0f32)
    }
}

/// FLUX.2 / MOSS-Image 128-channel patchified latent format matching
/// `/home/zkz098/ComfyUI/comfy/latent_formats.py`.
#[derive(Debug, Clone, Default)]
pub struct Flux2LatentFormat;

impl Flux2LatentFormat {
    pub const LATENT_CHANNELS: usize = 128;
    pub const BASE_CHANNELS: usize = 32;
    pub const SPATIAL_DOWNSCALE: usize = 16;

    pub const RGB_FACTORS: [[f32; 3]; 32] = [
        [0.0058, 0.0113, 0.0073],
        [0.0495, 0.0443, 0.0836],
        [-0.0099, 0.0096, 0.0644],
        [0.2144, 0.3009, 0.3652],
        [0.0166, -0.0039, -0.0054],
        [0.0157, 0.0103, -0.0160],
        [-0.0398, 0.0902, -0.0235],
        [-0.0052, 0.0095, 0.0109],
        [-0.3527, -0.2712, -0.1666],
        [-0.0301, -0.0356, -0.0180],
        [-0.0107, 0.0078, 0.0013],
        [0.0746, 0.0090, -0.0941],
        [0.0156, 0.0169, 0.0070],
        [-0.0034, -0.0040, -0.0114],
        [0.0032, 0.0181, 0.0080],
        [-0.0939, -0.0008, 0.0186],
        [0.0018, 0.0043, 0.0104],
        [0.0284, 0.0056, -0.0127],
        [-0.0024, -0.0022, -0.0030],
        [0.1207, -0.0026, 0.0065],
        [0.0128, 0.0101, 0.0142],
        [0.0137, -0.0072, -0.0007],
        [0.0095, 0.0092, -0.0059],
        [0.0000, -0.0077, -0.0049],
        [-0.0465, -0.0204, -0.0312],
        [0.0095, 0.0012, -0.0066],
        [0.0290, -0.0034, 0.0025],
        [0.0220, 0.0169, -0.0048],
        [-0.0332, -0.0457, -0.0468],
        [-0.0085, 0.0389, 0.0609],
        [-0.0076, 0.0003, -0.0043],
        [-0.0111, -0.0460, -0.0614],
    ];

    pub const RGB_FACTORS_BIAS: [f32; 3] = [-0.0329, -0.0718, -0.0851];

    /// Fast linear projection from `[B, 128, H, W]` or `[128, H, W]` to `[2*H, 2*W, 3]` RGB in `[0, 1]`.
    pub fn latent_to_rgb_preview(&self, latent: &Tensor) -> Result<Tensor> {
        let l = match latent.rank() {
            4 => latent.narrow(0, 0, 1)?,
            3 => latent.unsqueeze(0)?,
            r => candle_core::bail!("expected Flux2 latent rank 3 or 4 for preview, got {r}"),
        };
        let (b, c, h, w) = l.dims4()?;
        if c != Self::LATENT_CHANNELS {
            candle_core::bail!("expected 128 Flux2 latent channels, got {c}");
        }
        // Unpatchify: [B, 32, 2, 2, H, W] -> permute(0,1,4,2,5,3) -> [B, 32, 2*H, 2*W]
        let un = l
            .reshape((b, Self::BASE_CHANNELS, 2, 2, h, w))?
            .permute([0, 1, 4, 2, 5, 3])?
            .contiguous()?
            .reshape((Self::BASE_CHANNELS, h * 2, w * 2))?;
        let flat = un
            .to_dtype(DType::F32)?
            .reshape((Self::BASE_CHANNELS, h * 2 * w * 2))?
            .t()?;
        let weights_flat: Vec<f32> = Self::RGB_FACTORS.iter().flat_map(|r| *r).collect();
        let factors = Tensor::from_slice(&weights_flat, (Self::BASE_CHANNELS, 3), l.device())?;
        let bias = Tensor::from_slice(&Self::RGB_FACTORS_BIAS, (1, 3), l.device())?;
        let rgb = flat.matmul(&factors)?.broadcast_add(&bias)?;
        rgb.reshape((h * 2, w * 2, 3))?.clamp(0.0f32, 1.0f32)
    }
}

/// FLUX.1 / Z-Image 16-channel latent format matching `class Flux(SD3)` in
/// `/home/zkz098/ComfyUI/comfy/latent_formats.py`.
#[derive(Debug, Clone, Default)]
pub struct Flux1LatentFormat;

impl Flux1LatentFormat {
    pub const LATENT_CHANNELS: usize = 16;
    pub const SPATIAL_DOWNSCALE: usize = 8;
    pub const SCALE_FACTOR: f32 = 0.3611;
    pub const SHIFT_FACTOR: f32 = 0.1159;

    pub const RGB_FACTORS: [[f32; 3]; 16] = [
        [-0.0346, 0.0244, 0.0681],
        [0.0034, 0.0210, 0.0687],
        [0.0275, -0.0668, -0.0433],
        [-0.0174, 0.0160, 0.0617],
        [0.0859, 0.0721, 0.0329],
        [0.0004, 0.0383, 0.0115],
        [0.0405, 0.0861, 0.0915],
        [-0.0236, -0.0185, -0.0259],
        [-0.0245, 0.0250, 0.1180],
        [0.1008, 0.0755, -0.0421],
        [-0.0515, 0.0201, 0.0011],
        [0.0428, -0.0012, -0.0036],
        [0.0817, 0.0765, 0.0749],
        [-0.1264, -0.0522, -0.1103],
        [-0.0280, -0.0881, -0.0499],
        [-0.1262, -0.0982, -0.0778],
    ];

    pub const RGB_FACTORS_BIAS: [f32; 3] = [-0.0329, -0.0718, -0.0851];

    /// `(latent - shift) * scale`
    pub fn process_in(&self, latent: &Tensor) -> Result<Tensor> {
        (latent - Self::SHIFT_FACTOR as f64)? * Self::SCALE_FACTOR as f64
    }

    /// `latent / scale + shift`
    pub fn process_out(&self, latent: &Tensor) -> Result<Tensor> {
        (latent / Self::SCALE_FACTOR as f64)? + Self::SHIFT_FACTOR as f64
    }

    /// Fast linear projection from `[B, 16, H, W]` or `[16, H, W]` to `[H, W, 3]` RGB in `[0, 1]`.
    pub fn latent_to_rgb_preview(&self, latent: &Tensor) -> Result<Tensor> {
        let l = match latent.rank() {
            4 => latent.narrow(0, 0, 1)?.squeeze(0)?,
            3 => latent.clone(),
            r => candle_core::bail!("expected Flux1 latent rank 3 or 4 for preview, got {r}"),
        };
        let (c, h, w) = l.dims3()?;
        if c != Self::LATENT_CHANNELS {
            candle_core::bail!("expected 16 Flux1 latent channels, got {c}");
        }
        let flat = l.to_dtype(DType::F32)?.reshape((c, h * w))?.t()?;
        let weights_flat: Vec<f32> = Self::RGB_FACTORS.iter().flat_map(|r| *r).collect();
        let factors = Tensor::from_slice(&weights_flat, (Self::LATENT_CHANNELS, 3), l.device())?;
        let bias = Tensor::from_slice(&Self::RGB_FACTORS_BIAS, (1, 3), l.device())?;
        let rgb = flat.matmul(&factors)?.broadcast_add(&bias)?;
        rgb.reshape((h, w, 3))?.clamp(0.0f32, 1.0f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flux1_latent_format_roundtrip_and_preview() -> Result<()> {
        let dev = Device::Cpu;
        let fmt = Flux1LatentFormat;
        let raw = Tensor::from_vec(
            (0..16 * 4 * 4).map(|i| (i as f32) * 0.01 - 1.0).collect(),
            (1, 16, 4, 4),
            &dev,
        )?;
        let z = fmt.process_in(&raw)?;
        let back = fmt.process_out(&z)?;
        let max_err = (&raw - &back)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(max_err < 1e-5, "max_err={max_err}");
        let rgb = fmt.latent_to_rgb_preview(&z)?;
        assert_eq!(rgb.dims(), &[4, 4, 3]);
        Ok(())
    }
}
