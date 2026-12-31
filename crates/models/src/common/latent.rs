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
