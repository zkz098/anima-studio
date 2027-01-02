use anima_tensor::{DType, Tensor};
use anyhow::{Result, bail};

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

fn transform_per_channel(
    latent: &Tensor,
    channels: usize,
    f: impl Fn(usize, f32) -> f32,
) -> Result<Tensor> {
    let orig_dtype = latent.dtype();
    let dev = latent.device();
    let dims = latent.dims().to_vec();
    let (batch, c, inner) = match dims.as_slice() {
        [b, c, t, h, w] => (*b, *c, *t * *h * *w),
        [b, c, h, w] => (*b, *c, *h * *w),
        other => bail!("expected rank 4 or 5 latent, got {other:?}"),
    };
    if c != channels {
        bail!("expected {channels} latent channels, got {c}");
    }
    let mut vals = latent
        .contiguous()?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?;
    for bi in 0..batch {
        for ci in 0..c {
            let start = (bi * c + ci) * inner;
            for v in &mut vals[start..start + inner] {
                *v = f(ci, *v);
            }
        }
    }
    Ok(Tensor::from_slice(&vals, dims.as_slice(), &dev)?.to_dtype(orig_dtype)?)
}

fn project_chw_rgb(
    chw: &[f32],
    channels: usize,
    h: usize,
    w: usize,
    factors: &[[f32; 3]],
    bias: [f32; 3],
) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0f32; hw * 3];
    for p in 0..hw {
        let (mut r, mut g, mut b) = (bias[0], bias[1], bias[2]);
        for (c, fac) in factors.iter().enumerate().take(channels) {
            let v = chw[c * hw + p];
            r += v * fac[0];
            g += v * fac[1];
            b += v * fac[2];
        }
        let base = p * 3;
        out[base] = r.clamp(0.0, 1.0);
        out[base + 1] = g.clamp(0.0, 1.0);
        out[base + 2] = b.clamp(0.0, 1.0);
    }
    out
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

    pub fn process_in(&self, latent: &Tensor) -> Result<Tensor> {
        let sf = self.scale_factor;
        transform_per_channel(latent, Self::LATENT_CHANNELS, |c, v| {
            (v - Self::LATENTS_MEAN[c]) * sf / Self::LATENTS_STD[c]
        })
    }

    pub fn process_out(&self, latent: &Tensor) -> Result<Tensor> {
        let sf = self.scale_factor;
        transform_per_channel(latent, Self::LATENT_CHANNELS, |c, v| {
            v * Self::LATENTS_STD[c] / sf + Self::LATENTS_MEAN[c]
        })
    }

    /// Fast linear projection from a `[16, H, W]` latent frame to `[H, W, 3]` RGB in `[0, 1]`.
    pub fn latent_to_rgb_preview(&self, latent: &Tensor) -> Result<Tensor> {
        let l = match latent.rank() {
            5 => latent.squeeze(0)?.squeeze(1)?,
            4 => latent.squeeze(0)?,
            3 => latent.clone(),
            r => bail!("expected latent rank 3, 4, or 5 for preview, got {r}"),
        };
        let (c, h, w) = l.dims3()?;
        if c != Self::LATENT_CHANNELS {
            bail!("expected 16 latent channels, got {c}");
        }
        let chw = l.contiguous()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        let rgb = project_chw_rgb(
            &chw,
            Self::LATENT_CHANNELS,
            h,
            w,
            &Self::RGB_FACTORS,
            Self::RGB_FACTORS_BIAS,
        );
        Ok(Tensor::from_slice(&rgb, (h, w, 3), &l.device())?)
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
            4 => latent.narrow(0, 0, 1)?.contiguous()?,
            3 => latent.unsqueeze(0)?,
            r => bail!("expected Flux2 latent rank 3 or 4 for preview, got {r}"),
        };
        let (_b, c, h, w) = l.dims4()?;
        if c != Self::LATENT_CHANNELS {
            bail!("expected 128 Flux2 latent channels, got {c}");
        }
        let raw = l.contiguous()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        let (h2, w2) = (h * 2, w * 2);
        let mut un = vec![0.0f32; Self::BASE_CHANNELS * h2 * w2];
        for bc in 0..Self::BASE_CHANNELS {
            for dy in 0..2 {
                for dx in 0..2 {
                    let src_c = (bc * 2 + dy) * 2 + dx;
                    for y in 0..h {
                        for x in 0..w {
                            let val = raw[(src_c * h + y) * w + x];
                            un[(bc * h2 + y * 2 + dy) * w2 + (x * 2 + dx)] = val;
                        }
                    }
                }
            }
        }
        let rgb = project_chw_rgb(
            &un,
            Self::BASE_CHANNELS,
            h2,
            w2,
            &Self::RGB_FACTORS,
            Self::RGB_FACTORS_BIAS,
        );
        Ok(Tensor::from_slice(&rgb, (h2, w2, 3), &l.device())?)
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
        let shift = Self::SHIFT_FACTOR;
        let scale = Self::SCALE_FACTOR;
        transform_per_channel(latent, Self::LATENT_CHANNELS, |_, v| (v - shift) * scale)
    }

    /// `latent / scale + shift`
    pub fn process_out(&self, latent: &Tensor) -> Result<Tensor> {
        let shift = Self::SHIFT_FACTOR;
        let scale = Self::SCALE_FACTOR;
        transform_per_channel(latent, Self::LATENT_CHANNELS, |_, v| v / scale + shift)
    }

    /// Fast linear projection from `[B, 16, H, W]` or `[16, H, W]` to `[H, W, 3]` RGB in `[0, 1]`.
    pub fn latent_to_rgb_preview(&self, latent: &Tensor) -> Result<Tensor> {
        let l = match latent.rank() {
            4 => latent.narrow(0, 0, 1)?.squeeze(0)?,
            3 => latent.clone(),
            r => bail!("expected Flux1 latent rank 3 or 4 for preview, got {r}"),
        };
        let (c, h, w) = l.dims3()?;
        if c != Self::LATENT_CHANNELS {
            bail!("expected 16 Flux1 latent channels, got {c}");
        }
        let chw = l.contiguous()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        let rgb = project_chw_rgb(
            &chw,
            Self::LATENT_CHANNELS,
            h,
            w,
            &Self::RGB_FACTORS,
            Self::RGB_FACTORS_BIAS,
        );
        Ok(Tensor::from_slice(&rgb, (h, w, 3), &l.device())?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anima_tensor::Device;

    #[test]
    fn wan21_and_flux1_latent_roundtrip_and_preview() -> Result<()> {
        let dev = Device::Cpu;
        let data: Vec<f32> = (0..16 * 4 * 4).map(|i| (i as f32) * 0.01 - 1.0).collect();

        let wfmt = Wan21LatentFormat::default();
        let wraw = Tensor::from_slice(&data, (1, 16, 1, 4, 4), &dev)?;
        let wz = wfmt.process_in(&wraw)?;
        let wback = wfmt.process_out(&wz)?.to_vec1::<f32>()?;
        let werr = data
            .iter()
            .zip(&wback)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(werr < 1e-5, "wan21 max_err={werr}");
        assert_eq!(wfmt.latent_to_rgb_preview(&wz)?.dims(), &[4, 4, 3]);

        let ffmt = Flux1LatentFormat;
        let fraw = Tensor::from_slice(&data, (1, 16, 4, 4), &dev)?;
        let fz = ffmt.process_in(&fraw)?;
        let fback = ffmt.process_out(&fz)?.to_vec1::<f32>()?;
        let ferr = data
            .iter()
            .zip(&fback)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(ferr < 1e-5, "flux1 max_err={ferr}");
        assert_eq!(ffmt.latent_to_rgb_preview(&fz)?.dims(), &[4, 4, 3]);
        Ok(())
    }
}
