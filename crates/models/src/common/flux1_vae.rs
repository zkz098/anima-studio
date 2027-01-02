use std::path::Path;

use anima_core::{AutoEncoder, Offloadable, TilingConfig};
use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, GroupNorm, Module, VarBuilder};
use memmap2::MmapOptions;
use safetensors::SafeTensors;

use crate::common::{Flux1LatentFormat, VaeConv2d, VaeGroupNorm, vae_upsample_2x};

const GN_GROUPS: usize = 32;
const GN_EPS: f64 = 1e-6;

fn load_conv2d(
    vb: VarBuilder,
    out_c: usize,
    in_c: usize,
    k: usize,
    padding: usize,
    stride: usize,
) -> Result<Conv2d> {
    let w = vb.get((out_c, in_c, k, k), "weight")?;
    let b = vb.get(out_c, "bias").ok();
    Ok(Conv2d::new(
        w,
        b,
        Conv2dConfig {
            padding,
            stride,
            dilation: 1,
            groups: 1,
            cudnn_fwd_algo: None,
        },
    ))
}

#[derive(Debug, Clone)]
struct GroupNorm2D {
    inner: GroupNorm,
    weight: Tensor,
    bias: Tensor,
    channels: usize,
}

impl GroupNorm2D {
    fn load(vb: VarBuilder, channels: usize) -> Result<Self> {
        let weight = vb.get(channels, "weight")?;
        let bias = vb.get(channels, "bias")?;
        let inner = GroupNorm::new(weight.clone(), bias.clone(), channels, GN_GROUPS, GN_EPS)?;
        Ok(Self {
            inner,
            weight,
            bias,
            channels,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.inner.forward(x)?)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.weight = self.weight.to_device(dev)?;
        self.bias = self.bias.to_device(dev)?;
        self.inner = GroupNorm::new(
            self.weight.clone(),
            self.bias.clone(),
            self.channels,
            GN_GROUPS,
            GN_EPS,
        )?;
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        self.weight.elem_count() * self.weight.dtype().size_in_bytes()
            + self.bias.elem_count() * self.bias.dtype().size_in_bytes()
    }
}

fn conv_to_device(c: &mut Conv2d, dev: &Device) -> Result<()> {
    let w = c.weight().to_device(dev)?;
    let b = c.bias().map(|b| b.to_device(dev)).transpose()?;
    *c = Conv2d::new(w, b, *c.config());
    Ok(())
}

fn conv_bytes(c: &Conv2d) -> usize {
    c.weight().elem_count() * c.weight().dtype().size_in_bytes()
        + c.bias()
            .map(|b| b.elem_count() * b.dtype().size_in_bytes())
            .unwrap_or(0)
}

#[derive(Debug, Clone)]
struct ResnetBlock {
    norm1: VaeGroupNorm,
    conv1: VaeConv2d,
    norm2: VaeGroupNorm,
    conv2: VaeConv2d,
    nin_shortcut: Option<VaeConv2d>,
}

impl ResnetBlock {
    fn load(vb: VarBuilder, in_c: usize, out_c: usize, use_nhwc: bool) -> Result<Self> {
        let norm1 = VaeGroupNorm::load(vb.pp("norm1"), in_c, GN_GROUPS, GN_EPS, use_nhwc)?;
        let conv1 = VaeConv2d::load(vb.pp("conv1"), out_c, in_c, 3, 1, 1, use_nhwc)?;
        let norm2 = VaeGroupNorm::load(vb.pp("norm2"), out_c, GN_GROUPS, GN_EPS, use_nhwc)?;
        let conv2 = VaeConv2d::load(vb.pp("conv2"), out_c, out_c, 3, 1, 1, use_nhwc)?;
        let nin_shortcut = if in_c != out_c {
            Some(VaeConv2d::load(
                vb.pp("nin_shortcut"),
                out_c,
                in_c,
                1,
                0,
                1,
                use_nhwc,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1,
            conv1,
            norm2,
            conv2,
            nin_shortcut,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.conv1.forward(&self.norm1.forward(x, true)?, None)?;
        let h = self.norm2.forward(&h, true)?;
        let skip = match &self.nin_shortcut {
            Some(sc) => sc.forward(x, None)?,
            None => x.clone(),
        };
        self.conv2.forward(&h, Some(&skip))
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.norm1.move_to_device(dev)?;
        self.conv1.move_to_device(dev)?;
        self.norm2.move_to_device(dev)?;
        self.conv2.move_to_device(dev)?;
        if let Some(sc) = &mut self.nin_shortcut {
            sc.move_to_device(dev)?;
        }
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        self.norm1.estimated_bytes()
            + self.conv1.estimated_bytes()
            + self.norm2.estimated_bytes()
            + self.conv2.estimated_bytes()
            + self
                .nin_shortcut
                .as_ref()
                .map(VaeConv2d::estimated_bytes)
                .unwrap_or(0)
    }
}

#[derive(Debug, Clone)]
struct MidAttnBlock {
    norm: VaeGroupNorm,
    q: VaeConv2d,
    k: VaeConv2d,
    v: VaeConv2d,
    proj_out: VaeConv2d,
    channels: usize,
    use_nhwc: bool,
}

impl MidAttnBlock {
    fn load(vb: VarBuilder, channels: usize, use_nhwc: bool) -> Result<Self> {
        Ok(Self {
            norm: VaeGroupNorm::load(vb.pp("norm"), channels, GN_GROUPS, GN_EPS, use_nhwc)?,
            q: VaeConv2d::load(vb.pp("q"), channels, channels, 1, 0, 1, use_nhwc)?,
            k: VaeConv2d::load(vb.pp("k"), channels, channels, 1, 0, 1, use_nhwc)?,
            v: VaeConv2d::load(vb.pp("v"), channels, channels, 1, 0, 1, use_nhwc)?,
            proj_out: VaeConv2d::load(vb.pp("proj_out"), channels, channels, 1, 0, 1, use_nhwc)?,
            channels,
            use_nhwc,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let scale = 1.0f64 / (self.channels as f64).sqrt();
        let hn = self.norm.forward(x, false)?;
        if self.use_nhwc {
            let (b, h, w, c) = x.dims4()?;
            let hw = h * w;
            let q = self.q.forward(&hn, None)?.reshape((b, hw, c))?;
            let k = self.k.forward(&hn, None)?.reshape((b, hw, c))?;
            let v = self.v.forward(&hn, None)?.reshape((b, hw, c))?;
            let att = (q
                .to_dtype(DType::F32)?
                .matmul(&k.to_dtype(DType::F32)?.t()?)?
                * scale)?;
            let probs = candle_nn::ops::softmax_last_dim(&att)?;
            let out = probs
                .matmul(&v.to_dtype(DType::F32)?)?
                .to_dtype(x.dtype())?
                .reshape((b, h, w, c))?;
            return self.proj_out.forward(&out, Some(x));
        }
        let (b, c, h, w) = x.dims4()?;
        let hw = h * w;
        let q = self
            .q
            .forward(&hn, None)?
            .reshape((b, c, hw))?
            .transpose(1, 2)?;
        let k = self.k.forward(&hn, None)?.reshape((b, c, hw))?;
        let v = self
            .v
            .forward(&hn, None)?
            .reshape((b, c, hw))?
            .transpose(1, 2)?;
        let att = (q.to_dtype(DType::F32)?.matmul(&k.to_dtype(DType::F32)?)? * scale)?;
        let probs = candle_nn::ops::softmax_last_dim(&att)?.to_dtype(v.dtype())?;
        let out = probs
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, c, h, w))?;
        self.proj_out.forward(&out, Some(x))
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.norm.move_to_device(dev)?;
        self.q.move_to_device(dev)?;
        self.k.move_to_device(dev)?;
        self.v.move_to_device(dev)?;
        self.proj_out.move_to_device(dev)?;
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        self.norm.estimated_bytes()
            + self.q.estimated_bytes()
            + self.k.estimated_bytes()
            + self.v.estimated_bytes()
            + self.proj_out.estimated_bytes()
    }
}

#[derive(Debug, Clone)]
struct MidBlock {
    block_1: ResnetBlock,
    attn_1: MidAttnBlock,
    block_2: ResnetBlock,
}

impl MidBlock {
    fn load(vb: VarBuilder, channels: usize, use_nhwc: bool) -> Result<Self> {
        Ok(Self {
            block_1: ResnetBlock::load(vb.pp("block_1"), channels, channels, use_nhwc)?,
            attn_1: MidAttnBlock::load(vb.pp("attn_1"), channels, use_nhwc)?,
            block_2: ResnetBlock::load(vb.pp("block_2"), channels, channels, use_nhwc)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.block_1.forward(x)?;
        let h = self.attn_1.forward(&h)?;
        self.block_2.forward(&h)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.block_1.move_to_device(dev)?;
        self.attn_1.move_to_device(dev)?;
        self.block_2.move_to_device(dev)
    }

    fn estimated_bytes(&self) -> usize {
        self.block_1.estimated_bytes()
            + self.attn_1.estimated_bytes()
            + self.block_2.estimated_bytes()
    }
}

#[derive(Debug, Clone)]
struct DownStage {
    blocks: Vec<ResnetBlock>,
    downsample: Option<Conv2d>,
}

impl DownStage {
    fn forward(&self, mut x: Tensor) -> Result<Tensor> {
        for b in &self.blocks {
            x = b.forward(&x)?;
        }
        if let Some(ds) = &self.downsample {
            // Standard LDM asymmetric right/bottom zero padding (0, 1, 0, 1).
            let x_pad = x.pad_with_zeros(2, 0, 1)?.pad_with_zeros(3, 0, 1)?;
            x = ds.forward(&x_pad)?;
        }
        Ok(x)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        for b in &mut self.blocks {
            b.move_to_device(dev)?;
        }
        if let Some(ds) = &mut self.downsample {
            conv_to_device(ds, dev)?;
        }
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        self.blocks
            .iter()
            .map(ResnetBlock::estimated_bytes)
            .sum::<usize>()
            + self.downsample.as_ref().map(conv_bytes).unwrap_or(0)
    }
}

#[derive(Debug, Clone)]
struct UpStage {
    blocks: Vec<ResnetBlock>,
    upsample: Option<VaeConv2d>,
    use_nhwc: bool,
}

impl UpStage {
    fn forward(&self, mut x: Tensor) -> Result<Tensor> {
        for b in &self.blocks {
            x = b.forward(&x)?;
        }
        if let Some(us) = &self.upsample {
            x = vae_upsample_2x(&x, self.use_nhwc)?;
            x = us.forward(&x, None)?;
        }
        Ok(x)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        for b in &mut self.blocks {
            b.move_to_device(dev)?;
        }
        if let Some(us) = &mut self.upsample {
            us.move_to_device(dev)?;
        }
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        self.blocks
            .iter()
            .map(ResnetBlock::estimated_bytes)
            .sum::<usize>()
            + self
                .upsample
                .as_ref()
                .map(VaeConv2d::estimated_bytes)
                .unwrap_or(0)
    }
}

/// FLUX.1 / Z-Image 16-channel AutoencoderKL (`ae.safetensors`).
/// Matches Black Forest Labs `AutoEncoder` (`ch=128, ch_mult=[1,2,4,4], num_res_blocks=2, z_channels=16`).
#[derive(Debug, Clone)]
pub struct Flux1Vae {
    enc_conv_in: Conv2d,
    enc_down: Vec<DownStage>,
    enc_mid: MidBlock,
    enc_norm_out: GroupNorm2D,
    enc_conv_out: Conv2d,

    dec_conv_in: VaeConv2d,
    dec_mid: MidBlock,
    dec_up: Vec<UpStage>,
    dec_norm_out: VaeGroupNorm,
    dec_conv_out: VaeConv2d,

    dec_nhwc: bool,
    compute_dtype: DType,
    on_gpu: bool,
}

impl Flux1Vae {
    pub fn load(path: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let file = std::fs::File::open(path)
            .with_context(|| format!("failed to open Flux1 VAE {}", path.display()))?;
        // SAFETY: read-only memory mapping of local safetensors file.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let st = SafeTensors::deserialize(&mmap)
            .with_context(|| format!("failed to deserialize Flux1 VAE {}", path.display()))?;
        let mut tensors = std::collections::HashMap::with_capacity(st.len());
        for name in st.names() {
            let view = st.tensor(name)?;
            let t = crate::common::quant::view_to_tensor(&view, device, dtype)?;
            tensors.insert(name.to_string(), t);
        }
        let vb = VarBuilder::from_tensors(tensors, dtype, device);
        Self::from_varbuilder(vb, device, dtype)
    }

    pub fn from_varbuilder(vb: VarBuilder, device: &Device, dtype: DType) -> Result<Self> {
        Self::from_varbuilder_cfg(vb, 128, &[1, 2, 4, 4], 2, 16, device, dtype)
    }

    pub fn from_varbuilder_cfg(
        vb: VarBuilder,
        ch: usize,
        ch_mult: &[usize],
        num_res_blocks: usize,
        z_ch: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let dec_nhwc = anima_cuda_ops::cuda_available() && device.is_cuda() && dtype == DType::BF16;
        let n_levels = ch_mult.len();
        let enc_vb = vb.pp("encoder");
        let enc_conv_in = load_conv2d(enc_vb.pp("conv_in"), ch, 3, 3, 1, 1)?;
        let mut enc_down = Vec::with_capacity(n_levels);
        let mut in_c = ch;
        for (i, &mult) in ch_mult.iter().enumerate() {
            let out_c = ch * mult;
            let mut blocks = Vec::with_capacity(num_res_blocks);
            for j in 0..num_res_blocks {
                blocks.push(ResnetBlock::load(
                    enc_vb.pp(format!("down.{i}.block.{j}")),
                    in_c,
                    out_c,
                    false,
                )?);
                in_c = out_c;
            }
            let downsample = if i + 1 < n_levels {
                Some(load_conv2d(
                    enc_vb.pp(format!("down.{i}.downsample.conv")),
                    in_c,
                    in_c,
                    3,
                    0,
                    2,
                )?)
            } else {
                None
            };
            enc_down.push(DownStage { blocks, downsample });
        }
        let enc_mid = MidBlock::load(enc_vb.pp("mid"), in_c, false)?;
        let enc_norm_out = GroupNorm2D::load(enc_vb.pp("norm_out"), in_c)?;
        let enc_conv_out = load_conv2d(enc_vb.pp("conv_out"), z_ch * 2, in_c, 3, 1, 1)?;

        let dec_vb = vb.pp("decoder");
        let mut dec_c = ch * ch_mult[n_levels - 1];
        let dec_conv_in = VaeConv2d::load(dec_vb.pp("conv_in"), dec_c, z_ch, 3, 1, 1, dec_nhwc)?;
        let dec_mid = MidBlock::load(dec_vb.pp("mid"), dec_c, dec_nhwc)?;
        let mut dec_up = Vec::with_capacity(n_levels);
        // Decoder stages are indexed in reverse (n_levels-1 down to 0) matching LDM/FLUX.1 keys.
        for i in (0..n_levels).rev() {
            let out_c = ch * ch_mult[i];
            let mut blocks = Vec::with_capacity(num_res_blocks + 1);
            for j in 0..=num_res_blocks {
                blocks.push(ResnetBlock::load(
                    dec_vb.pp(format!("up.{i}.block.{j}")),
                    dec_c,
                    out_c,
                    dec_nhwc,
                )?);
                dec_c = out_c;
            }
            let upsample = if i > 0 {
                Some(VaeConv2d::load(
                    dec_vb.pp(format!("up.{i}.upsample.conv")),
                    dec_c,
                    dec_c,
                    3,
                    1,
                    1,
                    dec_nhwc,
                )?)
            } else {
                None
            };
            dec_up.push(UpStage {
                blocks,
                upsample,
                use_nhwc: dec_nhwc,
            });
        }
        let dec_norm_out =
            VaeGroupNorm::load(dec_vb.pp("norm_out"), dec_c, GN_GROUPS, GN_EPS, dec_nhwc)?;
        let dec_conv_out = VaeConv2d::load(dec_vb.pp("conv_out"), 3, dec_c, 3, 1, 1, dec_nhwc)?;

        Ok(Self {
            enc_conv_in,
            enc_down,
            enc_mid,
            enc_norm_out,
            enc_conv_out,
            dec_conv_in,
            dec_mid,
            dec_up,
            dec_norm_out,
            dec_conv_out,
            dec_nhwc,
            compute_dtype: dtype,
            on_gpu: device.is_cuda(),
        })
    }

    fn decode_raw(&self, latent: &Tensor) -> Result<Tensor> {
        let z = latent.to_dtype(self.compute_dtype)?;
        let (_b, c, _h, _w) = z.dims4()?;
        if c != Flux1LatentFormat::LATENT_CHANNELS {
            bail!("Flux1Vae::decode expected 16 latent channels, got {c}");
        }
        let z = Flux1LatentFormat.process_out(&z)?;
        let z = if self.dec_nhwc {
            z.permute([0, 2, 3, 1])?.contiguous()?
        } else {
            z
        };
        let mut h = self.dec_conv_in.forward(&z, None)?;
        h = self.dec_mid.forward(&h)?;
        for up in &self.dec_up {
            h = up.forward(h)?;
        }
        h = self.dec_norm_out.forward(&h, true)?;
        let rgb = self.dec_conv_out.forward(&h, None)?;
        let rgb = ((rgb + 1.0)? * 0.5)?.clamp(0.0f32, 1.0f32)?;
        if self.dec_nhwc {
            Ok(rgb)
        } else {
            Ok(rgb.permute([0, 2, 3, 1])?.contiguous()?)
        }
    }

    fn encode_raw(&self, image_bhwc: &Tensor) -> Result<Tensor> {
        let img = if image_bhwc.rank() == 3 {
            image_bhwc.unsqueeze(0)?
        } else {
            image_bhwc.clone()
        };
        let x = img
            .to_dtype(self.compute_dtype)?
            .permute([0, 3, 1, 2])?
            .contiguous()?;
        let mut h = ((x * 2.0)? - 1.0)?;
        h = self.enc_conv_in.forward(&h)?;
        for down in &self.enc_down {
            h = down.forward(h)?;
        }
        h = self.enc_mid.forward(&h)?;
        h = self.enc_norm_out.forward(&h)?.silu()?;
        let moments = self.enc_conv_out.forward(&h)?;
        let mean = moments.narrow(1, 0, Flux1LatentFormat::LATENT_CHANNELS)?;
        Ok(Flux1LatentFormat.process_in(&mean)?)
    }

    fn decode_tiled(&self, z: &Tensor, tiling: TilingConfig) -> Result<Tensor> {
        let (b, _c, h, w) = z.dims4()?;
        let tile = (tiling.tile_size / 8).max(16);
        let overlap = (tiling.overlap / 8).min(tile / 4);
        if h <= tile && w <= tile {
            return self.decode_raw(z);
        }
        let step = tile - overlap;
        let out_h = h * 8;
        let out_w = w * 8;
        let mut acc = vec![0.0f32; b * out_h * out_w * 3];
        let mut weight = vec![0.0f32; out_h * out_w];

        let mut y0 = 0usize;
        while y0 < h {
            let y1 = (y0 + tile).min(h);
            let ys = y1.saturating_sub(tile);
            let mut x0 = 0usize;
            while x0 < w {
                let x1 = (x0 + tile).min(w);
                let xs = x1.saturating_sub(tile);
                let tile_z = z.i((.., .., ys..y1, xs..x1))?.contiguous()?;
                let vals = self
                    .decode_raw(&tile_z)?
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                blend_tile(
                    &mut acc,
                    &mut weight,
                    &vals,
                    b,
                    out_h,
                    out_w,
                    ys * 8,
                    y1 * 8,
                    xs * 8,
                    x1 * 8,
                    overlap * 8,
                );
                if x1 == w {
                    break;
                }
                x0 += step;
            }
            if y1 == h {
                break;
            }
            y0 += step;
        }
        for bi in 0..b {
            for (px, &wt) in weight.iter().enumerate() {
                let inv = 1.0 / wt.max(1e-6);
                let idx = (bi * out_h * out_w + px) * 3;
                acc[idx] *= inv;
                acc[idx + 1] *= inv;
                acc[idx + 2] *= inv;
            }
        }
        Ok(
            Tensor::from_vec(acc, (b, out_h, out_w, 3), z.device())?
                .to_dtype(self.compute_dtype)?,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn blend_tile(
    acc: &mut [f32],
    weight: &mut [f32],
    vals: &[f32],
    b: usize,
    out_h: usize,
    out_w: usize,
    py0: usize,
    py1: usize,
    px0: usize,
    px1: usize,
    ov_px: usize,
) {
    let th = py1 - py0;
    let tw = px1 - px0;
    for ly in 0..th {
        let wy = feather_weight(ly, th, py0, py1, out_h, ov_px);
        let gy = py0 + ly;
        for lx in 0..tw {
            let wx = feather_weight(lx, tw, px0, px1, out_w, ov_px);
            let w_val = wy * wx;
            let gx = px0 + lx;
            weight[gy * out_w + gx] += w_val;
            for bi in 0..b {
                let src = ((bi * th + ly) * tw + lx) * 3;
                let dst = (bi * out_h * out_w + gy * out_w + gx) * 3;
                acc[dst] += vals[src] * w_val;
                acc[dst + 1] += vals[src + 1] * w_val;
                acc[dst + 2] += vals[src + 2] * w_val;
            }
        }
    }
}

fn feather_weight(
    local: usize,
    len: usize,
    start: usize,
    end: usize,
    total: usize,
    ov: usize,
) -> f32 {
    if ov == 0 {
        return 1.0;
    }
    let left = if start > 0 && local < ov {
        (local as f32 + 0.5) / ov as f32
    } else {
        1.0
    };
    let right = if end < total && local + ov >= len {
        ((len - 1 - local) as f32 + 0.5) / ov as f32
    } else {
        1.0
    };
    left.min(right)
}

impl AutoEncoder for Flux1Vae {
    fn latent_channels(&self) -> usize {
        Flux1LatentFormat::LATENT_CHANNELS
    }

    fn downscale_factor(&self) -> usize {
        Flux1LatentFormat::SPATIAL_DOWNSCALE
    }

    fn encode(&self, image: &Tensor, _tiling: Option<TilingConfig>) -> Result<Tensor> {
        self.encode_raw(image)
    }

    fn decode(&self, latent: &Tensor, tiling: Option<TilingConfig>) -> Result<Tensor> {
        match tiling {
            Some(t) => self.decode_tiled(latent, t),
            None => self.decode_raw(latent),
        }
    }
}

impl Offloadable for Flux1Vae {
    fn name(&self) -> &str {
        "flux1-vae"
    }

    fn estimated_bytes(&self) -> usize {
        let enc_down: usize = self.enc_down.iter().map(DownStage::estimated_bytes).sum();
        let dec_up: usize = self.dec_up.iter().map(UpStage::estimated_bytes).sum();
        conv_bytes(&self.enc_conv_in)
            + enc_down
            + self.enc_mid.estimated_bytes()
            + self.enc_norm_out.estimated_bytes()
            + conv_bytes(&self.enc_conv_out)
            + self.dec_conv_in.estimated_bytes()
            + self.dec_mid.estimated_bytes()
            + dec_up
            + self.dec_norm_out.estimated_bytes()
            + self.dec_conv_out.estimated_bytes()
    }

    fn is_on_gpu(&self) -> bool {
        self.on_gpu
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        conv_to_device(&mut self.enc_conv_in, dev)?;
        for d in &mut self.enc_down {
            d.move_to_device(dev)?;
        }
        self.enc_mid.move_to_device(dev)?;
        self.enc_norm_out.move_to_device(dev)?;
        conv_to_device(&mut self.enc_conv_out, dev)?;
        self.dec_conv_in.move_to_device(dev)?;
        self.dec_mid.move_to_device(dev)?;
        for u in &mut self.dec_up {
            u.move_to_device(dev)?;
        }
        self.dec_norm_out.move_to_device(dev)?;
        self.dec_conv_out.move_to_device(dev)?;
        self.on_gpu = dev.is_cuda();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flux1_vae_loads_real_ae_safetensors_and_roundtrips_small() -> Result<()> {
        let path = Path::new("/home/zkz098/ComfyUI/models/vae/ae.safetensors");
        if !path.exists() {
            return Ok(());
        }
        let dev = Device::Cpu;
        let vae = Flux1Vae::load(path, &dev, DType::F32)?;
        assert_eq!(vae.latent_channels(), 16);
        assert_eq!(vae.downscale_factor(), 8);
        let img = Tensor::zeros((1, 64, 64, 3), DType::F32, &dev)?;
        let z = vae.encode(&img, None)?;
        assert_eq!(z.dims(), &[1, 16, 8, 8]);
        let recon = vae.decode(&z, None)?;
        assert_eq!(recon.dims(), &[1, 64, 64, 3]);
        Ok(())
    }
}
