use anima_core::TilingConfig;
use anyhow::{Result, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, Module, VarBuilder};

use super::tiling::{feather_weights_1d, tile_positions};
use super::{ChannelRmsNorm, VaeConv2d, WanAttnBlock, WanResBlock, load_causal_conv_as_conv2d};

#[derive(Debug, Clone)]
struct WanDownsample2d {
    conv: Conv2d,
}

impl WanDownsample2d {
    fn new(dim: usize, vb: VarBuilder) -> candle_core::Result<Self> {
        let rvb = vb.pp("resample.1");
        let w = rvb.get((dim, dim, 3, 3), "weight")?;
        let b = rvb.get((dim,), "bias")?;
        let cfg = Conv2dConfig {
            padding: 0,
            stride: 2,
            dilation: 1,
            groups: 1,
            cudnn_fwd_algo: None,
        };
        Ok(Self {
            conv: Conv2d::new(w, Some(b), cfg),
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        // Matches nn.ZeroPad2d((0, 1, 0, 1)) followed by Conv2d(k=3, stride=2, padding=0).
        let padded = x.pad_with_zeros(2, 0, 1)?.pad_with_zeros(3, 0, 1)?;
        self.conv.forward(&padded)
    }

    fn estimated_bytes(&self) -> usize {
        self.conv.weight().elem_count() * self.conv.weight().dtype().size_in_bytes()
            + self
                .conv
                .bias()
                .map(|b| b.elem_count() * b.dtype().size_in_bytes())
                .unwrap_or(0)
    }

    fn move_to_device(&mut self, device: &Device) -> candle_core::Result<()> {
        let w = self.conv.weight().to_device(device)?;
        let b = match self.conv.bias() {
            Some(b) => Some(b.to_device(device)?),
            None => None,
        };
        self.conv = Conv2d::new(w, b, *self.conv.config());
        Ok(())
    }
}

/// Single-frame (`T = 1`) encoder for Qwen-Image / Wan2.1 16-channel VAE.
/// Runs in NCHW layout so it works identically on CPU and CUDA without custom stride-2 NHWC kernels.
pub(super) struct Wan21VaeEncoder {
    enc_conv1: VaeConv2d,
    down_0: WanResBlock,
    down_1: WanResBlock,
    down_2: WanDownsample2d,
    down_3: WanResBlock,
    down_4: WanResBlock,
    down_5: WanDownsample2d,
    down_6: WanResBlock,
    down_7: WanResBlock,
    down_8: WanDownsample2d,
    down_9: WanResBlock,
    down_10: WanResBlock,
    mid_res1: WanResBlock,
    mid_attn: WanAttnBlock,
    mid_res2: WanResBlock,
    head_norm: ChannelRmsNorm,
    head_conv: VaeConv2d,
    conv1: VaeConv2d,
}

impl Wan21VaeEncoder {
    pub(super) fn from_var_builder(vb: &VarBuilder) -> candle_core::Result<Self> {
        let enc = vb.pp("encoder");
        let downs = enc.pp("downsamples");
        Ok(Self {
            enc_conv1: load_causal_conv_as_conv2d(enc.pp("conv1"), 3, 96, 3, 1, false)?,
            down_0: WanResBlock::new(96, 96, downs.pp("0"), false)?,
            down_1: WanResBlock::new(96, 96, downs.pp("1"), false)?,
            down_2: WanDownsample2d::new(96, downs.pp("2"))?,
            down_3: WanResBlock::new(96, 192, downs.pp("3"), false)?,
            down_4: WanResBlock::new(192, 192, downs.pp("4"), false)?,
            down_5: WanDownsample2d::new(192, downs.pp("5"))?,
            down_6: WanResBlock::new(192, 384, downs.pp("6"), false)?,
            down_7: WanResBlock::new(384, 384, downs.pp("7"), false)?,
            down_8: WanDownsample2d::new(384, downs.pp("8"))?,
            down_9: WanResBlock::new(384, 384, downs.pp("9"), false)?,
            down_10: WanResBlock::new(384, 384, downs.pp("10"), false)?,
            mid_res1: WanResBlock::new(384, 384, enc.pp("middle.0"), false)?,
            mid_attn: WanAttnBlock::new(384, enc.pp("middle.1"), false)?,
            mid_res2: WanResBlock::new(384, 384, enc.pp("middle.2"), false)?,
            head_norm: ChannelRmsNorm::new(384, enc.pp("head.0"), false)?,
            head_conv: load_causal_conv_as_conv2d(enc.pp("head.2"), 384, 32, 3, 1, false)?,
            conv1: load_causal_conv_as_conv2d(vb.pp("conv1"), 32, 32, 1, 0, false)?,
        })
    }

    fn encode_raw_4d(&self, x_nchw: &Tensor) -> candle_core::Result<Tensor> {
        let mut h = self.enc_conv1.forward(x_nchw, None)?;
        h = self.down_0.forward(&h)?;
        h = self.down_1.forward(&h)?;
        h = self.down_2.forward(&h)?;
        h = self.down_3.forward(&h)?;
        h = self.down_4.forward(&h)?;
        h = self.down_5.forward(&h)?;
        h = self.down_6.forward(&h)?;
        h = self.down_7.forward(&h)?;
        h = self.down_8.forward(&h)?;
        h = self.down_9.forward(&h)?;
        h = self.down_10.forward(&h)?;
        h = self.mid_res1.forward(&h)?;
        h = self.mid_attn.forward(&h)?;
        h = self.mid_res2.forward(&h)?;
        h = self.head_norm.forward_silu(&h, true)?;
        h = self.head_conv.forward(&h, None)?;
        h = self.conv1.forward(&h, None)?;
        // Return posterior mean mu (first 16 channels of [mu, logvar]).
        h.narrow(1, 0, 16)?.contiguous()
    }

    fn encode_tiled(
        &self,
        x_nchw: &Tensor,
        cfg: TilingConfig,
        device: &Device,
        dtype: DType,
    ) -> Result<Tensor> {
        let (b, _c, h, w) = x_nchw.dims4()?;
        let tile = (cfg.tile_size / 8).max(16) * 8;
        let overlap = ((cfg.overlap / 8).min(tile / 32).max(2)) * 8;
        let stride = tile.saturating_sub(overlap).max(8);

        let out_h = h / 8;
        let out_w = w / 8;
        let feather = (overlap / 8).max(1);
        let ys = tile_positions(h, tile, stride);
        let xs = tile_positions(w, tile, stride);

        if device.is_cuda() && anima_cuda_ops::cuda_available() && dtype == DType::BF16 {
            let accum = Tensor::zeros((b, 16, out_h, out_w), DType::F32, device)?;
            let weight_sum = Tensor::zeros((out_h, out_w), DType::F32, device)?;
            for &ty in &ys {
                let th = tile.min(h - ty);
                let gy = ty / 8;
                for &tx in &xs {
                    let tw = tile.min(w - tx);
                    let gx = tx / 8;
                    let tile_x = x_nchw
                        .narrow(2, ty, th)?
                        .narrow(3, tx, tw)?
                        .to_device(device)?
                        .to_dtype(dtype)?
                        .contiguous()?;
                    let tile_z = self.encode_raw_4d(&tile_x)?;
                    anima_cuda_ops::vae_tile_scatter_add_nchw_bf16(
                        &tile_z,
                        &accum,
                        &weight_sum,
                        gy,
                        gx,
                        feather,
                        ty > 0,
                        ty + th < h,
                        tx > 0,
                        tx + tw < w,
                    )?;
                }
            }
            anima_cuda_ops::vae_accum_nchw_f32_normalize_inplace(&accum, &weight_sum)?;
            return Ok(accum);
        }

        let mut accum = vec![0.0f32; b * 16 * out_h * out_w];
        let mut weight_sum = vec![0.0f32; out_h * out_w];

        for &ty in &ys {
            let th = tile.min(h - ty);
            let gy = ty / 8;
            let oh = th / 8;
            let wy = feather_weights_1d(oh, ty > 0, ty + th < h, feather);
            for &tx in &xs {
                let tw = tile.min(w - tx);
                let gx = tx / 8;
                let ow = tw / 8;
                let wx = feather_weights_1d(ow, tx > 0, tx + tw < w, feather);
                let tile_x = x_nchw
                    .narrow(2, ty, th)?
                    .narrow(3, tx, tw)?
                    .to_device(device)?
                    .to_dtype(dtype)?
                    .contiguous()?;
                let tile_z = self
                    .encode_raw_4d(&tile_x)?
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                blend_latent_tile(
                    &mut accum,
                    &mut weight_sum,
                    &tile_z,
                    &wy,
                    &wx,
                    b,
                    out_h,
                    out_w,
                    gy,
                    gx,
                );
            }
        }

        for bi in 0..b {
            for ci in 0..16 {
                let base = (bi * 16 + ci) * out_h * out_w;
                for idx in 0..(out_h * out_w) {
                    let wsum = weight_sum[idx].max(1e-6);
                    accum[base + idx] /= wsum;
                }
            }
        }
        Ok(Tensor::from_vec(
            accum,
            (b, 16, out_h, out_w),
            &Device::Cpu,
        )?)
    }

    /// Encode `[B, H, W, 3]` or `[H, W, 3]` RGB image in `[0, 1]` to 5D latent `[B, 16, 1, H/8, W/8]`.
    pub(super) fn encode_image(
        &self,
        image: &Tensor,
        tiling: Option<TilingConfig>,
        device: &Device,
        dtype: DType,
    ) -> Result<Tensor> {
        let img4 = match image.rank() {
            3 => image.unsqueeze(0)?,
            4 => image.clone(),
            r => bail!("expected image rank 3 or 4 for VAE encode, got {r}"),
        };
        let (_b, h, w, c) = img4.dims4()?;
        if c != 3 {
            bail!("expected 3 RGB channels for VAE encode, got {c}");
        }
        if h < 8 || w < 8 {
            bail!("image dimensions must be at least 8x8 for VAE encode, got {w}x{h}");
        }
        let crop_h = (h / 8) * 8;
        let crop_w = (w / 8) * 8;
        let img4 = if crop_h != h || crop_w != w {
            img4.narrow(1, 0, crop_h)?.narrow(2, 0, crop_w)?
        } else {
            img4
        };

        // Normalize [0, 1] -> [-1, 1] (support both U8 and floating-point images).
        let x_f32 = if img4.dtype() == DType::U8 {
            (img4.to_dtype(DType::F32)? / 255.0)?
        } else {
            img4.to_dtype(DType::F32)?
        };
        let x_nchw = ((x_f32.permute([0, 3, 1, 2])?.contiguous()? * 2.0)? - 1.0)?;

        let z4 = match tiling {
            Some(cfg) if crop_h > cfg.tile_size || crop_w > cfg.tile_size => {
                self.encode_tiled(&x_nchw, cfg, device, dtype)?
            }
            _ => {
                let x_in = x_nchw.to_device(device)?.to_dtype(dtype)?.contiguous()?;
                self.encode_raw_4d(&x_in)?
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
            }
        };
        Ok(z4.unsqueeze(2)?)
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.enc_conv1.estimated_bytes()
            + self.down_0.estimated_bytes()
            + self.down_1.estimated_bytes()
            + self.down_2.estimated_bytes()
            + self.down_3.estimated_bytes()
            + self.down_4.estimated_bytes()
            + self.down_5.estimated_bytes()
            + self.down_6.estimated_bytes()
            + self.down_7.estimated_bytes()
            + self.down_8.estimated_bytes()
            + self.down_9.estimated_bytes()
            + self.down_10.estimated_bytes()
            + self.mid_res1.estimated_bytes()
            + self.mid_attn.norm.estimated_bytes()
            + self.mid_attn.to_qkv.estimated_bytes()
            + self.mid_attn.proj.estimated_bytes()
            + self.mid_res2.estimated_bytes()
            + self.head_norm.estimated_bytes()
            + self.head_conv.estimated_bytes()
            + self.conv1.estimated_bytes()
    }

    pub(super) fn move_to_device(&mut self, device: &Device) -> candle_core::Result<()> {
        self.enc_conv1.move_to_device(device)?;
        self.down_0.move_to_device(device)?;
        self.down_1.move_to_device(device)?;
        self.down_2.move_to_device(device)?;
        self.down_3.move_to_device(device)?;
        self.down_4.move_to_device(device)?;
        self.down_5.move_to_device(device)?;
        self.down_6.move_to_device(device)?;
        self.down_7.move_to_device(device)?;
        self.down_8.move_to_device(device)?;
        self.down_9.move_to_device(device)?;
        self.down_10.move_to_device(device)?;
        self.mid_res1.move_to_device(device)?;
        self.mid_attn.norm.move_to_device(device)?;
        self.mid_attn.to_qkv.move_to_device(device)?;
        self.mid_attn.proj.move_to_device(device)?;
        self.mid_res2.move_to_device(device)?;
        self.head_norm.move_to_device(device)?;
        self.head_conv.move_to_device(device)?;
        self.conv1.move_to_device(device)?;
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn blend_latent_tile(
    accum: &mut [f32],
    weight_sum: &mut [f32],
    tile_z: &[f32],
    wy: &[f32],
    wx: &[f32],
    b: usize,
    out_h: usize,
    out_w: usize,
    gy: usize,
    gx: usize,
) {
    let oh = wy.len();
    let ow = wx.len();
    for (dy, &wy_val) in wy.iter().enumerate() {
        let row = gy + dy;
        for (dx, &wx_val) in wx.iter().enumerate() {
            let w = wy_val * wx_val;
            let col = gx + dx;
            weight_sum[row * out_w + col] += w;
            for bi in 0..b {
                for ci in 0..16 {
                    let src = ((bi * 16 + ci) * oh + dy) * ow + dx;
                    let dst = ((bi * 16 + ci) * out_h + row) * out_w + col;
                    accum[dst] += tile_z[src] * w;
                }
            }
        }
    }
}
