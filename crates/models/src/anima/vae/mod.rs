mod encoder;
#[cfg(feature = "cuda")]
pub mod native_vae;
mod tiling;

#[cfg(feature = "cuda")]
pub use native_vae::NativeWan21VaeDecoder;

use std::path::Path;

use anima_core::{AutoEncoder, Offloadable, TilingConfig};
use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, Module, VarBuilder};

#[derive(Debug, Clone)]
pub(super) enum VaeConv2d {
    CudnnNhwc {
        weight_nhwc: Tensor,
        bias: Tensor,
        padding: usize,
    },
    CandleNchw(Conv2d),
}

impl VaeConv2d {
    fn from_weight_bias(
        w2: Tensor,
        bias: Tensor,
        padding: usize,
        use_nhwc: bool,
    ) -> candle_core::Result<Self> {
        if use_nhwc {
            let weight_nhwc = w2.permute([0, 2, 3, 1])?.contiguous()?;
            Ok(Self::CudnnNhwc {
                weight_nhwc,
                bias: bias.contiguous()?,
                padding,
            })
        } else {
            let cfg = Conv2dConfig {
                padding,
                stride: 1,
                dilation: 1,
                groups: 1,
                cudnn_fwd_algo: None,
            };
            Ok(Self::CandleNchw(Conv2d::new(w2, Some(bias), cfg)))
        }
    }

    fn forward(&self, x: &Tensor, skip: Option<&Tensor>) -> candle_core::Result<Tensor> {
        match self {
            Self::CudnnNhwc {
                weight_nhwc,
                bias,
                padding,
            } => anima_cuda_ops::cudnn_conv2d_nhwc_bf16(x, weight_nhwc, bias, skip, *padding),
            Self::CandleNchw(conv) => {
                let out = conv.forward(x)?;
                match skip {
                    Some(s) => out + s,
                    None => Ok(out),
                }
            }
        }
    }

    fn estimated_bytes(&self) -> usize {
        match self {
            Self::CudnnNhwc {
                weight_nhwc, bias, ..
            } => {
                weight_nhwc.elem_count() * weight_nhwc.dtype().size_in_bytes()
                    + bias.elem_count() * bias.dtype().size_in_bytes()
            }
            Self::CandleNchw(conv) => {
                conv.weight().elem_count() * conv.weight().dtype().size_in_bytes()
                    + conv
                        .bias()
                        .map(|b| b.elem_count() * b.dtype().size_in_bytes())
                        .unwrap_or(0)
            }
        }
    }

    fn move_to_device(&mut self, device: &Device) -> candle_core::Result<()> {
        match self {
            Self::CudnnNhwc {
                weight_nhwc, bias, ..
            } => {
                *weight_nhwc = weight_nhwc.to_device(device)?;
                *bias = bias.to_device(device)?;
            }
            Self::CandleNchw(conv) => {
                let w = conv.weight().to_device(device)?;
                let b = match conv.bias() {
                    Some(b) => Some(b.to_device(device)?),
                    None => None,
                };
                *conv = Conv2d::new(w, b, *conv.config());
            }
        }
        Ok(())
    }
}

/// Load a 5D `CausalConv3d` weight `[C_out, C_in, kt, kh, kw]` and slice the last
/// temporal kernel `kt - 1`, which is mathematically identical to `CausalConv3d`
/// for single-frame (`T = 1`) image decoding with zero causal padding.
pub(super) fn load_causal_conv_as_conv2d(
    vb: VarBuilder,
    in_c: usize,
    out_c: usize,
    kh: usize,
    padding: usize,
    use_nhwc: bool,
) -> candle_core::Result<VaeConv2d> {
    let w5 = vb.get_unchecked_dtype("weight", vb.dtype())?;
    let dims = w5.dims();
    let w2 = match dims.len() {
        5 => {
            let kt = dims[2];
            w5.i((.., .., kt - 1, .., ..))?.contiguous()?
        }
        4 => w5,
        r => candle_core::bail!("expected 4D or 5D conv weight, got rank {r} (dims {dims:?})"),
    };
    let w_dims = w2.dims4()?;
    if w_dims.0 != out_c || w_dims.1 != in_c || w_dims.2 != kh {
        candle_core::bail!(
            "unexpected conv2d weight shape {:?}, expected [{out_c}, {in_c}, {kh}, {kh}]",
            w_dims
        );
    }
    let bias = vb.get((out_c,), "bias")?;
    VaeConv2d::from_weight_bias(w2, bias, padding, use_nhwc)
}

fn load_conv2d(
    vb: VarBuilder,
    in_c: usize,
    out_c: usize,
    kh: usize,
    padding: usize,
    use_nhwc: bool,
) -> candle_core::Result<VaeConv2d> {
    let w = vb.get((out_c, in_c, kh, kh), "weight")?;
    let bias = vb.get((out_c,), "bias")?;
    VaeConv2d::from_weight_bias(w, bias, padding, use_nhwc)
}

/// Channel-first (or NHWC last-dim) RMS normalization matching `RMS_norm` in `comfy/ldm/wan/vae.py`:
/// `F.normalize(x, dim=C) * sqrt(C) * gamma`.
#[derive(Debug, Clone)]
pub(super) enum ChannelRmsNorm {
    Nhwc { gamma: Tensor },
    Nchw { gamma: Tensor, scale: f64 },
}

impl ChannelRmsNorm {
    fn new(channels: usize, vb: VarBuilder, use_nhwc: bool) -> candle_core::Result<Self> {
        let raw = vb.get_unchecked_dtype("gamma", vb.dtype())?;
        if use_nhwc {
            Ok(Self::Nhwc {
                gamma: raw.reshape((channels,))?.contiguous()?,
            })
        } else {
            Ok(Self::Nchw {
                gamma: raw.reshape((1, channels, 1, 1))?,
                scale: (channels as f64).sqrt(),
            })
        }
    }

    fn forward_silu(&self, x: &Tensor, apply_silu: bool) -> candle_core::Result<Tensor> {
        match self {
            Self::Nhwc { gamma } => anima_cuda_ops::fused_nhwc_rmsnorm_bf16(x, gamma, apply_silu),
            Self::Nchw { gamma, scale } => {
                if anima_cuda_ops::cuda_available()
                    && x.device().is_cuda()
                    && x.dtype() == DType::BF16
                    && gamma.dtype() == DType::BF16
                {
                    return anima_cuda_ops::fused_channel_rmsnorm_bf16(x, gamma, apply_silu);
                }
                let orig = x.dtype();
                let xf = x.to_dtype(DType::F32)?;
                let norm = xf.sqr()?.sum_keepdim(1)?.sqrt()?;
                let norm = norm.clamp(1e-12f32, f32::MAX)?;
                let normalized = (xf.broadcast_div(&norm)? * *scale)?;
                let out = normalized.to_dtype(orig)?.broadcast_mul(gamma)?;
                if apply_silu { out.silu() } else { Ok(out) }
            }
        }
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        self.forward_silu(x, false)
    }

    fn estimated_bytes(&self) -> usize {
        match self {
            Self::Nhwc { gamma } | Self::Nchw { gamma, .. } => {
                gamma.elem_count() * gamma.dtype().size_in_bytes()
            }
        }
    }

    fn move_to_device(&mut self, device: &Device) -> candle_core::Result<()> {
        match self {
            Self::Nhwc { gamma } | Self::Nchw { gamma, .. } => {
                *gamma = gamma.to_device(device)?;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub(super) struct WanResBlock {
    norm1: ChannelRmsNorm,
    conv1: VaeConv2d,
    norm2: ChannelRmsNorm,
    conv2: VaeConv2d,
    shortcut: Option<VaeConv2d>,
}

impl WanResBlock {
    fn new(in_c: usize, out_c: usize, vb: VarBuilder, use_nhwc: bool) -> candle_core::Result<Self> {
        let shortcut = if in_c != out_c {
            Some(load_causal_conv_as_conv2d(
                vb.pp("shortcut"),
                in_c,
                out_c,
                1,
                0,
                use_nhwc,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1: ChannelRmsNorm::new(in_c, vb.pp("residual.0"), use_nhwc)?,
            conv1: load_causal_conv_as_conv2d(vb.pp("residual.2"), in_c, out_c, 3, 1, use_nhwc)?,
            norm2: ChannelRmsNorm::new(out_c, vb.pp("residual.3"), use_nhwc)?,
            conv2: load_causal_conv_as_conv2d(vb.pp("residual.6"), out_c, out_c, 3, 1, use_nhwc)?,
            shortcut,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let h = self.norm1.forward_silu(x, true)?;
        let h = self.conv1.forward(&h, None)?;
        let h = self.norm2.forward_silu(&h, true)?;
        match &self.shortcut {
            Some(sc) => {
                let skip = sc.forward(x, None)?;
                self.conv2.forward(&h, Some(&skip))
            }
            None => self.conv2.forward(&h, Some(x)),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct WanAttnBlock {
    pub(super) norm: ChannelRmsNorm,
    pub(super) to_qkv: VaeConv2d,
    pub(super) proj: VaeConv2d,
    dim: usize,
    use_nhwc: bool,
}

impl WanAttnBlock {
    fn new(dim: usize, vb: VarBuilder, use_nhwc: bool) -> candle_core::Result<Self> {
        Ok(Self {
            norm: ChannelRmsNorm::new(dim, vb.pp("norm"), use_nhwc)?,
            to_qkv: load_conv2d(vb.pp("to_qkv"), dim, dim * 3, 1, 0, use_nhwc)?,
            proj: load_conv2d(vb.pp("proj"), dim, dim, 1, 0, use_nhwc)?,
            dim,
            use_nhwc,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let scale = (self.dim as f64).powf(-0.5);
        if self.use_nhwc {
            let (b, h, w, c) = x.dims4()?;
            let hw = h * w;
            let normed = self.norm.forward(x)?;
            let qkv = self
                .to_qkv
                .forward(&normed, None)?
                .reshape((b, hw, self.dim * 3))?;
            let out = if self.dim == 384
                && anima_cuda_ops::cuda_available()
                && x.device().is_cuda()
                && x.dtype() == DType::BF16
                && crate::anima::use_vae_flash_attn()
            {
                anima_cuda_ops::vae_attn_d384_qkv_bf16(&qkv, scale as f32)?
            } else {
                let q = qkv.narrow(2, 0, self.dim)?.contiguous()?;
                let k = qkv
                    .narrow(2, self.dim, self.dim)?
                    .transpose(1, 2)?
                    .contiguous()?;
                let v = qkv.narrow(2, self.dim * 2, self.dim)?.contiguous()?;

                if hw > 4096 {
                    let chunk_q = 2048usize;
                    let mut chunks = Vec::with_capacity(hw.div_ceil(chunk_q));
                    let mut start = 0usize;
                    while start < hw {
                        let len = chunk_q.min(hw - start);
                        let qc = q.narrow(1, start, len)?;
                        let attn = (qc.matmul(&k)? * scale)?;
                        let attn = candle_nn::ops::softmax_last_dim(&attn)?;
                        chunks.push(attn.matmul(&v)?);
                        start += len;
                    }
                    let refs: Vec<&Tensor> = chunks.iter().collect();
                    Tensor::cat(&refs, 1)?
                } else {
                    let attn = (q.matmul(&k)? * scale)?;
                    let attn = candle_nn::ops::softmax_last_dim(&attn)?;
                    attn.matmul(&v)?
                }
            };
            let out = out.reshape((b, h, w, c))?;
            return self.proj.forward(&out, Some(x));
        }

        let (b, c, h, w) = x.dims4()?;
        let hw = h * w;
        let normed = self.norm.forward(x)?;
        let qkv = self.to_qkv.forward(&normed, None)?;
        let q = qkv
            .narrow(1, 0, self.dim)?
            .reshape((b, c, hw))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = qkv
            .narrow(1, self.dim, self.dim)?
            .reshape((b, c, hw))?
            .contiguous()?;
        let v = qkv
            .narrow(1, self.dim * 2, self.dim)?
            .reshape((b, c, hw))?
            .transpose(1, 2)?
            .contiguous()?;

        let out = if hw > 4096 {
            let chunk_q = 2048usize;
            let mut chunks = Vec::with_capacity(hw.div_ceil(chunk_q));
            let mut start = 0usize;
            while start < hw {
                let len = chunk_q.min(hw - start);
                let qc = q.narrow(1, start, len)?;
                let attn = (qc.matmul(&k)? * scale)?;
                let attn = candle_nn::ops::softmax_last_dim(&attn)?;
                chunks.push(attn.matmul(&v)?);
                start += len;
            }
            let refs: Vec<&Tensor> = chunks.iter().collect();
            Tensor::cat(&refs, 1)?
        } else {
            let attn = (q.matmul(&k)? * scale)?;
            let attn = candle_nn::ops::softmax_last_dim(&attn)?;
            attn.matmul(&v)?
        };
        let out = out.transpose(1, 2)?.contiguous()?.reshape((b, c, h, w))?;
        self.proj.forward(&out, Some(x))
    }
}

#[derive(Debug, Clone)]
struct WanUpsample2d {
    conv: VaeConv2d,
    use_nhwc: bool,
}

impl WanUpsample2d {
    fn new(in_c: usize, out_c: usize, vb: VarBuilder, use_nhwc: bool) -> candle_core::Result<Self> {
        Ok(Self {
            conv: load_conv2d(vb.pp("resample.1"), in_c, out_c, 3, 1, use_nhwc)?,
            use_nhwc,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        if self.use_nhwc {
            let up = anima_cuda_ops::upsample_nearest2d_nhwc_bf16(x)?;
            return self.conv.forward(&up, None);
        }
        let (_b, _c, h, w) = x.dims4()?;
        let up = x.upsample_nearest2d(h * 2, w * 2)?;
        self.conv.forward(&up, None)
    }
}

/// Single-frame (`T = 1`) decoder for Qwen-Image / Wan2.1 16-channel VAE.
/// Keys verified directly against `/home/zkz098/ComfyUI/models/vae/qwen_image_vae.safetensors`.
pub struct Wan21VaeDecoder {
    conv2: VaeConv2d,
    dec_conv1: VaeConv2d,
    mid_res1: WanResBlock,
    mid_attn: WanAttnBlock,
    mid_res2: WanResBlock,
    // decoder.upsamples.0..=14
    up_0: WanResBlock,
    up_1: WanResBlock,
    up_2: WanResBlock,
    up_3: WanUpsample2d,
    up_4: WanResBlock,
    up_5: WanResBlock,
    up_6: WanResBlock,
    up_7: WanUpsample2d,
    up_8: WanResBlock,
    up_9: WanResBlock,
    up_10: WanResBlock,
    up_11: WanUpsample2d,
    up_12: WanResBlock,
    up_13: WanResBlock,
    up_14: WanResBlock,
    head_norm: ChannelRmsNorm,
    head_conv: VaeConv2d,
    encoder: Option<encoder::Wan21VaeEncoder>,
    use_nhwc: bool,
    dtype: DType,
    device: Device,
}

impl Wan21VaeDecoder {
    pub fn from_safetensors(path: &Path, device: &Device, dtype: DType) -> Result<Self> {
        if !path.exists() {
            bail!("Wan2.1 VAE not found: {}", path.display());
        }
        let use_nhwc =
            anima_cuda_ops::cudnn_available() && device.is_cuda() && dtype == DType::BF16;
        if let Ok(file) = std::fs::File::open(path)
            // SAFETY: best-effort read-only mmap to trigger async OS page-cache prefetch.
            && let Ok(mmap) = unsafe { memmap2::MmapOptions::new().map(&file) }
        {
            anima_cuda_ops::madvise_willneed(&mmap);
        }
        // SAFETY: read-only memory mapping of local safetensors weights.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], dtype, device)? };
        let dec = vb.pp("decoder");
        let ups = dec.pp("upsamples");
        let encoder = encoder::Wan21VaeEncoder::from_var_builder(&vb).ok();

        Ok(Self {
            conv2: load_causal_conv_as_conv2d(vb.pp("conv2"), 16, 16, 1, 0, use_nhwc)?,
            dec_conv1: load_causal_conv_as_conv2d(dec.pp("conv1"), 16, 384, 3, 1, use_nhwc)?,
            mid_res1: WanResBlock::new(384, 384, dec.pp("middle.0"), use_nhwc)?,
            mid_attn: WanAttnBlock::new(384, dec.pp("middle.1"), use_nhwc)?,
            mid_res2: WanResBlock::new(384, 384, dec.pp("middle.2"), use_nhwc)?,
            up_0: WanResBlock::new(384, 384, ups.pp("0"), use_nhwc)?,
            up_1: WanResBlock::new(384, 384, ups.pp("1"), use_nhwc)?,
            up_2: WanResBlock::new(384, 384, ups.pp("2"), use_nhwc)?,
            up_3: WanUpsample2d::new(384, 192, ups.pp("3"), use_nhwc)?,
            up_4: WanResBlock::new(192, 384, ups.pp("4"), use_nhwc)?,
            up_5: WanResBlock::new(384, 384, ups.pp("5"), use_nhwc)?,
            up_6: WanResBlock::new(384, 384, ups.pp("6"), use_nhwc)?,
            up_7: WanUpsample2d::new(384, 192, ups.pp("7"), use_nhwc)?,
            up_8: WanResBlock::new(192, 192, ups.pp("8"), use_nhwc)?,
            up_9: WanResBlock::new(192, 192, ups.pp("9"), use_nhwc)?,
            up_10: WanResBlock::new(192, 192, ups.pp("10"), use_nhwc)?,
            up_11: WanUpsample2d::new(192, 96, ups.pp("11"), use_nhwc)?,
            up_12: WanResBlock::new(96, 96, ups.pp("12"), use_nhwc)?,
            up_13: WanResBlock::new(96, 96, ups.pp("13"), use_nhwc)?,
            up_14: WanResBlock::new(96, 96, ups.pp("14"), use_nhwc)?,
            head_norm: ChannelRmsNorm::new(96, dec.pp("head.0"), use_nhwc)?,
            head_conv: load_causal_conv_as_conv2d(dec.pp("head.2"), 96, 3, 3, 1, use_nhwc)?,
            encoder,
            use_nhwc,
            dtype,
            device: device.clone(),
        })
    }

    fn run_layers(&self, mut h: Tensor) -> candle_core::Result<Tensor> {
        h = self.conv2.forward(&h, None)?;
        h = self.dec_conv1.forward(&h, None)?;
        h = self.mid_res1.forward(&h)?;
        h = self.mid_attn.forward(&h)?;
        h = self.mid_res2.forward(&h)?;
        h = self.up_0.forward(&h)?;
        h = self.up_1.forward(&h)?;
        h = self.up_2.forward(&h)?;
        h = self.up_3.forward(&h)?;
        h = self.up_4.forward(&h)?;
        h = self.up_5.forward(&h)?;
        h = self.up_6.forward(&h)?;
        h = self.up_7.forward(&h)?;
        h = self.up_8.forward(&h)?;
        h = self.up_9.forward(&h)?;
        h = self.up_10.forward(&h)?;
        h = self.up_11.forward(&h)?;
        h = self.up_12.forward(&h)?;
        h = self.up_13.forward(&h)?;
        h = self.up_14.forward(&h)?;
        h = self.head_norm.forward_silu(&h, true)?;
        self.head_conv.forward(&h, None)
    }

    fn decode_raw_4d_nhwc(&self, z_4d: &Tensor) -> candle_core::Result<Tensor> {
        let h = z_4d
            .to_device(&self.device)?
            .to_dtype(self.dtype)?
            .permute([0, 2, 3, 1])?
            .contiguous()?;
        self.run_layers(h)
    }

    fn decode_raw_4d(&self, z_4d: &Tensor) -> candle_core::Result<Tensor> {
        if self.use_nhwc {
            return self
                .decode_raw_4d_nhwc(z_4d)?
                .permute([0, 3, 1, 2])?
                .contiguous();
        }
        let h = z_4d.to_device(&self.device)?.to_dtype(self.dtype)?;
        self.run_layers(h)
    }

    /// Fast GPU-postprocessed decode returning packed RGB `u8` pixels `[H * W * 3]`
    /// (transfers 3 MB instead of 12 MB F32 DtoH and skips CPU float conversion).
    pub fn decode_to_rgb_u8(
        &self,
        latent: &Tensor,
        tiling: Option<TilingConfig>,
    ) -> Result<(usize, usize, Vec<u8>)> {
        let z4 = match latent.rank() {
            5 => latent.squeeze(2)?,
            4 => latent.clone(),
            r => bail!("expected latent rank 4 or 5 for VAE decode, got {r}"),
        };
        if self.use_nhwc && anima_cuda_ops::cuda_available() && self.device.is_cuda() {
            if let Some(cfg) = tiling {
                let (_b, _c, lh, lw) = z4.dims4()?;
                let tile_lat = (cfg.tile_size / 8).max(16);
                if lh > tile_lat || lw > tile_lat {
                    let (accum, wsum) = self.decode_tiled_nhwc_accum(&z4, cfg)?;
                    return Ok(anima_cuda_ops::vae_accum_nhwc_f32_to_rgb_u8(&accum, &wsum)?);
                }
            }
            let rgb_nhwc = self.decode_raw_4d_nhwc(&z4)?;
            return Ok(anima_cuda_ops::vae_nhwc_to_rgb_u8(&rgb_nhwc)?);
        }
        let rgb_nchw = match tiling {
            Some(cfg) => self.decode_tiled(&z4, cfg)?,
            None => self.decode_raw_4d(&z4)?,
        };
        if anima_cuda_ops::cuda_available()
            && rgb_nchw.device().is_cuda()
            && rgb_nchw.dtype() == DType::BF16
        {
            return Ok(anima_cuda_ops::vae_nchw_to_rgb_u8(&rgb_nchw)?);
        }
        let (_b, _c, h, w) = rgb_nchw.dims4()?;
        let f32_vals = ((rgb_nchw
            .to_dtype(DType::F32)?
            .permute([0, 2, 3, 1])?
            .contiguous()?
            + 1.0)?
            * 0.5)?
            .clamp(0.0f32, 1.0f32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let bytes: Vec<u8> = f32_vals
            .into_iter()
            .map(|v| (v * 255.0).round() as u8)
            .collect();
        Ok((w, h, bytes))
    }

    /// Decode `[B, 16, H_lat, W_lat]` or `[B, 16, 1, H_lat, W_lat]` into `[B, H, W, 3]` in `[0, 1]`.
    pub fn decode_to_image(&self, latent: &Tensor, tiling: Option<TilingConfig>) -> Result<Tensor> {
        let z4 = match latent.rank() {
            5 => latent.squeeze(2)?,
            4 => latent.clone(),
            r => bail!("expected latent rank 4 or 5 for VAE decode, got {r}"),
        };

        if self.use_nhwc && anima_cuda_ops::cuda_available() && self.device.is_cuda() {
            if let Some(cfg) = tiling {
                let (_b, _c, lh, lw) = z4.dims4()?;
                let tile_lat = (cfg.tile_size / 8).max(16);
                if lh > tile_lat || lw > tile_lat {
                    let (accum, wsum) = self.decode_tiled_nhwc_accum(&z4, cfg)?;
                    anima_cuda_ops::vae_accum_nhwc_f32_to_image_f32_inplace(&accum, &wsum)?;
                    return Ok(accum);
                }
            }
            let rgb_nhwc = self.decode_raw_4d_nhwc(&z4)?.to_dtype(DType::F32)?;
            return Ok(((rgb_nhwc + 1.0)? * 0.5)?.clamp(0.0f32, 1.0f32)?);
        }

        let rgb_nchw = match tiling {
            Some(cfg) => self.decode_tiled(&z4, cfg)?,
            None => self.decode_raw_4d(&z4)?,
        };

        let out = rgb_nchw
            .to_dtype(DType::F32)?
            .permute([0, 2, 3, 1])?
            .contiguous()?;
        let out = ((out + 1.0)? * 0.5)?.clamp(0.0f32, 1.0f32)?;
        Ok(out)
    }
}

impl AutoEncoder for Wan21VaeDecoder {
    fn latent_channels(&self) -> usize {
        16
    }

    fn downscale_factor(&self) -> usize {
        8
    }

    fn encode(&self, image: &Tensor, tiling: Option<TilingConfig>) -> Result<Tensor> {
        let enc = self
            .encoder
            .as_ref()
            .context("VAE checkpoint does not contain encoder weights")?;
        enc.encode_image(image, tiling, &self.device, self.dtype)
    }

    fn decode(&self, latent: &Tensor, tiling: Option<TilingConfig>) -> Result<Tensor> {
        self.decode_to_image(latent, tiling)
    }

    fn decode_rgb_u8(
        &self,
        latent: &Tensor,
        tiling: Option<TilingConfig>,
    ) -> Result<(usize, usize, Vec<u8>)> {
        self.decode_to_rgb_u8(latent, tiling)
    }
}

impl WanResBlock {
    fn estimated_bytes(&self) -> usize {
        self.norm1.estimated_bytes()
            + self.conv1.estimated_bytes()
            + self.norm2.estimated_bytes()
            + self.conv2.estimated_bytes()
            + self
                .shortcut
                .as_ref()
                .map(|c| c.estimated_bytes())
                .unwrap_or(0)
    }

    fn move_to_device(&mut self, device: &Device) -> candle_core::Result<()> {
        self.norm1.move_to_device(device)?;
        self.conv1.move_to_device(device)?;
        self.norm2.move_to_device(device)?;
        self.conv2.move_to_device(device)?;
        if let Some(sc) = &mut self.shortcut {
            sc.move_to_device(device)?;
        }
        Ok(())
    }
}

impl Offloadable for Wan21VaeDecoder {
    fn name(&self) -> &str {
        "wan21-vae-decoder"
    }

    fn estimated_bytes(&self) -> usize {
        self.conv2.estimated_bytes()
            + self.dec_conv1.estimated_bytes()
            + self.mid_res1.estimated_bytes()
            + self.mid_attn.norm.estimated_bytes()
            + self.mid_attn.to_qkv.estimated_bytes()
            + self.mid_attn.proj.estimated_bytes()
            + self.mid_res2.estimated_bytes()
            + self.up_0.estimated_bytes()
            + self.up_1.estimated_bytes()
            + self.up_2.estimated_bytes()
            + self.up_3.conv.estimated_bytes()
            + self.up_4.estimated_bytes()
            + self.up_5.estimated_bytes()
            + self.up_6.estimated_bytes()
            + self.up_7.conv.estimated_bytes()
            + self.up_8.estimated_bytes()
            + self.up_9.estimated_bytes()
            + self.up_10.estimated_bytes()
            + self.up_11.conv.estimated_bytes()
            + self.up_12.estimated_bytes()
            + self.up_13.estimated_bytes()
            + self.up_14.estimated_bytes()
            + self.head_norm.estimated_bytes()
            + self.head_conv.estimated_bytes()
            + self
                .encoder
                .as_ref()
                .map(|e| e.estimated_bytes())
                .unwrap_or(0)
    }

    fn is_on_gpu(&self) -> bool {
        self.device.is_cuda()
    }

    fn move_to_device(&mut self, device: &Device) -> Result<()> {
        self.conv2.move_to_device(device)?;
        self.dec_conv1.move_to_device(device)?;
        self.mid_res1.move_to_device(device)?;
        self.mid_attn.norm.move_to_device(device)?;
        self.mid_attn.to_qkv.move_to_device(device)?;
        self.mid_attn.proj.move_to_device(device)?;
        self.mid_res2.move_to_device(device)?;
        self.up_0.move_to_device(device)?;
        self.up_1.move_to_device(device)?;
        self.up_2.move_to_device(device)?;
        self.up_3.conv.move_to_device(device)?;
        self.up_4.move_to_device(device)?;
        self.up_5.move_to_device(device)?;
        self.up_6.move_to_device(device)?;
        self.up_7.conv.move_to_device(device)?;
        self.up_8.move_to_device(device)?;
        self.up_9.move_to_device(device)?;
        self.up_10.move_to_device(device)?;
        self.up_11.conv.move_to_device(device)?;
        self.up_12.move_to_device(device)?;
        self.up_13.move_to_device(device)?;
        self.up_14.move_to_device(device)?;
        self.head_norm.move_to_device(device)?;
        self.head_conv.move_to_device(device)?;
        if let Some(enc) = &mut self.encoder {
            enc.move_to_device(device)?;
        }
        self.device = device.clone();
        Ok(())
    }
}
