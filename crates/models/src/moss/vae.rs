use std::path::Path;

use anima_core::{AutoEncoder, Offloadable, TilingConfig};
use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, GroupNorm, Linear, Module, VarBuilder};
use memmap2::MmapOptions;
use safetensors::SafeTensors;

const BN_EPS: f64 = 1e-4;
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
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.inner.forward(x)?)
    }
}

fn load_group_norm(vb: VarBuilder, channels: usize) -> Result<GroupNorm2D> {
    let weight = vb.get(channels, "weight")?;
    let bias = vb.get(channels, "bias")?;
    let inner = GroupNorm::new(weight.clone(), bias.clone(), channels, GN_GROUPS, GN_EPS)?;
    Ok(GroupNorm2D {
        inner,
        weight,
        bias,
        channels,
    })
}

fn load_linear_bias(vb: VarBuilder, out_dim: usize, in_dim: usize) -> Result<Linear> {
    let w = vb.get((out_dim, in_dim), "weight")?;
    let b = vb.get(out_dim, "bias").ok();
    Ok(Linear::new(w, b))
}

fn conv2d_to_device(c: &mut Conv2d, dev: &Device) -> Result<()> {
    let w = c.weight().to_device(dev)?;
    let b = c.bias().map(|b| b.to_device(dev)).transpose()?;
    *c = Conv2d::new(w, b, *c.config());
    Ok(())
}

fn linear_to_device(l: &mut Linear, dev: &Device) -> Result<()> {
    let w = l.weight().to_device(dev)?;
    let b = l.bias().map(|b| b.to_device(dev)).transpose()?;
    *l = Linear::new(w, b);
    Ok(())
}

fn gn_to_device(gn: &mut GroupNorm2D, dev: &Device) -> Result<()> {
    gn.weight = gn.weight.to_device(dev)?;
    gn.bias = gn.bias.to_device(dev)?;
    gn.inner = GroupNorm::new(
        gn.weight.clone(),
        gn.bias.clone(),
        gn.channels,
        GN_GROUPS,
        GN_EPS,
    )?;
    Ok(())
}

fn conv_bytes(c: &Conv2d) -> usize {
    let wb = c.weight().elem_count() * c.weight().dtype().size_in_bytes();
    let bb = c
        .bias()
        .map(|b| b.elem_count() * b.dtype().size_in_bytes())
        .unwrap_or(0);
    wb + bb
}

fn lin_bytes(l: &Linear) -> usize {
    let wb = l.weight().elem_count() * l.weight().dtype().size_in_bytes();
    let bb = l
        .bias()
        .map(|b| b.elem_count() * b.dtype().size_in_bytes())
        .unwrap_or(0);
    wb + bb
}

fn gn_bytes(gn: &GroupNorm2D) -> usize {
    gn.weight.elem_count() * gn.weight.dtype().size_in_bytes()
        + gn.bias.elem_count() * gn.bias.dtype().size_in_bytes()
}

fn tensor_bytes(t: &Tensor) -> usize {
    t.elem_count() * t.dtype().size_in_bytes()
}

#[derive(Debug, Clone)]
struct ResnetBlock2D {
    norm1: GroupNorm2D,
    conv1: Conv2d,
    norm2: GroupNorm2D,
    conv2: Conv2d,
    conv_shortcut: Option<Conv2d>,
}

impl ResnetBlock2D {
    fn load(vb: VarBuilder, in_c: usize, out_c: usize) -> Result<Self> {
        let norm1 = load_group_norm(vb.pp("norm1"), in_c)?;
        let conv1 = load_conv2d(vb.pp("conv1"), out_c, in_c, 3, 1, 1)?;
        let norm2 = load_group_norm(vb.pp("norm2"), out_c)?;
        let conv2 = load_conv2d(vb.pp("conv2"), out_c, out_c, 3, 1, 1)?;
        let conv_shortcut = if in_c != out_c {
            Some(load_conv2d(vb.pp("conv_shortcut"), out_c, in_c, 1, 0, 1)?)
        } else {
            None
        };
        Ok(Self {
            norm1,
            conv1,
            norm2,
            conv2,
            conv_shortcut,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.norm1.forward(x)?.silu()?;
        let h = self.conv1.forward(&h)?;
        let h = self.norm2.forward(&h)?.silu()?;
        let h = self.conv2.forward(&h)?;
        let skip = match &self.conv_shortcut {
            Some(sc) => sc.forward(x)?,
            None => x.clone(),
        };
        Ok((skip + h)?)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        gn_to_device(&mut self.norm1, dev)?;
        conv2d_to_device(&mut self.conv1, dev)?;
        gn_to_device(&mut self.norm2, dev)?;
        conv2d_to_device(&mut self.conv2, dev)?;
        if let Some(sc) = &mut self.conv_shortcut {
            conv2d_to_device(sc, dev)?;
        }
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        gn_bytes(&self.norm1)
            + conv_bytes(&self.conv1)
            + gn_bytes(&self.norm2)
            + conv_bytes(&self.conv2)
            + self.conv_shortcut.as_ref().map(conv_bytes).unwrap_or(0)
    }
}

#[derive(Debug, Clone)]
struct AttnBlock2D {
    group_norm: GroupNorm2D,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
    channels: usize,
}

impl AttnBlock2D {
    fn load(vb: VarBuilder, channels: usize) -> Result<Self> {
        Ok(Self {
            group_norm: load_group_norm(vb.pp("group_norm"), channels)?,
            to_q: load_linear_bias(vb.pp("to_q"), channels, channels)?,
            to_k: load_linear_bias(vb.pp("to_k"), channels, channels)?,
            to_v: load_linear_bias(vb.pp("to_v"), channels, channels)?,
            to_out: load_linear_bias(vb.pp("to_out.0"), channels, channels)?,
            channels,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let hw = h * w;
        let residual = x.clone();
        let normed = self.group_norm.forward(x)?;
        // [B, C, H, W] -> [B, H*W, C]
        let seq = normed
            .reshape((b, c, hw))?
            .permute([0, 2, 1])?
            .contiguous()?;
        let q = self.to_q.forward(&seq)?;
        let k = self.to_k.forward(&seq)?;
        let v = self.to_v.forward(&seq)?;

        let q = q.reshape((b, hw, 1, c))?;
        let k = k.reshape((b, hw, 1, c))?;
        let v = v.reshape((b, hw, 1, c))?;
        let scale = 1.0f64 / (self.channels as f64).sqrt();

        // Single-head attention in F32 for numerical stability across BF16/F16/F32.
        let q32 = q
            .permute([0, 2, 1, 3])?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let k32 = k
            .permute([0, 2, 1, 3])?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let v32 = v
            .permute([0, 2, 1, 3])?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let attn = (q32.matmul(&k32.t()?)? * scale)?;
        let probs = candle_nn::ops::softmax_last_dim(&attn)?;
        let out = probs
            .matmul(&v32)?
            .permute([0, 2, 1, 3])?
            .contiguous()?
            .reshape((b, hw, c))?
            .to_dtype(x.dtype())?;
        let out = self.to_out.forward(&out)?;
        let out = out
            .permute([0, 2, 1])?
            .contiguous()?
            .reshape((b, c, h, w))?;
        Ok((residual + out)?)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        gn_to_device(&mut self.group_norm, dev)?;
        linear_to_device(&mut self.to_q, dev)?;
        linear_to_device(&mut self.to_k, dev)?;
        linear_to_device(&mut self.to_v, dev)?;
        linear_to_device(&mut self.to_out, dev)?;
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        gn_bytes(&self.group_norm)
            + lin_bytes(&self.to_q)
            + lin_bytes(&self.to_k)
            + lin_bytes(&self.to_v)
            + lin_bytes(&self.to_out)
    }
}

#[derive(Debug, Clone)]
struct MidBlock2D {
    res0: ResnetBlock2D,
    attn: AttnBlock2D,
    res1: ResnetBlock2D,
}

impl MidBlock2D {
    fn load(vb: VarBuilder, channels: usize) -> Result<Self> {
        Ok(Self {
            res0: ResnetBlock2D::load(vb.pp("resnets.0"), channels, channels)?,
            attn: AttnBlock2D::load(vb.pp("attentions.0"), channels)?,
            res1: ResnetBlock2D::load(vb.pp("resnets.1"), channels, channels)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.res0.forward(x)?;
        let h = self.attn.forward(&h)?;
        self.res1.forward(&h)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.res0.move_to_device(dev)?;
        self.attn.move_to_device(dev)?;
        self.res1.move_to_device(dev)
    }

    fn estimated_bytes(&self) -> usize {
        self.res0.estimated_bytes() + self.attn.estimated_bytes() + self.res1.estimated_bytes()
    }
}

#[derive(Debug, Clone)]
struct DownBlock2D {
    resnets: Vec<ResnetBlock2D>,
    downsample: Option<Conv2d>,
}

impl DownBlock2D {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        for res in &self.resnets {
            h = res.forward(&h)?;
        }
        if let Some(ds) = &self.downsample {
            // Diffusers Downsample2D asymmetric pad: (left=0, right=1, top=0, bottom=1)
            let h_pad = h.pad_with_zeros(2, 0, 1)?.pad_with_zeros(3, 0, 1)?;
            h = ds.forward(&h_pad)?;
        }
        Ok(h)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        for res in &mut self.resnets {
            res.move_to_device(dev)?;
        }
        if let Some(ds) = &mut self.downsample {
            conv2d_to_device(ds, dev)?;
        }
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        let rb: usize = self
            .resnets
            .iter()
            .map(ResnetBlock2D::estimated_bytes)
            .sum();
        rb + self.downsample.as_ref().map(conv_bytes).unwrap_or(0)
    }
}

#[derive(Debug, Clone)]
struct UpBlock2D {
    resnets: Vec<ResnetBlock2D>,
    upsample: Option<Conv2d>,
}

impl UpBlock2D {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        for res in &self.resnets {
            h = res.forward(&h)?;
        }
        if let Some(us) = &self.upsample {
            let (_b, _c, hh, ww) = h.dims4()?;
            let up = h.upsample_nearest2d(hh * 2, ww * 2)?;
            h = us.forward(&up)?;
        }
        Ok(h)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        for res in &mut self.resnets {
            res.move_to_device(dev)?;
        }
        if let Some(us) = &mut self.upsample {
            conv2d_to_device(us, dev)?;
        }
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        let rb: usize = self
            .resnets
            .iter()
            .map(ResnetBlock2D::estimated_bytes)
            .sum();
        rb + self.upsample.as_ref().map(conv_bytes).unwrap_or(0)
    }
}

fn infer_block_count(st: &SafeTensors<'_>, prefix: &str) -> usize {
    let mut i = 0usize;
    loop {
        let key = format!("{prefix}.{i}.resnets.0.conv1.weight");
        if st.tensor(&key).is_ok() {
            i += 1;
        } else {
            break;
        }
    }
    i
}

fn infer_resnet_count(st: &SafeTensors<'_>, prefix: &str) -> usize {
    let mut i = 0usize;
    loop {
        let key = format!("{prefix}.resnets.{i}.conv1.weight");
        if st.tensor(&key).is_ok() {
            i += 1;
        } else {
            break;
        }
    }
    i
}

/// FLUX.2 / MOSS-Image 32-base-channel (128 patchified) 2D AutoencoderKL with BatchNorm latent stats.
#[derive(Debug, Clone)]
pub struct Flux2Vae {
    bn_mean: Tensor,
    bn_std: Tensor,
    quant_conv: Conv2d,
    post_quant_conv: Conv2d,
    // Encoder
    enc_conv_in: Conv2d,
    enc_down_blocks: Vec<DownBlock2D>,
    enc_mid_block: MidBlock2D,
    enc_norm_out: GroupNorm2D,
    enc_conv_out: Conv2d,
    // Decoder
    dec_conv_in: Conv2d,
    dec_mid_block: MidBlock2D,
    dec_up_blocks: Vec<UpBlock2D>,
    dec_norm_out: GroupNorm2D,
    dec_conv_out: Conv2d,
    compute_dtype: DType,
    on_gpu: bool,
}

fn tile_feather_weight(
    pos: usize,
    len: usize,
    start: usize,
    end: usize,
    limit: usize,
    ov_px: usize,
) -> f32 {
    if start > 0 && pos < ov_px {
        (pos as f32 + 0.5) / ov_px as f32
    } else if end < limit && pos >= len.saturating_sub(ov_px) {
        ((len - pos) as f32 - 0.5).max(0.0) / ov_px as f32
    } else {
        1.0
    }
}

#[allow(clippy::too_many_arguments)]
fn blend_tile_into_acc(
    acc: &mut [f32],
    weight: &mut [f32],
    vals: &[f32],
    b: usize,
    out_h: usize,
    out_w: usize,
    ys: usize,
    y1: usize,
    xs: usize,
    x1: usize,
    h: usize,
    w: usize,
    overlap: usize,
) {
    let th = (y1 - ys) * 16;
    let tw = (x1 - xs) * 16;
    let oy = ys * 16;
    let ox = xs * 16;
    let ov_px = overlap * 16;
    for bi in 0..b {
        for ty in 0..th {
            let wy = tile_feather_weight(ty, th, ys, y1, h, ov_px);
            for tx in 0..tw {
                let wx = tile_feather_weight(tx, tw, xs, x1, w, ov_px);
                let wt = (wy * wx).max(1e-4);
                let dst_px = (oy + ty) * out_w + (ox + tx);
                if bi == 0 {
                    weight[dst_px] += wt;
                }
                let src_idx = ((bi * th + ty) * tw + tx) * 3;
                let dst_idx = (bi * out_h * out_w + dst_px) * 3;
                acc[dst_idx] += vals[src_idx] * wt;
                acc[dst_idx + 1] += vals[src_idx + 1] * wt;
                acc[dst_idx + 2] += vals[src_idx + 2] * wt;
            }
        }
    }
}

impl Flux2Vae {
    pub fn load(path: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let file = std::fs::File::open(path)
            .with_context(|| format!("failed to open Flux2 VAE {}", path.display()))?;
        // SAFETY: read-only memory map of local safetensors file.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let st = SafeTensors::deserialize(&mmap)
            .with_context(|| format!("failed to parse Flux2 VAE {}", path.display()))?;

        // Infer base dimensions from checkpoint shapes (supports both flux2-vae_small and full flux2-vae).
        let dec_in_w = st.tensor("decoder.conv_in.weight")?;
        let dec_top_c = dec_in_w.shape()[0];
        let z_channels = dec_in_w.shape()[1];
        let dec_out_norm_w = st.tensor("decoder.conv_norm_out.weight")?;
        let dec_bot_c = dec_out_norm_w.shape()[0];

        let enc_in_w = st.tensor("encoder.conv_in.weight")?;
        let enc_bot_c = enc_in_w.shape()[0];
        let enc_mid_w = st.tensor("encoder.mid_block.resnets.0.conv1.weight")?;
        let enc_top_c = enc_mid_w.shape()[0];

        let n_down = infer_block_count(&st, "encoder.down_blocks");
        let n_up = infer_block_count(&st, "decoder.up_blocks");
        if n_down == 0 || n_up == 0 {
            bail!("invalid Flux2 VAE block counts: down={n_down}, up={n_up}");
        }

        // Load tensors as target compute dtype (use F32 for BN stats for stability).
        let mut tensors = std::collections::HashMap::with_capacity(st.len());
        for name in st.names() {
            if name == "bn.num_batches_tracked" {
                continue;
            }
            let view = st.tensor(name)?;
            let dt = if name.starts_with("bn.") {
                DType::F32
            } else {
                dtype
            };
            tensors.insert(
                name.to_string(),
                crate::common::view_to_tensor(&view, device, dt)?,
            );
        }
        let bn_mean_raw = tensors
            .remove("bn.running_mean")
            .context("missing bn.running_mean")?;
        let bn_var_raw = tensors
            .remove("bn.running_var")
            .context("missing bn.running_var")?;
        let vb = VarBuilder::from_tensors(tensors, dtype, device);
        let bn_mean = bn_mean_raw.reshape((1, z_channels * 4, 1, 1))?;
        let bn_std = (bn_var_raw + BN_EPS)?
            .sqrt()?
            .reshape((1, z_channels * 4, 1, 1))?;

        let quant_conv = load_conv2d(vb.pp("quant_conv"), z_channels * 2, z_channels * 2, 1, 0, 1)?;
        let post_quant_conv =
            load_conv2d(vb.pp("post_quant_conv"), z_channels, z_channels, 1, 0, 1)?;

        // Build encoder from tensor shapes.
        let enc_conv_in = load_conv2d(vb.pp("encoder.conv_in"), enc_bot_c, 3, 3, 1, 1)?;
        let mut enc_down_blocks = Vec::with_capacity(n_down);
        let mut cur_c = enc_bot_c;
        for i in 0..n_down {
            let pfx = format!("encoder.down_blocks.{i}");
            let n_res = infer_resnet_count(&st, &pfx);
            let mut resnets = Vec::with_capacity(n_res);
            for r in 0..n_res {
                let w_view = st.tensor(&format!("{pfx}.resnets.{r}.conv1.weight"))?;
                let w_shape = w_view.shape();
                let out_c = w_shape[0];
                let in_c = w_shape[1];
                resnets.push(ResnetBlock2D::load(
                    vb.pp(format!("{pfx}.resnets.{r}")),
                    in_c,
                    out_c,
                )?);
                cur_c = out_c;
            }
            let downsample = if st
                .tensor(&format!("{pfx}.downsamplers.0.conv.weight"))
                .is_ok()
            {
                Some(load_conv2d(
                    vb.pp(format!("{pfx}.downsamplers.0.conv")),
                    cur_c,
                    cur_c,
                    3,
                    0,
                    2,
                )?)
            } else {
                None
            };
            enc_down_blocks.push(DownBlock2D {
                resnets,
                downsample,
            });
        }
        let enc_mid_block = MidBlock2D::load(vb.pp("encoder.mid_block"), enc_top_c)?;
        let enc_norm_out = load_group_norm(vb.pp("encoder.conv_norm_out"), enc_top_c)?;
        let enc_conv_out = load_conv2d(
            vb.pp("encoder.conv_out"),
            z_channels * 2,
            enc_top_c,
            3,
            1,
            1,
        )?;

        // Build decoder from tensor shapes.
        let dec_conv_in = load_conv2d(vb.pp("decoder.conv_in"), dec_top_c, z_channels, 3, 1, 1)?;
        let dec_mid_block = MidBlock2D::load(vb.pp("decoder.mid_block"), dec_top_c)?;
        let mut dec_up_blocks = Vec::with_capacity(n_up);
        let mut cur_dec_c = dec_top_c;
        for i in 0..n_up {
            let pfx = format!("decoder.up_blocks.{i}");
            let n_res = infer_resnet_count(&st, &pfx);
            let mut resnets = Vec::with_capacity(n_res);
            for r in 0..n_res {
                let w_view = st.tensor(&format!("{pfx}.resnets.{r}.conv1.weight"))?;
                let w_shape = w_view.shape();
                let out_c = w_shape[0];
                let in_c = w_shape[1];
                resnets.push(ResnetBlock2D::load(
                    vb.pp(format!("{pfx}.resnets.{r}")),
                    in_c,
                    out_c,
                )?);
                cur_dec_c = out_c;
            }
            let upsample = if st
                .tensor(&format!("{pfx}.upsamplers.0.conv.weight"))
                .is_ok()
            {
                Some(load_conv2d(
                    vb.pp(format!("{pfx}.upsamplers.0.conv")),
                    cur_dec_c,
                    cur_dec_c,
                    3,
                    1,
                    1,
                )?)
            } else {
                None
            };
            dec_up_blocks.push(UpBlock2D { resnets, upsample });
        }
        let dec_norm_out = load_group_norm(vb.pp("decoder.conv_norm_out"), dec_bot_c)?;
        let dec_conv_out = load_conv2d(vb.pp("decoder.conv_out"), 3, dec_bot_c, 3, 1, 1)?;

        Ok(Self {
            bn_mean,
            bn_std,
            quant_conv,
            post_quant_conv,
            enc_conv_in,
            enc_down_blocks,
            enc_mid_block,
            enc_norm_out,
            enc_conv_out,
            dec_conv_in,
            dec_mid_block,
            dec_up_blocks,
            dec_norm_out,
            dec_conv_out,
            compute_dtype: dtype,
            on_gpu: device.is_cuda(),
        })
    }

    fn decode_raw(&self, z_patchified: &Tensor) -> Result<Tensor> {
        let z = z_patchified.to_dtype(self.compute_dtype)?;
        let (b, c_patch, h, w) = z.dims4()?;
        if c_patch != 128 {
            bail!("Flux2Vae::decode expected 128 latent channels, got {c_patch}");
        }
        // Denormalize with BN stats in F32 for precision.
        let z32 = z.to_dtype(DType::F32)?;
        let z_denorm = z32
            .broadcast_mul(&self.bn_std)?
            .broadcast_add(&self.bn_mean)?
            .to_dtype(self.compute_dtype)?;
        // Unpatchify: [B, 32, 2, 2, H, W] -> permute(0, 1, 4, 2, 5, 3) -> [B, 32, 2*H, 2*W]
        let z_un = z_denorm
            .reshape((b, 32, 2, 2, h, w))?
            .permute([0, 1, 4, 2, 5, 3])?
            .contiguous()?
            .reshape((b, 32, h * 2, w * 2))?;

        let mut h = self.post_quant_conv.forward(&z_un)?;
        h = self.dec_conv_in.forward(&h)?;
        h = self.dec_mid_block.forward(&h)?;
        for up in &self.dec_up_blocks {
            h = up.forward(&h)?;
        }
        h = self.dec_norm_out.forward(&h)?.silu()?;
        let rgb = self.dec_conv_out.forward(&h)?;
        // [-1, 1] -> [0, 1], [B, 3, H, W] -> [B, H, W, 3]
        let rgb = ((rgb + 1.0)? * 0.5)?.clamp(0.0f32, 1.0f32)?;
        Ok(rgb.permute([0, 2, 3, 1])?.contiguous()?)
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
        // [0, 1] -> [-1, 1]
        let mut h = ((x * 2.0)? - 1.0)?;
        h = self.enc_conv_in.forward(&h)?;
        for down in &self.enc_down_blocks {
            h = down.forward(&h)?;
        }
        h = self.enc_mid_block.forward(&h)?;
        h = self.enc_norm_out.forward(&h)?.silu()?;
        h = self.enc_conv_out.forward(&h)?;
        let moments = self.quant_conv.forward(&h)?;
        // Diagonal Gaussian posterior mode (mean)
        let mean = moments.narrow(1, 0, 32)?;
        let (b, c, hh, ww) = mean.dims4()?;
        // Patchify: [B, 32, H/2, 2, W/2, 2] -> permute(0, 1, 3, 5, 2, 4) -> [B, 128, H/2, W/2]
        let z_patch = mean
            .reshape((b, c, hh / 2, 2, ww / 2, 2))?
            .permute([0, 1, 3, 5, 2, 4])?
            .contiguous()?
            .reshape((b, c * 4, hh / 2, ww / 2))?;
        let z32 = z_patch.to_dtype(DType::F32)?;
        let z_norm = z32
            .broadcast_sub(&self.bn_mean)?
            .broadcast_div(&self.bn_std)?;
        Ok(z_norm.to_dtype(self.compute_dtype)?)
    }

    fn decode_tiled(&self, z: &Tensor, tiling: TilingConfig) -> Result<Tensor> {
        let (b, _c, h, w) = z.dims4()?;
        let tile = (tiling.tile_size / 16).max(8);
        let overlap = (tiling.overlap / 16).min(tile / 4);
        if h <= tile && w <= tile {
            return self.decode_raw(z);
        }
        let step = tile - overlap;
        let out_h = h * 16;
        let out_w = w * 16;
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
                let tile_rgb = self
                    .decode_raw(&tile_z)?
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?;
                let vals = tile_rgb.flatten_all()?.to_vec1::<f32>()?;
                blend_tile_into_acc(
                    &mut acc,
                    &mut weight,
                    &vals,
                    b,
                    out_h,
                    out_w,
                    ys,
                    y1,
                    xs,
                    x1,
                    h,
                    w,
                    overlap,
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
            for (px, &wt_sum) in weight.iter().enumerate().take(out_h * out_w) {
                let inv = 1.0 / wt_sum.max(1e-6);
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

impl AutoEncoder for Flux2Vae {
    fn latent_channels(&self) -> usize {
        128
    }

    fn downscale_factor(&self) -> usize {
        16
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

impl Offloadable for Flux2Vae {
    fn name(&self) -> &str {
        "flux2-vae"
    }

    fn estimated_bytes(&self) -> usize {
        let enc_down: usize = self
            .enc_down_blocks
            .iter()
            .map(DownBlock2D::estimated_bytes)
            .sum();
        let dec_up: usize = self
            .dec_up_blocks
            .iter()
            .map(UpBlock2D::estimated_bytes)
            .sum();
        tensor_bytes(&self.bn_mean)
            + tensor_bytes(&self.bn_std)
            + conv_bytes(&self.quant_conv)
            + conv_bytes(&self.post_quant_conv)
            + conv_bytes(&self.enc_conv_in)
            + enc_down
            + self.enc_mid_block.estimated_bytes()
            + gn_bytes(&self.enc_norm_out)
            + conv_bytes(&self.enc_conv_out)
            + conv_bytes(&self.dec_conv_in)
            + self.dec_mid_block.estimated_bytes()
            + dec_up
            + gn_bytes(&self.dec_norm_out)
            + conv_bytes(&self.dec_conv_out)
    }

    fn is_on_gpu(&self) -> bool {
        self.on_gpu
    }

    fn move_to_device(&mut self, device: &Device) -> Result<()> {
        self.bn_mean = self.bn_mean.to_device(device)?;
        self.bn_std = self.bn_std.to_device(device)?;
        conv2d_to_device(&mut self.quant_conv, device)?;
        conv2d_to_device(&mut self.post_quant_conv, device)?;
        conv2d_to_device(&mut self.enc_conv_in, device)?;
        for d in &mut self.enc_down_blocks {
            d.move_to_device(device)?;
        }
        self.enc_mid_block.move_to_device(device)?;
        gn_to_device(&mut self.enc_norm_out, device)?;
        conv2d_to_device(&mut self.enc_conv_out, device)?;
        conv2d_to_device(&mut self.dec_conv_in, device)?;
        self.dec_mid_block.move_to_device(device)?;
        for u in &mut self.dec_up_blocks {
            u.move_to_device(device)?;
        }
        gn_to_device(&mut self.dec_norm_out, device)?;
        conv2d_to_device(&mut self.dec_conv_out, device)?;
        self.on_gpu = device.is_cuda();
        Ok(())
    }
}
