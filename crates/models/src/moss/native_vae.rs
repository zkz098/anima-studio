use std::fs::File;
use std::path::Path;

use anima_core::TilingConfig;
use anima_core::native::{NativeAutoEncoder, NativeOffloadable};
use anima_tensor::{DType, Device, Shape, Tensor, VarPrefix, WeightStore, from_safetensors_dtype};
use anyhow::{Context, Result, bail};
use foldhash::HashMap as FastMap;
use memmap2::MmapOptions;
use safetensors::SafeTensors;

use crate::common::native::vae::native_upsample_2x_nhwc;
use crate::common::native::{NativeLinearLayer, NativeVaeConv2d, NativeVaeGroupNorm};

const GN_GROUPS: usize = 32;
const GN_EPS: f32 = 1e-6;
const BN_EPS: f32 = 1e-4;

#[derive(Clone)]
struct NativeFlux2ResnetBlock {
    norm1: NativeVaeGroupNorm,
    conv1: NativeVaeConv2d,
    norm2: NativeVaeGroupNorm,
    conv2: NativeVaeConv2d,
    conv_shortcut: Option<NativeVaeConv2d>,
}

impl NativeFlux2ResnetBlock {
    fn load(vb: &VarPrefix, in_c: usize, out_c: usize) -> Result<Self> {
        let norm1 = NativeVaeGroupNorm::load(&vb.pp("norm1"), GN_GROUPS, in_c, GN_EPS)?;
        let conv1 = NativeVaeConv2d::load(&vb.pp("conv1"), out_c, in_c, 3, 1)?;
        let norm2 = NativeVaeGroupNorm::load(&vb.pp("norm2"), GN_GROUPS, out_c, GN_EPS)?;
        let conv2 = NativeVaeConv2d::load(&vb.pp("conv2"), out_c, out_c, 3, 1)?;
        let conv_shortcut = if in_c != out_c {
            Some(NativeVaeConv2d::load(
                &vb.pp("conv_shortcut"),
                out_c,
                in_c,
                1,
                0,
            )?)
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
        let h = self.conv1.forward(&self.norm1.forward(x, true)?, None)?;
        let h = self.norm2.forward(&h, true)?;
        let skip = match &self.conv_shortcut {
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
        if let Some(sc) = &mut self.conv_shortcut {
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
                .conv_shortcut
                .as_ref()
                .map(NativeVaeConv2d::estimated_bytes)
                .unwrap_or(0)
    }
}

#[derive(Clone)]
struct NativeFlux2AttnBlock {
    group_norm: NativeVaeGroupNorm,
    to_q: NativeLinearLayer,
    to_k: NativeLinearLayer,
    to_v: NativeLinearLayer,
    to_out: NativeLinearLayer,
    channels: usize,
}

impl NativeFlux2AttnBlock {
    fn load(vb: &VarPrefix, channels: usize) -> Result<Self> {
        Ok(Self {
            group_norm: NativeVaeGroupNorm::load(
                &vb.pp("group_norm"),
                GN_GROUPS,
                channels,
                GN_EPS,
            )?,
            to_q: NativeLinearLayer::load_dense(&vb.pp("to_q"), channels, channels, true)?,
            to_k: NativeLinearLayer::load_dense(&vb.pp("to_k"), channels, channels, true)?,
            to_v: NativeLinearLayer::load_dense(&vb.pp("to_v"), channels, channels, true)?,
            to_out: NativeLinearLayer::load_dense(&vb.pp("to_out.0"), channels, channels, true)?,
            channels,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, h, w, c) = x.dims4()?;
        let hw = h * w;
        let normed = self.group_norm.forward(x, false)?;
        let seq = normed.reshape((b, hw, c))?;
        let q = self.to_q.forward(&seq)?.to_dtype(DType::F32)?;
        let k = self.to_k.forward(&seq)?.to_dtype(DType::F32)?;
        let v = self.to_v.forward(&seq)?.to_dtype(DType::F32)?;
        let scale = 1.0f32 / (self.channels as f32).sqrt();
        let kt = k.transpose(1, 2)?.contiguous()?;
        let attn = q.matmul(&kt)?.affine(scale, 0.0)?;
        let probs = attn.softmax_last_dim()?;
        let out = probs.matmul(&v)?.to_dtype(x.dtype())?;
        let out = self.to_out.forward(&out)?.reshape((b, h, w, c))?;
        Ok(x.add(&out)?)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.group_norm.move_to_device(dev)?;
        self.to_q.move_to_device(dev)?;
        self.to_k.move_to_device(dev)?;
        self.to_v.move_to_device(dev)?;
        self.to_out.move_to_device(dev)
    }

    fn estimated_bytes(&self) -> usize {
        self.group_norm.estimated_bytes()
            + self.to_q.estimated_bytes()
            + self.to_k.estimated_bytes()
            + self.to_v.estimated_bytes()
            + self.to_out.estimated_bytes()
    }
}

#[derive(Clone)]
struct NativeFlux2MidBlock {
    res0: NativeFlux2ResnetBlock,
    attn: NativeFlux2AttnBlock,
    res1: NativeFlux2ResnetBlock,
}

impl NativeFlux2MidBlock {
    fn load(vb: &VarPrefix, channels: usize) -> Result<Self> {
        Ok(Self {
            res0: NativeFlux2ResnetBlock::load(&vb.pp("resnets.0"), channels, channels)?,
            attn: NativeFlux2AttnBlock::load(&vb.pp("attentions.0"), channels)?,
            res1: NativeFlux2ResnetBlock::load(&vb.pp("resnets.1"), channels, channels)?,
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

#[derive(Clone)]
struct NativeFlux2UpBlock {
    resnets: Vec<NativeFlux2ResnetBlock>,
    upsample: Option<NativeVaeConv2d>,
}

impl NativeFlux2UpBlock {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        for res in &self.resnets {
            h = res.forward(&h)?;
        }
        if let Some(us) = &self.upsample {
            let up = native_upsample_2x_nhwc(&h)?;
            h = us.forward(&up, None)?;
        }
        Ok(h)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        for res in &mut self.resnets {
            res.move_to_device(dev)?;
        }
        if let Some(us) = &mut self.upsample {
            us.move_to_device(dev)?;
        }
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        self.resnets
            .iter()
            .map(NativeFlux2ResnetBlock::estimated_bytes)
            .sum::<usize>()
            + self
                .upsample
                .as_ref()
                .map(NativeVaeConv2d::estimated_bytes)
                .unwrap_or(0)
    }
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

/// Zero-Candle FLUX.2 / MOSS-Image 32-base-channel (128 patchified) NHWC BF16 VAE decoder
/// running 100% on `anima-tensor` + `anima_cuda_ops::native`.
pub struct NativeFlux2VaeDecoder {
    bn_mean: Tensor,
    bn_std: Tensor,
    z_channels: usize,
    post_quant_conv: NativeVaeConv2d,
    dec_conv_in: NativeVaeConv2d,
    dec_mid_block: NativeFlux2MidBlock,
    dec_up_blocks: Vec<NativeFlux2UpBlock>,
    dec_norm_out: NativeVaeGroupNorm,
    dec_conv_out: NativeVaeConv2d,
    compute_dtype: DType,
    on_gpu: bool,
}

impl NativeFlux2VaeDecoder {
    pub fn from_var_prefix(vb: &VarPrefix, dtype: DType) -> Result<Self> {
        let dec_in_w = vb.pp("decoder.conv_in").get_raw("weight")?;
        let (dec_top_c, z_channels, _, _) = dec_in_w.dims4()?;
        let dec_bot_c = vb.pp("decoder.conv_norm_out").get_raw("weight")?.dims1()?;

        let bn_mean_raw = vb.get_raw("bn.running_mean")?.to_dtype(DType::F32)?;
        let bn_var_raw = vb.get_raw("bn.running_var")?.to_dtype(DType::F32)?;
        let on_gpu = bn_mean_raw.device().is_cuda();
        let bn_mean = bn_mean_raw.reshape((1, z_channels * 4, 1, 1))?;
        let bn_std = bn_var_raw
            .affine(1.0, BN_EPS)?
            .sqrt()?
            .reshape((1, z_channels * 4, 1, 1))?;

        let post_quant_conv =
            NativeVaeConv2d::load(&vb.pp("post_quant_conv"), z_channels, z_channels, 1, 0)?;
        let dec_conv_in =
            NativeVaeConv2d::load(&vb.pp("decoder.conv_in"), dec_top_c, z_channels, 3, 1)?;
        let dec_mid_block = NativeFlux2MidBlock::load(&vb.pp("decoder.mid_block"), dec_top_c)?;

        let mut dec_up_blocks = Vec::new();
        let mut cur_c = dec_top_c;
        let mut i = 0usize;
        while vb
            .pp(format!("decoder.up_blocks.{i}.resnets.0.conv1"))
            .contains_tensor("weight")
        {
            let pfx = format!("decoder.up_blocks.{i}");
            let mut resnets = Vec::new();
            let mut r = 0usize;
            while vb
                .pp(format!("{pfx}.resnets.{r}.conv1"))
                .contains_tensor("weight")
            {
                let r_vb = vb.pp(format!("{pfx}.resnets.{r}"));
                let (out_c, in_c, _, _) = r_vb.pp("conv1").get_raw("weight")?.dims4()?;
                resnets.push(NativeFlux2ResnetBlock::load(&r_vb, in_c, out_c)?);
                cur_c = out_c;
                r += 1;
            }
            let us_vb = vb.pp(format!("{pfx}.upsamplers.0.conv"));
            let upsample = if us_vb.contains_tensor("weight") {
                Some(NativeVaeConv2d::load(&us_vb, cur_c, cur_c, 3, 1)?)
            } else {
                None
            };
            dec_up_blocks.push(NativeFlux2UpBlock { resnets, upsample });
            i += 1;
        }
        if dec_up_blocks.is_empty() {
            bail!("invalid Flux2 VAE decoder: zero up_blocks");
        }

        let dec_norm_out = NativeVaeGroupNorm::load(
            &vb.pp("decoder.conv_norm_out"),
            GN_GROUPS,
            dec_bot_c,
            GN_EPS,
        )?;
        let dec_conv_out = NativeVaeConv2d::load(&vb.pp("decoder.conv_out"), 3, dec_bot_c, 3, 1)?;

        Ok(Self {
            bn_mean,
            bn_std,
            z_channels,
            post_quant_conv,
            dec_conv_in,
            dec_mid_block,
            dec_up_blocks,
            dec_norm_out,
            dec_conv_out,
            compute_dtype: dtype,
            on_gpu,
        })
    }

    pub fn load(path: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open Flux2 VAE {}", path.display()))?;
        // SAFETY: read-only memory map of local safetensors file.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let st = SafeTensors::deserialize(&mmap)
            .with_context(|| format!("failed to parse Flux2 VAE {}", path.display()))?;

        let mut tensors: FastMap<String, Tensor> =
            FastMap::with_capacity_and_hasher(st.len(), Default::default());
        for name in st.names() {
            if name == "bn.num_batches_tracked"
                || name.starts_with("encoder.")
                || name.starts_with("quant_conv.")
            {
                continue;
            }
            let view = st.tensor(name)?;
            let src_dt = from_safetensors_dtype(view.dtype())?;
            let shape = Shape::from(view.shape());
            let mut t = Tensor::from_bytes(view.data().to_vec(), shape, src_dt, &Device::Cpu)?;
            let target_dt = if name.starts_with("bn.") {
                DType::F32
            } else {
                dtype
            };
            if t.dtype() != target_dt {
                t = t.to_dtype(target_dt)?;
            }
            let t = t.to_device(device)?;
            tensors.insert(name.to_string(), t);
        }
        let store = std::sync::Arc::new(WeightStore::from_tensors(tensors, dtype, device));
        Self::from_var_prefix(&store.var_prefix(), dtype)
    }

    /// Decode patchified NCHW latent `[B, z_channels*4, H, W]` -> NHWC RGB `[B, H*16, W*16, 3]` in `[0, 1]`.
    pub fn decode_raw(&self, z_patchified: &Tensor) -> Result<Tensor> {
        let z = z_patchified.to_dtype(self.compute_dtype)?;
        let (b, c_patch, h, w) = z.dims4()?;
        let expected = self.z_channels * 4;
        if c_patch != expected {
            bail!("NativeFlux2VaeDecoder expected {expected} latent channels, got {c_patch}");
        }
        let z32 = z.to_dtype(DType::F32)?;
        let z_denorm = z32
            .broadcast_mul(&self.bn_std)?
            .broadcast_add(&self.bn_mean)?
            .to_dtype(self.compute_dtype)?;
        let z_un = z_denorm
            .reshape([b, self.z_channels, 2, 2, h, w])?
            .permute(&[0, 1, 4, 2, 5, 3])?
            .contiguous()?
            .reshape((b, self.z_channels, h * 2, w * 2))?;
        let z_in = z_un.permute(&[0, 2, 3, 1])?.contiguous()?;

        let mut cur = self.post_quant_conv.forward(&z_in, None)?;
        cur = self.dec_conv_in.forward(&cur, None)?;
        cur = self.dec_mid_block.forward(&cur)?;
        for up in &self.dec_up_blocks {
            cur = up.forward(&cur)?;
        }
        cur = self.dec_norm_out.forward(&cur, true)?;
        let rgb = self.dec_conv_out.forward(&cur, None)?;
        Ok(rgb.affine(0.5, 0.5)?.clamp(0.0, 1.0)?)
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
                let tile_z = z
                    .narrow(2, ys, y1 - ys)?
                    .narrow(3, xs, x1 - xs)?
                    .contiguous()?;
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
        Ok(Tensor::from_slice(&acc, (b, out_h, out_w, 3), &z.device())?
            .to_dtype(self.compute_dtype)?)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.bn_mean = self.bn_mean.to_device(dev)?;
        self.bn_std = self.bn_std.to_device(dev)?;
        self.post_quant_conv.move_to_device(dev)?;
        self.dec_conv_in.move_to_device(dev)?;
        self.dec_mid_block.move_to_device(dev)?;
        for up in &mut self.dec_up_blocks {
            up.move_to_device(dev)?;
        }
        self.dec_norm_out.move_to_device(dev)?;
        self.dec_conv_out.move_to_device(dev)?;
        self.on_gpu = dev.is_cuda();
        Ok(())
    }

    pub fn estimated_bytes(&self) -> usize {
        self.bn_mean.nbytes()
            + self.bn_std.nbytes()
            + self.post_quant_conv.estimated_bytes()
            + self.dec_conv_in.estimated_bytes()
            + self.dec_mid_block.estimated_bytes()
            + self
                .dec_up_blocks
                .iter()
                .map(NativeFlux2UpBlock::estimated_bytes)
                .sum::<usize>()
            + self.dec_norm_out.estimated_bytes()
            + self.dec_conv_out.estimated_bytes()
    }
}

impl NativeOffloadable for NativeFlux2VaeDecoder {
    fn name(&self) -> &str {
        "flux2-vae-decoder"
    }

    fn estimated_bytes(&self) -> usize {
        self.estimated_bytes()
    }

    fn is_on_gpu(&self) -> bool {
        self.on_gpu
    }

    fn move_to_device(&mut self, device: &Device) -> Result<()> {
        self.move_to_device(device)
    }
}

impl NativeAutoEncoder for NativeFlux2VaeDecoder {
    fn latent_channels(&self) -> usize {
        self.z_channels * 4
    }

    fn downscale_factor(&self) -> usize {
        16
    }

    fn encode(&self, _image: &Tensor, _tiling: Option<TilingConfig>) -> Result<Tensor> {
        bail!("NativeFlux2VaeDecoder is decode-only")
    }

    fn decode(&self, latent: &Tensor, tiling: Option<TilingConfig>) -> Result<Tensor> {
        match tiling {
            Some(t) => self.decode_tiled(latent, t),
            None => self.decode_raw(latent),
        }
    }
}
