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

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use anima_core::AutoEncoder;
    use candle_core::{DType as CDType, Device as CDevice, Tensor as CTensor};
    use half::bf16;

    use super::*;
    use crate::common::native::default_cuda_device;
    use crate::moss::Flux2Vae;

    fn det(n: usize, seed: usize, scale: f32, bias: f32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 31 + seed * 17 + 3) % 97) as f32 / 97.0 - 0.5) * scale + bias)
            .collect()
    }

    fn push_f32(
        raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        name: &str,
        shape: Vec<usize>,
        seed: usize,
        scale: f32,
        bias: f32,
    ) {
        let count: usize = shape.iter().product();
        let bytes: Vec<u8> = det(count, seed, scale, bias)
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect();
        raw.push((name.to_string(), shape, bytes));
    }

    fn push_conv(
        raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        out_c: usize,
        in_c: usize,
        k: usize,
        seed: usize,
    ) {
        push_f32(
            raw,
            &format!("{prefix}.weight"),
            vec![out_c, in_c, k, k],
            seed,
            0.12,
            0.0,
        );
        push_f32(
            raw,
            &format!("{prefix}.bias"),
            vec![out_c],
            seed + 1,
            0.04,
            0.0,
        );
    }

    fn push_gn(raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>, prefix: &str, c: usize, seed: usize) {
        push_f32(raw, &format!("{prefix}.weight"), vec![c], seed, 0.2, 1.0);
        push_f32(raw, &format!("{prefix}.bias"), vec![c], seed + 1, 0.05, 0.0);
    }

    fn push_lin(
        raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        out_d: usize,
        in_d: usize,
        seed: usize,
    ) {
        push_f32(
            raw,
            &format!("{prefix}.weight"),
            vec![out_d, in_d],
            seed,
            0.1,
            0.0,
        );
        push_f32(
            raw,
            &format!("{prefix}.bias"),
            vec![out_d],
            seed + 1,
            0.02,
            0.0,
        );
    }

    fn push_res(
        raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        seed: usize,
    ) {
        push_gn(raw, &format!("{prefix}.norm1"), in_c, seed);
        push_conv(raw, &format!("{prefix}.conv1"), out_c, in_c, 3, seed + 2);
        push_gn(raw, &format!("{prefix}.norm2"), out_c, seed + 4);
        push_conv(raw, &format!("{prefix}.conv2"), out_c, out_c, 3, seed + 6);
        if in_c != out_c {
            push_conv(
                raw,
                &format!("{prefix}.conv_shortcut"),
                out_c,
                in_c,
                1,
                seed + 8,
            );
        }
    }

    fn push_mid(raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>, prefix: &str, c: usize, seed: usize) {
        push_res(raw, &format!("{prefix}.resnets.0"), c, c, seed);
        push_gn(
            raw,
            &format!("{prefix}.attentions.0.group_norm"),
            c,
            seed + 10,
        );
        push_lin(raw, &format!("{prefix}.attentions.0.to_q"), c, c, seed + 12);
        push_lin(raw, &format!("{prefix}.attentions.0.to_k"), c, c, seed + 14);
        push_lin(raw, &format!("{prefix}.attentions.0.to_v"), c, c, seed + 16);
        push_lin(
            raw,
            &format!("{prefix}.attentions.0.to_out.0"),
            c,
            c,
            seed + 18,
        );
        push_res(raw, &format!("{prefix}.resnets.1"), c, c, seed + 20);
    }

    #[test]
    fn parity_native_flux2_vae_decoder_vs_candle() -> Result<()> {
        let z_ch = 32usize;
        let c = 32usize;
        let mut raw = Vec::new();
        push_f32(&mut raw, "bn.running_mean", vec![z_ch * 4], 1, 0.2, 0.0);
        push_f32(&mut raw, "bn.running_var", vec![z_ch * 4], 2, 0.5, 1.0);
        push_conv(&mut raw, "quant_conv", z_ch * 2, z_ch * 2, 1, 3);
        push_conv(&mut raw, "post_quant_conv", z_ch, z_ch, 1, 5);

        // Minimal encoder so `Flux2Vae::load` succeeds.
        push_conv(&mut raw, "encoder.conv_in", c, 3, 3, 7);
        push_res(&mut raw, "encoder.down_blocks.0.resnets.0", c, c, 9);
        push_mid(&mut raw, "encoder.mid_block", c, 21);
        push_gn(&mut raw, "encoder.conv_norm_out", c, 51);
        push_conv(&mut raw, "encoder.conv_out", z_ch * 2, c, 3, 53);

        // Decoder: 1 up block with 1 resnet + upsampler.
        push_conv(&mut raw, "decoder.conv_in", c, z_ch, 3, 61);
        push_mid(&mut raw, "decoder.mid_block", c, 63);
        push_res(&mut raw, "decoder.up_blocks.0.resnets.0", c, c, 93);
        push_conv(
            &mut raw,
            "decoder.up_blocks.0.upsamplers.0.conv",
            c,
            c,
            3,
            105,
        );
        push_gn(&mut raw, "decoder.conv_norm_out", c, 107);
        push_conv(&mut raw, "decoder.conv_out", 3, c, 3, 109);

        let mut views = HashMap::new();
        for (k, shape, bytes) in &raw {
            views.insert(
                k.clone(),
                safetensors::tensor::TensorView::new(
                    safetensors::Dtype::F32,
                    shape.clone(),
                    bytes,
                )?,
            );
        }
        let path = std::env::temp_dir().join(format!(
            "anima_native_flux2_vae_{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&path, safetensors::serialize(&views, None)?)?;

        let c_dev = CDevice::new_cuda(0)?;
        let a_dev = default_cuda_device()?;
        let ctx = Arc::clone(a_dev.cuda_context().expect("ctx"));

        let c_vae = Flux2Vae::load(&path, &c_dev, CDType::BF16)?;
        let a_vae = NativeFlux2VaeDecoder::load(&path, &a_dev, DType::BF16)?;
        let _ = std::fs::remove_file(&path);

        let z_bf: Vec<bf16> = det(128 * 4 * 4, 200, 1.0, 0.0)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let cz = CTensor::from_vec(z_bf, (1, 128, 4, 4), &c_dev)?;
        let az = Tensor::from_candle(&cz, Some(&ctx))?;

        let c_out = c_vae.decode(&cz, None)?.flatten_all()?.to_vec1::<bf16>()?;
        let a_out = a_vae.decode(&az, None)?.to_vec1::<bf16>()?;
        assert_eq!(c_out.len(), a_out.len());

        let mut max_diff = 0.0f32;
        let mut sum_diff = 0.0f64;
        for (cv, av) in c_out.iter().zip(a_out.iter()) {
            let d = (cv.to_f32() - av.to_f32()).abs();
            max_diff = max_diff.max(d);
            sum_diff += d as f64;
        }
        let mean_diff = (sum_diff / c_out.len() as f64) as f32;
        assert!(
            max_diff <= 5e-2 && mean_diff <= 1e-2,
            "NativeFlux2VaeDecoder parity failed: max_diff={max_diff}, mean_diff={mean_diff}"
        );
        Ok(())
    }
}
