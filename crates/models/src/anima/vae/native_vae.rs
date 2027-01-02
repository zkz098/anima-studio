use std::path::Path;

use anima_core::TilingConfig;
use anima_core::native::{NativeAutoEncoder, NativeOffloadable};
use anima_tensor::{DType, Device, Tensor, VarPrefix};
use anyhow::{Result, bail};

use crate::common::native::vae::native_upsample_2x_nhwc;
use crate::common::native::{NativeVaeConv2d, load_native_checkpoint};

fn load_causal_conv_nhwc(
    vb: &VarPrefix,
    in_c: usize,
    out_c: usize,
    kh: usize,
    padding: usize,
) -> Result<NativeVaeConv2d> {
    let w_raw = vb.get_raw("weight")?.to_dtype(DType::BF16)?;
    let w2 = match w_raw.rank() {
        5 => {
            let kt = w_raw.dims()[2];
            w_raw.narrow(2, kt - 1, 1)?.squeeze(2)?.contiguous()?
        }
        4 => w_raw,
        r => bail!("expected 4D or 5D causal conv weight, got rank {r}"),
    };
    let (wc_out, wc_in, wkh, wkw) = w2.dims4()?;
    if wc_out != out_c || wc_in != in_c || wkh != kh || wkw != kh {
        bail!(
            "unexpected causal conv weight shape ({wc_out}, {wc_in}, {wkh}, {wkw}), expected ({out_c}, {in_c}, {kh}, {kh})"
        );
    }
    let weight_nhwc = w2.permute(&[0, 2, 3, 1])?.contiguous()?;
    let bias = vb.get((out_c,), "bias")?.to_dtype(DType::BF16)?;
    NativeVaeConv2d::new(weight_nhwc, Some(bias), kh, padding)
}

fn load_conv2d_nhwc(
    vb: &VarPrefix,
    in_c: usize,
    out_c: usize,
    kh: usize,
    padding: usize,
) -> Result<NativeVaeConv2d> {
    NativeVaeConv2d::load(vb, out_c, in_c, kh, padding)
}

#[derive(Clone)]
struct NativeChannelRmsNorm {
    gamma: Tensor,
}

impl NativeChannelRmsNorm {
    fn load(vb: &VarPrefix, channels: usize) -> Result<Self> {
        let gamma = vb
            .get_raw("gamma")?
            .to_dtype(DType::BF16)?
            .reshape((channels,))?
            .contiguous()?;
        Ok(Self { gamma })
    }

    fn forward_silu(&self, x: &Tensor, apply_silu: bool) -> Result<Tensor> {
        Ok(anima_cuda_ops::native::fused_nhwc_rmsnorm_bf16(
            x,
            &self.gamma,
            apply_silu,
        )?)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.gamma = self.gamma.to_device(dev)?;
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        self.gamma.nbytes()
    }
}

#[derive(Clone)]
struct NativeWanResBlock {
    norm1: NativeChannelRmsNorm,
    conv1: NativeVaeConv2d,
    norm2: NativeChannelRmsNorm,
    conv2: NativeVaeConv2d,
    shortcut: Option<NativeVaeConv2d>,
}

impl NativeWanResBlock {
    fn load(vb: &VarPrefix, in_c: usize, out_c: usize) -> Result<Self> {
        let shortcut = if in_c != out_c {
            Some(load_causal_conv_nhwc(
                &vb.pp("shortcut"),
                in_c,
                out_c,
                1,
                0,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1: NativeChannelRmsNorm::load(&vb.pp("residual.0"), in_c)?,
            conv1: load_causal_conv_nhwc(&vb.pp("residual.2"), in_c, out_c, 3, 1)?,
            norm2: NativeChannelRmsNorm::load(&vb.pp("residual.3"), out_c)?,
            conv2: load_causal_conv_nhwc(&vb.pp("residual.6"), out_c, out_c, 3, 1)?,
            shortcut,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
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

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.norm1.move_to_device(dev)?;
        self.conv1.move_to_device(dev)?;
        self.norm2.move_to_device(dev)?;
        self.conv2.move_to_device(dev)?;
        if let Some(sc) = &mut self.shortcut {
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
                .shortcut
                .as_ref()
                .map(NativeVaeConv2d::estimated_bytes)
                .unwrap_or(0)
    }
}

#[derive(Clone)]
struct NativeWanAttnBlock {
    norm: NativeChannelRmsNorm,
    to_qkv: NativeVaeConv2d,
    proj: NativeVaeConv2d,
    dim: usize,
}

impl NativeWanAttnBlock {
    fn load(vb: &VarPrefix, dim: usize) -> Result<Self> {
        Ok(Self {
            norm: NativeChannelRmsNorm::load(&vb.pp("norm"), dim)?,
            to_qkv: load_conv2d_nhwc(&vb.pp("to_qkv"), dim, dim * 3, 1, 0)?,
            proj: load_conv2d_nhwc(&vb.pp("proj"), dim, dim, 1, 0)?,
            dim,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, h, w, c) = x.dims4()?;
        let hw = h * w;
        let scale = (self.dim as f32).powf(-0.5);
        let normed = self.norm.forward_silu(x, false)?;
        let qkv = self
            .to_qkv
            .forward(&normed, None)?
            .reshape((b, hw, self.dim * 3))?;
        let q = qkv
            .narrow(2, 0, self.dim)?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let k = qkv
            .narrow(2, self.dim, self.dim)?
            .to_dtype(DType::F32)?
            .transpose(1, 2)?
            .contiguous()?;
        let v = qkv
            .narrow(2, self.dim * 2, self.dim)?
            .to_dtype(DType::F32)?
            .contiguous()?;

        let out = if hw > 4096 {
            let chunk_q = 2048usize;
            let mut chunks = Vec::with_capacity(hw.div_ceil(chunk_q));
            let mut start = 0usize;
            while start < hw {
                let len = chunk_q.min(hw - start);
                let qc = q.narrow(1, start, len)?.contiguous()?;
                let attn = qc.matmul(&k)?.affine(scale, 0.0)?.softmax_last_dim()?;
                chunks.push(attn.matmul(&v)?);
                start += len;
            }
            let refs: Vec<&Tensor> = chunks.iter().collect();
            Tensor::cat(&refs, 1)?
        } else {
            let attn = q.matmul(&k)?.affine(scale, 0.0)?.softmax_last_dim()?;
            attn.matmul(&v)?
        };
        let out = out.to_dtype(x.dtype())?.reshape((b, h, w, c))?;
        self.proj.forward(&out, Some(x))
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.norm.move_to_device(dev)?;
        self.to_qkv.move_to_device(dev)?;
        self.proj.move_to_device(dev)
    }

    fn estimated_bytes(&self) -> usize {
        self.norm.estimated_bytes() + self.to_qkv.estimated_bytes() + self.proj.estimated_bytes()
    }
}

#[derive(Clone)]
struct NativeWanUpsample2d {
    conv: NativeVaeConv2d,
}

impl NativeWanUpsample2d {
    fn load(vb: &VarPrefix, in_c: usize, out_c: usize) -> Result<Self> {
        Ok(Self {
            conv: load_conv2d_nhwc(&vb.pp("resample.1"), in_c, out_c, 3, 1)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let up = native_upsample_2x_nhwc(x)?;
        self.conv.forward(&up, None)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.conv.move_to_device(dev)
    }

    fn estimated_bytes(&self) -> usize {
        self.conv.estimated_bytes()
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

struct TileBlendTarget<'a> {
    acc: &'a mut [f32],
    weight: &'a mut [f32],
    b: usize,
    out_h: usize,
    out_w: usize,
    h: usize,
    w: usize,
    overlap: usize,
}

fn blend_tile_into_acc(
    t: &mut TileBlendTarget<'_>,
    vals: &[f32],
    y_range: (usize, usize),
    x_range: (usize, usize),
) {
    let (ys, y1) = y_range;
    let (xs, x1) = x_range;
    let th = (y1 - ys) * 8;
    let tw = (x1 - xs) * 8;
    let oy = ys * 8;
    let ox = xs * 8;
    let ov_px = t.overlap * 8;
    for bi in 0..t.b {
        for ty in 0..th {
            let wy = tile_feather_weight(ty, th, ys, y1, t.h, ov_px);
            for tx in 0..tw {
                let wx = tile_feather_weight(tx, tw, xs, x1, t.w, ov_px);
                let wt = (wy * wx).max(1e-4);
                let dst_px = (oy + ty) * t.out_w + (ox + tx);
                if bi == 0 {
                    t.weight[dst_px] += wt;
                }
                let src_idx = ((bi * th + ty) * tw + tx) * 3;
                let dst_idx = (bi * t.out_h * t.out_w + dst_px) * 3;
                t.acc[dst_idx] += vals[src_idx] * wt;
                t.acc[dst_idx + 1] += vals[src_idx + 1] * wt;
                t.acc[dst_idx + 2] += vals[src_idx + 2] * wt;
            }
        }
    }
}

/// Zero-Candle single-frame (`T = 1`) NHWC BF16 decoder for Qwen-Image / Wan2.1 16-channel VAE
/// running 100% on `anima-tensor` + `anima_cuda_ops::native`.
pub struct NativeWan21VaeDecoder {
    conv2: NativeVaeConv2d,
    dec_conv1: NativeVaeConv2d,
    mid_res1: NativeWanResBlock,
    mid_attn: NativeWanAttnBlock,
    mid_res2: NativeWanResBlock,
    up_blocks: [NativeWanResBlock; 12],
    upsamples: [NativeWanUpsample2d; 3],
    head_norm: NativeChannelRmsNorm,
    head_conv: NativeVaeConv2d,
    on_gpu: bool,
}

impl NativeWan21VaeDecoder {
    pub fn from_var_prefix(vb: &VarPrefix) -> Result<Self> {
        let dec = vb.pp("decoder");
        let ups = dec.pp("upsamples");
        let conv2 = load_causal_conv_nhwc(&vb.pp("conv2"), 16, 16, 1, 0)?;
        let dec_conv1 = load_causal_conv_nhwc(&dec.pp("conv1"), 16, 384, 3, 1)?;
        let on_gpu = vb
            .pp("decoder.middle.1.norm")
            .get_raw("gamma")?
            .device()
            .is_cuda();
        Ok(Self {
            conv2,
            dec_conv1,
            mid_res1: NativeWanResBlock::load(&dec.pp("middle.0"), 384, 384)?,
            mid_attn: NativeWanAttnBlock::load(&dec.pp("middle.1"), 384)?,
            mid_res2: NativeWanResBlock::load(&dec.pp("middle.2"), 384, 384)?,
            up_blocks: [
                NativeWanResBlock::load(&ups.pp("0"), 384, 384)?,
                NativeWanResBlock::load(&ups.pp("1"), 384, 384)?,
                NativeWanResBlock::load(&ups.pp("2"), 384, 384)?,
                NativeWanResBlock::load(&ups.pp("4"), 192, 384)?,
                NativeWanResBlock::load(&ups.pp("5"), 384, 384)?,
                NativeWanResBlock::load(&ups.pp("6"), 384, 384)?,
                NativeWanResBlock::load(&ups.pp("8"), 192, 192)?,
                NativeWanResBlock::load(&ups.pp("9"), 192, 192)?,
                NativeWanResBlock::load(&ups.pp("10"), 192, 192)?,
                NativeWanResBlock::load(&ups.pp("12"), 96, 96)?,
                NativeWanResBlock::load(&ups.pp("13"), 96, 96)?,
                NativeWanResBlock::load(&ups.pp("14"), 96, 96)?,
            ],
            upsamples: [
                NativeWanUpsample2d::load(&ups.pp("3"), 384, 192)?,
                NativeWanUpsample2d::load(&ups.pp("7"), 384, 192)?,
                NativeWanUpsample2d::load(&ups.pp("11"), 192, 96)?,
            ],
            head_norm: NativeChannelRmsNorm::load(&dec.pp("head.0"), 96)?,
            head_conv: load_causal_conv_nhwc(&dec.pp("head.2"), 96, 3, 3, 1)?,
            on_gpu,
        })
    }

    pub fn load(path: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let ckpt = load_native_checkpoint(path, device, dtype, None)?;
        Self::from_var_prefix(&ckpt.var_prefix())
    }

    fn run_layers(&self, mut h: Tensor) -> Result<Tensor> {
        h = self.conv2.forward(&h, None)?;
        h = self.dec_conv1.forward(&h, None)?;
        h = self.mid_res1.forward(&h)?;
        h = self.mid_attn.forward(&h)?;
        h = self.mid_res2.forward(&h)?;
        for s in 0..3 {
            let base = s * 3;
            h = self.up_blocks[base].forward(&h)?;
            h = self.up_blocks[base + 1].forward(&h)?;
            h = self.up_blocks[base + 2].forward(&h)?;
            h = self.upsamples[s].forward(&h)?;
        }
        h = self.up_blocks[9].forward(&h)?;
        h = self.up_blocks[10].forward(&h)?;
        h = self.up_blocks[11].forward(&h)?;
        h = self.head_norm.forward_silu(&h, true)?;
        self.head_conv.forward(&h, None)
    }

    /// Decode `[B, 16, H, W]` or `[B, 16, 1, H, W]` -> NHWC RGB `[B, H*8, W*8, 3]` in `[0, 1]`.
    pub fn decode_raw(&self, latent: &Tensor) -> Result<Tensor> {
        let z4 = match latent.rank() {
            5 => latent.squeeze(2)?,
            4 => latent.clone(),
            r => bail!("NativeWan21VaeDecoder expected latent rank 4 or 5, got {r}"),
        };
        let (_b, c, _h, _w) = z4.dims4()?;
        if c != 16 {
            bail!("NativeWan21VaeDecoder expected 16 latent channels, got {c}");
        }
        let h_in = z4
            .to_dtype(DType::BF16)?
            .permute(&[0, 2, 3, 1])?
            .contiguous()?;
        let rgb = self.run_layers(h_in)?;
        Ok(rgb.affine(0.5, 0.5)?.clamp(0.0, 1.0)?)
    }

    fn decode_tiled(&self, latent: &Tensor, tiling: TilingConfig) -> Result<Tensor> {
        let z4 = match latent.rank() {
            5 => latent.squeeze(2)?,
            4 => latent.clone(),
            r => bail!("NativeWan21VaeDecoder expected latent rank 4 or 5, got {r}"),
        };
        let (b, _c, h, w) = z4.dims4()?;
        let tile = (tiling.tile_size / 8).max(16);
        let overlap = (tiling.overlap / 8).min(tile / 4);
        if h <= tile && w <= tile {
            return self.decode_raw(&z4);
        }
        let step = tile - overlap;
        let out_h = h * 8;
        let out_w = w * 8;
        let mut acc = vec![0.0f32; b * out_h * out_w * 3];
        let mut weight = vec![0.0f32; out_h * out_w];
        let mut target = TileBlendTarget {
            acc: &mut acc,
            weight: &mut weight,
            b,
            out_h,
            out_w,
            h,
            w,
            overlap,
        };
        let mut y0 = 0usize;
        while y0 < h {
            let y1 = (y0 + tile).min(h);
            let ys = y1.saturating_sub(tile);
            let mut x0 = 0usize;
            while x0 < w {
                let x1 = (x0 + tile).min(w);
                let xs = x1.saturating_sub(tile);
                let tile_z = z4
                    .narrow(2, ys, y1 - ys)?
                    .narrow(3, xs, x1 - xs)?
                    .contiguous()?;
                let vals = self
                    .decode_raw(&tile_z)?
                    .to_dtype(DType::F32)?
                    .to_vec1::<f32>()?;
                blend_tile_into_acc(&mut target, &vals, (ys, y1), (xs, x1));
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
        Ok(Tensor::from_slice(&acc, (b, out_h, out_w, 3), &z4.device())?.to_dtype(DType::BF16)?)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.conv2.move_to_device(dev)?;
        self.dec_conv1.move_to_device(dev)?;
        self.mid_res1.move_to_device(dev)?;
        self.mid_attn.move_to_device(dev)?;
        self.mid_res2.move_to_device(dev)?;
        for b in &mut self.up_blocks {
            b.move_to_device(dev)?;
        }
        for u in &mut self.upsamples {
            u.move_to_device(dev)?;
        }
        self.head_norm.move_to_device(dev)?;
        self.head_conv.move_to_device(dev)?;
        self.on_gpu = dev.is_cuda();
        Ok(())
    }

    pub fn estimated_bytes(&self) -> usize {
        self.conv2.estimated_bytes()
            + self.dec_conv1.estimated_bytes()
            + self.mid_res1.estimated_bytes()
            + self.mid_attn.estimated_bytes()
            + self.mid_res2.estimated_bytes()
            + self
                .up_blocks
                .iter()
                .map(NativeWanResBlock::estimated_bytes)
                .sum::<usize>()
            + self
                .upsamples
                .iter()
                .map(NativeWanUpsample2d::estimated_bytes)
                .sum::<usize>()
            + self.head_norm.estimated_bytes()
            + self.head_conv.estimated_bytes()
    }
}

impl NativeOffloadable for NativeWan21VaeDecoder {
    fn name(&self) -> &str {
        "wan21-vae-decoder"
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

impl NativeAutoEncoder for NativeWan21VaeDecoder {
    fn latent_channels(&self) -> usize {
        16
    }

    fn downscale_factor(&self) -> usize {
        8
    }

    fn encode(&self, _image: &Tensor, _tiling: Option<TilingConfig>) -> Result<Tensor> {
        bail!("NativeWan21VaeDecoder is decode-only")
    }

    fn decode(&self, latent: &Tensor, tiling: Option<TilingConfig>) -> Result<Tensor> {
        match tiling {
            Some(t) => self.decode_tiled(latent, t),
            None => self.decode_raw(latent),
        }
    }
}
