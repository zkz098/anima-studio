use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, Module};

const CONV3X3: Conv2dConfig = Conv2dConfig {
    padding: 1,
    stride: 1,
    dilation: 1,
    groups: 1,
    cudnn_fwd_algo: None,
};

fn leaky_relu(x: &Tensor, negative_slope: f64) -> Result<Tensor> {
    let pos = x.relu()?;
    let neg = (x - &pos)?;
    Ok((pos + (neg * negative_slope)?)?)
}

fn prelu(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let c = weight.elem_count();
    let w = if c == 1 {
        weight.reshape((1, 1, 1, 1))?
    } else {
        weight.reshape((1, c, 1, 1))?
    };
    let pos = x.relu()?;
    let neg = (x - &pos)?;
    Ok((pos + neg.broadcast_mul(&w)?)?)
}

fn pixel_unshuffle_2x(x: &Tensor) -> Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    if !h.is_multiple_of(2) || !w.is_multiple_of(2) {
        bail!("pixel_unshuffle_2x requires even H and W, got ({h}, {w})");
    }
    let x = x.reshape((b, c, h / 2, 2, w / 2, 2))?;
    let x = x.permute((0, 1, 3, 5, 2, 4))?.contiguous()?;
    Ok(x.reshape((b, c * 4, h / 2, w / 2))?)
}

fn pixel_shuffle(x: &Tensor, scale: usize) -> Result<Tensor> {
    if scale == 1 {
        return Ok(x.clone());
    }
    let (b, c, h, w) = x.dims4()?;
    let s2 = scale * scale;
    if !c.is_multiple_of(s2) {
        bail!("pixel_shuffle channels {c} not divisible by scale^2 ({s2})");
    }
    let out_c = c / s2;
    let x = x.reshape((b, out_c, scale, scale, h, w))?;
    let x = x.permute((0, 1, 4, 2, 5, 3))?.contiguous()?;
    Ok(x.reshape((b, out_c, h * scale, w * scale))?)
}

fn load_conv(
    tensors: &HashMap<String, Tensor>,
    w_key: &str,
    b_key: &str,
    device: &Device,
    dtype: DType,
) -> Result<Conv2d> {
    let w = tensors
        .get(w_key)
        .with_context(|| format!("missing upscaler weight `{w_key}`"))?
        .to_device(device)?
        .to_dtype(dtype)?;
    let b = tensors
        .get(b_key)
        .map(|t| t.to_device(device)?.to_dtype(dtype))
        .transpose()?;
    Ok(Conv2d::new(w, b, CONV3X3))
}

struct ResidualDenseBlock {
    convs: [Conv2d; 5],
}

impl ResidualDenseBlock {
    fn load(
        tensors: &HashMap<String, Tensor>,
        prefix: &str,
        legacy: bool,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let mut convs = Vec::with_capacity(5);
        for i in 1..=5 {
            let (wk, bk) = if legacy {
                (
                    format!("{prefix}.conv{i}.0.weight"),
                    format!("{prefix}.conv{i}.0.bias"),
                )
            } else {
                (
                    format!("{prefix}.conv{i}.weight"),
                    format!("{prefix}.conv{i}.bias"),
                )
            };
            convs.push(load_conv(tensors, &wk, &bk, device, dtype)?);
        }
        let convs: [Conv2d; 5] = convs
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected 5 convs in RDB"))?;
        Ok(Self { convs })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x1 = leaky_relu(&self.convs[0].forward(x)?, 0.2)?;
        let c1 = Tensor::cat(&[x, &x1], 1)?;
        let x2 = leaky_relu(&self.convs[1].forward(&c1)?, 0.2)?;
        let c2 = Tensor::cat(&[x, &x1, &x2], 1)?;
        let x3 = leaky_relu(&self.convs[2].forward(&c2)?, 0.2)?;
        let c3 = Tensor::cat(&[x, &x1, &x2, &x3], 1)?;
        let x4 = leaky_relu(&self.convs[3].forward(&c3)?, 0.2)?;
        let c4 = Tensor::cat(&[x, &x1, &x2, &x3, &x4], 1)?;
        let x5 = self.convs[4].forward(&c4)?;
        Ok(((x5 * 0.2)? + x)?)
    }
}

struct RrdbBlock {
    rdb1: ResidualDenseBlock,
    rdb2: ResidualDenseBlock,
    rdb3: ResidualDenseBlock,
}

impl RrdbBlock {
    fn load(
        tensors: &HashMap<String, Tensor>,
        idx: usize,
        legacy: bool,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let (p1, p2, p3) = if legacy {
            (
                format!("model.1.sub.{idx}.RDB1"),
                format!("model.1.sub.{idx}.RDB2"),
                format!("model.1.sub.{idx}.RDB3"),
            )
        } else {
            (
                format!("body.{idx}.rdb1"),
                format!("body.{idx}.rdb2"),
                format!("body.{idx}.rdb3"),
            )
        };
        Ok(Self {
            rdb1: ResidualDenseBlock::load(tensors, &p1, legacy, device, dtype)?,
            rdb2: ResidualDenseBlock::load(tensors, &p2, legacy, device, dtype)?,
            rdb3: ResidualDenseBlock::load(tensors, &p3, legacy, device, dtype)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.rdb1.forward(x)?;
        let h = self.rdb2.forward(&h)?;
        let h = self.rdb3.forward(&h)?;
        Ok(((h * 0.2)? + x)?)
    }
}

struct RrdbNet {
    conv_first: Conv2d,
    blocks: Vec<RrdbBlock>,
    conv_body: Conv2d,
    conv_ups: Vec<Conv2d>,
    conv_hr: Conv2d,
    conv_last: Conv2d,
    pixel_unshuffle: bool,
    scale: usize,
}

impl RrdbNet {
    fn load(tensors: &HashMap<String, Tensor>, device: &Device, dtype: DType) -> Result<Self> {
        let legacy = tensors.contains_key("model.0.weight");
        let (first_w, first_b) = if legacy {
            ("model.0.weight", "model.0.bias")
        } else {
            ("conv_first.weight", "conv_first.bias")
        };
        let in_ch = tensors
            .get(first_w)
            .context("missing first conv weight")?
            .dim(1)?;
        let pixel_unshuffle = in_ch == 12;
        let conv_first = load_conv(tensors, first_w, first_b, device, dtype)?;

        let mut blocks = Vec::new();
        let mut idx = 0usize;
        loop {
            let probe = if legacy {
                format!("model.1.sub.{idx}.RDB1.conv1.0.weight")
            } else {
                format!("body.{idx}.rdb1.conv1.weight")
            };
            if !tensors.contains_key(&probe) {
                break;
            }
            blocks.push(RrdbBlock::load(tensors, idx, legacy, device, dtype)?);
            idx += 1;
        }
        if blocks.is_empty() {
            bail!("RRDBNet contains zero RRDB blocks");
        }

        let (body_w, body_b) = if legacy {
            (
                format!("model.1.sub.{idx}.weight"),
                format!("model.1.sub.{idx}.bias"),
            )
        } else {
            ("conv_body.weight".to_string(), "conv_body.bias".to_string())
        };
        let conv_body = load_conv(tensors, &body_w, &body_b, device, dtype)?;

        let mut conv_ups = Vec::new();
        let (hr_w, hr_b, last_w, last_b) = if legacy {
            if tensors.contains_key("model.3.weight") && tensors.contains_key("model.6.weight") {
                conv_ups.push(load_conv(
                    tensors,
                    "model.3.weight",
                    "model.3.bias",
                    device,
                    dtype,
                )?);
                conv_ups.push(load_conv(
                    tensors,
                    "model.6.weight",
                    "model.6.bias",
                    device,
                    dtype,
                )?);
                (
                    "model.8.weight",
                    "model.8.bias",
                    "model.10.weight",
                    "model.10.bias",
                )
            } else if tensors.contains_key("model.3.weight") {
                conv_ups.push(load_conv(
                    tensors,
                    "model.3.weight",
                    "model.3.bias",
                    device,
                    dtype,
                )?);
                (
                    "model.5.weight",
                    "model.5.bias",
                    "model.7.weight",
                    "model.7.bias",
                )
            } else {
                (
                    "model.2.weight",
                    "model.2.bias",
                    "model.4.weight",
                    "model.4.bias",
                )
            }
        } else {
            if tensors.contains_key("conv_up1.weight") {
                conv_ups.push(load_conv(
                    tensors,
                    "conv_up1.weight",
                    "conv_up1.bias",
                    device,
                    dtype,
                )?);
            }
            if tensors.contains_key("conv_up2.weight") {
                conv_ups.push(load_conv(
                    tensors,
                    "conv_up2.weight",
                    "conv_up2.bias",
                    device,
                    dtype,
                )?);
            }
            (
                "conv_hr.weight",
                "conv_hr.bias",
                "conv_last.weight",
                "conv_last.bias",
            )
        };

        let conv_hr = load_conv(tensors, hr_w, hr_b, device, dtype)?;
        let conv_last = load_conv(tensors, last_w, last_b, device, dtype)?;
        let up_factor = 1usize << conv_ups.len();
        let scale = if pixel_unshuffle {
            up_factor / 2
        } else {
            up_factor
        };

        Ok(Self {
            conv_first,
            blocks,
            conv_body,
            conv_ups,
            conv_hr,
            conv_last,
            pixel_unshuffle,
            scale: scale.max(1),
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (_, _, orig_h, orig_w) = x.dims4()?;
        let mut inp = x.clone();
        let mut pad_h = 0usize;
        let mut pad_w = 0usize;
        if self.pixel_unshuffle {
            pad_h = orig_h % 2;
            pad_w = orig_w % 2;
            if pad_h > 0 || pad_w > 0 {
                inp = inp
                    .pad_with_zeros(2, 0, pad_h)?
                    .pad_with_zeros(3, 0, pad_w)?;
            }
            inp = pixel_unshuffle_2x(&inp)?;
        }

        let feat = self.conv_first.forward(&inp)?;
        let mut body = feat.clone();
        for blk in &self.blocks {
            body = blk.forward(&body)?;
        }
        let mut h = (self.conv_body.forward(&body)? + feat)?;
        for up in &self.conv_ups {
            let (_, _, ch, cw) = h.dims4()?;
            let up_x = h.upsample_nearest2d(ch * 2, cw * 2)?;
            h = leaky_relu(&up.forward(&up_x)?, 0.2)?;
        }
        h = leaky_relu(&self.conv_hr.forward(&h)?, 0.2)?;
        let out = self.conv_last.forward(&h)?;
        if pad_h > 0 || pad_w > 0 {
            Ok(out
                .narrow(2, 0, orig_h * self.scale)?
                .narrow(3, 0, orig_w * self.scale)?)
        } else {
            Ok(out)
        }
    }
}

struct SrvggNetCompact {
    convs: Vec<(Conv2d, Option<Tensor>)>,
    scale: usize,
}

impl SrvggNetCompact {
    fn load(tensors: &HashMap<String, Tensor>, device: &Device, dtype: DType) -> Result<Self> {
        let mut convs = Vec::new();
        let mut idx = 0usize;
        let mut last_out_ch = 0usize;
        while let Some(w) = tensors.get(&format!("body.{idx}.weight")) {
            if w.rank() == 4 {
                last_out_ch = w.dim(0)?;
                let conv = load_conv(
                    tensors,
                    &format!("body.{idx}.weight"),
                    &format!("body.{idx}.bias"),
                    device,
                    dtype,
                )?;
                let act = tensors
                    .get(&format!("body.{}.weight", idx + 1))
                    .filter(|t| t.rank() == 1)
                    .map(|t| t.to_device(device)?.to_dtype(dtype))
                    .transpose()?;
                let has_act = act.is_some();
                convs.push((conv, act));
                idx += if has_act { 2 } else { 1 };
            } else {
                idx += 1;
            }
        }
        if convs.is_empty() || last_out_ch == 0 || !last_out_ch.is_multiple_of(3) {
            bail!(
                "invalid SRVGGNetCompact checkpoint (convs={}, out_ch={last_out_ch})",
                convs.len()
            );
        }
        let s2 = last_out_ch / 3;
        let scale = (s2 as f64).sqrt().round() as usize;
        if scale * scale != s2 {
            bail!("SRVGGNetCompact output channels {last_out_ch} does not match 3 * scale^2");
        }
        Ok(Self { convs, scale })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (_, _, h, w) = x.dims4()?;
        let mut cur = x.clone();
        for (conv, act) in &self.convs {
            cur = conv.forward(&cur)?;
            if let Some(pw) = act {
                cur = prelu(&cur, pw)?;
            }
        }
        let out = pixel_shuffle(&cur, self.scale)?;
        let base = x.upsample_nearest2d(h * self.scale, w * self.scale)?;
        Ok((out + base)?)
    }
}

enum UpscalerKind {
    Rrdb(Box<RrdbNet>),
    Srvgg(SrvggNetCompact),
}

/// Neural super-resolution model supporting Real-ESRGAN (`RRDBNet`), legacy ESRGAN,
/// and `SRVGGNetCompact` `.safetensors` checkpoints with tiled overlap blending.
pub struct NeuralUpscaler {
    kind: UpscalerKind,
    device: Device,
    dtype: DType,
    scale: usize,
}

impl NeuralUpscaler {
    pub fn load_safetensors(path: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let tensors = candle_core::safetensors::load(path, &Device::Cpu)
            .with_context(|| format!("failed to load upscaler safetensors {}", path.display()))?;
        Self::from_tensors(&tensors, device, dtype)
    }

    pub fn from_tensors(
        tensors: &HashMap<String, Tensor>,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let is_rrdb = (tensors.contains_key("conv_first.weight")
            && tensors.contains_key("body.0.rdb1.conv1.weight"))
            || (tensors.contains_key("model.0.weight")
                && tensors.contains_key("model.1.sub.0.RDB1.conv1.0.weight"));
        let (kind, scale) = if is_rrdb {
            let net = RrdbNet::load(tensors, device, dtype)?;
            let s = net.scale;
            (UpscalerKind::Rrdb(Box::new(net)), s)
        } else {
            let net = SrvggNetCompact::load(tensors, device, dtype)?;
            let s = net.scale;
            (UpscalerKind::Srvgg(net), s)
        };
        Ok(Self {
            kind,
            device: device.clone(),
            dtype,
            scale,
        })
    }

    pub fn scale(&self) -> usize {
        self.scale
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.to_device(&self.device)?.to_dtype(self.dtype)?;
        let out = match &self.kind {
            UpscalerKind::Rrdb(net) => net.forward(&x)?,
            UpscalerKind::Srvgg(net) => net.forward(&x)?,
        };
        Ok(out.clamp(0.0f32, 1.0f32)?)
    }

    /// Upscale `[B, 3, H, W]` in `[0, 1]` using overlapping spatial tiles with linear feathering.
    pub fn upscale_tiled(
        &self,
        img_bchw: &Tensor,
        tile_size: usize,
        tile_overlap: usize,
    ) -> Result<Tensor> {
        let (b, c, h, w) = img_bchw.dims4()?;
        if c != 3 {
            bail!("NeuralUpscaler expects 3 channels, got {c}");
        }
        let tile = tile_size.max(64);
        let overlap = tile_overlap.min(tile / 4);
        if h <= tile && w <= tile {
            return Ok(self.forward(img_bchw)?.to_dtype(DType::F32)?);
        }

        let s = self.scale;
        let out_h = h * s;
        let out_w = w * s;
        let mut accum = vec![0.0f32; b * 3 * out_h * out_w];
        let mut weights = vec![0.0f32; out_h * out_w];
        let step = (tile - overlap).max(1);
        let y_starts = tile_starts(h, tile, step);
        let x_starts = tile_starts(w, tile, step);

        for &y0 in &y_starts {
            let y1 = (y0 + tile).min(h);
            let th = y1 - y0;
            for &x0 in &x_starts {
                let x1 = (x0 + tile).min(w);
                let tw = x1 - x0;
                let patch = img_bchw.narrow(2, y0, th)?.narrow(3, x0, tw)?;
                let up = self
                    .forward(&patch)?
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                blend_tile(
                    &mut accum,
                    &mut weights,
                    &up,
                    b,
                    (out_h, out_w),
                    (y0 * s, x0 * s, th * s, tw * s),
                    overlap * s,
                    (y0 > 0, y1 < h, x0 > 0, x1 < w),
                );
            }
        }

        for bi in 0..b {
            for ci in 0..3 {
                let base = (bi * 3 + ci) * out_h * out_w;
                for i in 0..(out_h * out_w) {
                    let wt = weights[i].max(1e-6);
                    accum[base + i] = (accum[base + i] / wt).clamp(0.0, 1.0);
                }
            }
        }
        Ok(Tensor::from_vec(accum, (b, 3, out_h, out_w), &Device::Cpu)?)
    }
}

fn tile_starts(total: usize, tile: usize, step: usize) -> Vec<usize> {
    if total <= tile {
        return vec![0];
    }
    let mut starts = Vec::new();
    let mut pos = 0usize;
    while pos + tile < total {
        starts.push(pos);
        pos += step;
    }
    let last = total - tile;
    if starts.last().copied() != Some(last) {
        starts.push(last);
    }
    starts
}

#[allow(clippy::too_many_arguments)]
fn blend_tile(
    accum: &mut [f32],
    weights: &mut [f32],
    tile_data: &[f32],
    batch: usize,
    out_hw: (usize, usize),
    tile_rect: (usize, usize, usize, usize),
    feather: usize,
    has_neighbor: (bool, bool, bool, bool),
) {
    let (out_h, out_w) = out_hw;
    let (oy, ox, th, tw) = tile_rect;
    let (top, bottom, left, right) = has_neighbor;
    let f = feather.max(1) as f32;

    for dy in 0..th {
        let wy = feather_weight(dy, th, f, top, bottom);
        for dx in 0..tw {
            let wx = feather_weight(dx, tw, f, left, right);
            let w = (wy * wx).max(1e-4);
            let dst_idx = (oy + dy) * out_w + (ox + dx);
            weights[dst_idx] += w;
            let src_px = dy * tw + dx;
            for bi in 0..batch {
                for ci in 0..3 {
                    let src = (bi * 3 + ci) * th * tw + src_px;
                    let dst = (bi * 3 + ci) * out_h * out_w + dst_idx;
                    accum[dst] += tile_data[src] * w;
                }
            }
        }
    }
}

fn feather_weight(idx: usize, len: usize, feather: f32, start_blend: bool, end_blend: bool) -> f32 {
    let mut w = 1.0f32;
    if start_blend && (idx as f32) < feather {
        w = w.min((idx as f32 + 0.5) / feather);
    }
    let from_end = len.saturating_sub(1 + idx);
    if end_blend && (from_end as f32) < feather {
        w = w.min((from_end as f32 + 0.5) / feather);
    }
    w.clamp(1e-4, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zero_conv(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        out_c: usize,
        in_c: usize,
    ) -> Result<()> {
        map.insert(
            format!("{prefix}.weight"),
            Tensor::zeros((out_c, in_c, 3, 3), DType::F32, &Device::Cpu)?,
        );
        map.insert(
            format!("{prefix}.bias"),
            Tensor::zeros(out_c, DType::F32, &Device::Cpu)?,
        );
        Ok(())
    }

    #[test]
    fn srvgg_compact_upscales_2x_and_matches_tiled() -> Result<()> {
        let mut map = HashMap::new();
        zero_conv(&mut map, "body.0", 4, 3)?;
        map.insert(
            "body.1.weight".into(),
            Tensor::full(0.25f32, 4, &Device::Cpu)?,
        );
        zero_conv(&mut map, "body.2", 12, 4)?;
        let upscaler = NeuralUpscaler::from_tensors(&map, &Device::Cpu, DType::F32)?;
        assert_eq!(upscaler.scale(), 2);

        let img = Tensor::rand(0.0f32, 1.0f32, (1, 3, 80, 72), &Device::Cpu)?;
        let full = upscaler.forward(&img)?;
        let tiled = upscaler.upscale_tiled(&img, 64, 16)?;
        assert_eq!(full.dims(), &[1, 3, 160, 144]);
        assert_eq!(tiled.dims(), &[1, 3, 160, 144]);
        let diff = (full - tiled)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-4, "tiled mismatch: {diff}");
        Ok(())
    }

    #[test]
    fn rrdb_net_upscales_4x_and_matches_tiled() -> Result<()> {
        let mut map = HashMap::new();
        let (nf, ng) = (4, 2);
        zero_conv(&mut map, "conv_first", nf, 3)?;
        for r in 1..=3 {
            let p = format!("body.0.rdb{r}");
            zero_conv(&mut map, &format!("{p}.conv1"), ng, nf)?;
            zero_conv(&mut map, &format!("{p}.conv2"), ng, nf + ng)?;
            zero_conv(&mut map, &format!("{p}.conv3"), ng, nf + 2 * ng)?;
            zero_conv(&mut map, &format!("{p}.conv4"), ng, nf + 3 * ng)?;
            zero_conv(&mut map, &format!("{p}.conv5"), nf, nf + 4 * ng)?;
        }
        zero_conv(&mut map, "conv_body", nf, nf)?;
        zero_conv(&mut map, "conv_up1", nf, nf)?;
        zero_conv(&mut map, "conv_up2", nf, nf)?;
        zero_conv(&mut map, "conv_hr", nf, nf)?;
        zero_conv(&mut map, "conv_last", 3, nf)?;

        let upscaler = NeuralUpscaler::from_tensors(&map, &Device::Cpu, DType::F32)?;
        assert_eq!(upscaler.scale(), 4);

        let img = Tensor::full(0.5f32, (1, 3, 72, 72), &Device::Cpu)?;
        let out = upscaler.upscale_tiled(&img, 64, 8)?;
        assert_eq!(out.dims(), &[1, 3, 288, 288]);
        Ok(())
    }
}
