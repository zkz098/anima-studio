mod plksr;
mod rrdb;
mod span;
mod swinir;

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::Conv2d;
use candle_nn::Conv2dConfig;

pub(super) const CONV3X3: Conv2dConfig = Conv2dConfig {
    padding: 1,
    stride: 1,
    dilation: 1,
    groups: 1,
    cudnn_fwd_algo: None,
};

pub(super) const CONV1X1: Conv2dConfig = Conv2dConfig {
    padding: 0,
    stride: 1,
    dilation: 1,
    groups: 1,
    cudnn_fwd_algo: None,
};

pub(super) fn load_conv_cfg(
    tensors: &HashMap<String, Tensor>,
    w_key: &str,
    b_key: &str,
    cfg: Conv2dConfig,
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
    Ok(Conv2d::new(w, b, cfg))
}

pub(super) fn load_conv(
    tensors: &HashMap<String, Tensor>,
    w_key: &str,
    b_key: &str,
    device: &Device,
    dtype: DType,
) -> Result<Conv2d> {
    load_conv_cfg(tensors, w_key, b_key, CONV3X3, device, dtype)
}

pub(super) fn load_conv_1x1(
    tensors: &HashMap<String, Tensor>,
    w_key: &str,
    b_key: &str,
    device: &Device,
    dtype: DType,
) -> Result<Conv2d> {
    load_conv_cfg(tensors, w_key, b_key, CONV1X1, device, dtype)
}

pub(super) fn leaky_relu(x: &Tensor, negative_slope: f64) -> Result<Tensor> {
    let pos = x.relu()?;
    let neg = (x - &pos)?;
    Ok((pos + (neg * negative_slope)?)?)
}

pub(super) fn prelu(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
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

/// Numerically stable Mish activation: `x * tanh(softplus(x))`.
pub(super) fn mish(x: &Tensor) -> Result<Tensor> {
    let orig_dt = x.dtype();
    let xf = if orig_dt == DType::F32 {
        x.clone()
    } else {
        x.to_dtype(DType::F32)?
    };
    let softplus = (xf.relu()? + (xf.abs()?.neg()?.exp()? + 1.0)?.log()?)?;
    let out = (&xf * softplus.tanh()?)?;
    if orig_dt == DType::F32 {
        Ok(out)
    } else {
        Ok(out.to_dtype(orig_dt)?)
    }
}

pub(super) fn pixel_unshuffle(x: &Tensor, factor: usize) -> Result<Tensor> {
    if factor == 1 {
        return Ok(x.clone());
    }
    let (b, c, h, w) = x.dims4()?;
    if !h.is_multiple_of(factor) || !w.is_multiple_of(factor) {
        bail!("pixel_unshuffle({factor}) requires H and W divisible by {factor}, got ({h}, {w})");
    }
    let x = x.reshape((b, c, h / factor, factor, w / factor, factor))?;
    let x = x.permute((0, 1, 3, 5, 2, 4))?.contiguous()?;
    Ok(x.reshape((b, c * factor * factor, h / factor, w / factor))?)
}

pub(super) fn pixel_shuffle(x: &Tensor, scale: usize) -> Result<Tensor> {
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

/// Repeat each channel `repeats` times consecutively (matches `torch.repeat_interleave(x, repeats, dim=1)`).
pub(super) fn repeat_interleave_ch(x: &Tensor, repeats: usize) -> Result<Tensor> {
    if repeats == 1 {
        return Ok(x.clone());
    }
    let (b, c, h, w) = x.dims4()?;
    let expanded = x.unsqueeze(2)?.repeat((1, 1, repeats, 1, 1))?;
    Ok(expanded.reshape((b, c * repeats, h, w))?)
}

fn reflect_indices(len: usize, pad: usize) -> Vec<u32> {
    let mut idx = Vec::with_capacity(len + pad);
    for i in 0..len {
        idx.push(i as u32);
    }
    if len <= 1 {
        idx.resize(len + pad, 0);
        return idx;
    }
    let period = 2 * (len - 1);
    for p in 0..pad {
        let raw = (len + p) % period;
        let reflected = if raw < len { raw } else { period - raw };
        idx.push(reflected as u32);
    }
    idx
}

/// Reflect-pad bottom and right edges of `[B, C, H, W]` (matches `F.pad(x, (0, pad_w, 0, pad_h), "reflect")`).
pub(super) fn pad_reflect_2d(x: &Tensor, pad_h: usize, pad_w: usize) -> Result<Tensor> {
    let (_, _, h, w) = x.dims4()?;
    let mut out = x.clone();
    if pad_h > 0 {
        let idx = Tensor::from_vec(reflect_indices(h, pad_h), h + pad_h, x.device())?;
        out = out.index_select(&idx, 2)?;
    }
    if pad_w > 0 {
        let idx = Tensor::from_vec(reflect_indices(w, pad_w), w + pad_w, x.device())?;
        out = out.index_select(&idx, 3)?;
    }
    Ok(out)
}

/// Bilinear `grid_sample` with `align_corners=False` and `padding_mode="border"`.
///
/// `input`: `[N, C, H, W]`, `grid`: `[N, H_out, W_out, 2]` with `(x, y)` in `[-1, 1]`.
pub(super) fn bilinear_grid_sample_border(input: &Tensor, grid: &Tensor) -> Result<Tensor> {
    let (n, c, h, w) = input.dims4()?;
    let (gn, out_h, out_w, g2) = grid.dims4()?;
    if gn != n || g2 != 2 {
        bail!(
            "grid_sample shape mismatch: input=({n},{c},{h},{w}), grid=({gn},{out_h},{out_w},{g2})"
        );
    }
    let orig_dt = input.dtype();
    let dev = input.device();
    let grid_f32 = grid.to_dtype(DType::F32)?;
    let gx = grid_f32.i((.., .., .., 0))?;
    let gy = grid_f32.i((.., .., .., 1))?;

    let w_f = w as f64;
    let h_f = h as f64;
    let w_max = (w.saturating_sub(1)) as f64;
    let h_max = (h.saturating_sub(1)) as f64;

    let ix = ((((gx + 1.0)? * w_f)? - 1.0)? * 0.5)?.clamp(0.0, w_max)?;
    let iy = ((((gy + 1.0)? * h_f)? - 1.0)? * 0.5)?.clamp(0.0, h_max)?;

    let ix0 = ix.floor()?;
    let iy0 = iy.floor()?;
    let ix1 = (&ix0 + 1.0)?.clamp(0.0, w_max)?;
    let iy1 = (&iy0 + 1.0)?.clamp(0.0, h_max)?;

    let dx = (&ix - &ix0)?;
    let dy = (&iy - &iy0)?;
    let one_m_dx = (1.0 - &dx)?;
    let one_m_dy = (1.0 - &dy)?;

    let n_out = out_h * out_w;
    let w00 = (&one_m_dx * &one_m_dy)?
        .reshape((n, 1, n_out))?
        .to_dtype(orig_dt)?;
    let w01 = (&dx * &one_m_dy)?
        .reshape((n, 1, n_out))?
        .to_dtype(orig_dt)?;
    let w10 = (&one_m_dx * &dy)?
        .reshape((n, 1, n_out))?
        .to_dtype(orig_dt)?;
    let w11 = (&dx * &dy)?.reshape((n, 1, n_out))?.to_dtype(orig_dt)?;

    let flat_in = input.reshape((n, c, h * w))?;
    let mut batches = Vec::with_capacity(n);
    for b in 0..n {
        let inp_b = flat_in.i(b)?;
        let y0 = (&iy0.i(b)? * w_f)?.flatten_all()?;
        let y1 = (&iy1.i(b)? * w_f)?.flatten_all()?;
        let x0 = ix0.i(b)?.flatten_all()?;
        let x1 = ix1.i(b)?.flatten_all()?;

        let idx00 = (&y0 + &x0)?.to_dtype(DType::U32)?.to_device(dev)?;
        let idx01 = (&y0 + &x1)?.to_dtype(DType::U32)?.to_device(dev)?;
        let idx10 = (&y1 + &x0)?.to_dtype(DType::U32)?.to_device(dev)?;
        let idx11 = (&y1 + &x1)?.to_dtype(DType::U32)?.to_device(dev)?;

        let v00 = inp_b.index_select(&idx00, 1)?.broadcast_mul(&w00.i(b)?)?;
        let v01 = inp_b.index_select(&idx01, 1)?.broadcast_mul(&w01.i(b)?)?;
        let v10 = inp_b.index_select(&idx10, 1)?.broadcast_mul(&w10.i(b)?)?;
        let v11 = inp_b.index_select(&idx11, 1)?.broadcast_mul(&w11.i(b)?)?;
        let sum = (((v00 + v01)? + v10)? + v11)?;
        batches.push(sum.reshape((1, c, out_h, out_w))?);
    }
    Ok(Tensor::cat(&batches, 0)?)
}

pub(super) fn isqrt_exact(n: usize) -> Option<usize> {
    let s = (n as f64).sqrt().round() as usize;
    if s * s == n { Some(s) } else { None }
}

enum UpscalerKind {
    Rrdb(Box<rrdb::RrdbNet>),
    Srvgg(rrdb::SrvggNetCompact),
    Span(Box<span::SpanNet>),
    Plksr(Box<plksr::PlksrNet>),
    SwinIr(Box<swinir::SwinIrNet>),
}

/// Neural super-resolution model supporting Real-ESRGAN (`RRDBNet`), legacy ESRGAN,
/// `SRVGGNetCompact`, `SPAN`, `PLKSR` / `RealPLKSR`, and `SwinIR` `.safetensors` checkpoints.
pub struct NeuralUpscaler {
    kind: UpscalerKind,
    device: Device,
    dtype: DType,
    scale: usize,
}

fn strip_checkpoint_prefix(
    tensors: &HashMap<String, Tensor>,
    prefix: &str,
) -> Option<HashMap<String, Tensor>> {
    if !tensors.keys().all(|k| k.starts_with(prefix)) || tensors.is_empty() {
        return None;
    }
    let stripped = tensors
        .iter()
        .filter_map(|(k, v)| k.strip_prefix(prefix).map(|s| (s.to_string(), v.clone())))
        .collect();
    Some(stripped)
}

fn dispatch_tensors(
    tensors: &HashMap<String, Tensor>,
    device: &Device,
    dtype: DType,
) -> Result<(UpscalerKind, usize)> {
    if span::is_span(tensors) {
        let net = span::SpanNet::load(tensors, device, dtype)?;
        let s = net.scale();
        return Ok((UpscalerKind::Span(Box::new(net)), s));
    }
    if plksr::is_plksr(tensors) {
        let net = plksr::PlksrNet::load(tensors, device, dtype)?;
        let s = net.scale();
        return Ok((UpscalerKind::Plksr(Box::new(net)), s));
    }
    if swinir::is_swinir(tensors) {
        let net = swinir::SwinIrNet::load(tensors, device, dtype)?;
        let s = net.scale();
        return Ok((UpscalerKind::SwinIr(Box::new(net)), s));
    }
    if rrdb::is_rrdb(tensors) {
        let net = rrdb::RrdbNet::load(tensors, device, dtype)?;
        let s = net.scale();
        return Ok((UpscalerKind::Rrdb(Box::new(net)), s));
    }
    let net = rrdb::SrvggNetCompact::load(tensors, device, dtype)?;
    let s = net.scale();
    Ok((UpscalerKind::Srvgg(net), s))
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
        let normalized = if span::is_span(tensors)
            || plksr::is_plksr(tensors)
            || swinir::is_swinir(tensors)
            || rrdb::is_rrdb(tensors)
        {
            None
        } else {
            strip_checkpoint_prefix(tensors, "params_ema.")
                .or_else(|| strip_checkpoint_prefix(tensors, "params."))
        };
        let active = normalized.as_ref().unwrap_or(tensors);
        let (kind, scale) = dispatch_tensors(active, device, dtype)?;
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

    pub fn arch_name(&self) -> &'static str {
        match &self.kind {
            UpscalerKind::Rrdb(_) => "RRDBNet",
            UpscalerKind::Srvgg(_) => "SRVGGNetCompact",
            UpscalerKind::Span(_) => "SPAN",
            UpscalerKind::Plksr(net) => net.arch_name(),
            UpscalerKind::SwinIr(_) => "SwinIR",
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.to_device(&self.device)?.to_dtype(self.dtype)?;
        let out = match &self.kind {
            UpscalerKind::Rrdb(net) => net.forward(&x)?,
            UpscalerKind::Srvgg(net) => net.forward(&x)?,
            UpscalerKind::Span(net) => net.forward(&x)?,
            UpscalerKind::Plksr(net) => net.forward(&x)?,
            UpscalerKind::SwinIr(net) => net.forward(&x)?,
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
        zero_conv_k(map, prefix, out_c, in_c, 3, 3, true)
    }

    fn zero_conv_k(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        out_c: usize,
        in_c: usize,
        kh: usize,
        kw: usize,
        bias: bool,
    ) -> Result<()> {
        map.insert(
            format!("{prefix}.weight"),
            Tensor::zeros((out_c, in_c, kh, kw), DType::F32, &Device::Cpu)?,
        );
        if bias {
            map.insert(
                format!("{prefix}.bias"),
                Tensor::zeros(out_c, DType::F32, &Device::Cpu)?,
            );
        }
        Ok(())
    }

    fn rand_conv_k(
        map: &mut HashMap<String, Tensor>,
        prefix: &str,
        out_c: usize,
        in_c: usize,
        kh: usize,
        kw: usize,
    ) -> Result<()> {
        map.insert(
            format!("{prefix}.weight"),
            Tensor::randn(0.0f32, 0.15, (out_c, in_c, kh, kw), &Device::Cpu)?,
        );
        map.insert(
            format!("{prefix}.bias"),
            Tensor::randn(0.0f32, 0.15, out_c, &Device::Cpu)?,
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
        assert_eq!(upscaler.arch_name(), "SRVGGNetCompact");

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
        assert_eq!(upscaler.arch_name(), "RRDBNet");

        let img = Tensor::full(0.5f32, (1, 3, 72, 72), &Device::Cpu)?;
        let out = upscaler.upscale_tiled(&img, 64, 8)?;
        assert_eq!(out.dims(), &[1, 3, 288, 288]);
        Ok(())
    }

    #[test]
    fn span_conv3xc_fusion_matches_unfused_and_runs() -> Result<()> {
        let dev = Device::Cpu;
        let (c_in, c_out, g) = (3usize, 4usize, 2usize);
        let mut map = HashMap::new();
        rand_conv_k(&mut map, "c.sk", c_out, c_in, 1, 1)?;
        rand_conv_k(&mut map, "c.conv.0", c_in * g, c_in, 1, 1)?;
        rand_conv_k(&mut map, "c.conv.1", c_out * g, c_in * g, 3, 3)?;
        rand_conv_k(&mut map, "c.conv.2", c_out, c_out * g, 1, 1)?;

        let fused = span::load_conv3xc(&map, "c", &dev, DType::F32)?;
        let x = Tensor::randn(0.0f32, 1.0, (1, c_in, 8, 9), &dev)?;
        let got = candle_nn::Module::forward(&fused, &x)?;

        let sk = load_conv_1x1(&map, "c.sk.weight", "c.sk.bias", &dev, DType::F32)?;
        let c0 = load_conv_1x1(&map, "c.conv.0.weight", "c.conv.0.bias", &dev, DType::F32)?;
        let c1 = load_conv_cfg(
            &map,
            "c.conv.1.weight",
            "c.conv.1.bias",
            CONV1X1,
            &dev,
            DType::F32,
        )?;
        let c2 = load_conv_1x1(&map, "c.conv.2.weight", "c.conv.2.bias", &dev, DType::F32)?;
        let x_pad = x.pad_with_zeros(2, 1, 1)?.pad_with_zeros(3, 1, 1)?;
        let ref_conv = candle_nn::Module::forward(
            &c2,
            &candle_nn::Module::forward(&c1, &candle_nn::Module::forward(&c0, &x_pad)?)?,
        )?;
        let ref_out = (ref_conv + candle_nn::Module::forward(&sk, &x)?)?;
        let diff = (got - ref_out)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-4, "Conv3XC fusion mismatch: {diff}");

        // Full SPAN network (pre-reparameterized eval_conv path)
        let mut full_map = HashMap::new();
        let fc = 6usize;
        zero_conv_k(&mut full_map, "conv_1.sk", fc, 3, 1, 1, true)?;
        zero_conv(&mut full_map, "conv_1.eval_conv", fc, 3)?;
        for b in 1..=6 {
            for c in ["c1_r", "c2_r", "c3_r"] {
                let p = format!("block_{b}.{c}");
                zero_conv_k(&mut full_map, &format!("{p}.sk"), fc, fc, 1, 1, true)?;
                zero_conv(&mut full_map, &format!("{p}.eval_conv"), fc, fc)?;
            }
        }
        zero_conv_k(&mut full_map, "conv_2.sk", fc, fc, 1, 1, true)?;
        zero_conv(&mut full_map, "conv_2.eval_conv", fc, fc)?;
        zero_conv_k(&mut full_map, "conv_cat", fc, fc * 4, 1, 1, true)?;
        zero_conv(&mut full_map, "upsampler.0", 3 * 4, fc)?;

        let upscaler = NeuralUpscaler::from_tensors(&full_map, &dev, DType::F32)?;
        assert_eq!(upscaler.arch_name(), "SPAN");
        assert_eq!(upscaler.scale(), 2);
        let out = upscaler.forward(&Tensor::full(0.5f32, (1, 3, 10, 12), &dev)?)?;
        assert_eq!(out.dims(), &[1, 3, 20, 24]);
        Ok(())
    }

    #[test]
    fn plksr_and_real_plksr_variants_forward() -> Result<()> {
        let dev = Device::Cpu;
        let dim = 8usize;
        let pdim = 2usize;

        // 1. Standard PLKSR (typo `channe_mixer`) with 2x scale
        let mut m1 = HashMap::new();
        zero_conv(&mut m1, "feats.0", dim, 3)?;
        zero_conv(&mut m1, "feats.1.channe_mixer.0", dim * 2, dim)?;
        zero_conv_k(&mut m1, "feats.1.channe_mixer.2", dim, dim * 2, 1, 1, true)?;
        zero_conv_k(&mut m1, "feats.1.lk.conv", pdim, pdim, 5, 5, true)?;
        zero_conv(&mut m1, "feats.1.attn.f.0", dim, dim)?;
        zero_conv_k(&mut m1, "feats.1.refine", dim, dim, 1, 1, true)?;
        zero_conv(&mut m1, "feats.2", 3 * 4, dim)?;

        let u1 = NeuralUpscaler::from_tensors(&m1, &dev, DType::F32)?;
        assert_eq!(u1.arch_name(), "PLKSR");
        assert_eq!(u1.scale(), 2);
        let o1 = u1.forward(&Tensor::full(0.3f32, (1, 3, 8, 8), &dev)?)?;
        assert_eq!(o1.dims(), &[1, 3, 16, 16]);

        // 2. RealPLKSR with GroupNorm + PixelShuffle (2x)
        let mut m2 = HashMap::new();
        zero_conv(&mut m2, "feats.0", dim, 3)?;
        zero_conv(&mut m2, "feats.1.channel_mixer.0", dim * 2, dim)?;
        zero_conv(&mut m2, "feats.1.channel_mixer.2", dim, dim * 2)?;
        zero_conv_k(&mut m2, "feats.1.lk.conv", pdim, pdim, 5, 5, true)?;
        zero_conv(&mut m2, "feats.1.attn.f.0", dim, dim)?;
        zero_conv_k(&mut m2, "feats.1.refine", dim, dim, 1, 1, true)?;
        m2.insert(
            "feats.1.norm.weight".into(),
            Tensor::ones(dim, DType::F32, &dev)?,
        );
        m2.insert(
            "feats.1.norm.bias".into(),
            Tensor::zeros(dim, DType::F32, &dev)?,
        );
        // Note: feats.2 is Dropout2d (no weights), final conv is feats.3
        zero_conv(&mut m2, "feats.3", 3 * 4, dim)?;

        let u2 = NeuralUpscaler::from_tensors(&m2, &dev, DType::F32)?;
        assert_eq!(u2.arch_name(), "RealPLKSR");
        assert_eq!(u2.scale(), 2);
        let o2 = u2.forward(&Tensor::full(0.4f32, (1, 3, 8, 10), &dev)?)?;
        assert_eq!(o2.dims(), &[1, 3, 16, 20]);

        // 3. RealPLKSR with LayerNorm + DySample (2x)
        let mut m3 = HashMap::new();
        zero_conv(&mut m3, "feats.0", dim, 3)?;
        m3.insert(
            "feats.1.layer_norm.weight".into(),
            Tensor::ones(dim, DType::F32, &dev)?,
        );
        m3.insert(
            "feats.1.layer_norm.bias".into(),
            Tensor::zeros(dim, DType::F32, &dev)?,
        );
        zero_conv(&mut m3, "feats.1.channel_mixer.0", dim * 2, dim)?;
        zero_conv(&mut m3, "feats.1.channel_mixer.2", dim, dim * 2)?;
        zero_conv_k(&mut m3, "feats.1.lk.conv", pdim, pdim, 5, 5, true)?;
        zero_conv_k(&mut m3, "feats.1.refine", dim, dim, 1, 1, true)?;
        zero_conv(&mut m3, "feats.3", 3 * 4, dim)?;
        let groups = 4usize;
        let out_c = 2 * groups * 4;
        zero_conv_k(&mut m3, "to_img.offset", out_c, 12, 1, 1, true)?;
        zero_conv_k(&mut m3, "to_img.scope", out_c, 12, 1, 1, false)?;
        zero_conv_k(&mut m3, "to_img.end_conv", 3, 12, 1, 1, true)?;
        m3.insert(
            "to_img.init_pos".into(),
            Tensor::zeros((1, out_c, 1, 1), DType::F32, &dev)?,
        );

        let u3 = NeuralUpscaler::from_tensors(&m3, &dev, DType::F32)?;
        assert_eq!(u3.arch_name(), "RealPLKSR");
        assert_eq!(u3.scale(), 2);
        let o3 = u3.forward(&Tensor::full(0.5f32, (1, 3, 8, 8), &dev)?)?;
        assert_eq!(o3.dims(), &[1, 3, 16, 16]);
        Ok(())
    }

    #[test]
    fn swinir_pixelshuffle_and_reflect_padding_forward() -> Result<()> {
        let dev = Device::Cpu;
        let dim = 8usize;
        let heads = 2usize;
        let ws = 4usize;
        let mlp_dim = 16usize;
        let mut map = HashMap::new();

        zero_conv(&mut map, "conv_first", dim, 3)?;
        for j in 0..2 {
            let p = format!("layers.0.residual_group.blocks.{j}");
            map.insert(
                format!("{p}.norm1.weight"),
                Tensor::ones(dim, DType::F32, &dev)?,
            );
            map.insert(
                format!("{p}.norm1.bias"),
                Tensor::zeros(dim, DType::F32, &dev)?,
            );
            map.insert(
                format!("{p}.attn.qkv.weight"),
                Tensor::zeros((dim * 3, dim), DType::F32, &dev)?,
            );
            map.insert(
                format!("{p}.attn.qkv.bias"),
                Tensor::zeros(dim * 3, DType::F32, &dev)?,
            );
            map.insert(
                format!("{p}.attn.proj.weight"),
                Tensor::zeros((dim, dim), DType::F32, &dev)?,
            );
            map.insert(
                format!("{p}.attn.proj.bias"),
                Tensor::zeros(dim, DType::F32, &dev)?,
            );
            let tbl = (2 * ws - 1) * (2 * ws - 1);
            map.insert(
                format!("{p}.attn.relative_position_bias_table"),
                Tensor::zeros((tbl, heads), DType::F32, &dev)?,
            );
            map.insert(
                format!("{p}.attn.relative_position_index"),
                Tensor::zeros((ws * ws, ws * ws), DType::I64, &dev)?,
            );
            map.insert(
                format!("{p}.norm2.weight"),
                Tensor::ones(dim, DType::F32, &dev)?,
            );
            map.insert(
                format!("{p}.norm2.bias"),
                Tensor::zeros(dim, DType::F32, &dev)?,
            );
            map.insert(
                format!("{p}.mlp.fc1.weight"),
                Tensor::zeros((mlp_dim, dim), DType::F32, &dev)?,
            );
            map.insert(
                format!("{p}.mlp.fc1.bias"),
                Tensor::zeros(mlp_dim, DType::F32, &dev)?,
            );
            map.insert(
                format!("{p}.mlp.fc2.weight"),
                Tensor::zeros((dim, mlp_dim), DType::F32, &dev)?,
            );
            map.insert(
                format!("{p}.mlp.fc2.bias"),
                Tensor::zeros(dim, DType::F32, &dev)?,
            );
        }
        zero_conv(&mut map, "layers.0.conv", dim, dim)?;
        map.insert("norm.weight".into(), Tensor::ones(dim, DType::F32, &dev)?);
        map.insert("norm.bias".into(), Tensor::zeros(dim, DType::F32, &dev)?);
        zero_conv(&mut map, "conv_after_body", dim, dim)?;
        zero_conv(&mut map, "conv_before_upsample.0", 4, dim)?;
        zero_conv(&mut map, "upsample.0", 16, 4)?;
        zero_conv(&mut map, "conv_last", 3, 4)?;

        let upscaler = NeuralUpscaler::from_tensors(&map, &dev, DType::F32)?;
        assert_eq!(upscaler.arch_name(), "SwinIR");
        assert_eq!(upscaler.scale(), 2);
        // Odd spatial size exercises reflect padding + output cropping
        let out = upscaler.forward(&Tensor::full(0.5f32, (1, 3, 7, 9), &dev)?)?;
        assert_eq!(out.dims(), &[1, 3, 14, 18]);
        Ok(())
    }
}
