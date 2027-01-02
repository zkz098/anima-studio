use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::{Conv2d, LayerNorm, Linear, Module};

use super::{
    isqrt_exact, leaky_relu, load_conv, load_conv_1x1, pad_reflect_2d, pixel_shuffle,
    pixel_unshuffle,
};

const LN_EPS: f64 = 1e-5;
const RGB_MEAN: [f32; 3] = [0.4488, 0.4371, 0.4040];

pub(super) fn is_swinir(tensors: &HashMap<String, Tensor>) -> bool {
    let has_first =
        tensors.contains_key("conv_first.weight") || tensors.contains_key("conv_first.1.weight");
    has_first
        && tensors.contains_key("layers.0.residual_group.blocks.0.norm1.weight")
        && tensors.contains_key("layers.0.residual_group.blocks.0.attn.relative_position_index")
}

fn load_layer_norm(
    tensors: &HashMap<String, Tensor>,
    prefix: &str,
    device: &Device,
) -> Result<LayerNorm> {
    let w = tensors
        .get(&format!("{prefix}.weight"))
        .with_context(|| format!("missing `{prefix}.weight`"))?
        .to_device(device)?
        .to_dtype(DType::F32)?;
    let b = tensors
        .get(&format!("{prefix}.bias"))
        .with_context(|| format!("missing `{prefix}.bias`"))?
        .to_device(device)?
        .to_dtype(DType::F32)?;
    Ok(LayerNorm::new(w, b, LN_EPS))
}

fn load_linear(
    tensors: &HashMap<String, Tensor>,
    prefix: &str,
    device: &Device,
    dtype: DType,
) -> Result<Linear> {
    let w = tensors
        .get(&format!("{prefix}.weight"))
        .with_context(|| format!("missing `{prefix}.weight`"))?
        .to_device(device)?
        .to_dtype(dtype)?;
    let b = tensors
        .get(&format!("{prefix}.bias"))
        .map(|t| t.to_device(device)?.to_dtype(dtype))
        .transpose()?;
    Ok(Linear::new(w, b))
}

fn layer_norm_f32(ln: &LayerNorm, x: &Tensor) -> Result<Tensor> {
    let orig_dt = x.dtype();
    let xf = if orig_dt == DType::F32 {
        x.clone()
    } else {
        x.to_dtype(DType::F32)?
    };
    let out = ln.forward(&xf)?;
    if orig_dt == DType::F32 {
        Ok(out)
    } else {
        Ok(out.to_dtype(orig_dt)?)
    }
}

fn window_partition(x: &Tensor, ws: usize) -> Result<Tensor> {
    let (b, h, w, c) = x.dims4()?;
    let nh = h / ws;
    let nw = w / ws;
    let x = x.reshape((b, nh, ws, nw, ws, c))?;
    let x = x.permute((0, 1, 3, 2, 4, 5))?.contiguous()?;
    Ok(x.reshape((b * nh * nw, ws * ws, c))?)
}

fn window_reverse(windows: &Tensor, ws: usize, h: usize, w: usize) -> Result<Tensor> {
    let c = windows.dim(2)?;
    let nh = h / ws;
    let nw = w / ws;
    let b = windows.dim(0)? / (nh * nw);
    let x = windows.reshape((b, nh, nw, ws, ws, c))?;
    let x = x.permute((0, 1, 3, 2, 4, 5))?.contiguous()?;
    Ok(x.reshape((b, h, w, c))?)
}

fn roll_2d(x: &Tensor, shift_h: usize, shift_w: usize, forward_neg: bool) -> Result<Tensor> {
    let (_, h, w, _) = x.dims4()?;
    let mut out = x.clone();
    if shift_h > 0 {
        let s = if forward_neg { shift_h } else { h - shift_h };
        let head = out.narrow(1, 0, s)?;
        let tail = out.narrow(1, s, h - s)?;
        out = Tensor::cat(&[&tail, &head], 1)?;
    }
    if shift_w > 0 {
        let s = if forward_neg { shift_w } else { w - shift_w };
        let head = out.narrow(2, 0, s)?;
        let tail = out.narrow(2, s, w - s)?;
        out = Tensor::cat(&[&tail, &head], 2)?;
    }
    Ok(out)
}

fn swin_region(pos: usize, len: usize, ws: usize, shift: usize) -> usize {
    if pos < len - ws {
        0
    } else if pos < len - shift {
        1
    } else {
        2
    }
}

fn fill_window_mask(
    out: &mut [f32],
    ids: &mut [usize],
    dims: (usize, usize, usize, usize),
    win_origin: (usize, usize),
) {
    let (h, w, ws, shift) = dims;
    let (wy, wx) = win_origin;
    let n_tok = ws * ws;
    for dy in 0..ws {
        let ry = swin_region(wy * ws + dy, h, ws, shift);
        for dx in 0..ws {
            let rx = swin_region(wx * ws + dx, w, ws, shift);
            ids[dy * ws + dx] = ry * 3 + rx;
        }
    }
    for i in 0..n_tok {
        let row = &mut out[i * n_tok..(i + 1) * n_tok];
        for (j, cell) in row.iter_mut().enumerate() {
            if ids[i] != ids[j] {
                *cell = -100.0;
            }
        }
    }
}

fn calculate_swin_mask(
    h: usize,
    w: usize,
    ws: usize,
    shift: usize,
    device: &Device,
) -> Result<Tensor> {
    let nh = h / ws;
    let nw = w / ws;
    let n_win = nh * nw;
    let n_tok = ws * ws;
    let win_stride = n_tok * n_tok;
    let mut data = vec![0.0f32; n_win * win_stride];
    let mut ids = vec![0usize; n_tok];
    for wy in 0..nh {
        for wx in 0..nw {
            let base = (wy * nw + wx) * win_stride;
            fill_window_mask(
                &mut data[base..base + win_stride],
                &mut ids,
                (h, w, ws, shift),
                (wy, wx),
            );
        }
    }
    Ok(Tensor::from_vec(data, (n_win, 1, n_tok, n_tok), device)?)
}

fn load_rel_pos_bias(
    tensors: &HashMap<String, Tensor>,
    prefix: &str,
    ws: usize,
    device: &Device,
) -> Result<(Tensor, usize)> {
    let table = tensors
        .get(&format!("{prefix}.relative_position_bias_table"))
        .with_context(|| format!("missing `{prefix}.relative_position_bias_table`"))?
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?;
    let num_heads = table.dim(1)?;
    let index = tensors
        .get(&format!("{prefix}.relative_position_index"))
        .with_context(|| format!("missing `{prefix}.relative_position_index`"))?
        .to_device(&Device::Cpu)?
        .to_dtype(DType::U32)?
        .flatten_all()?;
    let n_tok = ws * ws;
    let bias = table
        .index_select(&index, 0)?
        .reshape((n_tok, n_tok, num_heads))?
        .permute((2, 0, 1))?
        .contiguous()?
        .reshape((1, num_heads, n_tok, n_tok))?
        .to_device(device)?;
    Ok((bias, num_heads))
}

struct WindowAttention {
    qkv: Linear,
    proj: Linear,
    rel_pos_bias_f32: Tensor,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl WindowAttention {
    fn load(
        tensors: &HashMap<String, Tensor>,
        prefix: &str,
        ws: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let qkv = load_linear(tensors, &format!("{prefix}.qkv"), device, dtype)?;
        let proj = load_linear(tensors, &format!("{prefix}.proj"), device, dtype)?;
        let dim = proj.weight().dim(0)?;
        let (rel_pos_bias_f32, num_heads) = load_rel_pos_bias(tensors, prefix, ws, device)?;
        let head_dim = dim / num_heads;
        let scale = 1.0 / (head_dim as f64).sqrt();
        Ok(Self {
            qkv,
            proj,
            rel_pos_bias_f32,
            num_heads,
            head_dim,
            scale,
        })
    }

    fn forward(&self, x: &Tensor, mask_f32: Option<&Tensor>) -> Result<Tensor> {
        let orig_dt = x.dtype();
        let (bw, n, c) = x.dims3()?;
        let qkv = self
            .qkv
            .forward(x)?
            .reshape((bw, n, 3, self.num_heads, self.head_dim))?
            .permute((2, 0, 3, 1, 4))?
            .to_dtype(DType::F32)?;
        let q = (qkv.get(0)? * self.scale)?;
        let k = qkv.get(1)?;
        let v = qkv.get(2)?;

        let mut attn = q
            .matmul(&k.transpose(2, 3)?)?
            .broadcast_add(&self.rel_pos_bias_f32)?;
        if let Some(m) = mask_f32 {
            let nw = m.dim(0)?;
            let b = bw / nw;
            attn = attn
                .reshape((b, nw, self.num_heads, n, n))?
                .broadcast_add(&m.unsqueeze(0)?)?
                .reshape((bw, self.num_heads, n, n))?;
        }
        let attn = candle_nn::ops::softmax_last_dim(&attn)?;
        let out = attn
            .matmul(&v)?
            .transpose(1, 2)?
            .reshape((bw, n, c))?
            .to_dtype(orig_dt)?;
        Ok(self.proj.forward(&out)?)
    }
}

struct SwinBlock {
    norm1: LayerNorm,
    attn: WindowAttention,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    window_size: usize,
    shift_size: usize,
}

impl SwinBlock {
    fn load(
        tensors: &HashMap<String, Tensor>,
        prefix: &str,
        ws: usize,
        shift_size: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        Ok(Self {
            norm1: load_layer_norm(tensors, &format!("{prefix}.norm1"), device)?,
            attn: WindowAttention::load(tensors, &format!("{prefix}.attn"), ws, device, dtype)?,
            norm2: load_layer_norm(tensors, &format!("{prefix}.norm2"), device)?,
            fc1: load_linear(tensors, &format!("{prefix}.mlp.fc1"), device, dtype)?,
            fc2: load_linear(tensors, &format!("{prefix}.mlp.fc2"), device, dtype)?,
            window_size: ws,
            shift_size,
        })
    }

    fn forward(&self, x: &Tensor, h: usize, w: usize, mask_f32: Option<&Tensor>) -> Result<Tensor> {
        let (b, l, c) = x.dims3()?;
        let norm1 = layer_norm_f32(&self.norm1, x)?.reshape((b, h, w, c))?;
        let shifted = if self.shift_size > 0 {
            roll_2d(&norm1, self.shift_size, self.shift_size, true)?
        } else {
            norm1
        };
        let wins = window_partition(&shifted, self.window_size)?;
        let active_mask = if self.shift_size > 0 { mask_f32 } else { None };
        let attn_out = self.attn.forward(&wins, active_mask)?;
        let merged = window_reverse(&attn_out, self.window_size, h, w)?;
        let unshifted = if self.shift_size > 0 {
            roll_2d(&merged, self.shift_size, self.shift_size, false)?
        } else {
            merged
        };
        let x1 = (x + unshifted.reshape((b, l, c))?)?;
        let mlp = self.fc2.forward(
            &self
                .fc1
                .forward(&layer_norm_f32(&self.norm2, &x1)?)?
                .gelu()?,
        )?;
        Ok((x1 + mlp)?)
    }
}

enum ResConv {
    One(Conv2d),
    Three(Conv2d, Conv2d, Conv2d),
}

impl ResConv {
    fn load(
        tensors: &HashMap<String, Tensor>,
        prefix: &str,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let one_w = format!("{prefix}.weight");
        if tensors.contains_key(&one_w) {
            return Ok(Self::One(load_conv(
                tensors,
                &one_w,
                &format!("{prefix}.bias"),
                device,
                dtype,
            )?));
        }
        let c0 = load_conv(
            tensors,
            &format!("{prefix}.0.weight"),
            &format!("{prefix}.0.bias"),
            device,
            dtype,
        )?;
        let c1 = load_conv_1x1(
            tensors,
            &format!("{prefix}.2.weight"),
            &format!("{prefix}.2.bias"),
            device,
            dtype,
        )?;
        let c2 = load_conv(
            tensors,
            &format!("{prefix}.4.weight"),
            &format!("{prefix}.4.bias"),
            device,
            dtype,
        )?;
        Ok(Self::Three(c0, c1, c2))
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::One(c) => Ok(c.forward(x)?),
            Self::Three(c0, c1, c2) => {
                let h = leaky_relu(&c0.forward(x)?, 0.2)?;
                let h = leaky_relu(&c1.forward(&h)?, 0.2)?;
                Ok(c2.forward(&h)?)
            }
        }
    }
}

struct Rstb {
    blocks: Vec<SwinBlock>,
    conv: ResConv,
}

impl Rstb {
    fn load(
        tensors: &HashMap<String, Tensor>,
        idx: usize,
        ws: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let mut blocks = Vec::new();
        let mut j = 0usize;
        loop {
            let p = format!("layers.{idx}.residual_group.blocks.{j}");
            if !tensors.contains_key(&format!("{p}.norm1.weight")) {
                break;
            }
            let shift = if j.is_multiple_of(2) { 0 } else { ws / 2 };
            blocks.push(SwinBlock::load(tensors, &p, ws, shift, device, dtype)?);
            j += 1;
        }
        if blocks.is_empty() {
            bail!("SwinIR RSTB layer {idx} contains zero blocks");
        }
        let conv = ResConv::load(tensors, &format!("layers.{idx}.conv"), device, dtype)?;
        Ok(Self { blocks, conv })
    }

    fn forward(&self, x: &Tensor, h: usize, w: usize, mask_f32: Option<&Tensor>) -> Result<Tensor> {
        let (b, l, c) = x.dims3()?;
        let mut cur = x.clone();
        for blk in &self.blocks {
            cur = blk.forward(&cur, h, w, mask_f32)?;
        }
        let img = cur.transpose(1, 2)?.reshape((b, c, h, w))?;
        let conv_out = self
            .conv
            .forward(&img)?
            .reshape((b, c, l))?
            .transpose(1, 2)?;
        Ok((conv_out + x)?)
    }
}

enum SwinUpsampler {
    NearestConv {
        conv_before: Conv2d,
        conv_ups: Vec<Conv2d>,
        conv_hr: Conv2d,
        conv_last: Conv2d,
    },
    PixelShuffle {
        conv_before: Conv2d,
        stages: Vec<(Conv2d, usize)>,
        conv_last: Conv2d,
    },
    PixelShuffleDirect {
        conv: Conv2d,
        scale: usize,
    },
    None {
        conv_last: Conv2d,
    },
}

fn load_upsampler(
    tensors: &HashMap<String, Tensor>,
    out_ch: usize,
    device: &Device,
    dtype: DType,
) -> Result<(SwinUpsampler, usize)> {
    if tensors.contains_key("conv_before_upsample.0.weight") {
        let conv_before = load_conv(
            tensors,
            "conv_before_upsample.0.weight",
            "conv_before_upsample.0.bias",
            device,
            dtype,
        )?;
        let conv_last = load_conv(tensors, "conv_last.weight", "conv_last.bias", device, dtype)?;
        if tensors.contains_key("conv_up1.weight") {
            let mut conv_ups = Vec::new();
            let mut i = 1usize;
            while tensors.contains_key(&format!("conv_up{i}.weight")) {
                conv_ups.push(load_conv(
                    tensors,
                    &format!("conv_up{i}.weight"),
                    &format!("conv_up{i}.bias"),
                    device,
                    dtype,
                )?);
                i += 1;
            }
            let conv_hr = load_conv(tensors, "conv_hr.weight", "conv_hr.bias", device, dtype)?;
            let scale = 1usize << conv_ups.len();
            return Ok((
                SwinUpsampler::NearestConv {
                    conv_before,
                    conv_ups,
                    conv_hr,
                    conv_last,
                },
                scale,
            ));
        }
        let num_feat = conv_before.weight().dim(0)?;
        let mut stages = Vec::new();
        let mut scale = 1usize;
        let mut i = 0usize;
        while let Some(w) = tensors.get(&format!("upsample.{i}.weight")) {
            let stage_out = w.dim(0)?;
            let factor = isqrt_exact(stage_out / num_feat)
                .with_context(|| format!("SwinIR upsample.{i} channels {stage_out} invalid"))?;
            stages.push((
                load_conv(
                    tensors,
                    &format!("upsample.{i}.weight"),
                    &format!("upsample.{i}.bias"),
                    device,
                    dtype,
                )?,
                factor,
            ));
            scale *= factor;
            i += 2;
        }
        return Ok((
            SwinUpsampler::PixelShuffle {
                conv_before,
                stages,
                conv_last,
            },
            scale,
        ));
    }

    if tensors.contains_key("upsample.0.weight") {
        let conv = load_conv(
            tensors,
            "upsample.0.weight",
            "upsample.0.bias",
            device,
            dtype,
        )?;
        let up_out = conv.weight().dim(0)?;
        let scale = isqrt_exact(up_out / out_ch)
            .with_context(|| format!("SwinIR direct upsample channels {up_out} invalid"))?;
        return Ok((SwinUpsampler::PixelShuffleDirect { conv, scale }, scale));
    }

    let conv_last = load_conv(tensors, "conv_last.weight", "conv_last.bias", device, dtype)?;
    Ok((SwinUpsampler::None { conv_last }, 1))
}

/// SwinIR super-resolution / restoration network.
pub(super) struct SwinIrNet {
    conv_first: Conv2d,
    patch_norm: Option<LayerNorm>,
    layers: Vec<Rstb>,
    norm: LayerNorm,
    conv_after_body: ResConv,
    upsampler: SwinUpsampler,
    mean: Option<Tensor>,
    img_range: f64,
    window_size: usize,
    start_unshuffle: usize,
    real_scale: usize,
}

impl SwinIrNet {
    pub(super) fn load(
        tensors: &HashMap<String, Tensor>,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let (first_w, first_b, has_unshuffle) = if tensors.contains_key("conv_first.1.weight") {
            ("conv_first.1.weight", "conv_first.1.bias", true)
        } else {
            ("conv_first.weight", "conv_first.bias", false)
        };
        let conv_first = load_conv(tensors, first_w, first_b, device, dtype)?;
        let in_ch = conv_first.weight().dim(1)?;
        let start_unshuffle = if has_unshuffle {
            isqrt_exact(in_ch / 3).unwrap_or(1)
        } else {
            1
        };
        let in_nc = in_ch / (start_unshuffle * start_unshuffle);
        let out_ch = tensors
            .get("conv_last.weight")
            .map(|t| t.dim(0))
            .transpose()?
            .unwrap_or(in_nc);

        let rpi = tensors
            .get("layers.0.residual_group.blocks.0.attn.relative_position_index")
            .context("SwinIR missing relative_position_index")?;
        let window_size = isqrt_exact(rpi.dim(0)?)
            .context("SwinIR relative_position_index dim0 is not a square")?;

        let patch_norm = if tensors.contains_key("patch_embed.norm.weight") {
            Some(load_layer_norm(tensors, "patch_embed.norm", device)?)
        } else {
            None
        };

        let mut layers = Vec::new();
        let mut idx = 0usize;
        while tensors.contains_key(&format!(
            "layers.{idx}.residual_group.blocks.0.norm1.weight"
        )) {
            layers.push(Rstb::load(tensors, idx, window_size, device, dtype)?);
            idx += 1;
        }
        let norm = load_layer_norm(tensors, "norm", device)?;
        let conv_after_body = ResConv::load(tensors, "conv_after_body", device, dtype)?;
        let (upsampler, upscale) = load_upsampler(tensors, out_ch, device, dtype)?;
        let real_scale = (upscale / start_unshuffle).max(1);
        let img_range = if window_size == 7 { 255.0 } else { 1.0 };
        let mean = if in_nc == 3 {
            Some(Tensor::from_slice(&RGB_MEAN, (1, 3, 1, 1), device)?.to_dtype(dtype)?)
        } else {
            None
        };

        Ok(Self {
            conv_first,
            patch_norm,
            layers,
            norm,
            conv_after_body,
            upsampler,
            mean,
            img_range,
            window_size,
            start_unshuffle,
            real_scale,
        })
    }

    pub(super) fn scale(&self) -> usize {
        self.real_scale
    }

    fn forward_features(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let mut tokens = x.reshape((b, c, h * w))?.transpose(1, 2)?;
        if let Some(pn) = &self.patch_norm {
            tokens = layer_norm_f32(pn, &tokens)?;
        }
        let shift = self.window_size / 2;
        let mask_f32 = if shift > 0 && h > self.window_size && w > self.window_size {
            Some(calculate_swin_mask(
                h,
                w,
                self.window_size,
                shift,
                x.device(),
            )?)
        } else {
            None
        };
        for layer in &self.layers {
            tokens = layer.forward(&tokens, h, w, mask_f32.as_ref())?;
        }
        let tokens = layer_norm_f32(&self.norm, &tokens)?;
        Ok(tokens.transpose(1, 2)?.reshape((b, c, h, w))?)
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (_, _, orig_h, orig_w) = x.dims4()?;
        let mult = self.window_size * self.start_unshuffle;
        let pad_h = (mult - (orig_h % mult)) % mult;
        let pad_w = (mult - (orig_w % mult)) % mult;
        let mut inp = if pad_h > 0 || pad_w > 0 {
            pad_reflect_2d(x, pad_h, pad_w)?
        } else {
            x.clone()
        };

        if let Some(m) = &self.mean {
            inp = (inp.broadcast_sub(m)? * self.img_range)?;
        } else {
            inp = (inp * self.img_range)?;
        }
        if self.start_unshuffle > 1 {
            inp = pixel_unshuffle(&inp, self.start_unshuffle)?;
        }

        let x_first = self.conv_first.forward(&inp)?;
        let body = (self
            .conv_after_body
            .forward(&self.forward_features(&x_first)?)?
            + &x_first)?;

        let mut out = match &self.upsampler {
            SwinUpsampler::NearestConv {
                conv_before,
                conv_ups,
                conv_hr,
                conv_last,
            } => {
                let mut h = leaky_relu(&conv_before.forward(&body)?, 0.2)?;
                for up in conv_ups {
                    let (_, _, ch, cw) = h.dims4()?;
                    let up_x = h.upsample_nearest2d(ch * 2, cw * 2)?;
                    h = leaky_relu(&up.forward(&up_x)?, 0.2)?;
                }
                h = leaky_relu(&conv_hr.forward(&h)?, 0.2)?;
                conv_last.forward(&h)?
            }
            SwinUpsampler::PixelShuffle {
                conv_before,
                stages,
                conv_last,
            } => {
                let mut h = leaky_relu(&conv_before.forward(&body)?, 0.2)?;
                for (conv, factor) in stages {
                    h = pixel_shuffle(&conv.forward(&h)?, *factor)?;
                }
                conv_last.forward(&h)?
            }
            SwinUpsampler::PixelShuffleDirect { conv, scale } => {
                pixel_shuffle(&conv.forward(&body)?, *scale)?
            }
            SwinUpsampler::None { conv_last } => conv_last.forward(&body)?,
        };

        out = (out / self.img_range)?;
        if let Some(m) = &self.mean {
            out = out.broadcast_add(m)?;
        }
        if pad_h > 0 || pad_w > 0 {
            out = out.narrow(2, 0, orig_h * self.real_scale)?.narrow(
                3,
                0,
                orig_w * self.real_scale,
            )?;
        }
        Ok(out)
    }
}
