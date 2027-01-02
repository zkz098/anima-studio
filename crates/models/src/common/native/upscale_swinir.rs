use anima_tensor::{DType, Device, Tensor, VarPrefix};
use anyhow::{Context, Result, bail};

use super::upscale::{native_leaky_relu, native_pixel_shuffle_nhwc};
use super::vae::native_upsample_2x_nhwc;
use super::{NativeLinearLayer, NativeVaeConv2d};

const LN_EPS: f32 = 1e-5;
const RGB_MEAN: [f32; 3] = [0.4488, 0.4371, 0.4040];

fn isqrt_exact(n: usize) -> Option<usize> {
    let s = (n as f64).sqrt().round() as usize;
    (s * s == n).then_some(s)
}

pub(super) fn is_native_swinir(vb: &VarPrefix) -> bool {
    let has_first =
        vb.contains_tensor("conv_first.weight") || vb.contains_tensor("conv_first.1.weight");
    has_first
        && vb.contains_tensor("layers.0.residual_group.blocks.0.norm1.weight")
        && vb.contains_tensor("layers.0.residual_group.blocks.0.attn.relative_position_index")
}

struct NativeLayerNormF32 {
    weight: Tensor,
    bias: Tensor,
}

impl NativeLayerNormF32 {
    fn load(vb: &VarPrefix, prefix: &str) -> Result<Self> {
        let p = vb.pp(prefix);
        Ok(Self {
            weight: p.get_raw("weight")?.to_dtype(DType::F32)?,
            bias: p.get_raw("bias")?.to_dtype(DType::F32)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dt = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        let last = xf.rank() - 1;
        let mean = xf.mean_last_dim()?.unsqueeze(last)?;
        let diff = xf.broadcast_sub(&mean)?;
        let var = diff.mul(&diff)?.mean_last_dim()?.unsqueeze(last)?;
        let normed = diff.broadcast_div(&var.affine(1.0, LN_EPS)?.sqrt()?)?;
        Ok(normed
            .broadcast_mul(&self.weight)?
            .broadcast_add(&self.bias)?
            .to_dtype(orig_dt)?)
    }
}

fn load_conv3x3(vb: &VarPrefix, prefix: &str) -> Result<NativeVaeConv2d> {
    let (p, (oc, ic, _, _)) = (vb.pp(prefix), vb.pp(prefix).get_raw("weight")?.dims4()?);
    NativeVaeConv2d::load(&p, oc, ic, 3, 1)
}
fn load_conv1x1(vb: &VarPrefix, prefix: &str) -> Result<NativeVaeConv2d> {
    let (p, (oc, ic, _, _)) = (vb.pp(prefix), vb.pp(prefix).get_raw("weight")?.dims4()?);
    NativeVaeConv2d::load(&p, oc, ic, 1, 0)
}

fn load_lin(vb: &VarPrefix, prefix: &str) -> Result<NativeLinearLayer> {
    let p = vb.pp(prefix);
    let (out_d, in_d) = p.get_raw("weight")?.dims2()?;
    NativeLinearLayer::load_dense(&p, in_d, out_d, true)
}

fn window_partition(x: &Tensor, ws: usize) -> Result<Tensor> {
    let (b, h, w, c) = x.dims4()?;
    let nh = h / ws;
    let nw = w / ws;
    Ok(x.reshape([b, nh, ws, nw, ws, c])?
        .permute(&[0, 1, 3, 2, 4, 5])?
        .contiguous()?
        .reshape((b * nh * nw, ws * ws, c))?)
}

fn window_reverse(windows: &Tensor, ws: usize, h: usize, w: usize) -> Result<Tensor> {
    let c = windows.dims()[2];
    let nh = h / ws;
    let nw = w / ws;
    let b = windows.dims()[0] / (nh * nw);
    Ok(windows
        .reshape([b, nh, nw, ws, ws, c])?
        .permute(&[0, 1, 3, 2, 4, 5])?
        .contiguous()?
        .reshape((b, h, w, c))?)
}

fn roll_2d_nhwc(x: &Tensor, shift_h: usize, shift_w: usize, forward_neg: bool) -> Result<Tensor> {
    let (_, h, w, _) = x.dims4()?;
    let mut out = x.clone();
    if shift_h > 0 {
        let s = if forward_neg { shift_h } else { h - shift_h };
        let head = out.narrow(1, 0, s)?.contiguous()?;
        let tail = out.narrow(1, s, h - s)?.contiguous()?;
        out = Tensor::cat(&[&tail, &head], 1)?;
    }
    if shift_w > 0 {
        let s = if forward_neg { shift_w } else { w - shift_w };
        let head = out.narrow(2, 0, s)?.contiguous()?;
        let tail = out.narrow(2, s, w - s)?.contiguous()?;
        out = Tensor::cat(&[&tail, &head], 2)?;
    }
    Ok(out)
}

fn reflect_indices(len: usize, pad: usize) -> Vec<usize> {
    let mut idx = Vec::with_capacity(len + pad);
    for i in 0..len {
        idx.push(i);
    }
    if len <= 1 {
        idx.resize(len + pad, 0);
        return idx;
    }
    let period = 2 * (len - 1);
    for p in 0..pad {
        let raw = (len + p) % period;
        idx.push(if raw < len { raw } else { period - raw });
    }
    idx
}

fn pad_reflect_axis_nhwc(out: &Tensor, axis: usize, pad: usize) -> Result<Tensor> {
    if pad == 0 {
        return Ok(out.clone());
    }
    let len = out.dims()[axis];
    let slices: Vec<Tensor> = reflect_indices(len, pad)
        .into_iter()
        .skip(len)
        .map(|i| out.narrow(axis, i, 1).and_then(|t| t.contiguous()))
        .collect::<std::result::Result<_, _>>()?;
    let mut refs = vec![out];
    refs.extend(slices.iter());
    Ok(Tensor::cat(&refs, axis)?)
}

fn pad_reflect_2d_nhwc(x: &Tensor, pad_h: usize, pad_w: usize) -> Result<Tensor> {
    pad_reflect_2d_impl(x, pad_h, pad_w)
}

fn pad_reflect_2d_impl(x: &Tensor, pad_h: usize, pad_w: usize) -> Result<Tensor> {
    let h_padded = pad_reflect_axis_nhwc(x, 1, pad_h)?;
    pad_reflect_axis_nhwc(&h_padded, 2, pad_w)
}

fn native_pixel_unshuffle_nhwc(x: &Tensor, factor: usize) -> Result<Tensor> {
    if factor == 1 {
        return Ok(x.clone());
    }
    let (b, h, w, c) = x.dims4()?;
    if !h.is_multiple_of(factor) || !w.is_multiple_of(factor) {
        bail!("pixel_unshuffle({factor}) requires H,W divisible by {factor}, got ({h},{w})");
    }
    Ok(x.reshape([b, h / factor, factor, w / factor, factor, c])?
        .permute(&[0, 1, 3, 5, 2, 4])?
        .contiguous()?
        .reshape((b, h / factor, w / factor, c * factor * factor))?)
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
    Ok(Tensor::from_slice(&data, (n_win, 1, n_tok, n_tok), device)?)
}

fn load_rel_pos_bias(
    vb: &VarPrefix,
    prefix: &str,
    ws: usize,
    device: &Device,
) -> Result<(Tensor, usize)> {
    let p = vb.pp(prefix);
    let table_t = p
        .get_raw("relative_position_bias_table")?
        .to_dtype(DType::F32)?;
    let num_heads = table_t.dims()[1];
    let table = table_t.to_vec1::<f32>()?;
    let idx_t = p.get_native_dtype("relative_position_index")?;
    let idx_vec: Vec<usize> = match idx_t.dtype() {
        DType::I64 => idx_t
            .to_vec1::<i64>()?
            .into_iter()
            .map(|v| v as usize)
            .collect(),
        DType::I32 => idx_t
            .to_vec1::<i32>()?
            .into_iter()
            .map(|v| v as usize)
            .collect(),
        DType::U32 => idx_t
            .to_vec1::<u32>()?
            .into_iter()
            .map(|v| v as usize)
            .collect(),
        other => bail!("unsupported relative_position_index dtype {}", other.name()),
    };
    let n_tok = ws * ws;
    let mut bias = vec![0.0f32; num_heads * n_tok * n_tok];
    for i in 0..n_tok {
        for j in 0..n_tok {
            let row = idx_vec[i * n_tok + j];
            for h in 0..num_heads {
                bias[(h * n_tok + i) * n_tok + j] = table[row * num_heads + h];
            }
        }
    }
    Ok((
        Tensor::from_slice(&bias, (1, num_heads, n_tok, n_tok), device)?,
        num_heads,
    ))
}

struct NativeWindowAttention {
    qkv: NativeLinearLayer,
    proj: NativeLinearLayer,
    rel_pos_bias_f32: Tensor,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl NativeWindowAttention {
    fn load(vb: &VarPrefix, prefix: &str, ws: usize, device: &Device) -> Result<Self> {
        let qkv = load_lin(vb, &format!("{prefix}.qkv"))?;
        let proj = load_lin(vb, &format!("{prefix}.proj"))?;
        let dim = vb
            .pp(format!("{prefix}.proj"))
            .get_raw("weight")?
            .dims2()?
            .0;
        let (rel_pos_bias_f32, num_heads) = load_rel_pos_bias(vb, prefix, ws, device)?;
        let head_dim = dim / num_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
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
            .reshape([bw, n, 3, self.num_heads, self.head_dim])?
            .permute(&[2, 0, 3, 1, 4])?
            .contiguous()?
            .to_dtype(DType::F32)?;
        let q = qkv
            .narrow(0, 0, 1)?
            .squeeze(0)?
            .contiguous()?
            .affine(self.scale, 0.0)?;
        let k = qkv.narrow(0, 1, 1)?.squeeze(0)?.contiguous()?;
        let v = qkv.narrow(0, 2, 1)?.squeeze(0)?.contiguous()?;

        let mut attn = q
            .matmul(&k.transpose(2, 3)?.contiguous()?)?
            .broadcast_add(&self.rel_pos_bias_f32)?;
        if let Some(m) = mask_f32 {
            let nw = m.dims()[0];
            let b = bw / nw;
            attn = attn
                .reshape([b, nw, self.num_heads, n, n])?
                .broadcast_add(&m.unsqueeze(0)?)?
                .reshape([bw, self.num_heads, n, n])?;
        }
        let probs = attn.softmax_last_dim()?;
        let out = probs
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((bw, n, c))?
            .to_dtype(orig_dt)?;
        self.proj.forward(&out)
    }
}

struct NativeSwinBlock {
    norm1: NativeLayerNormF32,
    attn: NativeWindowAttention,
    norm2: NativeLayerNormF32,
    fc1: NativeLinearLayer,
    fc2: NativeLinearLayer,
    window_size: usize,
    shift_size: usize,
}

impl NativeSwinBlock {
    fn load(
        vb: &VarPrefix,
        prefix: &str,
        ws: usize,
        shift_size: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            norm1: NativeLayerNormF32::load(vb, &format!("{prefix}.norm1"))?,
            attn: NativeWindowAttention::load(vb, &format!("{prefix}.attn"), ws, device)?,
            norm2: NativeLayerNormF32::load(vb, &format!("{prefix}.norm2"))?,
            fc1: load_lin(vb, &format!("{prefix}.mlp.fc1"))?,
            fc2: load_lin(vb, &format!("{prefix}.mlp.fc2"))?,
            window_size: ws,
            shift_size,
        })
    }

    fn forward(&self, x: &Tensor, h: usize, w: usize, mask_f32: Option<&Tensor>) -> Result<Tensor> {
        let (b, l, c) = x.dims3()?;
        let norm1 = self.norm1.forward(x)?.reshape((b, h, w, c))?;
        let shifted = if self.shift_size > 0 {
            roll_2d_nhwc(&norm1, self.shift_size, self.shift_size, true)?
        } else {
            norm1
        };
        let wins = window_partition(&shifted, self.window_size)?;
        let active_mask = (self.shift_size > 0).then_some(mask_f32).flatten();
        let attn_out = self.attn.forward(&wins, active_mask)?;
        let merged = window_reverse(&attn_out, self.window_size, h, w)?;
        let unshifted = if self.shift_size > 0 {
            roll_2d_nhwc(&merged, self.shift_size, self.shift_size, false)?
        } else {
            merged
        };
        let x1 = x.add(&unshifted.reshape((b, l, c))?)?;
        let mlp = self
            .fc2
            .forward(&self.fc1.forward(&self.norm2.forward(&x1)?)?.gelu()?)?;
        Ok(x1.add(&mlp)?)
    }
}

enum NativeResConv {
    One(NativeVaeConv2d),
    Three(Box<(NativeVaeConv2d, NativeVaeConv2d, NativeVaeConv2d)>),
}

impl NativeResConv {
    fn load(vb: &VarPrefix, prefix: &str) -> Result<Self> {
        if vb.contains_tensor(&format!("{prefix}.weight")) {
            return Ok(Self::One(load_conv3x3(vb, prefix)?));
        }
        Ok(Self::Three(Box::new((
            load_conv3x3(vb, &format!("{prefix}.0"))?,
            load_conv1x1(vb, &format!("{prefix}.2"))?,
            load_conv3x3(vb, &format!("{prefix}.4"))?,
        ))))
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::One(c) => c.forward(x, None),
            Self::Three(t) => {
                let (c0, c1, c2) = t.as_ref();
                let h = native_leaky_relu(&c0.forward(x, None)?, 0.2)?;
                let h = native_leaky_relu(&c1.forward(&h, None)?, 0.2)?;
                c2.forward(&h, None)
            }
        }
    }
}

struct NativeRstb {
    blocks: Vec<NativeSwinBlock>,
    conv: NativeResConv,
}

impl NativeRstb {
    fn load(vb: &VarPrefix, idx: usize, ws: usize, device: &Device) -> Result<Self> {
        let mut blocks = Vec::new();
        let mut j = 0usize;
        loop {
            let p = format!("layers.{idx}.residual_group.blocks.{j}");
            if !vb.contains_tensor(&format!("{p}.norm1.weight")) {
                break;
            }
            let shift = if j.is_multiple_of(2) { 0 } else { ws / 2 };
            blocks.push(NativeSwinBlock::load(vb, &p, ws, shift, device)?);
            j += 1;
        }
        if blocks.is_empty() {
            bail!("NativeSwinIrNet RSTB layer {idx} contains zero blocks");
        }
        Ok(Self {
            blocks,
            conv: NativeResConv::load(vb, &format!("layers.{idx}.conv"))?,
        })
    }

    fn forward(&self, x: &Tensor, h: usize, w: usize, mask_f32: Option<&Tensor>) -> Result<Tensor> {
        let (b, l, c) = x.dims3()?;
        let mut cur = x.clone();
        for blk in &self.blocks {
            cur = blk.forward(&cur, h, w, mask_f32)?;
        }
        let img = cur.reshape((b, h, w, c))?;
        let conv_out = self.conv.forward(&img)?.reshape((b, l, c))?;
        Ok(conv_out.add(x)?)
    }
}

enum NativeSwinUpsampler {
    NearestConv {
        conv_before: NativeVaeConv2d,
        conv_ups: Vec<NativeVaeConv2d>,
        conv_hr: NativeVaeConv2d,
        conv_last: NativeVaeConv2d,
    },
    PixelShuffle {
        conv_before: NativeVaeConv2d,
        stages: Vec<(NativeVaeConv2d, usize)>,
        conv_last: NativeVaeConv2d,
    },
    PixelShuffleDirect {
        conv: NativeVaeConv2d,
        scale: usize,
    },
    None {
        conv_last: NativeVaeConv2d,
    },
}

fn load_upsampler(vb: &VarPrefix, out_ch: usize) -> Result<(NativeSwinUpsampler, usize)> {
    if vb.contains_tensor("conv_before_upsample.0.weight") {
        let conv_before = load_conv3x3(vb, "conv_before_upsample.0")?;
        let conv_last = load_conv3x3(vb, "conv_last")?;
        if vb.contains_tensor("conv_up1.weight") {
            let mut conv_ups = Vec::new();
            let mut i = 1usize;
            while vb.contains_tensor(&format!("conv_up{i}.weight")) {
                conv_ups.push(load_conv3x3(vb, &format!("conv_up{i}"))?);
                i += 1;
            }
            let conv_hr = load_conv3x3(vb, "conv_hr")?;
            let scale = 1usize << conv_ups.len();
            return Ok((
                NativeSwinUpsampler::NearestConv {
                    conv_before,
                    conv_ups,
                    conv_hr,
                    conv_last,
                },
                scale,
            ));
        }
        let num_feat = vb
            .pp("conv_before_upsample.0")
            .get_raw("weight")?
            .dims4()?
            .0;
        let mut stages = Vec::new();
        let mut scale = 1usize;
        let mut i = 0usize;
        while vb.contains_tensor(&format!("upsample.{i}.weight")) {
            let stage_out = vb.pp(format!("upsample.{i}")).get_raw("weight")?.dims4()?.0;
            let factor = isqrt_exact(stage_out / num_feat)
                .with_context(|| format!("SwinIR upsample.{i} channels {stage_out} invalid"))?;
            stages.push((load_conv3x3(vb, &format!("upsample.{i}"))?, factor));
            scale *= factor;
            i += 2;
        }
        return Ok((
            NativeSwinUpsampler::PixelShuffle {
                conv_before,
                stages,
                conv_last,
            },
            scale,
        ));
    }

    if vb.contains_tensor("upsample.0.weight") {
        let up_out = vb.pp("upsample.0").get_raw("weight")?.dims4()?.0;
        let scale = isqrt_exact(up_out / out_ch)
            .with_context(|| format!("SwinIR direct upsample channels {up_out} invalid"))?;
        return Ok((
            NativeSwinUpsampler::PixelShuffleDirect {
                conv: load_conv3x3(vb, "upsample.0")?,
                scale,
            },
            scale,
        ));
    }

    Ok((
        NativeSwinUpsampler::None {
            conv_last: load_conv3x3(vb, "conv_last")?,
        },
        1,
    ))
}

/// Zero-Candle NHWC BF16 SwinIR super-resolution / restoration network.
pub struct NativeSwinIrNet {
    conv_first: NativeVaeConv2d,
    patch_norm: Option<NativeLayerNormF32>,
    layers: Vec<NativeRstb>,
    norm: NativeLayerNormF32,
    conv_after_body: NativeResConv,
    upsampler: NativeSwinUpsampler,
    mean: Option<Tensor>,
    img_range: f32,
    window_size: usize,
    start_unshuffle: usize,
    pub(super) scale: usize,
}

impl NativeSwinIrNet {
    pub fn from_var_prefix(vb: &VarPrefix) -> Result<Self> {
        let (first_pfx, has_unshuffle) = if vb.contains_tensor("conv_first.1.weight") {
            ("conv_first.1", true)
        } else {
            ("conv_first", false)
        };
        let first_w = vb.pp(first_pfx).get_raw("weight")?;
        let device = first_w.device();
        let in_ch = first_w.dims4()?.1;
        let conv_first = load_conv3x3(vb, first_pfx)?;
        let start_unshuffle = if has_unshuffle {
            isqrt_exact(in_ch / 3).unwrap_or(1)
        } else {
            1
        };
        let in_nc = in_ch / (start_unshuffle * start_unshuffle);
        let out_ch = if vb.contains_tensor("conv_last.weight") {
            vb.pp("conv_last").get_raw("weight")?.dims4()?.0
        } else {
            in_nc
        };
        let rpi =
            vb.get_native_dtype("layers.0.residual_group.blocks.0.attn.relative_position_index")?;
        let window_size = isqrt_exact(rpi.dims()[0])
            .context("SwinIR relative_position_index dim0 is not a square")?;
        let patch_norm = vb
            .contains_tensor("patch_embed.norm.weight")
            .then(|| NativeLayerNormF32::load(vb, "patch_embed.norm"))
            .transpose()?;
        let mut layers = Vec::new();
        let mut idx = 0usize;
        while vb.contains_tensor(&format!(
            "layers.{idx}.residual_group.blocks.0.norm1.weight"
        )) {
            layers.push(NativeRstb::load(vb, idx, window_size, &device)?);
            idx += 1;
        }
        let norm = NativeLayerNormF32::load(vb, "norm")?;
        let conv_after_body = NativeResConv::load(vb, "conv_after_body")?;
        let (upsampler, upscale) = load_upsampler(vb, out_ch)?;
        let real_scale = (upscale / start_unshuffle).max(1);
        let img_range = if window_size == 7 { 255.0 } else { 1.0 };
        let mean = (in_nc == 3)
            .then(|| Tensor::from_slice(&RGB_MEAN, (1, 1, 1, 3), &device)?.to_dtype(DType::BF16))
            .transpose()?;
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
            scale: real_scale,
        })
    }

    fn forward_features(&self, x: &Tensor) -> Result<Tensor> {
        let (b, h, w, c) = x.dims4()?;
        let mut tokens = x.reshape((b, h * w, c))?;
        if let Some(pn) = &self.patch_norm {
            tokens = pn.forward(&tokens)?;
        }
        let shift = self.window_size / 2;
        let mask_f32 = if shift > 0 && h > self.window_size && w > self.window_size {
            Some(calculate_swin_mask(
                h,
                w,
                self.window_size,
                shift,
                &x.device(),
            )?)
        } else {
            None
        };
        for layer in &self.layers {
            tokens = layer.forward(&tokens, h, w, mask_f32.as_ref())?;
        }
        let tokens = self.norm.forward(&tokens)?;
        Ok(tokens.reshape((b, h, w, c))?)
    }

    pub fn forward_nhwc(&self, x: &Tensor) -> Result<Tensor> {
        let (_, orig_h, orig_w, _) = x.dims4()?;
        let mult = self.window_size * self.start_unshuffle;
        let pad_h = (mult - (orig_h % mult)) % mult;
        let pad_w = (mult - (orig_w % mult)) % mult;
        let mut inp = if pad_h > 0 || pad_w > 0 {
            pad_reflect_2d_nhwc(x, pad_h, pad_w)?
        } else {
            x.clone()
        };
        inp = match &self.mean {
            Some(m) => inp.broadcast_sub(m)?.affine(self.img_range, 0.0)?,
            None => inp.affine(self.img_range, 0.0)?,
        };
        if self.start_unshuffle > 1 {
            inp = native_pixel_unshuffle_nhwc(&inp, self.start_unshuffle)?;
        }
        let x_first = self.conv_first.forward(&inp, None)?;
        let body = self
            .conv_after_body
            .forward(&self.forward_features(&x_first)?)?
            .add(&x_first)?;

        let mut out = match &self.upsampler {
            NativeSwinUpsampler::NearestConv {
                conv_before,
                conv_ups,
                conv_hr,
                conv_last,
            } => {
                let mut h = native_leaky_relu(&conv_before.forward(&body, None)?, 0.2)?;
                for up in conv_ups {
                    h = native_leaky_relu(&up.forward(&native_upsample_2x_nhwc(&h)?, None)?, 0.2)?;
                }
                h = native_leaky_relu(&conv_hr.forward(&h, None)?, 0.2)?;
                conv_last.forward(&h, None)?
            }
            NativeSwinUpsampler::PixelShuffle {
                conv_before,
                stages,
                conv_last,
            } => {
                let mut h = native_leaky_relu(&conv_before.forward(&body, None)?, 0.2)?;
                for (conv, factor) in stages {
                    h = native_pixel_shuffle_nhwc(&conv.forward(&h, None)?, *factor)?;
                }
                conv_last.forward(&h, None)?
            }
            NativeSwinUpsampler::PixelShuffleDirect { conv, scale } => {
                native_pixel_shuffle_nhwc(&conv.forward(&body, None)?, *scale)?
            }
            NativeSwinUpsampler::None { conv_last } => conv_last.forward(&body, None)?,
        };
        out = out.affine(1.0 / self.img_range, 0.0)?;
        if let Some(m) = &self.mean {
            out = out.broadcast_add(m)?;
        }
        if pad_h > 0 || pad_w > 0 {
            out = out
                .narrow(1, 0, orig_h * self.scale)?
                .narrow(2, 0, orig_w * self.scale)?
                .contiguous()?;
        }
        Ok(out)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use anima_tensor::WeightStore;
    use candle_core::{DType as CDType, Device as CDevice, Tensor as CTensor};
    use foldhash::HashMap as FastMap;
    use half::bf16;

    use super::*;
    use crate::common::native::{NativeUpscaler, default_cuda_device};
    use crate::common::upscale::NeuralUpscaler;

    fn det(n: usize, seed: usize, scale: f32) -> Vec<bf16> {
        let mut s = (seed as u32).wrapping_mul(0x9E37_79B9).max(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                bf16::from_f32((s as f32 / u32::MAX as f32 - 0.5) * scale)
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn push_bf16(
        c_map: &mut HashMap<String, CTensor>,
        a_map: &mut FastMap<String, Tensor>,
        name: &str,
        shape: &[usize],
        seed: usize,
        scale: f32,
        c_dev: &CDevice,
        ctx: &Arc<anima_tensor::CudaContext>,
    ) -> Result<()> {
        let n: usize = shape.iter().product();
        let ct = CTensor::from_vec(det(n, seed, scale), shape, c_dev)?;
        let at = Tensor::from_candle(&ct, Some(ctx))?;
        c_map.insert(name.to_string(), ct);
        a_map.insert(name.to_string(), at);
        Ok(())
    }

    #[test]
    fn parity_native_swinir_vs_candle() -> Result<()> {
        let c_dev = CDevice::new_cuda(0)?;
        let a_dev = default_cuda_device()?;
        let ctx = Arc::clone(a_dev.cuda_context().expect("ctx"));

        let (dim, heads, ws) = (8usize, 2usize, 4usize);
        let n_tok = ws * ws;
        let tbl_n = (2 * ws - 1) * (2 * ws - 1);
        let rpi_vec: Vec<i64> = (0..n_tok * n_tok).map(|i| (i % tbl_n) as i64).collect();
        let rpi_c = CTensor::from_vec(rpi_vec.clone(), (n_tok, n_tok), &c_dev)?;
        let rpi_a = Tensor::from_slice(&rpi_vec, (n_tok, n_tok), &a_dev)?;

        let mut c_map = HashMap::new();
        let mut a_map = FastMap::default();
        let mut push = |name: &str, shape: &[usize], seed: usize, scale: f32| {
            push_bf16(
                &mut c_map, &mut a_map, name, shape, seed, scale, &c_dev, &ctx,
            )
        };
        push("conv_first.weight", &[dim, 3, 3, 3], 1, 0.2)?;
        push("conv_first.bias", &[dim], 2, 0.05)?;
        for j in 0..2 {
            let p = format!("layers.0.residual_group.blocks.{j}");
            let s = 10 + j * 20;
            push(&format!("{p}.norm1.weight"), &[dim], s, 0.4)?;
            push(&format!("{p}.norm1.bias"), &[dim], s + 1, 0.05)?;
            push(&format!("{p}.attn.qkv.weight"), &[dim * 3, dim], s + 2, 0.2)?;
            push(&format!("{p}.attn.qkv.bias"), &[dim * 3], s + 3, 0.05)?;
            push(&format!("{p}.attn.proj.weight"), &[dim, dim], s + 4, 0.2)?;
            push(&format!("{p}.attn.proj.bias"), &[dim], s + 5, 0.05)?;
            push(
                &format!("{p}.attn.relative_position_bias_table"),
                &[tbl_n, heads],
                s + 6,
                0.1,
            )?;
            push(&format!("{p}.norm2.weight"), &[dim], s + 7, 0.4)?;
            push(&format!("{p}.norm2.bias"), &[dim], s + 8, 0.05)?;
            push(&format!("{p}.mlp.fc1.weight"), &[dim * 2, dim], s + 9, 0.2)?;
            push(&format!("{p}.mlp.fc1.bias"), &[dim * 2], s + 10, 0.05)?;
            push(&format!("{p}.mlp.fc2.weight"), &[dim, dim * 2], s + 11, 0.2)?;
            push(&format!("{p}.mlp.fc2.bias"), &[dim], s + 12, 0.05)?;
        }
        push("layers.0.conv.weight", &[dim, dim, 3, 3], 60, 0.2)?;
        push("layers.0.conv.bias", &[dim], 61, 0.05)?;
        push("norm.weight", &[dim], 62, 0.4)?;
        push("norm.bias", &[dim], 63, 0.05)?;
        push("conv_after_body.weight", &[dim, dim, 3, 3], 64, 0.2)?;
        push("conv_after_body.bias", &[dim], 65, 0.05)?;
        push("upsample.0.weight", &[12, dim, 3, 3], 66, 0.2)?;
        push("upsample.0.bias", &[12], 67, 0.05)?;
        drop(push);
        for j in 0..2 {
            let p = format!("layers.0.residual_group.blocks.{j}");
            c_map.insert(format!("{p}.attn.relative_position_index"), rpi_c.clone());
            a_map.insert(format!("{p}.attn.relative_position_index"), rpi_a.clone());
        }

        let c_net = NeuralUpscaler::from_tensors(&c_map, &c_dev, CDType::BF16)?;
        let store = Arc::new(WeightStore::from_tensors(a_map, DType::BF16, &a_dev));
        let a_net = NativeUpscaler::from_var_prefix(&store.var_prefix())?;
        assert_eq!(a_net.scale(), 2);

        let cx = CTensor::from_vec(det(3 * 8 * 8, 99, 0.8), (1, 3, 8, 8), &c_dev)?;
        let ax = Tensor::from_candle(&cx, Some(&ctx))?;
        let cv = c_net.forward(&cx)?.flatten_all()?.to_vec1::<bf16>()?;
        let av = a_net.forward_nchw(&ax)?.to_vec1::<bf16>()?;
        let max_diff = cv
            .iter()
            .zip(av.iter())
            .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff <= 5e-2, "NativeSwinIrNet max_diff={max_diff}");
        Ok(())
    }
}
