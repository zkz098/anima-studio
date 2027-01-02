use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, GroupNorm, Module};

use super::{
    CONV1X1, CONV3X3, bilinear_grid_sample_border, isqrt_exact, load_conv, load_conv_1x1,
    load_conv_cfg, mish, pixel_shuffle, repeat_interleave_ch,
};

const LN_EPS: f64 = 1e-6;
const GN_GROUPS: usize = 4;
const GN_EPS: f64 = 1e-5;
const DEFAULT_SPARSE_DILATIONS: [usize; 4] = [1, 2, 3, 4];

pub(super) fn is_plksr(tensors: &HashMap<String, Tensor>) -> bool {
    let has_lk = tensors.contains_key("feats.1.lk.conv.weight")
        || tensors.contains_key("feats.1.lk.convs.0.weight")
        || tensors.contains_key("feats.1.lk.mn_conv.weight");
    let has_mixer = tensors.contains_key("feats.1.channe_mixer.0.weight")
        || tensors.contains_key("feats.1.channel_mixer.0.weight");
    tensors.contains_key("feats.0.weight")
        && tensors.contains_key("feats.1.refine.weight")
        && has_lk
        && has_mixer
}

struct LayerNorm2d {
    weight: Tensor,
    bias: Tensor,
}

impl LayerNorm2d {
    fn load(
        tensors: &HashMap<String, Tensor>,
        prefix: &str,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let weight = tensors
            .get(&format!("{prefix}.weight"))
            .with_context(|| format!("missing `{prefix}.weight`"))?
            .to_device(device)?
            .to_dtype(dtype)?;
        let bias = tensors
            .get(&format!("{prefix}.bias"))
            .with_context(|| format!("missing `{prefix}.bias`"))?
            .to_device(device)?
            .to_dtype(dtype)?;
        let c = weight.dim(0)?;
        Ok(Self {
            weight: weight.reshape((1, c, 1, 1))?,
            bias: bias.reshape((1, c, 1, 1))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        let mean = xf.mean_keepdim(1)?;
        let diff = xf.broadcast_sub(&mean)?;
        let var = diff.sqr()?.mean_keepdim(1)?;
        let normed = diff.broadcast_div(&(var + LN_EPS)?.sqrt()?)?.to_dtype(dt)?;
        Ok(normed
            .broadcast_mul(&self.weight)?
            .broadcast_add(&self.bias)?)
    }
}

fn load_conv_auto_pad(
    tensors: &HashMap<String, Tensor>,
    w_key: &str,
    b_key: &str,
    dilation: usize,
    device: &Device,
    dtype: DType,
) -> Result<(Conv2d, usize, usize)> {
    let w = tensors
        .get(w_key)
        .with_context(|| format!("missing `{w_key}`"))?;
    let (_, _, kh, kw) = w.dims4()?;
    let pad_h = (kh / 2) * dilation;
    let pad_w = (kw / 2) * dilation;
    let pad = if pad_h == pad_w { pad_h } else { 0 };
    let cfg = Conv2dConfig {
        padding: pad,
        stride: 1,
        dilation,
        groups: 1,
        cudnn_fwd_algo: None,
    };
    let conv = load_conv_cfg(tensors, w_key, b_key, cfg, device, dtype)?;
    if pad_h == pad_w {
        Ok((conv, 0, 0))
    } else {
        Ok((conv, pad_h, pad_w))
    }
}

fn run_conv_padded(conv: &Conv2d, x: &Tensor, pad_h: usize, pad_w: usize) -> Result<Tensor> {
    if pad_h == 0 && pad_w == 0 {
        return Ok(conv.forward(x)?);
    }
    let xp = x
        .pad_with_zeros(2, pad_h, pad_h)?
        .pad_with_zeros(3, pad_w, pad_w)?;
    Ok(conv.forward(&xp)?)
}

enum LkConv {
    Single {
        conv: Conv2d,
        pdim: usize,
    },
    RectSparse {
        mn: (Conv2d, usize, usize),
        nm: (Conv2d, usize, usize),
        nn: (Conv2d, usize, usize),
        pdim: usize,
    },
    Sparse {
        convs: Vec<Conv2d>,
        pdim: usize,
    },
}

impl LkConv {
    fn load(
        tensors: &HashMap<String, Tensor>,
        prefix: &str,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let single_w = format!("{prefix}.conv.weight");
        if tensors.contains_key(&single_w) {
            let (conv, _, _) = load_conv_auto_pad(
                tensors,
                &single_w,
                &format!("{prefix}.conv.bias"),
                1,
                device,
                dtype,
            )?;
            let pdim = conv.weight().dim(0)?;
            return Ok(Self::Single { conv, pdim });
        }
        let mn_w = format!("{prefix}.mn_conv.weight");
        if tensors.contains_key(&mn_w) {
            let mn = load_conv_auto_pad(
                tensors,
                &mn_w,
                &format!("{prefix}.mn_conv.bias"),
                1,
                device,
                dtype,
            )?;
            let nm = load_conv_auto_pad(
                tensors,
                &format!("{prefix}.nm_conv.weight"),
                &format!("{prefix}.nm_conv.bias"),
                1,
                device,
                dtype,
            )?;
            let nn = load_conv_auto_pad(
                tensors,
                &format!("{prefix}.nn_conv.weight"),
                &format!("{prefix}.nn_conv.bias"),
                1,
                device,
                dtype,
            )?;
            let pdim = mn.0.weight().dim(0)?;
            return Ok(Self::RectSparse { mn, nm, nn, pdim });
        }
        let mut convs = Vec::new();
        let mut idx = 0usize;
        while tensors.contains_key(&format!("{prefix}.convs.{idx}.weight")) {
            let dil = DEFAULT_SPARSE_DILATIONS
                .get(idx)
                .copied()
                .unwrap_or(idx + 1);
            let (conv, _, _) = load_conv_auto_pad(
                tensors,
                &format!("{prefix}.convs.{idx}.weight"),
                &format!("{prefix}.convs.{idx}.bias"),
                dil,
                device,
                dtype,
            )?;
            convs.push(conv);
            idx += 1;
        }
        if convs.is_empty() {
            bail!("PLKSR block `{prefix}` missing recognized LK convolution weights");
        }
        let pdim = convs[0].weight().dim(0)?;
        Ok(Self::Sparse { convs, pdim })
    }

    fn pdim(&self) -> usize {
        match self {
            Self::Single { pdim, .. }
            | Self::RectSparse { pdim, .. }
            | Self::Sparse { pdim, .. } => *pdim,
        }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let total_c = x.dim(1)?;
        let pdim = self.pdim();
        let x1 = x.narrow(1, 0, pdim)?;
        let y1 = match self {
            Self::Single { conv, .. } => conv.forward(&x1)?,
            Self::RectSparse { mn, nm, nn, .. } => {
                let a = run_conv_padded(&mn.0, &x1, mn.1, mn.2)?;
                let b = run_conv_padded(&nm.0, &x1, nm.1, nm.2)?;
                let c = run_conv_padded(&nn.0, &x1, nn.1, nn.2)?;
                ((a + b)? + c)?
            }
            Self::Sparse { convs, .. } => {
                let mut acc = convs[0].forward(&x1)?;
                for conv in &convs[1..] {
                    acc = (acc + conv.forward(&x1)?)?;
                }
                acc
            }
        };
        if pdim >= total_c {
            Ok(y1)
        } else {
            let x2 = x.narrow(1, pdim, total_c - pdim)?;
            Ok(Tensor::cat(&[&y1, &x2], 1)?)
        }
    }
}

struct PlkBlock {
    layer_norm: Option<LayerNorm2d>,
    mixer0: Conv2d,
    mixer2: Conv2d,
    use_mish: bool,
    lk: LkConv,
    ea_conv: Option<Conv2d>,
    refine: Conv2d,
    group_norm: Option<GroupNorm>,
}

impl PlkBlock {
    fn load(
        tensors: &HashMap<String, Tensor>,
        prefix: &str,
        is_real: bool,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let mixer_key = if is_real {
            "channel_mixer"
        } else {
            "channe_mixer"
        };
        let (mixer0, _, _) = load_conv_auto_pad(
            tensors,
            &format!("{prefix}.{mixer_key}.0.weight"),
            &format!("{prefix}.{mixer_key}.0.bias"),
            1,
            device,
            dtype,
        )?;
        let (mixer2, _, _) = load_conv_auto_pad(
            tensors,
            &format!("{prefix}.{mixer_key}.2.weight"),
            &format!("{prefix}.{mixer_key}.2.bias"),
            1,
            device,
            dtype,
        )?;
        let lk = LkConv::load(tensors, &format!("{prefix}.lk"), device, dtype)?;
        let ea_w = format!("{prefix}.attn.f.0.weight");
        let ea_conv = if tensors.contains_key(&ea_w) {
            Some(load_conv(
                tensors,
                &ea_w,
                &format!("{prefix}.attn.f.0.bias"),
                device,
                dtype,
            )?)
        } else {
            None
        };
        let refine = load_conv_1x1(
            tensors,
            &format!("{prefix}.refine.weight"),
            &format!("{prefix}.refine.bias"),
            device,
            dtype,
        )?;
        let layer_norm = if tensors.contains_key(&format!("{prefix}.layer_norm.weight")) {
            Some(LayerNorm2d::load(
                tensors,
                &format!("{prefix}.layer_norm"),
                device,
                dtype,
            )?)
        } else {
            None
        };
        let group_norm = if is_real && tensors.contains_key(&format!("{prefix}.norm.weight")) {
            let dim = refine.weight().dim(0)?;
            let nw = tensors
                .get(&format!("{prefix}.norm.weight"))
                .context("missing norm.weight")?
                .to_device(device)?
                .to_dtype(dtype)?;
            let nb = tensors
                .get(&format!("{prefix}.norm.bias"))
                .context("missing norm.bias")?
                .to_device(device)?
                .to_dtype(dtype)?;
            Some(GroupNorm::new(nw, nb, dim, GN_GROUPS, GN_EPS)?)
        } else {
            None
        };

        Ok(Self {
            layer_norm,
            mixer0,
            mixer2,
            use_mish: is_real,
            lk,
            ea_conv,
            refine,
            group_norm,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = match &self.layer_norm {
            Some(ln) => ln.forward(x)?,
            None => x.clone(),
        };
        h = self.mixer0.forward(&h)?;
        h = if self.use_mish { mish(&h)? } else { h.gelu()? };
        h = self.mixer2.forward(&h)?;
        h = self.lk.forward(&h)?;
        if let Some(ea) = &self.ea_conv {
            h = (&h * candle_nn::ops::sigmoid(&ea.forward(&h)?)?)?;
        }
        h = self.refine.forward(&h)?;
        if let Some(gn) = &self.group_norm {
            h = gn.forward(&h)?;
        }
        Ok((h + x)?)
    }
}

struct DySample {
    offset: Conv2d,
    scope: Conv2d,
    init_pos: Tensor,
    end_conv: Option<Conv2d>,
    scale: usize,
    groups: usize,
}

impl DySample {
    fn load(
        tensors: &HashMap<String, Tensor>,
        scale: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let offset = load_conv_1x1(
            tensors,
            "to_img.offset.weight",
            "to_img.offset.bias",
            device,
            dtype,
        )?;
        let scope = load_conv_cfg(
            tensors,
            "to_img.scope.weight",
            "to_img.scope.bias",
            CONV1X1,
            device,
            dtype,
        )?;
        let init_pos = tensors
            .get("to_img.init_pos")
            .context("missing `to_img.init_pos`")?
            .to_device(device)?
            .to_dtype(dtype)?;
        let end_conv = if tensors.contains_key("to_img.end_conv.weight") {
            Some(load_conv_1x1(
                tensors,
                "to_img.end_conv.weight",
                "to_img.end_conv.bias",
                device,
                dtype,
            )?)
        } else {
            None
        };
        let out_ch = scope.weight().dim(0)?;
        let denom = 2 * scale * scale;
        if denom == 0 || !out_ch.is_multiple_of(denom) {
            bail!("DySample scope channels {out_ch} invalid for scale={scale}");
        }
        let groups = out_ch / denom;
        Ok(Self {
            offset,
            scope,
            init_pos,
            end_conv,
            scale,
            groups,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let dev = x.device();
        let dt = x.dtype();
        let offset_raw =
            ((self.offset.forward(x)? * candle_nn::ops::sigmoid(&self.scope.forward(x)?)?)? * 0.5)?;
        let offset = offset_raw
            .broadcast_add(&self.init_pos)?
            .reshape((b, 2, self.groups * self.scale * self.scale, h, w))?
            .to_dtype(DType::F32)?;

        let xs = Tensor::arange(0u32, w as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((1, 1, 1, 1, w))?;
        let xs = (xs + 0.5)?.repeat((1, 1, 1, h, 1))?;
        let ys = Tensor::arange(0u32, h as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((1, 1, 1, h, 1))?;
        let ys = (ys + 0.5)?.repeat((1, 1, 1, 1, w))?;
        let coords_base = Tensor::cat(&[&xs, &ys], 1)?;

        let norm_vals = Tensor::from_slice(&[w as f32, h as f32], (1, 2, 1, 1, 1), dev)?;
        let coords = (((offset
            .broadcast_add(&coords_base)?
            .broadcast_mul(&norm_vals.recip()?)?)
            * 2.0)?
            - 1.0)?;

        let s = self.scale;
        let coords_ps = pixel_shuffle(&coords.reshape((b, 2 * self.groups * s * s, h, w))?, s)?;
        let grid = coords_ps
            .reshape((b, 2, self.groups, s * h, s * w))?
            .permute((0, 2, 3, 4, 1))?
            .contiguous()?
            .reshape((b * self.groups, s * h, s * w, 2))?;

        let x_grouped = x.reshape((b * self.groups, c / self.groups, h, w))?;
        let sampled = bilinear_grid_sample_border(&x_grouped, &grid)?
            .reshape((b, c, s * h, s * w))?
            .to_dtype(dt)?;

        match &self.end_conv {
            Some(conv) => Ok(conv.forward(&sampled)?),
            None => Ok(sampled),
        }
    }
}

/// PLKSR / RealPLKSR super-resolution network.
pub(super) struct PlksrNet {
    conv_in: Conv2d,
    blocks: Vec<PlkBlock>,
    conv_out: Conv2d,
    dysample: Option<DySample>,
    scale: usize,
    is_real: bool,
}

fn find_max_feat_idx(tensors: &HashMap<String, Tensor>) -> Option<usize> {
    tensors
        .keys()
        .filter_map(|k| {
            let rest = k.strip_prefix("feats.")?;
            let idx_str = rest.strip_suffix(".weight")?;
            idx_str.parse::<usize>().ok()
        })
        .max()
}

impl PlksrNet {
    pub(super) fn load(
        tensors: &HashMap<String, Tensor>,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let is_real = tensors.contains_key("feats.1.channel_mixer.0.weight");
        let max_idx = find_max_feat_idx(tensors).context("PLKSR missing feats.*.weight")?;
        let conv_in = load_conv_cfg(
            tensors,
            "feats.0.weight",
            "feats.0.bias",
            CONV3X3,
            device,
            dtype,
        )?;
        let conv_out = load_conv(
            tensors,
            &format!("feats.{max_idx}.weight"),
            &format!("feats.{max_idx}.bias"),
            device,
            dtype,
        )?;
        let out_ch = conv_out.weight().dim(0)?;
        if out_ch == 0 || !out_ch.is_multiple_of(3) {
            bail!("PLKSR output channels {out_ch} not divisible by 3");
        }
        let scale = isqrt_exact(out_ch / 3)
            .with_context(|| format!("PLKSR output channels {out_ch} invalid for 3*scale^2"))?;

        let mut blocks = Vec::new();
        for idx in 1..max_idx {
            let probe = format!("feats.{idx}.refine.weight");
            if tensors.contains_key(&probe) {
                blocks.push(PlkBlock::load(
                    tensors,
                    &format!("feats.{idx}"),
                    is_real,
                    device,
                    dtype,
                )?);
            }
        }
        if blocks.is_empty() {
            bail!("PLKSR checkpoint contains zero PLK blocks");
        }

        let dysample = if tensors.contains_key("to_img.init_pos") {
            Some(DySample::load(tensors, scale, device, dtype)?)
        } else {
            None
        };

        Ok(Self {
            conv_in,
            blocks,
            conv_out,
            dysample,
            scale,
            is_real,
        })
    }

    pub(super) fn scale(&self) -> usize {
        self.scale
    }

    pub(super) fn arch_name(&self) -> &'static str {
        if self.is_real { "RealPLKSR" } else { "PLKSR" }
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = self.conv_in.forward(x)?;
        for blk in &self.blocks {
            h = blk.forward(&h)?;
        }
        h = (self.conv_out.forward(&h)? + repeat_interleave_ch(x, self.scale * self.scale)?)?;
        match &self.dysample {
            Some(dy) => dy.forward(&h),
            None => pixel_shuffle(&h, self.scale),
        }
    }
}
