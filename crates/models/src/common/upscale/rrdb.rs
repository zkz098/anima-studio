use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::{Conv2d, Module};

use super::{leaky_relu, load_conv, pixel_shuffle, pixel_unshuffle, prelu};

pub(super) fn is_rrdb(tensors: &HashMap<String, Tensor>) -> bool {
    (tensors.contains_key("conv_first.weight") && tensors.contains_key("body.0.rdb1.conv1.weight"))
        || (tensors.contains_key("model.0.weight")
            && tensors.contains_key("model.1.sub.0.RDB1.conv1.0.weight"))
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

pub(super) struct RrdbNet {
    conv_first: Conv2d,
    blocks: Vec<RrdbBlock>,
    conv_body: Conv2d,
    conv_ups: Vec<Conv2d>,
    conv_hr: Conv2d,
    conv_last: Conv2d,
    pixel_unshuffle: bool,
    scale: usize,
}

fn load_legacy_ups(
    tensors: &HashMap<String, Tensor>,
    device: &Device,
    dtype: DType,
) -> Result<(
    Vec<Conv2d>,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
)> {
    let mut conv_ups = Vec::new();
    let keys = if tensors.contains_key("model.3.weight") && tensors.contains_key("model.6.weight") {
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
    };
    Ok((conv_ups, keys.0, keys.1, keys.2, keys.3))
}

fn load_modern_ups(
    tensors: &HashMap<String, Tensor>,
    device: &Device,
    dtype: DType,
) -> Result<(
    Vec<Conv2d>,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
)> {
    let mut conv_ups = Vec::new();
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
    Ok((
        conv_ups,
        "conv_hr.weight",
        "conv_hr.bias",
        "conv_last.weight",
        "conv_last.bias",
    ))
}

impl RrdbNet {
    pub(super) fn load(
        tensors: &HashMap<String, Tensor>,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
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
        let pixel_unshuffle_flag = in_ch == 12;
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

        let (conv_ups, hr_w, hr_b, last_w, last_b) = if legacy {
            load_legacy_ups(tensors, device, dtype)?
        } else {
            load_modern_ups(tensors, device, dtype)?
        };

        let conv_hr = load_conv(tensors, hr_w, hr_b, device, dtype)?;
        let conv_last = load_conv(tensors, last_w, last_b, device, dtype)?;
        let up_factor = 1usize << conv_ups.len();
        let scale = if pixel_unshuffle_flag {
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
            pixel_unshuffle: pixel_unshuffle_flag,
            scale: scale.max(1),
        })
    }

    pub(super) fn scale(&self) -> usize {
        self.scale
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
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
            inp = pixel_unshuffle(&inp, 2)?;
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

pub(super) struct SrvggNetCompact {
    convs: Vec<(Conv2d, Option<Tensor>)>,
    scale: usize,
}

impl SrvggNetCompact {
    pub(super) fn load(
        tensors: &HashMap<String, Tensor>,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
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

    pub(super) fn scale(&self) -> usize {
        self.scale
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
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
