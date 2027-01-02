use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Conv2d, Module};

use super::{CONV3X3, isqrt_exact, load_conv, load_conv_1x1, pixel_shuffle};

const SPAN_RGB_MEAN: [f32; 3] = [0.4488, 0.4371, 0.4040];
const SPAN_IMG_RANGE: f64 = 255.0;

pub(super) fn is_span(tensors: &HashMap<String, Tensor>) -> bool {
    tensors.contains_key("conv_1.sk.weight")
        && tensors.contains_key("block_1.c1_r.sk.weight")
        && tensors.contains_key("conv_cat.weight")
        && tensors.contains_key("upsampler.0.weight")
}

fn load_bias_or_zero(tensors: &HashMap<String, Tensor>, key: &str, len: usize) -> Result<Tensor> {
    match tensors.get(key) {
        Some(t) => Ok(t.to_device(&Device::Cpu)?.to_dtype(DType::F32)?),
        None => Ok(Tensor::zeros(len, DType::F32, &Device::Cpu)?),
    }
}

/// Fuse a `Conv3XC` block (1x1 -> 3x3 -> 1x1 branch + 1x1 skip) into a single 3x3 `Conv2d`
/// on CPU in F32, or load pre-reparameterized `eval_conv` directly when branch keys are absent.
pub(super) fn load_conv3xc(
    tensors: &HashMap<String, Tensor>,
    prefix: &str,
    device: &Device,
    dtype: DType,
) -> Result<Conv2d> {
    let w0_key = format!("{prefix}.conv.0.weight");
    if !tensors.contains_key(&w0_key) {
        return load_conv(
            tensors,
            &format!("{prefix}.eval_conv.weight"),
            &format!("{prefix}.eval_conv.bias"),
            device,
            dtype,
        );
    }

    let cpu = Device::Cpu;
    let w1 = tensors
        .get(&w0_key)
        .with_context(|| format!("missing `{w0_key}`"))?
        .to_device(&cpu)?
        .to_dtype(DType::F32)?;
    let w2 = tensors
        .get(&format!("{prefix}.conv.1.weight"))
        .with_context(|| format!("missing `{prefix}.conv.1.weight`"))?
        .to_device(&cpu)?
        .to_dtype(DType::F32)?;
    let w3 = tensors
        .get(&format!("{prefix}.conv.2.weight"))
        .with_context(|| format!("missing `{prefix}.conv.2.weight`"))?
        .to_device(&cpu)?
        .to_dtype(DType::F32)?;
    let sk_w = tensors
        .get(&format!("{prefix}.sk.weight"))
        .with_context(|| format!("missing `{prefix}.sk.weight`"))?
        .to_device(&cpu)?
        .to_dtype(DType::F32)?;

    let (c_mid1, c_in, _, _) = w1.dims4()?;
    let (c_mid2, _, kh, kw) = w2.dims4()?;
    let (c_out, _, _, _) = w3.dims4()?;
    if kh != 3 || kw != 3 {
        bail!("Conv3XC expected 3x3 middle kernel at `{prefix}`, got ({kh}, {kw})");
    }

    let b1 = load_bias_or_zero(tensors, &format!("{prefix}.conv.0.bias"), c_mid1)?;
    let b2 = load_bias_or_zero(tensors, &format!("{prefix}.conv.1.bias"), c_mid2)?;
    let b3 = load_bias_or_zero(tensors, &format!("{prefix}.conv.2.bias"), c_out)?;
    let sk_b = load_bias_or_zero(tensors, &format!("{prefix}.sk.bias"), c_out)?;

    let w1_2d = w1.reshape((c_mid1, c_in))?;
    let w3_2d = w3.reshape((c_out, c_mid2))?;
    let sk_2d = sk_w.reshape((c_out, c_in))?;

    let mut rows = Vec::with_capacity(9);
    for ky in 0..3usize {
        for kx in 0..3usize {
            let k2 = w2.i((.., .., ky, kx))?.contiguous()?;
            let mut fused = w3_2d.matmul(&k2.matmul(&w1_2d)?)?;
            if ky == 1 && kx == 1 {
                fused = (fused + &sk_2d)?;
            }
            rows.push(fused.reshape((c_out, c_in, 1, 1))?);
        }
    }
    let w_fused = Tensor::cat(&rows, 2)?
        .reshape((c_out, c_in, 3, 3))?
        .to_device(device)?
        .to_dtype(dtype)?;

    let w2_sum = w2.sum((2, 3))?;
    let b_mid = (w2_sum.matmul(&b1.reshape((c_mid1, 1))?)?.reshape(c_mid2)? + b2)?;
    let b_fused = ((w3_2d.matmul(&b_mid.reshape((c_mid2, 1))?)?.reshape(c_out)? + b3)? + sk_b)?
        .to_device(device)?
        .to_dtype(dtype)?;

    Ok(Conv2d::new(w_fused, Some(b_fused), CONV3X3))
}

struct Spab {
    c1_r: Conv2d,
    c2_r: Conv2d,
    c3_r: Conv2d,
}

impl Spab {
    fn load(
        tensors: &HashMap<String, Tensor>,
        prefix: &str,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        Ok(Self {
            c1_r: load_conv3xc(tensors, &format!("{prefix}.c1_r"), device, dtype)?,
            c2_r: load_conv3xc(tensors, &format!("{prefix}.c2_r"), device, dtype)?,
            c3_r: load_conv3xc(tensors, &format!("{prefix}.c3_r"), device, dtype)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let out1 = self.c1_r.forward(x)?;
        let out2 = self.c2_r.forward(&candle_nn::ops::silu(&out1)?)?;
        let out3 = self.c3_r.forward(&candle_nn::ops::silu(&out2)?)?;
        let sim_att = (candle_nn::ops::sigmoid(&out3)? - 0.5)?;
        let out = ((&out3 + x)? * sim_att)?;
        Ok((out, out1))
    }
}

/// Swift Parameter-free Attention Network (SPAN).
pub(super) struct SpanNet {
    conv_1: Conv2d,
    blocks: [Spab; 6],
    conv_2: Conv2d,
    conv_cat: Conv2d,
    upsampler_conv: Conv2d,
    mean: Option<Tensor>,
    scale: usize,
}

impl SpanNet {
    pub(super) fn load(
        tensors: &HashMap<String, Tensor>,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let conv_1 = load_conv3xc(tensors, "conv_1", device, dtype)?;
        let in_ch = conv_1.weight().dim(1)?;
        let mut blocks_vec = Vec::with_capacity(6);
        for i in 1..=6 {
            blocks_vec.push(Spab::load(tensors, &format!("block_{i}"), device, dtype)?);
        }
        let blocks: [Spab; 6] = blocks_vec
            .try_into()
            .map_err(|_| anyhow::anyhow!("SPAN requires exactly 6 SPAB blocks"))?;
        let conv_2 = load_conv3xc(tensors, "conv_2", device, dtype)?;
        let conv_cat = load_conv_1x1(tensors, "conv_cat.weight", "conv_cat.bias", device, dtype)?;
        let upsampler_conv = load_conv(
            tensors,
            "upsampler.0.weight",
            "upsampler.0.bias",
            device,
            dtype,
        )?;
        let up_out = upsampler_conv.weight().dim(0)?;
        if in_ch == 0 || !up_out.is_multiple_of(in_ch) {
            bail!("SPAN upsampler output channels {up_out} not divisible by {in_ch}");
        }
        let scale = isqrt_exact(up_out / in_ch).with_context(|| {
            format!("SPAN upsampler channels {up_out} invalid for in_ch={in_ch}")
        })?;
        let mean = if tensors.contains_key("no_norm") || in_ch != 3 {
            None
        } else {
            Some(Tensor::from_slice(&SPAN_RGB_MEAN, (1, 3, 1, 1), device)?.to_dtype(dtype)?)
        };
        Ok(Self {
            conv_1,
            blocks,
            conv_2,
            conv_cat,
            upsampler_conv,
            mean,
            scale,
        })
    }

    pub(super) fn scale(&self) -> usize {
        self.scale
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let inp = match &self.mean {
            Some(m) => (x.broadcast_sub(m)? * SPAN_IMG_RANGE)?,
            None => x.clone(),
        };
        let out_feature = self.conv_1.forward(&inp)?;
        let (out_b1, _) = self.blocks[0].forward(&out_feature)?;
        let (out_b2, _) = self.blocks[1].forward(&out_b1)?;
        let (out_b3, _) = self.blocks[2].forward(&out_b2)?;
        let (out_b4, _) = self.blocks[3].forward(&out_b3)?;
        let (out_b5, _) = self.blocks[4].forward(&out_b4)?;
        let (out_b6, out_b5_2) = self.blocks[5].forward(&out_b5)?;

        let out_b6 = self.conv_2.forward(&out_b6)?;
        let cat = Tensor::cat(&[&out_feature, &out_b6, &out_b1, &out_b5_2], 1)?;
        let out = self.conv_cat.forward(&cat)?;
        pixel_shuffle(&self.upsampler_conv.forward(&out)?, self.scale)
    }
}
