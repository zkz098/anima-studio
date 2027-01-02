use anima_tensor::{DType, Device, Tensor, VarPrefix};
use anyhow::{Context, Result, bail};

use super::NativeVaeConv2d;
use super::upscale::native_pixel_shuffle_nhwc;

const SPAN_RGB_MEAN: [f32; 3] = [0.4488, 0.4371, 0.4040];
const SPAN_IMG_RANGE: f32 = 255.0;

pub(super) fn is_native_span(vb: &VarPrefix) -> bool {
    let has_c1 = vb.pp("conv_1.sk").contains_tensor("weight")
        || vb.pp("conv_1.eval_conv").contains_tensor("weight");
    let has_b1 = vb.pp("block_1.c1_r.sk").contains_tensor("weight")
        || vb.pp("block_1.c1_r.eval_conv").contains_tensor("weight");
    has_c1
        && has_b1
        && vb.pp("conv_cat").contains_tensor("weight")
        && vb.pp("upsampler.0").contains_tensor("weight")
}

fn load_bias_f32(vb: &VarPrefix, name: &str, len: usize) -> Result<Vec<f32>> {
    if vb.contains_tensor(name) {
        Ok(vb.get_raw(name)?.to_dtype(DType::F32)?.to_vec1::<f32>()?)
    } else {
        Ok(vec![0.0f32; len])
    }
}

fn matmul_f32(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let o_row = &mut out[i * n..(i + 1) * n];
        for (p, &av) in a_row.iter().enumerate() {
            let b_row = &b[p * n..(p + 1) * n];
            for (o, &bv) in o_row.iter_mut().zip(b_row.iter()) {
                *o += av * bv;
            }
        }
    }
    out
}

fn matvec_f32(a: &[f32], x: &[f32], m: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m];
    for (i, o) in out.iter_mut().enumerate() {
        let row = &a[i * k..(i + 1) * k];
        let mut s = 0.0f32;
        for (&rv, &xv) in row.iter().zip(x.iter()) {
            s += rv * xv;
        }
        *o = s;
    }
    out
}

struct Conv3xcParams<'a> {
    w1: &'a [f32],
    w2: &'a [f32],
    w3: &'a [f32],
    sk_w: &'a [f32],
    b1: &'a [f32],
    b2: &'a [f32],
    b3: &'a [f32],
    sk_b: &'a [f32],
    c_out: usize,
    c_mid2: usize,
    c_mid1: usize,
    c_in: usize,
}

fn fuse_conv3xc_weights(p: &Conv3xcParams<'_>) -> (Vec<f32>, Vec<f32>) {
    let (c_out, c_mid2, c_mid1, c_in) = (p.c_out, p.c_mid2, p.c_mid1, p.c_in);
    // Store fused kernel directly in NHWC [c_out, 3, 3, c_in].
    let mut w_nhwc = vec![0.0f32; c_out * 9 * c_in];
    let mut w2_sum = vec![0.0f32; c_mid2 * c_mid1];
    let mut k2 = vec![0.0f32; c_mid2 * c_mid1];

    for ky in 0..3usize {
        for kx in 0..3usize {
            let tap = ky * 3 + kx;
            for o in 0..c_mid2 {
                for i in 0..c_mid1 {
                    let v = p.w2[((o * c_mid1 + i) * 3 + ky) * 3 + kx];
                    k2[o * c_mid1 + i] = v;
                    w2_sum[o * c_mid1 + i] += v;
                }
            }
            let tmp = matmul_f32(&k2, p.w1, c_mid2, c_mid1, c_in);
            let mut fused = matmul_f32(p.w3, &tmp, c_out, c_mid2, c_in);
            if ky == 1 && kx == 1 {
                for (fv, &sv) in fused.iter_mut().zip(p.sk_w.iter()) {
                    *fv += sv;
                }
            }
            for o in 0..c_out {
                let dst = (o * 9 + tap) * c_in;
                let src = o * c_in;
                w_nhwc[dst..dst + c_in].copy_from_slice(&fused[src..src + c_in]);
            }
        }
    }

    let mut b_mid = matvec_f32(&w2_sum, p.b1, c_mid2, c_mid1);
    for (bm, &b2v) in b_mid.iter_mut().zip(p.b2.iter()) {
        *bm += b2v;
    }
    let mut b_fused = matvec_f32(p.w3, &b_mid, c_out, c_mid2);
    for ((bf, &b3v), &sbv) in b_fused.iter_mut().zip(p.b3.iter()).zip(p.sk_b.iter()) {
        *bf += b3v + sbv;
    }
    (w_nhwc, b_fused)
}

fn load_native_conv3xc(
    vb: &VarPrefix,
    prefix: &str,
    device: &Device,
    dtype: DType,
) -> Result<NativeVaeConv2d> {
    let pvb = vb.pp(prefix);
    if !pvb.contains_tensor("conv.0.weight") {
        let ev = pvb.pp("eval_conv");
        let (out_c, in_c, _, _) = ev.get_raw("weight")?.dims4()?;
        return NativeVaeConv2d::load(&ev, out_c, in_c, 3, 1);
    }

    let w1_t = pvb.get_raw("conv.0.weight")?.to_dtype(DType::F32)?;
    let w2_t = pvb.get_raw("conv.1.weight")?.to_dtype(DType::F32)?;
    let w3_t = pvb.get_raw("conv.2.weight")?.to_dtype(DType::F32)?;
    let sk_t = pvb.get_raw("sk.weight")?.to_dtype(DType::F32)?;

    let (c_mid1, c_in, _, _) = w1_t.dims4()?;
    let (c_mid2, _, kh, kw) = w2_t.dims4()?;
    let (c_out, _, _, _) = w3_t.dims4()?;
    if kh != 3 || kw != 3 {
        bail!("NativeConv3XC expected 3x3 middle kernel at `{prefix}`, got ({kh}, {kw})");
    }

    let w1 = w1_t.to_vec1::<f32>()?;
    let w2 = w2_t.to_vec1::<f32>()?;
    let w3 = w3_t.to_vec1::<f32>()?;
    let sk_w = sk_t.to_vec1::<f32>()?;
    let b1 = load_bias_f32(&pvb, "conv.0.bias", c_mid1)?;
    let b2 = load_bias_f32(&pvb, "conv.1.bias", c_mid2)?;
    let b3 = load_bias_f32(&pvb, "conv.2.bias", c_out)?;
    let sk_b = load_bias_f32(&pvb, "sk.bias", c_out)?;

    let (w_nhwc, b_fused) = fuse_conv3xc_weights(&Conv3xcParams {
        w1: &w1,
        w2: &w2,
        w3: &w3,
        sk_w: &sk_w,
        b1: &b1,
        b2: &b2,
        b3: &b3,
        sk_b: &sk_b,
        c_out,
        c_mid2,
        c_mid1,
        c_in,
    });
    let w_tensor = Tensor::from_slice(&w_nhwc, (c_out, 3, 3, c_in), device)?.to_dtype(dtype)?;
    let b_tensor = Tensor::from_slice(&b_fused, (c_out,), device)?.to_dtype(dtype)?;
    NativeVaeConv2d::new(w_tensor, Some(b_tensor), 3, 1)
}

fn isqrt_exact(n: usize) -> Option<usize> {
    let r = (n as f64).sqrt().round() as usize;
    (r * r == n).then_some(r)
}

struct NativeSpab {
    c1_r: NativeVaeConv2d,
    c2_r: NativeVaeConv2d,
    c3_r: NativeVaeConv2d,
}

impl NativeSpab {
    fn load(vb: &VarPrefix, prefix: &str, device: &Device, dtype: DType) -> Result<Self> {
        Ok(Self {
            c1_r: load_native_conv3xc(vb, &format!("{prefix}.c1_r"), device, dtype)?,
            c2_r: load_native_conv3xc(vb, &format!("{prefix}.c2_r"), device, dtype)?,
            c3_r: load_native_conv3xc(vb, &format!("{prefix}.c3_r"), device, dtype)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let out1 = self.c1_r.forward(x, None)?;
        let out2 = self.c2_r.forward(&out1.silu()?, None)?;
        let out3 = self.c3_r.forward(&out2.silu()?, None)?;
        let sim_att = out3.sigmoid()?.affine(1.0, -0.5)?;
        let out = out3.add(x)?.mul(&sim_att)?;
        Ok((out, out1))
    }
}

/// Zero-Candle NHWC BF16 Swift Parameter-free Attention Network (SPAN) upscaler.
pub struct NativeSpanNet {
    conv_1: NativeVaeConv2d,
    blocks: [NativeSpab; 6],
    conv_2: NativeVaeConv2d,
    conv_cat: NativeVaeConv2d,
    upsampler_conv: NativeVaeConv2d,
    mean: Option<Tensor>,
    pub(super) scale: usize,
}

impl NativeSpanNet {
    pub fn from_var_prefix(vb: &VarPrefix) -> Result<Self> {
        let probe = vb.pp("upsampler.0").get_raw("weight")?;
        let device = probe.device();
        let dtype = DType::BF16;
        let conv_1 = load_native_conv3xc(vb, "conv_1", &device, dtype)?;
        let c1_key = if vb.pp("conv_1").contains_tensor("sk.weight") {
            "conv_1.sk.weight"
        } else {
            "conv_1.eval_conv.weight"
        };
        let in_ch = vb.get_raw(c1_key)?.dims4()?.1;
        let mut blocks_vec = Vec::with_capacity(6);
        for i in 1..=6 {
            blocks_vec.push(NativeSpab::load(vb, &format!("block_{i}"), &device, dtype)?);
        }
        let blocks: [NativeSpab; 6] = blocks_vec
            .try_into()
            .map_err(|_| anyhow::anyhow!("NativeSpanNet requires exactly 6 SPAB blocks"))?;
        let conv_2 = load_native_conv3xc(vb, "conv_2", &device, dtype)?;
        let (cat_out, cat_in, _, _) = vb.pp("conv_cat").get_raw("weight")?.dims4()?;
        let conv_cat = NativeVaeConv2d::load(&vb.pp("conv_cat"), cat_out, cat_in, 1, 0)?;
        let (up_out, up_in, _, _) = probe.dims4()?;
        let upsampler_conv = NativeVaeConv2d::load(&vb.pp("upsampler.0"), up_out, up_in, 3, 1)?;
        if in_ch == 0 || !up_out.is_multiple_of(in_ch) {
            bail!("NativeSpanNet upsampler output channels {up_out} not divisible by {in_ch}");
        }
        let scale = isqrt_exact(up_out / in_ch).with_context(|| {
            format!("NativeSpanNet upsampler channels {up_out} invalid for in_ch={in_ch}")
        })?;
        let mean = if vb.contains_tensor("no_norm") || in_ch != 3 {
            None
        } else {
            Some(Tensor::from_slice(&SPAN_RGB_MEAN, (1, 1, 1, 3), &device)?.to_dtype(dtype)?)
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

    pub fn forward_nhwc(&self, x: &Tensor) -> Result<Tensor> {
        let inp = match &self.mean {
            Some(m) => x.broadcast_sub(m)?.affine(SPAN_IMG_RANGE, 0.0)?,
            None => x.clone(),
        };
        let out_feature = self.conv_1.forward(&inp, None)?;
        let (out_b1, _) = self.blocks[0].forward(&out_feature)?;
        let (out_b2, _) = self.blocks[1].forward(&out_b1)?;
        let (out_b3, _) = self.blocks[2].forward(&out_b2)?;
        let (out_b4, _) = self.blocks[3].forward(&out_b3)?;
        let (out_b5, _) = self.blocks[4].forward(&out_b4)?;
        let (out_b6, out_b5_2) = self.blocks[5].forward(&out_b5)?;

        let out_b6 = self.conv_2.forward(&out_b6, None)?;
        let cat = Tensor::cat(&[&out_feature, &out_b6, &out_b1, &out_b5_2], 3)?;
        let out = self.conv_cat.forward(&cat, None)?;
        native_pixel_shuffle_nhwc(&self.upsampler_conv.forward(&out, None)?, self.scale)
    }
}
