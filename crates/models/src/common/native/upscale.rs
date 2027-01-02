use anima_tensor::{DType, Tensor, VarPrefix};
use anyhow::{Result, bail};

use super::NativeVaeConv2d;
use super::upscale_plksr::{NativePlksrNet, is_native_plksr};
use super::upscale_span::{NativeSpanNet, is_native_span};
use super::upscale_swinir::{NativeSwinIrNet, is_native_swinir};
use super::vae::native_upsample_2x_nhwc;

/// Nearest-neighbor integer upsample on NHWC `[B, H, W, C]` -> `[B, H*scale, W*scale, C]`.
pub fn native_upsample_nearest_nhwc(x: &Tensor, scale: usize) -> Result<Tensor> {
    if scale == 1 {
        return Ok(x.clone());
    }
    if scale == 2 {
        return native_upsample_2x_nhwc(x);
    }
    let (b, h, w, c) = x.dims4()?;
    let x1 = x.reshape([b, h, 1, w, 1, c])?;
    let w_refs: Vec<&Tensor> = std::iter::repeat_n(&x1, scale).collect();
    let x2 = Tensor::cat(&w_refs, 4)?;
    let h_refs: Vec<&Tensor> = std::iter::repeat_n(&x2, scale).collect();
    let x3 = Tensor::cat(&h_refs, 2)?;
    Ok(x3.contiguous()?.reshape((b, h * scale, w * scale, c))?)
}

pub fn native_leaky_relu(x: &Tensor, negative_slope: f32) -> Result<Tensor> {
    let pos = x.relu()?;
    let neg = x.sub(&pos)?;
    Ok(pos.add(&neg.affine(negative_slope, 0.0)?)?)
}

pub fn native_prelu_nhwc(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let c = weight.elem_count();
    let w = if c == 1 {
        weight.reshape([1, 1, 1, 1])?
    } else {
        weight.reshape([1, 1, 1, c])?
    };
    let pos = x.relu()?;
    let neg = x.sub(&pos)?;
    Ok(pos.add(&neg.broadcast_mul(&w)?)?)
}

/// NHWC pixel shuffle: `[B, H, W, C * scale^2]` -> `[B, H*scale, W*scale, C]`.
pub fn native_pixel_shuffle_nhwc(x: &Tensor, scale: usize) -> Result<Tensor> {
    if scale == 1 {
        return Ok(x.clone());
    }
    let (b, h, w, c) = x.dims4()?;
    let s2 = scale * scale;
    if !c.is_multiple_of(s2) {
        bail!("native_pixel_shuffle_nhwc channels {c} not divisible by scale^2 ({s2})");
    }
    let out_c = c / s2;
    Ok(x.reshape([b, h, w, out_c, scale, scale])?
        .permute(&[0, 1, 4, 2, 5, 3])?
        .contiguous()?
        .reshape((b, h * scale, w * scale, out_c))?)
}

fn load_conv3x3_infer(vb: &VarPrefix, name: &str) -> Result<NativeVaeConv2d> {
    let w = vb.pp(name).get_raw("weight")?;
    let (out_c, in_c, kh, kw) = w.dims4()?;
    if kh != 3 || kw != 3 {
        bail!("NativeUpscaler expects 3x3 conv at '{name}', got {kh}x{kw}");
    }
    NativeVaeConv2d::load(&vb.pp(name), out_c, in_c, 3, 1)
}

/// Zero-Candle NHWC BF16 `SRVGGNetCompact` super-resolution network.
pub struct NativeSrvggNet {
    convs: Vec<(NativeVaeConv2d, Option<Tensor>)>,
    scale: usize,
}

impl NativeSrvggNet {
    pub fn from_var_prefix(vb: &VarPrefix) -> Result<Self> {
        let mut convs = Vec::new();
        let mut idx = 0usize;
        let mut last_out_ch = 0usize;
        while vb.pp(format!("body.{idx}")).contains_tensor("weight") {
            let w = vb.pp(format!("body.{idx}")).get_raw("weight")?;
            if w.rank() == 4 {
                let (out_c, in_c, _, _) = w.dims4()?;
                last_out_ch = out_c;
                let conv = NativeVaeConv2d::load(&vb.pp(format!("body.{idx}")), out_c, in_c, 3, 1)?;
                let act_vp = vb.pp(format!("body.{}", idx + 1));
                let act = if act_vp.contains_tensor("weight") {
                    let aw = act_vp.get_raw("weight")?;
                    (aw.rank() == 1).then_some(aw)
                } else {
                    None
                };
                let has_act = act.is_some();
                convs.push((conv, act));
                idx += if has_act { 2 } else { 1 };
            } else {
                idx += 1;
            }
        }
        if convs.is_empty() || last_out_ch == 0 || !last_out_ch.is_multiple_of(3) {
            bail!(
                "invalid NativeSrvggNet checkpoint (convs={}, out_ch={last_out_ch})",
                convs.len()
            );
        }
        let s2 = last_out_ch / 3;
        let scale = (s2 as f64).sqrt().round() as usize;
        if scale * scale != s2 {
            bail!("NativeSrvggNet output channels {last_out_ch} do not match 3 * scale^2");
        }
        Ok(Self { convs, scale })
    }

    pub fn forward_nhwc(&self, x: &Tensor) -> Result<Tensor> {
        let mut cur = x.clone();
        for (conv, act) in &self.convs {
            cur = conv.forward(&cur, None)?;
            if let Some(pw) = act {
                cur = native_prelu_nhwc(&cur, pw)?;
            }
        }
        let out = native_pixel_shuffle_nhwc(&cur, self.scale)?;
        let base = native_upsample_nearest_nhwc(x, self.scale)?;
        Ok(out.add(&base)?)
    }
}

struct NativeRdb {
    convs: [NativeVaeConv2d; 5],
}

impl NativeRdb {
    fn load(vb: &VarPrefix) -> Result<Self> {
        Ok(Self {
            convs: [
                load_conv3x3_infer(vb, "conv1")?,
                load_conv3x3_infer(vb, "conv2")?,
                load_conv3x3_infer(vb, "conv3")?,
                load_conv3x3_infer(vb, "conv4")?,
                load_conv3x3_infer(vb, "conv5")?,
            ],
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x1 = native_leaky_relu(&self.convs[0].forward(x, None)?, 0.2)?;
        let c1 = Tensor::cat(&[x, &x1], 3)?;
        let x2 = native_leaky_relu(&self.convs[1].forward(&c1, None)?, 0.2)?;
        let c2 = Tensor::cat(&[x, &x1, &x2], 3)?;
        let x3 = native_leaky_relu(&self.convs[2].forward(&c2, None)?, 0.2)?;
        let c3 = Tensor::cat(&[x, &x1, &x2, &x3], 3)?;
        let x4 = native_leaky_relu(&self.convs[3].forward(&c3, None)?, 0.2)?;
        let c4 = Tensor::cat(&[x, &x1, &x2, &x3, &x4], 3)?;
        let x5 = self.convs[4].forward(&c4, None)?;
        Ok(x5.affine(0.2, 0.0)?.add(x)?)
    }
}

struct NativeRrdbBlock {
    rdb1: NativeRdb,
    rdb2: NativeRdb,
    rdb3: NativeRdb,
}

impl NativeRrdbBlock {
    fn load(vb: &VarPrefix) -> Result<Self> {
        Ok(Self {
            rdb1: NativeRdb::load(&vb.pp("rdb1"))?,
            rdb2: NativeRdb::load(&vb.pp("rdb2"))?,
            rdb3: NativeRdb::load(&vb.pp("rdb3"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.rdb1.forward(x)?;
        let h = self.rdb2.forward(&h)?;
        let h = self.rdb3.forward(&h)?;
        Ok(h.affine(0.2, 0.0)?.add(x)?)
    }
}

/// Zero-Candle NHWC BF16 modern `RRDBNet` (Real-ESRGAN) super-resolution network.
pub struct NativeRrdbNet {
    conv_first: NativeVaeConv2d,
    blocks: Vec<NativeRrdbBlock>,
    conv_body: NativeVaeConv2d,
    conv_ups: Vec<NativeVaeConv2d>,
    conv_hr: NativeVaeConv2d,
    conv_last: NativeVaeConv2d,
    scale: usize,
}

impl NativeRrdbNet {
    pub fn from_var_prefix(vb: &VarPrefix) -> Result<Self> {
        let conv_first = load_conv3x3_infer(vb, "conv_first")?;
        let mut blocks = Vec::new();
        let mut idx = 0usize;
        while vb
            .pp(format!("body.{idx}.rdb1.conv1"))
            .contains_tensor("weight")
        {
            blocks.push(NativeRrdbBlock::load(&vb.pp(format!("body.{idx}")))?);
            idx += 1;
        }
        if blocks.is_empty() {
            bail!("NativeRrdbNet contains zero RRDB blocks");
        }
        let conv_body = load_conv3x3_infer(vb, "conv_body")?;
        let mut conv_ups = Vec::new();
        for name in ["conv_up1", "conv_up2"] {
            if vb.pp(name).contains_tensor("weight") {
                conv_ups.push(load_conv3x3_infer(vb, name)?);
            }
        }
        let conv_hr = load_conv3x3_infer(vb, "conv_hr")?;
        let conv_last = load_conv3x3_infer(vb, "conv_last")?;
        let scale = (1usize << conv_ups.len()).max(1);
        Ok(Self {
            conv_first,
            blocks,
            conv_body,
            conv_ups,
            conv_hr,
            conv_last,
            scale,
        })
    }

    pub fn forward_nhwc(&self, x: &Tensor) -> Result<Tensor> {
        let feat = self.conv_first.forward(x, None)?;
        let mut body = feat.clone();
        for blk in &self.blocks {
            body = blk.forward(&body)?;
        }
        let mut h = self.conv_body.forward(&body, Some(&feat))?;
        for up in &self.conv_ups {
            let up_x = native_upsample_2x_nhwc(&h)?;
            h = native_leaky_relu(&up.forward(&up_x, None)?, 0.2)?;
        }
        h = native_leaky_relu(&self.conv_hr.forward(&h, None)?, 0.2)?;
        self.conv_last.forward(&h, None)
    }
}

/// Zero-Candle NHWC BF16 neural super-resolution model
/// (`SRVGGNetCompact` / `RRDBNet` / `SPAN` / `PLKSR` / `SwinIR`).
pub enum NativeUpscaler {
    Srvgg(NativeSrvggNet),
    Rrdb(Box<NativeRrdbNet>),
    Span(Box<NativeSpanNet>),
    Plksr(Box<NativePlksrNet>),
    SwinIr(Box<NativeSwinIrNet>),
}

impl NativeUpscaler {
    pub fn from_var_prefix(vb: &VarPrefix) -> Result<Self> {
        if is_native_swinir(vb) {
            Ok(Self::SwinIr(Box::new(NativeSwinIrNet::from_var_prefix(
                vb,
            )?)))
        } else if is_native_plksr(vb) {
            Ok(Self::Plksr(Box::new(NativePlksrNet::from_var_prefix(vb)?)))
        } else if is_native_span(vb) {
            Ok(Self::Span(Box::new(NativeSpanNet::from_var_prefix(vb)?)))
        } else if vb.pp("conv_first").contains_tensor("weight")
            && vb.pp("body.0.rdb1.conv1").contains_tensor("weight")
        {
            Ok(Self::Rrdb(Box::new(NativeRrdbNet::from_var_prefix(vb)?)))
        } else {
            Ok(Self::Srvgg(NativeSrvggNet::from_var_prefix(vb)?))
        }
    }

    pub fn scale(&self) -> usize {
        match self {
            Self::Srvgg(n) => n.scale,
            Self::Rrdb(n) => n.scale,
            Self::Span(n) => n.scale,
            Self::Plksr(n) => n.scale,
            Self::SwinIr(n) => n.scale,
        }
    }

    /// Upscale NCHW `[B, 3, H, W]` in `[0, 1]` -> NCHW `[B, 3, H*s, W*s]` clamped to `[0, 1]`.
    pub fn forward_nchw(&self, x_nchw: &Tensor) -> Result<Tensor> {
        let x_nhwc = x_nchw
            .to_dtype(DType::BF16)?
            .permute(&[0, 2, 3, 1])?
            .contiguous()?;
        let out_nhwc = match self {
            Self::Srvgg(n) => n.forward_nhwc(&x_nhwc)?,
            Self::Rrdb(n) => n.forward_nhwc(&x_nhwc)?,
            Self::Span(n) => n.forward_nhwc(&x_nhwc)?,
            Self::Plksr(n) => n.forward_nhwc(&x_nhwc)?,
            Self::SwinIr(n) => n.forward_nhwc(&x_nhwc)?,
        };
        Ok(out_nhwc
            .clamp(0.0, 1.0)?
            .permute(&[0, 3, 1, 2])?
            .contiguous()?)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use anima_tensor::WeightStore;
    use candle_core::{DType as CDType, Device as CDevice, Tensor as CTensor};
    use half::bf16;

    use super::*;
    use crate::common::native::default_cuda_device;
    use crate::common::upscale::NeuralUpscaler;

    fn det(n: usize, seed: usize, scale: f32, bias: f32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 29 + seed * 23 + 5) % 97) as f32 / 97.0 - 0.5) * scale + bias)
            .collect()
    }

    fn push_conv(
        raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        c_map: &mut HashMap<String, CTensor>,
        name: &str,
        out_c: usize,
        in_c: usize,
        seed: usize,
        c_dev: &CDevice,
    ) -> Result<()> {
        let wv = det(out_c * in_c * 9, seed, 0.15, 0.0);
        let bv = det(out_c, seed + 1, 0.05, 0.0);
        raw.push((
            format!("{name}.weight"),
            vec![out_c, in_c, 3, 3],
            wv.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
        raw.push((
            format!("{name}.bias"),
            vec![out_c],
            bv.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
        c_map.insert(
            format!("{name}.weight"),
            CTensor::from_vec(
                wv.into_iter().map(bf16::from_f32).collect::<Vec<_>>(),
                (out_c, in_c, 3, 3),
                c_dev,
            )?,
        );
        c_map.insert(
            format!("{name}.bias"),
            CTensor::from_vec(
                bv.into_iter().map(bf16::from_f32).collect::<Vec<_>>(),
                out_c,
                c_dev,
            )?,
        );
        Ok(())
    }

    fn write_st(raw: &[(String, Vec<usize>, Vec<u8>)], tag: &str) -> Result<std::path::PathBuf> {
        let mut views = HashMap::new();
        for (k, shape, bytes) in raw {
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
            "anima_upscale_{tag}_{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&path, safetensors::serialize(&views, None)?)?;
        Ok(path)
    }

    fn max_diff(c: &CTensor, a: &Tensor) -> Result<f32> {
        let cv = c.flatten_all()?.to_vec1::<bf16>()?;
        let av = a.to_vec1::<bf16>()?;
        Ok(cv
            .iter()
            .zip(av.iter())
            .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
            .fold(0.0f32, f32::max))
    }

    #[test]
    fn parity_native_upscaler_srvgg_and_rrdb_vs_candle() -> Result<()> {
        let c_dev = CDevice::new_cuda(0)?;
        let a_dev = default_cuda_device()?;
        let ctx = Arc::clone(a_dev.cuda_context().expect("ctx"));

        let x_bf: Vec<bf16> = det(3 * 8 * 8, 99, 0.8, 0.5)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let cx = CTensor::from_vec(x_bf, (1, 3, 8, 8), &c_dev)?;
        let ax = Tensor::from_candle(&cx, Some(&ctx))?;

        // 1. SRVGGNetCompact 2x
        let mut s_raw = Vec::new();
        let mut s_map = HashMap::new();
        push_conv(&mut s_raw, &mut s_map, "body.0", 16, 3, 1, &c_dev)?;
        let pv = det(16, 3, 0.2, 0.25);
        s_raw.push((
            "body.1.weight".into(),
            vec![16],
            pv.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
        s_map.insert(
            "body.1.weight".into(),
            CTensor::from_vec(
                pv.into_iter().map(bf16::from_f32).collect::<Vec<_>>(),
                16,
                &c_dev,
            )?,
        );
        push_conv(&mut s_raw, &mut s_map, "body.2", 12, 16, 4, &c_dev)?;
        let s_path = write_st(&s_raw, "srvgg")?;
        let s_store = Arc::new(WeightStore::from_safetensors_file(
            &s_path,
            DType::BF16,
            &a_dev,
        )?);
        let c_srvgg = NeuralUpscaler::from_tensors(&s_map, &c_dev, CDType::BF16)?;
        let a_srvgg = NativeUpscaler::from_var_prefix(&s_store.var_prefix())?;
        assert_eq!(a_srvgg.scale(), 2);
        let d_srvgg = max_diff(&c_srvgg.forward(&cx)?, &a_srvgg.forward_nchw(&ax)?)?;
        assert!(d_srvgg <= 2e-2, "NativeSrvggNet max_diff={d_srvgg}");
        let _ = std::fs::remove_file(&s_path);

        // 2. RRDBNet 4x
        let (nf, ng) = (8usize, 4usize);
        let mut r_raw = Vec::new();
        let mut r_map = HashMap::new();
        push_conv(&mut r_raw, &mut r_map, "conv_first", nf, 3, 10, &c_dev)?;
        for r in 1..=3 {
            let p = format!("body.0.rdb{r}");
            let s = 15 + r * 10;
            push_conv(
                &mut r_raw,
                &mut r_map,
                &format!("{p}.conv1"),
                ng,
                nf,
                s,
                &c_dev,
            )?;
            push_conv(
                &mut r_raw,
                &mut r_map,
                &format!("{p}.conv2"),
                ng,
                nf + ng,
                s + 2,
                &c_dev,
            )?;
            push_conv(
                &mut r_raw,
                &mut r_map,
                &format!("{p}.conv3"),
                ng,
                nf + 2 * ng,
                s + 4,
                &c_dev,
            )?;
            push_conv(
                &mut r_raw,
                &mut r_map,
                &format!("{p}.conv4"),
                ng,
                nf + 3 * ng,
                s + 6,
                &c_dev,
            )?;
            push_conv(
                &mut r_raw,
                &mut r_map,
                &format!("{p}.conv5"),
                nf,
                nf + 4 * ng,
                s + 8,
                &c_dev,
            )?;
        }
        push_conv(&mut r_raw, &mut r_map, "conv_body", nf, nf, 50, &c_dev)?;
        push_conv(&mut r_raw, &mut r_map, "conv_up1", nf, nf, 52, &c_dev)?;
        push_conv(&mut r_raw, &mut r_map, "conv_up2", nf, nf, 54, &c_dev)?;
        push_conv(&mut r_raw, &mut r_map, "conv_hr", nf, nf, 56, &c_dev)?;
        push_conv(&mut r_raw, &mut r_map, "conv_last", 3, nf, 58, &c_dev)?;
        let r_path = write_st(&r_raw, "rrdb")?;
        let r_store = Arc::new(WeightStore::from_safetensors_file(
            &r_path,
            DType::BF16,
            &a_dev,
        )?);
        let c_rrdb = NeuralUpscaler::from_tensors(&r_map, &c_dev, CDType::BF16)?;
        let a_rrdb = NativeUpscaler::from_var_prefix(&r_store.var_prefix())?;
        assert_eq!(a_rrdb.scale(), 4);
        let d_rrdb = max_diff(&c_rrdb.forward(&cx)?, &a_rrdb.forward_nchw(&ax)?)?;
        assert!(d_rrdb <= 2e-2, "NativeRrdbNet max_diff={d_rrdb}");
        let _ = std::fs::remove_file(&r_path);
        Ok(())
    }
}
