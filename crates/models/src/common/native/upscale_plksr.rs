use anima_tensor::{DType, Tensor, VarPrefix};
use anyhow::{Context, Result, bail};

use super::upscale::native_pixel_shuffle_nhwc;
use super::{NativeVaeConv2d, NativeVaeGroupNorm};

const LN_EPS: f32 = 1e-6;
const GN_GROUPS: usize = 4;
const GN_EPS: f32 = 1e-5;
const DEFAULT_SPARSE_DILATIONS: [usize; 4] = [1, 2, 3, 4];

fn isqrt_exact(n: usize) -> Option<usize> {
    let s = (n as f64).sqrt().round() as usize;
    (s * s == n).then_some(s)
}

pub(super) fn is_native_plksr(vb: &VarPrefix) -> bool {
    let has_lk = vb.contains_tensor("feats.1.lk.conv.weight")
        || vb.contains_tensor("feats.1.lk.convs.0.weight")
        || vb.contains_tensor("feats.1.lk.mn_conv.weight");
    let has_mixer = vb.contains_tensor("feats.1.channe_mixer.0.weight")
        || vb.contains_tensor("feats.1.channel_mixer.0.weight");
    vb.contains_tensor("feats.0.weight")
        && vb.contains_tensor("feats.1.refine.weight")
        && has_lk
        && has_mixer
}

enum NativePlkConv2d {
    Fast(NativeVaeConv2d),
    General {
        weight_2d: Tensor,
        bias: Option<Tensor>,
        out_c: usize,
        in_c: usize,
        kh: usize,
        kw: usize,
        pad_h: usize,
        pad_w: usize,
        dilation: usize,
    },
}

impl NativePlkConv2d {
    fn load(vb: &VarPrefix, prefix: &str, dilation: usize) -> Result<Self> {
        let p = vb.pp(prefix);
        let w = p.get_raw("weight")?;
        let (out_c, in_c, kh, kw) = w.dims4()?;
        let pad_h = (kh / 2) * dilation;
        let pad_w = (kw / 2) * dilation;
        if kh == kw && (kh == 1 || kh == 3) && dilation == 1 && pad_h == pad_w {
            return Ok(Self::Fast(NativeVaeConv2d::load(
                &p, out_c, in_c, kh, pad_h,
            )?));
        }
        let weight_2d = w
            .to_dtype(DType::F32)?
            .reshape((out_c, in_c * kh * kw))?
            .contiguous()?;
        let bias = p
            .get_opt((out_c,), "bias")?
            .map(|b| b.to_dtype(DType::F32))
            .transpose()?;
        Ok(Self::General {
            weight_2d,
            bias,
            out_c,
            in_c,
            kh,
            kw,
            pad_h,
            pad_w,
            dilation,
        })
    }

    fn copy_dilated_col_row(
        dst: &mut [f32],
        x_b: &[f32],
        ch: (usize, usize),
        pos: (usize, usize, usize),
        pad_dil: (usize, usize),
    ) {
        let (ic, c_in) = ch;
        let (iy, w, kx) = pos;
        let (pad_w, dilation) = pad_dil;
        let row_off = iy * w * c_in + ic;
        for (ox, d) in dst.iter_mut().enumerate() {
            let ix = (ox + kx * dilation) as isize - pad_w as isize;
            if ix >= 0 && ix < w as isize {
                *d = x_b[row_off + ix as usize * c_in];
            }
        }
    }

    fn forward_general(
        &self,
        x_nhwc: &Tensor,
        weight_2d: &Tensor,
        bias: Option<&Tensor>,
        dims: (usize, usize, usize, usize),
        pads: (usize, usize, usize),
    ) -> Result<Tensor> {
        let (out_c, in_c, kh, kw) = dims;
        let (pad_h, pad_w, dilation) = pads;
        let (b, h, w, c) = x_nhwc.dims4()?;
        if c != in_c {
            bail!("NativePlkConv2d channel mismatch: expected {in_c}, got {c}");
        }
        let x_vec = x_nhwc.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        let dev = x_nhwc.device();
        let hw = h * w;
        let k_dim = in_c * kh * kw;
        let mut col = vec![0.0f32; k_dim * hw];
        let mut outs = Vec::with_capacity(b);
        for bi in 0..b {
            col.fill(0.0);
            let x_b = &x_vec[bi * h * w * c..(bi + 1) * h * w * c];
            for ic in 0..in_c {
                for ky in 0..kh {
                    for kx in 0..kw {
                        let col_row = (ic * kh + ky) * kw + kx;
                        let dst_row = &mut col[col_row * hw..(col_row + 1) * hw];
                        for oy in 0..h {
                            let iy = (oy + ky * dilation) as isize - pad_h as isize;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            Self::copy_dilated_col_row(
                                &mut dst_row[oy * w..(oy + 1) * w],
                                x_b,
                                (ic, c),
                                (iy as usize, w, kx),
                                (pad_w, dilation),
                            );
                        }
                    }
                }
            }
            let col_t = Tensor::from_slice(&col, (k_dim, hw), &dev)?;
            let mut y = weight_2d.matmul(&col_t)?;
            if let Some(bv) = bias {
                y = y.broadcast_add(&bv.reshape((out_c, 1))?)?;
            }
            outs.push(
                y.reshape((out_c, h, w))?
                    .permute(&[1, 2, 0])?
                    .contiguous()?
                    .unsqueeze(0)?,
            );
        }
        let refs: Vec<&Tensor> = outs.iter().collect();
        Ok(Tensor::cat(&refs, 0)?.to_dtype(x_nhwc.dtype())?)
    }

    fn forward(&self, x_nhwc: &Tensor) -> Result<Tensor> {
        match self {
            Self::Fast(c) => c.forward(x_nhwc, None),
            Self::General {
                weight_2d,
                bias,
                out_c,
                in_c,
                kh,
                kw,
                pad_h,
                pad_w,
                dilation,
            } => self.forward_general(
                x_nhwc,
                weight_2d,
                bias.as_ref(),
                (*out_c, *in_c, *kh, *kw),
                (*pad_h, *pad_w, *dilation),
            ),
        }
    }
}

struct NativeLayerNorm2dNhwc {
    weight: Tensor,
    bias: Tensor,
}

impl NativeLayerNorm2dNhwc {
    fn load(vb: &VarPrefix, prefix: &str) -> Result<Self> {
        let p = vb.pp(prefix);
        let w = p.get_raw("weight")?;
        let c = w.elem_count();
        Ok(Self {
            weight: w.reshape((1, 1, 1, c))?,
            bias: p.get_raw("bias")?.reshape((1, 1, 1, c))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dt = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        let mean = xf.mean_last_dim()?.unsqueeze(3)?;
        let diff = xf.broadcast_sub(&mean)?;
        let var = diff.mul(&diff)?.mean_last_dim()?.unsqueeze(3)?;
        let normed = diff
            .broadcast_div(&var.affine(1.0, LN_EPS)?.sqrt()?)?
            .to_dtype(orig_dt)?;
        Ok(normed
            .broadcast_mul(&self.weight)?
            .broadcast_add(&self.bias)?)
    }
}

fn native_mish(x: &Tensor) -> Result<Tensor> {
    let vals = x.to_dtype(DType::F32)?.to_vec1::<f32>()?;
    let out: Vec<f32> = vals
        .into_iter()
        .map(|v| {
            let sp = v.max(0.0) + (-v.abs()).exp().ln_1p();
            v * sp.tanh()
        })
        .collect();
    Ok(Tensor::from_slice(&out, x.shape().clone(), &x.device())?.to_dtype(x.dtype())?)
}

fn native_repeat_interleave_ch_nhwc(x: &Tensor, repeats: usize) -> Result<Tensor> {
    if repeats == 1 {
        return Ok(x.clone());
    }
    let (b, h, w, c) = x.dims4()?;
    let xu = x.unsqueeze(4)?;
    let refs: Vec<&Tensor> = std::iter::repeat_n(&xu, repeats).collect();
    Ok(Tensor::cat(&refs, 4)?
        .contiguous()?
        .reshape((b, h, w, c * repeats))?)
}

enum NativeLkConv {
    Single {
        conv: NativePlkConv2d,
        pdim: usize,
    },
    RectSparse {
        mn: Box<NativePlkConv2d>,
        nm: Box<NativePlkConv2d>,
        nn: Box<NativePlkConv2d>,
        pdim: usize,
    },
    Sparse {
        convs: Vec<NativePlkConv2d>,
        pdim: usize,
    },
}

impl NativeLkConv {
    fn load(vb: &VarPrefix, prefix: &str) -> Result<Self> {
        let single_w = format!("{prefix}.conv.weight");
        if vb.contains_tensor(&single_w) {
            let pdim = vb.get_raw(&single_w)?.dims4()?.0;
            return Ok(Self::Single {
                conv: NativePlkConv2d::load(vb, &format!("{prefix}.conv"), 1)?,
                pdim,
            });
        }
        let mn_w = format!("{prefix}.mn_conv.weight");
        if vb.contains_tensor(&mn_w) {
            let pdim = vb.get_raw(&mn_w)?.dims4()?.0;
            return Ok(Self::RectSparse {
                mn: Box::new(NativePlkConv2d::load(vb, &format!("{prefix}.mn_conv"), 1)?),
                nm: Box::new(NativePlkConv2d::load(vb, &format!("{prefix}.nm_conv"), 1)?),
                nn: Box::new(NativePlkConv2d::load(vb, &format!("{prefix}.nn_conv"), 1)?),
                pdim,
            });
        }
        let mut convs = Vec::new();
        let mut idx = 0usize;
        let mut pdim = 0usize;
        while vb.contains_tensor(&format!("{prefix}.convs.{idx}.weight")) {
            if idx == 0 {
                pdim = vb.get_raw(&format!("{prefix}.convs.0.weight"))?.dims4()?.0;
            }
            let dil = DEFAULT_SPARSE_DILATIONS
                .get(idx)
                .copied()
                .unwrap_or(idx + 1);
            convs.push(NativePlkConv2d::load(
                vb,
                &format!("{prefix}.convs.{idx}"),
                dil,
            )?);
            idx += 1;
        }
        if convs.is_empty() {
            bail!("NativePlksrNet block `{prefix}` missing recognized LK conv weights");
        }
        Ok(Self::Sparse { convs, pdim })
    }

    fn pdim(&self) -> usize {
        match self {
            Self::Single { pdim, .. }
            | Self::RectSparse { pdim, .. }
            | Self::Sparse { pdim, .. } => *pdim,
        }
    }

    fn forward(&self, x_nhwc: &Tensor) -> Result<Tensor> {
        let total_c = x_nhwc.dims()[3];
        let pdim = self.pdim();
        let x1 = x_nhwc.narrow(3, 0, pdim)?.contiguous()?;
        let y1 = match self {
            Self::Single { conv, .. } => conv.forward(&x1)?,
            Self::RectSparse { mn, nm, nn, .. } => {
                let a = mn.forward(&x1)?;
                let b = nm.forward(&x1)?;
                let c = nn.forward(&x1)?;
                a.add(&b)?.add(&c)?
            }
            Self::Sparse { convs, .. } => {
                let mut acc = convs[0].forward(&x1)?;
                for conv in &convs[1..] {
                    acc = acc.add(&conv.forward(&x1)?)?;
                }
                acc
            }
        };
        if pdim >= total_c {
            Ok(y1)
        } else {
            let x2 = x_nhwc.narrow(3, pdim, total_c - pdim)?.contiguous()?;
            Ok(Tensor::cat(&[&y1, &x2], 3)?)
        }
    }
}

struct NativePlkBlock {
    layer_norm: Option<NativeLayerNorm2dNhwc>,
    mixer0: NativePlkConv2d,
    mixer2: NativePlkConv2d,
    use_mish: bool,
    lk: NativeLkConv,
    ea_conv: Option<NativeVaeConv2d>,
    refine: NativeVaeConv2d,
    group_norm: Option<NativeVaeGroupNorm>,
}

impl NativePlkBlock {
    fn load(vb: &VarPrefix, prefix: &str, is_real: bool) -> Result<Self> {
        let mixer_key = if is_real {
            "channel_mixer"
        } else {
            "channe_mixer"
        };
        let mixer0 = NativePlkConv2d::load(vb, &format!("{prefix}.{mixer_key}.0"), 1)?;
        let mixer2 = NativePlkConv2d::load(vb, &format!("{prefix}.{mixer_key}.2"), 1)?;
        let lk = NativeLkConv::load(vb, &format!("{prefix}.lk"))?;
        let ea_pfx = format!("{prefix}.attn.f.0");
        let ea_conv = vb
            .contains_tensor(&format!("{ea_pfx}.weight"))
            .then(|| {
                let (oc, ic, _, _) = vb.pp(&ea_pfx).get_raw("weight")?.dims4()?;
                NativeVaeConv2d::load(&vb.pp(&ea_pfx), oc, ic, 3, 1)
            })
            .transpose()?;
        let ref_pfx = format!("{prefix}.refine");
        let (dim, ref_in, _, _) = vb.pp(&ref_pfx).get_raw("weight")?.dims4()?;
        let refine = NativeVaeConv2d::load(&vb.pp(&ref_pfx), dim, ref_in, 1, 0)?;
        let layer_norm = vb
            .contains_tensor(&format!("{prefix}.layer_norm.weight"))
            .then(|| NativeLayerNorm2dNhwc::load(vb, &format!("{prefix}.layer_norm")))
            .transpose()?;
        let group_norm = (is_real && vb.contains_tensor(&format!("{prefix}.norm.weight")))
            .then(|| {
                NativeVaeGroupNorm::load(&vb.pp(format!("{prefix}.norm")), GN_GROUPS, dim, GN_EPS)
            })
            .transpose()?;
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
        h = if self.use_mish {
            native_mish(&h)?
        } else {
            h.gelu()?
        };
        h = self.mixer2.forward(&h)?;
        h = self.lk.forward(&h)?;
        if let Some(ea) = &self.ea_conv {
            h = h.mul(&ea.forward(&h, None)?.sigmoid()?)?;
        }
        h = self.refine.forward(&h, None)?;
        if let Some(gn) = &self.group_norm {
            h = gn.forward(&h, false)?;
        }
        Ok(h.add(x)?)
    }
}

fn find_max_feat_idx(vb: &VarPrefix) -> Option<usize> {
    let mut best = None;
    for i in 0..256usize {
        if vb.contains_tensor(&format!("feats.{i}.weight")) {
            best = Some(i);
        }
    }
    best
}

fn load_conv_infer(vb: &VarPrefix, prefix: &str, k: usize, pad: usize) -> Result<NativeVaeConv2d> {
    let p = vb.pp(prefix);
    let (out_c, in_c, _, _) = p.get_raw("weight")?.dims4()?;
    NativeVaeConv2d::load(&p, out_c, in_c, k, pad)
}

/// Zero-Candle NHWC BF16 PLKSR / RealPLKSR super-resolution network.
pub struct NativePlksrNet {
    conv_in: NativeVaeConv2d,
    blocks: Vec<NativePlkBlock>,
    conv_out: NativeVaeConv2d,
    pub(super) scale: usize,
}

impl NativePlksrNet {
    pub fn from_var_prefix(vb: &VarPrefix) -> Result<Self> {
        if vb.contains_tensor("to_img.init_pos") {
            bail!("NativePlksrNet DySample head is not yet migrated to anima-tensor");
        }
        let is_real = vb.contains_tensor("feats.1.channel_mixer.0.weight");
        let max_idx = find_max_feat_idx(vb).context("PLKSR missing feats.*.weight")?;
        let conv_in = load_conv_infer(vb, "feats.0", 3, 1)?;
        let out_pfx = format!("feats.{max_idx}");
        let out_ch = vb.pp(&out_pfx).get_raw("weight")?.dims4()?.0;
        let conv_out = load_conv_infer(vb, &out_pfx, 3, 1)?;
        if out_ch == 0 || !out_ch.is_multiple_of(3) {
            bail!("NativePlksrNet output channels {out_ch} not divisible by 3");
        }
        let scale = isqrt_exact(out_ch / 3)
            .with_context(|| format!("NativePlksrNet output channels {out_ch} invalid"))?;
        let mut blocks = Vec::new();
        for idx in 1..max_idx {
            if vb.contains_tensor(&format!("feats.{idx}.refine.weight")) {
                blocks.push(NativePlkBlock::load(vb, &format!("feats.{idx}"), is_real)?);
            }
        }
        if blocks.is_empty() {
            bail!("NativePlksrNet contains zero PLK blocks");
        }
        Ok(Self {
            conv_in,
            blocks,
            conv_out,
            scale,
        })
    }

    pub fn forward_nhwc(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = self.conv_in.forward(x, None)?;
        for blk in &self.blocks {
            h = blk.forward(&h)?;
        }
        let base = native_repeat_interleave_ch_nhwc(x, self.scale * self.scale)?;
        let out = self.conv_out.forward(&h, Some(&base))?;
        native_pixel_shuffle_nhwc(&out, self.scale)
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

    fn det(n: usize, seed: usize, scale: f32, bias: f32) -> Vec<bf16> {
        let mut s = (seed as u32).wrapping_mul(0x9E37_79B9).max(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                bf16::from_f32((s as f32 / u32::MAX as f32 - 0.5) * scale + bias)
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
        bias: f32,
        c_dev: &CDevice,
        ctx: &Arc<anima_tensor::CudaContext>,
    ) -> Result<()> {
        let n: usize = shape.iter().product();
        let ct = CTensor::from_vec(det(n, seed, scale, bias), shape, c_dev)?;
        let at = Tensor::from_candle(&ct, Some(ctx))?;
        c_map.insert(name.to_string(), ct);
        a_map.insert(name.to_string(), at);
        Ok(())
    }

    #[test]
    fn parity_native_plksr_vs_candle() -> Result<()> {
        let c_dev = CDevice::new_cuda(0)?;
        let a_dev = default_cuda_device()?;
        let ctx = Arc::clone(a_dev.cuda_context().expect("ctx"));

        let (dim, pdim) = (8usize, 4usize);
        let mut c_map = HashMap::new();
        let mut a_map = FastMap::default();
        let mut push = |name: &str, shape: &[usize], seed: usize, scale: f32, bias: f32| {
            push_bf16(
                &mut c_map, &mut a_map, name, shape, seed, scale, bias, &c_dev, &ctx,
            )
        };
        push("feats.0.weight", &[dim, 3, 3, 3], 1, 0.2, 0.0)?;
        push("feats.0.bias", &[dim], 2, 0.05, 0.0)?;
        push("feats.1.layer_norm.weight", &[dim], 3, 0.2, 1.0)?;
        push("feats.1.layer_norm.bias", &[dim], 4, 0.05, 0.0)?;
        push(
            "feats.1.channel_mixer.0.weight",
            &[dim * 2, dim, 1, 1],
            5,
            0.2,
            0.0,
        )?;
        push("feats.1.channel_mixer.0.bias", &[dim * 2], 6, 0.05, 0.0)?;
        push(
            "feats.1.channel_mixer.2.weight",
            &[dim, dim * 2, 1, 1],
            7,
            0.2,
            0.0,
        )?;
        push("feats.1.channel_mixer.2.bias", &[dim], 8, 0.05, 0.0)?;
        push("feats.1.lk.conv.weight", &[pdim, pdim, 5, 5], 9, 0.12, 0.0)?;
        push("feats.1.lk.conv.bias", &[pdim], 10, 0.03, 0.0)?;
        push("feats.1.attn.f.0.weight", &[dim, dim, 3, 3], 11, 0.15, 0.0)?;
        push("feats.1.attn.f.0.bias", &[dim], 12, 0.03, 0.0)?;
        push("feats.1.refine.weight", &[dim, dim, 1, 1], 13, 0.2, 0.0)?;
        push("feats.1.refine.bias", &[dim], 14, 0.05, 0.0)?;
        push("feats.1.norm.weight", &[dim], 15, 0.2, 1.0)?;
        push("feats.1.norm.bias", &[dim], 16, 0.05, 0.0)?;
        push("feats.2.weight", &[12, dim, 3, 3], 17, 0.2, 0.0)?;
        push("feats.2.bias", &[12], 18, 0.05, 0.0)?;

        let c_net = NeuralUpscaler::from_tensors(&c_map, &c_dev, CDType::BF16)?;
        let store = Arc::new(WeightStore::from_tensors(a_map, DType::BF16, &a_dev));
        let a_net = NativeUpscaler::from_var_prefix(&store.var_prefix())?;
        assert_eq!(a_net.scale(), 2);

        let cx = CTensor::from_vec(det(3 * 8 * 8, 99, 0.8, 0.5), (1, 3, 8, 8), &c_dev)?;
        let ax = Tensor::from_candle(&cx, Some(&ctx))?;
        let cv = c_net.forward(&cx)?.flatten_all()?.to_vec1::<bf16>()?;
        let av = a_net.forward_nchw(&ax)?.to_vec1::<bf16>()?;
        let max_diff = cv
            .iter()
            .zip(av.iter())
            .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff <= 5e-2, "NativePlksrNet max_diff={max_diff}");
        Ok(())
    }
}
