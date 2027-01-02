use std::path::Path;

use anima_tensor::{DType, Device, Tensor, VarPrefix, WeightStore};
use anyhow::{Result, bail};

struct Conv2dF32 {
    weight_2d: Tensor,
    bias: Option<Tensor>,
    out_c: usize,
    in_c: usize,
    kh: usize,
    kw: usize,
    stride: usize,
    padding: usize,
}

impl Conv2dF32 {
    fn load(
        vb: &VarPrefix,
        out_c: usize,
        in_c: usize,
        k: usize,
        stride: usize,
        padding: usize,
        with_bias: bool,
    ) -> Result<Self> {
        let w = vb
            .get((out_c, in_c, k, k), "weight")?
            .to_dtype(DType::F32)?;
        let weight_2d = w.reshape((out_c, in_c * k * k))?.contiguous()?;
        let bias = if with_bias {
            vb.get_opt((out_c,), "bias")?
                .map(|b| b.to_dtype(DType::F32))
                .transpose()?
        } else {
            None
        };
        Ok(Self {
            weight_2d,
            bias,
            out_c,
            in_c,
            kh: k,
            kw: k,
            stride,
            padding,
        })
    }

    fn apply_bias(&self, y: &Tensor) -> Result<Tensor> {
        if let Some(bias) = &self.bias {
            Ok(y.broadcast_add(&bias.reshape((self.out_c, 1))?)?)
        } else {
            Ok(y.clone())
        }
    }

    fn forward_1x1(&self, x: &Tensor, b: usize, c: usize, h: usize, w: usize) -> Result<Tensor> {
        let mut outs = Vec::with_capacity(b);
        for bi in 0..b {
            let col = x.narrow(0, bi, 1)?.reshape((c, h * w))?.contiguous()?;
            let y = self.apply_bias(&self.weight_2d.matmul(&col)?)?;
            outs.push(y.reshape((1, self.out_c, h, w))?);
        }
        Self::concat_batches(outs)
    }

    fn fill_im2col_channel(
        &self,
        col: &mut [f32],
        x_c: &[f32],
        ic: usize,
        hw: (usize, usize),
        out_hw: (usize, usize),
    ) {
        let (h, w) = hw;
        let (out_h, out_w) = out_hw;
        let hw_out = out_h * out_w;
        for ky in 0..self.kh {
            for kx in 0..self.kw {
                let col_row = (ic * self.kh + ky) * self.kw + kx;
                let dst_row = &mut col[col_row * hw_out..(col_row + 1) * hw_out];
                for oy in 0..out_h {
                    let iy = (oy * self.stride + ky) as isize - self.padding as isize;
                    if iy < 0 || iy >= h as isize {
                        continue;
                    }
                    let x_row = &x_c[iy as usize * w..(iy as usize + 1) * w];
                    let dst_slice = &mut dst_row[oy * out_w..(oy + 1) * out_w];
                    self.copy_im2col_row(dst_slice, x_row, kx, w);
                }
            }
        }
    }

    fn copy_im2col_row(&self, dst_slice: &mut [f32], x_row: &[f32], kx: usize, w: usize) {
        for (ox, d) in dst_slice.iter_mut().enumerate() {
            let ix = (ox * self.stride + kx) as isize - self.padding as isize;
            if ix >= 0 && ix < w as isize {
                *d = x_row[ix as usize];
            }
        }
    }

    fn concat_batches(mut outs: Vec<Tensor>) -> Result<Tensor> {
        if outs.len() == 1 {
            return outs
                .pop()
                .ok_or_else(|| anyhow::anyhow!("empty batch output"));
        }
        let refs: Vec<&Tensor> = outs.iter().collect();
        Ok(Tensor::cat(&refs, 0)?)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        if c != self.in_c {
            bail!(
                "Conv2dF32 input channel mismatch: expected {}, got {c}",
                self.in_c
            );
        }
        if self.kh == 1 && self.kw == 1 && self.stride == 1 && self.padding == 0 {
            return self.forward_1x1(x, b, c, h, w);
        }

        let dev = x.device();
        let out_h = (h + 2 * self.padding).saturating_sub(self.kh) / self.stride + 1;
        let out_w = (w + 2 * self.padding).saturating_sub(self.kw) / self.stride + 1;
        let k_dim = self.in_c * self.kh * self.kw;
        let hw_out = out_h * out_w;
        let x_vec = x.contiguous()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        let mut outs = Vec::with_capacity(b);
        let mut col = vec![0.0f32; k_dim * hw_out];

        for bi in 0..b {
            col.fill(0.0);
            let x_b = &x_vec[bi * c * h * w..(bi + 1) * c * h * w];
            for ic in 0..self.in_c {
                let x_c = &x_b[ic * h * w..(ic + 1) * h * w];
                self.fill_im2col_channel(&mut col, x_c, ic, (h, w), (out_h, out_w));
            }
            let col_t = Tensor::from_slice(&col, (k_dim, hw_out), &dev)?;
            let y = self.apply_bias(&self.weight_2d.matmul(&col_t)?)?;
            outs.push(y.reshape((1, self.out_c, out_h, out_w))?);
        }
        Self::concat_batches(outs)
    }
}

fn max_pool2d_3x3_s2_f32(x: &Tensor) -> Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    let out_h = (h - 3) / 2 + 1;
    let out_w = (w - 3) / 2 + 1;
    let x_vec = x.contiguous()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
    let mut out = vec![f32::NEG_INFINITY; b * c * out_h * out_w];
    for bc in 0..(b * c) {
        let src = &x_vec[bc * h * w..(bc + 1) * h * w];
        let dst = &mut out[bc * out_h * out_w..(bc + 1) * out_h * out_w];
        for oy in 0..out_h {
            let sy = oy * 2;
            for ox in 0..out_w {
                let sx = ox * 2;
                let mut m = f32::NEG_INFINITY;
                for ky in 0..3 {
                    let row = &src[(sy + ky) * w..];
                    for kx in 0..3 {
                        m = m.max(row[sx + kx]);
                    }
                }
                dst[oy * out_w + ox] = m;
            }
        }
    }
    Ok(Tensor::from_slice(&out, (b, c, out_h, out_w), &x.device())?)
}

/// Zero-Candle LPIPS v0.1 evaluator using the AlexNet backbone (`net='alex'`).
///
/// Expects `[B, 3, H, W]` F32 inputs scaled to `[-1.0, 1.0]` with `H >= 64` and `W >= 64`.
pub struct NativeLpipsAlexNet {
    shift: Tensor,
    scale: Tensor,
    convs: [Conv2dF32; 5],
    lins: [Conv2dF32; 5],
}

impl NativeLpipsAlexNet {
    pub fn from_var_prefix(vb: &VarPrefix, device: &Device) -> Result<Self> {
        let shift = Tensor::from_slice(&[-0.030f32, -0.088, -0.188], (1, 3, 1, 1), device)?;
        let scale = Tensor::from_slice(&[0.458f32, 0.448, 0.450], (1, 3, 1, 1), device)?;
        let convs = [
            Conv2dF32::load(&vb.pp("net.features.0"), 64, 3, 11, 4, 2, true)?,
            Conv2dF32::load(&vb.pp("net.features.3"), 192, 64, 5, 1, 2, true)?,
            Conv2dF32::load(&vb.pp("net.features.6"), 384, 192, 3, 1, 1, true)?,
            Conv2dF32::load(&vb.pp("net.features.8"), 256, 384, 3, 1, 1, true)?,
            Conv2dF32::load(&vb.pp("net.features.10"), 256, 256, 3, 1, 1, true)?,
        ];
        let lins = [
            Conv2dF32::load(&vb.pp("lin0.model.1"), 1, 64, 1, 1, 0, false)?,
            Conv2dF32::load(&vb.pp("lin1.model.1"), 1, 192, 1, 1, 0, false)?,
            Conv2dF32::load(&vb.pp("lin2.model.1"), 1, 384, 1, 1, 0, false)?,
            Conv2dF32::load(&vb.pp("lin3.model.1"), 1, 256, 1, 1, 0, false)?,
            Conv2dF32::load(&vb.pp("lin4.model.1"), 1, 256, 1, 1, 0, false)?,
        ];
        Ok(Self {
            shift,
            scale,
            convs,
            lins,
        })
    }

    pub fn from_safetensors(path: &Path, device: &Device) -> Result<Self> {
        let store = std::sync::Arc::new(WeightStore::from_safetensors_file(
            path,
            DType::F32,
            device,
        )?);
        Self::from_var_prefix(&store.var_prefix(), device)
    }

    fn extract_features(&self, img_m11: &Tensor) -> Result<[Tensor; 5]> {
        let x = img_m11
            .broadcast_sub(&self.shift)?
            .broadcast_div(&self.scale)?;
        let f0 = self.convs[0].forward(&x)?.relu()?;
        let p1 = max_pool2d_3x3_s2_f32(&f0)?;
        let f1 = self.convs[1].forward(&p1)?.relu()?;
        let p2 = max_pool2d_3x3_s2_f32(&f1)?;
        let f2 = self.convs[2].forward(&p2)?.relu()?;
        let f3 = self.convs[3].forward(&f2)?.relu()?;
        let f4 = self.convs[4].forward(&f3)?.relu()?;
        Ok([f0, f1, f2, f3, f4])
    }

    fn normalize_channel(f: &Tensor) -> Result<Tensor> {
        // Permute NCHW -> NHWC so we can reduce along the last dim on GPU.
        let nhwc = f.permute(&[0, 2, 3, 1])?.contiguous()?;
        let norm = nhwc
            .mul(&nhwc)?
            .sum_last_dim()?
            .unsqueeze(3)?
            .sqrt()?
            .affine(1.0, 1e-10)?;
        Ok(nhwc
            .broadcast_div(&norm)?
            .permute(&[0, 3, 1, 2])?
            .contiguous()?)
    }

    pub fn forward(&self, img0: &Tensor, img1: &Tensor) -> Result<f32> {
        if img0.dims() != img1.dims() {
            bail!(
                "LPIPS image shape mismatch: {:?} vs {:?}",
                img0.dims(),
                img1.dims()
            );
        }
        let (b, ch, h, w) = img0.dims4()?;
        if ch != 3 || h < 64 || w < 64 {
            bail!("LPIPS AlexNet expects [B, 3, H>=64, W>=64], got [{b}, {ch}, {h}, {w}]");
        }
        let i0 = img0.to_dtype(DType::F32)?;
        let i1 = img1.to_dtype(DType::F32)?;

        let feats0 = self.extract_features(&i0)?;
        let feats1 = self.extract_features(&i1)?;

        let mut total = 0.0f32;
        for (idx, (f0, f1)) in feats0.iter().zip(feats1.iter()).enumerate() {
            let n0 = Self::normalize_channel(f0)?;
            let n1 = Self::normalize_channel(f1)?;
            let diff = n0.sub(&n1)?;
            let diff_sq = diff.mul(&diff)?;
            let weighted = self.lins[idx].forward(&diff_sq)?;
            let vals = weighted.to_vec1::<f32>()?;
            let mean = vals.iter().map(|&v| v as f64).sum::<f64>() / vals.len().max(1) as f64;
            total += mean as f32;
        }
        Ok(total)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use std::sync::Arc;

    use foldhash::HashMap;

    use super::*;
    use crate::common::native::default_cuda_device;

    #[test]
    fn native_lpips_alexnet_identity_symmetry_and_monotonicity() -> Result<()> {
        let dev = default_cuda_device()?;
        let mut tensors = HashMap::default();
        let make = |shape: &[usize], seed: u32, dev: &Device| -> Result<Tensor> {
            let n: usize = shape.iter().product();
            let mut s = seed.max(1);
            let data: Vec<f32> = (0..n)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    (s as f32 / u32::MAX as f32 - 0.5) * 0.1
                })
                .collect();
            Ok(Tensor::from_slice(&data, shape, dev)?)
        };
        let specs = [
            ("net.features.0.weight", vec![64, 3, 11, 11]),
            ("net.features.0.bias", vec![64]),
            ("net.features.3.weight", vec![192, 64, 5, 5]),
            ("net.features.3.bias", vec![192]),
            ("net.features.6.weight", vec![384, 192, 3, 3]),
            ("net.features.6.bias", vec![384]),
            ("net.features.8.weight", vec![256, 384, 3, 3]),
            ("net.features.8.bias", vec![256]),
            ("net.features.10.weight", vec![256, 256, 3, 3]),
            ("net.features.10.bias", vec![256]),
            ("lin0.model.1.weight", vec![1, 64, 1, 1]),
            ("lin1.model.1.weight", vec![1, 192, 1, 1]),
            ("lin2.model.1.weight", vec![1, 384, 1, 1]),
            ("lin3.model.1.weight", vec![1, 256, 1, 1]),
            ("lin4.model.1.weight", vec![1, 256, 1, 1]),
        ];
        for (i, (k, shape)) in specs.iter().enumerate() {
            let t = if k.starts_with("lin") {
                let n: usize = shape.iter().product();
                Tensor::from_slice(&vec![0.05f32; n], shape.as_slice(), &dev)?
            } else {
                make(shape, 100 + i as u32, &dev)?
            };
            tensors.insert((*k).to_string(), t);
        }
        let store = Arc::new(anima_tensor::WeightStore::from_tensors(
            tensors,
            DType::F32,
            &dev,
        ));
        let lpips = NativeLpipsAlexNet::from_var_prefix(&store.var_prefix(), &dev)?;

        let a = make(&[1, 3, 64, 64], 7, &dev)?;
        let n_small = make(&[1, 3, 64, 64], 8, &dev)?.affine(0.5, 0.0)?;
        let n_large = make(&[1, 3, 64, 64], 9, &dev)?.affine(5.0, 0.0)?;
        let b_small = a.add(&n_small)?;
        let b_large = a.add(&n_large)?;

        let d_id = lpips.forward(&a, &a)?;
        assert!(d_id.abs() < 1e-5, "identity distance={d_id}");
        let d_ab = lpips.forward(&a, &b_small)?;
        let d_ba = lpips.forward(&b_small, &a)?;
        assert!((d_ab - d_ba).abs() < 1e-5, "symmetry: {d_ab} vs {d_ba}");
        let d_lg = lpips.forward(&a, &b_large)?;
        assert!(d_lg > d_ab, "monotonicity: {d_lg} vs {d_ab}");
        Ok(())
    }
}
