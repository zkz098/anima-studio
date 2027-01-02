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
    use std::collections::HashMap;
    use std::sync::Arc;

    use candle_core::{Device as CDevice, Tensor as CTensor};

    use super::*;
    use crate::common::metrics::LpipsAlexNet;
    use crate::common::native::default_cuda_device;

    fn det(n: usize, seed: usize, scale: f32, bias: f32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 29 + seed * 19 + 7) % 101) as f32 / 101.0 - 0.5) * scale + bias)
            .collect()
    }

    fn push_conv(
        raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        pfx: &str,
        out_c: usize,
        in_c: usize,
        k: usize,
        seed: usize,
    ) {
        let w = det(out_c * in_c * k * k, seed, 0.1, 0.0);
        let b = det(out_c, seed + 1, 0.02, 0.0);
        raw.push((
            format!("{pfx}.weight"),
            vec![out_c, in_c, k, k],
            w.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
        raw.push((
            format!("{pfx}.bias"),
            vec![out_c],
            b.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
    }

    fn push_lin(raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>, idx: usize, in_c: usize) {
        let w = vec![0.1f32; in_c];
        raw.push((
            format!("lin{idx}.model.1.weight"),
            vec![1, in_c, 1, 1],
            w.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
    }

    #[test]
    fn parity_native_lpips_alexnet_vs_candle() -> Result<()> {
        let mut raw = Vec::new();
        push_conv(&mut raw, "net.features.0", 64, 3, 11, 1);
        push_conv(&mut raw, "net.features.3", 192, 64, 5, 3);
        push_conv(&mut raw, "net.features.6", 384, 192, 3, 5);
        push_conv(&mut raw, "net.features.8", 256, 384, 3, 7);
        push_conv(&mut raw, "net.features.10", 256, 256, 3, 9);
        push_lin(&mut raw, 0, 64);
        push_lin(&mut raw, 1, 192);
        push_lin(&mut raw, 2, 384);
        push_lin(&mut raw, 3, 256);
        push_lin(&mut raw, 4, 256);

        let mut views = HashMap::new();
        for (k, shape, bytes) in &raw {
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
            "anima_native_lpips_{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&path, safetensors::serialize(&views, None)?)?;

        let c_dev = CDevice::new_cuda(0)?;
        let a_dev = default_cuda_device()?;
        let ctx = Arc::clone(a_dev.cuda_context().expect("ctx"));

        let c_lpips = LpipsAlexNet::from_safetensors(&path, &c_dev)?;
        let a_lpips = NativeLpipsAlexNet::from_safetensors(&path, &a_dev)?;
        let _ = std::fs::remove_file(&path);

        let a_vals = det(3 * 64 * 64, 41, 1.5, 0.0);
        let b_small_vals: Vec<f32> = a_vals
            .iter()
            .zip(det(3 * 64 * 64, 42, 0.1, 0.0))
            .map(|(x, n)| (x + n).clamp(-1.0, 1.0))
            .collect();
        let b_large_vals: Vec<f32> = a_vals
            .iter()
            .zip(det(3 * 64 * 64, 43, 0.8, 0.0))
            .map(|(x, n)| (x + n).clamp(-1.0, 1.0))
            .collect();

        let ca = CTensor::from_vec(a_vals.clone(), (1, 3, 64, 64), &c_dev)?;
        let cb = CTensor::from_vec(b_large_vals.clone(), (1, 3, 64, 64), &c_dev)?;
        let aa = Tensor::from_candle(&ca, Some(&ctx))?;
        let ab_small = Tensor::from_slice(&b_small_vals, (1, 3, 64, 64), &a_dev)?;
        let ab_large = Tensor::from_candle(&cb, Some(&ctx))?;

        let d_id = a_lpips.forward(&aa, &aa)?;
        assert!(d_id.abs() < 1e-6, "identity LPIPS expected 0, got {d_id}");

        let d_ab = a_lpips.forward(&aa, &ab_small)?;
        let d_ba = a_lpips.forward(&ab_small, &aa)?;
        assert!((d_ab - d_ba).abs() < 1e-5, "LPIPS symmetry failed");

        let d_large = a_lpips.forward(&aa, &ab_large)?;
        assert!(
            d_ab > 0.0 && d_large > d_ab,
            "monotonicity failed: d_small={d_ab}, d_large={d_large}"
        );

        let d_candle = c_lpips.forward(&ca, &cb)?;
        assert!(
            (d_candle - d_large).abs() < 1e-4,
            "NativeLpipsAlexNet parity failed: candle={d_candle}, native={d_large}"
        );
        Ok(())
    }
}
