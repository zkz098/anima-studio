use anima_tensor::{DType, Device, Tensor, VarPrefix};
use anyhow::{Result, bail};

use super::{NativeVaeConv2d, NativeVaeGroupNorm};
use crate::common::Flux1LatentFormat;

const GN_GROUPS: usize = 32;
const GN_EPS: f32 = 1e-6;

/// Nearest-neighbor 2x spatial upsample on NHWC `[B, H, W, C]` -> `[B, 2*H, 2*W, C]`.
pub fn native_upsample_2x_nhwc(x: &Tensor) -> Result<Tensor> {
    let (b, h, w, c) = x.dims4()?;
    let x1 = x.reshape([b, h, 1, w, 1, c])?;
    let x2 = Tensor::cat(&[&x1, &x1], 4)?;
    let x3 = Tensor::cat(&[&x2, &x2], 2)?;
    Ok(x3.contiguous()?.reshape((b, 2 * h, 2 * w, c))?)
}

/// Zero-Candle NHWC BF16 ResNet block matching `common::flux1_vae::ResnetBlock`.
#[derive(Clone)]
pub struct NativeVaeResnetBlock {
    norm1: NativeVaeGroupNorm,
    conv1: NativeVaeConv2d,
    norm2: NativeVaeGroupNorm,
    conv2: NativeVaeConv2d,
    nin_shortcut: Option<NativeVaeConv2d>,
}

impl NativeVaeResnetBlock {
    pub fn load(vb: &VarPrefix, in_c: usize, out_c: usize) -> Result<Self> {
        let norm1 = NativeVaeGroupNorm::load(&vb.pp("norm1"), GN_GROUPS, in_c, GN_EPS)?;
        let conv1 = NativeVaeConv2d::load(&vb.pp("conv1"), out_c, in_c, 3, 1)?;
        let norm2 = NativeVaeGroupNorm::load(&vb.pp("norm2"), GN_GROUPS, out_c, GN_EPS)?;
        let conv2 = NativeVaeConv2d::load(&vb.pp("conv2"), out_c, out_c, 3, 1)?;
        let nin_shortcut = if in_c != out_c {
            Some(NativeVaeConv2d::load(
                &vb.pp("nin_shortcut"),
                out_c,
                in_c,
                1,
                0,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1,
            conv1,
            norm2,
            conv2,
            nin_shortcut,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.conv1.forward(&self.norm1.forward(x, true)?, None)?;
        let h = self.norm2.forward(&h, true)?;
        let skip = match &self.nin_shortcut {
            Some(sc) => sc.forward(x, None)?,
            None => x.clone(),
        };
        self.conv2.forward(&h, Some(&skip))
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.norm1.move_to_device(dev)?;
        self.conv1.move_to_device(dev)?;
        self.norm2.move_to_device(dev)?;
        self.conv2.move_to_device(dev)?;
        if let Some(sc) = &mut self.nin_shortcut {
            sc.move_to_device(dev)?;
        }
        Ok(())
    }

    pub fn estimated_bytes(&self) -> usize {
        self.norm1.estimated_bytes()
            + self.conv1.estimated_bytes()
            + self.norm2.estimated_bytes()
            + self.conv2.estimated_bytes()
            + self
                .nin_shortcut
                .as_ref()
                .map(NativeVaeConv2d::estimated_bytes)
                .unwrap_or(0)
    }
}

/// Zero-Candle NHWC BF16 single-head self-attention block matching `common::flux1_vae::MidAttnBlock`.
#[derive(Clone)]
pub struct NativeVaeAttnBlock {
    norm: NativeVaeGroupNorm,
    q: NativeVaeConv2d,
    k: NativeVaeConv2d,
    v: NativeVaeConv2d,
    proj_out: NativeVaeConv2d,
    channels: usize,
}

impl NativeVaeAttnBlock {
    pub fn load(vb: &VarPrefix, channels: usize) -> Result<Self> {
        Ok(Self {
            norm: NativeVaeGroupNorm::load(&vb.pp("norm"), GN_GROUPS, channels, GN_EPS)?,
            q: NativeVaeConv2d::load(&vb.pp("q"), channels, channels, 1, 0)?,
            k: NativeVaeConv2d::load(&vb.pp("k"), channels, channels, 1, 0)?,
            v: NativeVaeConv2d::load(&vb.pp("v"), channels, channels, 1, 0)?,
            proj_out: NativeVaeConv2d::load(&vb.pp("proj_out"), channels, channels, 1, 0)?,
            channels,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, h, w, c) = x.dims4()?;
        let hw = h * w;
        let scale = 1.0f32 / (self.channels as f32).sqrt();
        let hn = self.norm.forward(x, false)?;
        let q = self.q.forward(&hn, None)?.reshape((b, hw, c))?;
        let k = self.k.forward(&hn, None)?.reshape((b, hw, c))?;
        let v = self.v.forward(&hn, None)?.reshape((b, hw, c))?;
        let kt = k.to_dtype(DType::F32)?.transpose(1, 2)?.contiguous()?;
        let att = q.to_dtype(DType::F32)?.matmul(&kt)?.affine(scale, 0.0)?;
        let probs = att.softmax_last_dim()?;
        let out = probs
            .matmul(&v.to_dtype(DType::F32)?)?
            .to_dtype(x.dtype())?
            .reshape((b, h, w, c))?;
        self.proj_out.forward(&out, Some(x))
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.norm.move_to_device(dev)?;
        self.q.move_to_device(dev)?;
        self.k.move_to_device(dev)?;
        self.v.move_to_device(dev)?;
        self.proj_out.move_to_device(dev)
    }

    pub fn estimated_bytes(&self) -> usize {
        self.norm.estimated_bytes()
            + self.q.estimated_bytes()
            + self.k.estimated_bytes()
            + self.v.estimated_bytes()
            + self.proj_out.estimated_bytes()
    }
}

/// Zero-Candle NHWC BF16 VAE MidBlock (`block_1 -> attn_1 -> block_2`).
#[derive(Clone)]
pub struct NativeVaeMidBlock {
    block_1: NativeVaeResnetBlock,
    attn_1: NativeVaeAttnBlock,
    block_2: NativeVaeResnetBlock,
}

impl NativeVaeMidBlock {
    pub fn load(vb: &VarPrefix, channels: usize) -> Result<Self> {
        Ok(Self {
            block_1: NativeVaeResnetBlock::load(&vb.pp("block_1"), channels, channels)?,
            attn_1: NativeVaeAttnBlock::load(&vb.pp("attn_1"), channels)?,
            block_2: NativeVaeResnetBlock::load(&vb.pp("block_2"), channels, channels)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.block_1.forward(x)?;
        let h = self.attn_1.forward(&h)?;
        self.block_2.forward(&h)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.block_1.move_to_device(dev)?;
        self.attn_1.move_to_device(dev)?;
        self.block_2.move_to_device(dev)
    }

    pub fn estimated_bytes(&self) -> usize {
        self.block_1.estimated_bytes()
            + self.attn_1.estimated_bytes()
            + self.block_2.estimated_bytes()
    }
}

/// Zero-Candle NHWC BF16 VAE UpStage (ResNet blocks + optional 2x upsample + conv).
#[derive(Clone)]
pub struct NativeVaeUpStage {
    blocks: Vec<NativeVaeResnetBlock>,
    upsample: Option<NativeVaeConv2d>,
}

impl NativeVaeUpStage {
    pub fn forward(&self, mut x: Tensor) -> Result<Tensor> {
        for b in &self.blocks {
            x = b.forward(&x)?;
        }
        if let Some(us) = &self.upsample {
            x = native_upsample_2x_nhwc(&x)?;
            x = us.forward(&x, None)?;
        }
        Ok(x)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        for b in &mut self.blocks {
            b.move_to_device(dev)?;
        }
        if let Some(us) = &mut self.upsample {
            us.move_to_device(dev)?;
        }
        Ok(())
    }

    pub fn estimated_bytes(&self) -> usize {
        self.blocks
            .iter()
            .map(NativeVaeResnetBlock::estimated_bytes)
            .sum::<usize>()
            + self
                .upsample
                .as_ref()
                .map(NativeVaeConv2d::estimated_bytes)
                .unwrap_or(0)
    }
}

/// Full zero-Candle FLUX.1 / Z-Image 16-channel NHWC BF16 VAE decoder
/// running 100% on `anima-tensor` + `anima_cuda_ops::native`.
pub struct NativeFlux1VaeDecoder {
    dec_conv_in: NativeVaeConv2d,
    dec_mid: NativeVaeMidBlock,
    dec_up: Vec<NativeVaeUpStage>,
    dec_norm_out: NativeVaeGroupNorm,
    dec_conv_out: NativeVaeConv2d,
    z_channels: usize,
}

impl NativeFlux1VaeDecoder {
    pub fn from_var_prefix(
        vb: &VarPrefix,
        ch: usize,
        ch_mult: &[usize],
        num_res_blocks: usize,
        z_ch: usize,
    ) -> Result<Self> {
        let dec_vb = vb.pp("decoder");
        let n_levels = ch_mult.len();
        let mut dec_c = ch * ch_mult[n_levels - 1];
        let dec_conv_in = NativeVaeConv2d::load(&dec_vb.pp("conv_in"), dec_c, z_ch, 3, 1)?;
        let dec_mid = NativeVaeMidBlock::load(&dec_vb.pp("mid"), dec_c)?;
        let mut dec_up = Vec::with_capacity(n_levels);
        for i in (0..n_levels).rev() {
            let out_c = ch * ch_mult[i];
            let mut blocks = Vec::with_capacity(num_res_blocks + 1);
            for j in 0..=num_res_blocks {
                blocks.push(NativeVaeResnetBlock::load(
                    &dec_vb.pp(format!("up.{i}.block.{j}")),
                    dec_c,
                    out_c,
                )?);
                dec_c = out_c;
            }
            let upsample = if i > 0 {
                Some(NativeVaeConv2d::load(
                    &dec_vb.pp(format!("up.{i}.upsample.conv")),
                    dec_c,
                    dec_c,
                    3,
                    1,
                )?)
            } else {
                None
            };
            dec_up.push(NativeVaeUpStage { blocks, upsample });
        }
        let dec_norm_out =
            NativeVaeGroupNorm::load(&dec_vb.pp("norm_out"), GN_GROUPS, dec_c, GN_EPS)?;
        let dec_conv_out = NativeVaeConv2d::load(&dec_vb.pp("conv_out"), 3, dec_c, 3, 1)?;
        Ok(Self {
            dec_conv_in,
            dec_mid,
            dec_up,
            dec_norm_out,
            dec_conv_out,
            z_channels: z_ch,
        })
    }

    pub fn load(path: &std::path::Path, device: &Device, dtype: DType) -> Result<Self> {
        let ckpt = crate::common::native::load_native_checkpoint(path, device, dtype, None)?;
        Self::from_var_prefix(&ckpt.var_prefix(), 128, &[1, 2, 4, 4], 2, 16)
    }

    /// Decode NCHW latent `[B, z_channels, H, W]` -> NHWC RGB `[B, H*2^(L-1), W*2^(L-1), 3]` in `[0, 1]`.
    pub fn decode_raw(&self, latent: &Tensor) -> Result<Tensor> {
        let (_b, c, _h, _w) = latent.dims4()?;
        if c != self.z_channels {
            bail!(
                "NativeFlux1VaeDecoder expected {} latent channels, got {c}",
                self.z_channels
            );
        }
        let z = latent.to_dtype(DType::BF16)?.affine(
            1.0 / Flux1LatentFormat::SCALE_FACTOR,
            Flux1LatentFormat::SHIFT_FACTOR,
        )?;
        let mut h = z.permute(&[0, 2, 3, 1])?.contiguous()?;
        h = self.dec_conv_in.forward(&h, None)?;
        h = self.dec_mid.forward(&h)?;
        for stage in &self.dec_up {
            h = stage.forward(h)?;
        }
        h = self.dec_norm_out.forward(&h, true)?;
        let rgb_nhwc = self.dec_conv_out.forward(&h, None)?;
        Ok(rgb_nhwc.affine(0.5, 0.5)?.clamp(0.0, 1.0)?)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.dec_conv_in.move_to_device(dev)?;
        self.dec_mid.move_to_device(dev)?;
        for stage in &mut self.dec_up {
            stage.move_to_device(dev)?;
        }
        self.dec_norm_out.move_to_device(dev)?;
        self.dec_conv_out.move_to_device(dev)
    }

    pub fn estimated_bytes(&self) -> usize {
        self.dec_conv_in.estimated_bytes()
            + self.dec_mid.estimated_bytes()
            + self
                .dec_up
                .iter()
                .map(NativeVaeUpStage::estimated_bytes)
                .sum::<usize>()
            + self.dec_norm_out.estimated_bytes()
            + self.dec_conv_out.estimated_bytes()
    }
}

impl anima_core::native::NativeOffloadable for NativeFlux1VaeDecoder {
    fn name(&self) -> &str {
        "flux1-vae-decoder"
    }

    fn estimated_bytes(&self) -> usize {
        self.estimated_bytes()
    }

    fn is_on_gpu(&self) -> bool {
        self.dec_conv_in.estimated_bytes() > 0
    }

    fn move_to_device(&mut self, device: &Device) -> Result<()> {
        self.move_to_device(device)
    }
}

impl anima_core::native::NativeAutoEncoder for NativeFlux1VaeDecoder {
    fn latent_channels(&self) -> usize {
        self.z_channels
    }

    fn downscale_factor(&self) -> usize {
        8
    }

    fn encode(&self, _image: &Tensor, _tiling: Option<anima_core::TilingConfig>) -> Result<Tensor> {
        bail!("NativeFlux1VaeDecoder is decode-only")
    }

    fn decode(&self, latent: &Tensor, _tiling: Option<anima_core::TilingConfig>) -> Result<Tensor> {
        self.decode_raw(latent)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use anima_core::AutoEncoder;
    use anima_tensor::WeightStore;
    use candle_core::{DType as CDType, Device as CDevice, Tensor as CTensor};
    use candle_nn::VarBuilder;
    use half::bf16;

    use super::*;
    use crate::common::flux1_vae::Flux1Vae;
    use crate::common::native::default_cuda_device;

    fn det(n: usize, seed: usize, scale: f32, bias: f32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 29 + seed * 23 + 5) % 97) as f32 / 97.0 - 0.5) * scale + bias)
            .collect()
    }

    fn push_f32(
        raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        name: &str,
        shape: Vec<usize>,
        seed: usize,
        scale: f32,
        bias: f32,
    ) {
        let count: usize = shape.iter().product();
        let bytes: Vec<u8> = det(count, seed, scale, bias)
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect();
        raw.push((name.to_string(), shape, bytes));
    }

    fn push_conv(
        raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        out_c: usize,
        in_c: usize,
        k: usize,
        seed: usize,
    ) {
        push_f32(
            raw,
            &format!("{prefix}.weight"),
            vec![out_c, in_c, k, k],
            seed,
            0.1,
            0.0,
        );
        push_f32(
            raw,
            &format!("{prefix}.bias"),
            vec![out_c],
            seed + 1,
            0.05,
            0.0,
        );
    }

    fn push_gn(raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>, prefix: &str, c: usize, seed: usize) {
        push_f32(raw, &format!("{prefix}.weight"), vec![c], seed, 0.2, 1.0);
        push_f32(raw, &format!("{prefix}.bias"), vec![c], seed + 1, 0.05, 0.0);
    }

    fn push_res(
        raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        seed: usize,
    ) {
        push_gn(raw, &format!("{prefix}.norm1"), in_c, seed);
        push_conv(raw, &format!("{prefix}.conv1"), out_c, in_c, 3, seed + 2);
        push_gn(raw, &format!("{prefix}.norm2"), out_c, seed + 4);
        push_conv(raw, &format!("{prefix}.conv2"), out_c, out_c, 3, seed + 6);
        if in_c != out_c {
            push_conv(
                raw,
                &format!("{prefix}.nin_shortcut"),
                out_c,
                in_c,
                1,
                seed + 8,
            );
        }
    }

    #[test]
    fn parity_native_vae_decoder_vs_candle() {
        let ch = 32usize;
        let ch_mult = [1usize, 2usize];
        let num_res_blocks = 1usize;
        let z_ch = 16usize;

        let mut raw = Vec::new();
        // Minimal encoder weights so `Flux1Vae::from_varbuilder_cfg` loads cleanly.
        push_conv(&mut raw, "encoder.conv_in", ch, 3, 3, 1);
        push_res(&mut raw, "encoder.down.0.block.0", ch, ch, 5);
        push_conv(&mut raw, "encoder.down.0.downsample.conv", ch, ch, 3, 15);
        push_res(&mut raw, "encoder.down.1.block.0", ch, 2 * ch, 20);
        push_res(&mut raw, "encoder.mid.block_1", 2 * ch, 2 * ch, 30);
        push_gn(&mut raw, "encoder.mid.attn_1.norm", 2 * ch, 40);
        for (i, n) in ["q", "k", "v", "proj_out"].into_iter().enumerate() {
            push_conv(
                &mut raw,
                &format!("encoder.mid.attn_1.{n}"),
                2 * ch,
                2 * ch,
                1,
                42 + i * 2,
            );
        }
        push_res(&mut raw, "encoder.mid.block_2", 2 * ch, 2 * ch, 50);
        push_gn(&mut raw, "encoder.norm_out", 2 * ch, 60);
        push_conv(&mut raw, "encoder.conv_out", z_ch * 2, 2 * ch, 3, 62);

        // Decoder weights.
        push_conv(&mut raw, "decoder.conv_in", 2 * ch, z_ch, 3, 70);
        push_res(&mut raw, "decoder.mid.block_1", 2 * ch, 2 * ch, 75);
        push_gn(&mut raw, "decoder.mid.attn_1.norm", 2 * ch, 85);
        for (i, n) in ["q", "k", "v", "proj_out"].into_iter().enumerate() {
            push_conv(
                &mut raw,
                &format!("decoder.mid.attn_1.{n}"),
                2 * ch,
                2 * ch,
                1,
                87 + i * 2,
            );
        }
        push_res(&mut raw, "decoder.mid.block_2", 2 * ch, 2 * ch, 95);
        push_res(&mut raw, "decoder.up.1.block.0", 2 * ch, 2 * ch, 105);
        push_res(&mut raw, "decoder.up.1.block.1", 2 * ch, 2 * ch, 115);
        push_conv(
            &mut raw,
            "decoder.up.1.upsample.conv",
            2 * ch,
            2 * ch,
            3,
            125,
        );
        push_res(&mut raw, "decoder.up.0.block.0", 2 * ch, ch, 130);
        push_res(&mut raw, "decoder.up.0.block.1", ch, ch, 140);
        push_gn(&mut raw, "decoder.norm_out", ch, 150);
        push_conv(&mut raw, "decoder.conv_out", 3, ch, 3, 152);

        let mut views = HashMap::new();
        for (k, shape, bytes) in &raw {
            views.insert(
                k.clone(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), bytes)
                    .expect("view"),
            );
        }
        let encoded = safetensors::serialize(&views, None).expect("serialize");
        let tmp_path = std::env::temp_dir().join(format!(
            "anima_vae_dec_parity_{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&tmp_path, encoded).expect("write tmp");

        let c_dev = CDevice::new_cuda(0).expect("candle cuda 0");
        let a_dev = default_cuda_device().expect("anima cuda 0");
        let ctx = Arc::clone(a_dev.cuda_context().expect("ctx"));

        let c_vb = unsafe {
            // SAFETY: Temp file created right above is immutable for the duration of this test.
            VarBuilder::from_mmaped_safetensors(&[&tmp_path], CDType::BF16, &c_dev)
        }
        .expect("candle vb");
        let c_vae = Flux1Vae::from_varbuilder_cfg(
            c_vb,
            ch,
            &ch_mult,
            num_res_blocks,
            z_ch,
            &c_dev,
            CDType::BF16,
        )
        .expect("c vae");

        let store = Arc::new(
            WeightStore::from_safetensors_file(&tmp_path, DType::BF16, &a_dev).expect("store"),
        );
        let a_dec = NativeFlux1VaeDecoder::from_var_prefix(
            &store.var_prefix(),
            ch,
            &ch_mult,
            num_res_blocks,
            z_ch,
        )
        .expect("a dec");

        let z_bf: Vec<bf16> = det(z_ch * 4 * 4, 200, 0.5, 0.0)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let cz = CTensor::from_vec(z_bf, (1, z_ch, 4, 4), &c_dev).expect("cz");
        let az = Tensor::from_candle(&cz, Some(&ctx)).expect("az");

        let cy = c_vae.decode(&cz, None).expect("c dec fwd");
        let ay = a_dec.decode_raw(&az).expect("a dec fwd");

        let cv = cy.flatten_all().expect("cf").to_vec1::<bf16>().expect("cv");
        let av = ay.to_vec1::<bf16>().expect("av");
        let max_diff = cv
            .iter()
            .zip(av.iter())
            .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
            .fold(0.0f32, f32::max);
        let mean_diff: f32 = cv
            .iter()
            .zip(av.iter())
            .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
            .sum::<f32>()
            / (cv.len() as f32);
        assert!(
            max_diff <= 5e-2 && mean_diff <= 1e-2,
            "NativeFlux1VaeDecoder parity max_diff={max_diff}, mean_diff={mean_diff}"
        );

        let _ = std::fs::remove_file(&tmp_path);
    }
}
