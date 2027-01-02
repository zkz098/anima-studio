use anima_tensor::nn::RmsNorm;
use anima_tensor::{Device, Tensor, VarPrefix};
use anyhow::{Context, Result, bail};

use super::dit::ZImageConfig;
use super::dit_blocks::NORM_EPS;
use crate::common::native::NativeLinearLayer;

/// Zero-Candle Z-Image transformer block running entirely on `anima-tensor` + `anima_cuda_ops::native`.
#[derive(Clone)]
pub struct NativeZImageBlock {
    qkv: NativeLinearLayer,
    out: NativeLinearLayer,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    w1: NativeLinearLayer,
    w2: NativeLinearLayer,
    w3: NativeLinearLayer,
    attn_norm1: RmsNorm,
    attn_norm2: RmsNorm,
    ffn_norm1: RmsNorm,
    ffn_norm2: RmsNorm,
    ada_ln: Option<NativeLinearLayer>,
    dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
}

impl NativeZImageBlock {
    pub fn load(vb: &VarPrefix, cfg: &ZImageConfig, with_modulation: bool) -> Result<Self> {
        let hd = cfg.head_dim();
        let q_dim = cfg.n_heads * hd;
        let kv_dim = cfg.n_kv_heads * hd;
        let qkv_out = q_dim + 2 * kv_dim;
        let eps = NORM_EPS as f32;
        let ada_ln = if with_modulation {
            Some(NativeLinearLayer::load_dense(
                &vb.pp("adaLN_modulation.0"),
                cfg.dim.min(256),
                4 * cfg.dim,
                true,
            )?)
        } else {
            None
        };
        Ok(Self {
            qkv: NativeLinearLayer::load_dense(&vb.pp("attention.qkv"), cfg.dim, qkv_out, false)?,
            out: NativeLinearLayer::load_dense(&vb.pp("attention.out"), q_dim, cfg.dim, false)?,
            q_norm: RmsNorm::load(&vb.pp("attention.q_norm"), hd, eps)?,
            k_norm: RmsNorm::load(&vb.pp("attention.k_norm"), hd, eps)?,
            w1: NativeLinearLayer::load_dense(
                &vb.pp("feed_forward.w1"),
                cfg.dim,
                cfg.ffn_hidden_dim,
                false,
            )?,
            w2: NativeLinearLayer::load_dense(
                &vb.pp("feed_forward.w2"),
                cfg.ffn_hidden_dim,
                cfg.dim,
                false,
            )?,
            w3: NativeLinearLayer::load_dense(
                &vb.pp("feed_forward.w3"),
                cfg.dim,
                cfg.ffn_hidden_dim,
                false,
            )?,
            attn_norm1: RmsNorm::load(&vb.pp("attention_norm1"), cfg.dim, eps)?,
            attn_norm2: RmsNorm::load(&vb.pp("attention_norm2"), cfg.dim, eps)?,
            ffn_norm1: RmsNorm::load(&vb.pp("ffn_norm1"), cfg.dim, eps)?,
            ffn_norm2: RmsNorm::load(&vb.pp("ffn_norm2"), cfg.dim, eps)?,
            ada_ln,
            dim: cfg.dim,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: hd,
        })
    }

    fn run_attention(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        if self.n_heads != self.n_kv_heads {
            bail!(
                "NativeZImageBlock currently requires n_heads == n_kv_heads (got {} vs {})",
                self.n_heads,
                self.n_kv_heads
            );
        }
        let (b, seq, _) = x.dims3()?;
        let q_dim = self.n_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let qkv_stride = q_dim + 2 * kv_dim;
        let eps = NORM_EPS as f32;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();

        let qkv = self.qkv.forward(x)?;
        let q_bshd = anima_cuda_ops::native::fused_rmsnorm_rope_interleaved_bshd_bf16(
            &qkv,
            self.q_norm.weight(),
            cos,
            sin,
            self.n_heads,
            self.head_dim,
            qkv_stride,
            0,
            eps,
        )?;
        let k_bshd = anima_cuda_ops::native::fused_rmsnorm_rope_interleaved_bshd_bf16(
            &qkv,
            self.k_norm.weight(),
            cos,
            sin,
            self.n_kv_heads,
            self.head_dim,
            qkv_stride,
            q_dim,
            eps,
        )?;
        let v_bshd = qkv
            .narrow(2, q_dim + kv_dim, kv_dim)?
            .contiguous()?
            .reshape((b, seq, self.n_kv_heads, self.head_dim))?;

        let q_bhsd = q_bshd.transpose(1, 2)?.contiguous()?;
        let k_bhsd = k_bshd.transpose(1, 2)?.contiguous()?;
        let v_bhsd = v_bshd.transpose(1, 2)?.contiguous()?;
        let attn =
            anima_cuda_ops::native::flash_attn_bf16(&q_bhsd, &k_bhsd, &v_bhsd, scale, false)?;
        let ctx = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, seq, q_dim))?;
        self.out.forward(&ctx)
    }

    fn run_ffn(&self, x: &Tensor) -> Result<Tensor> {
        let x1 = self.w1.forward(x)?;
        let x3 = self.w3.forward(x)?;
        if let Some((w_fp4, w_scale, scale_2)) = self.w2.nvfp4_parts() {
            return Ok(anima_cuda_ops::native::swiglu_split_nvfp4_linear(
                &x1, &x3, w_fp4, w_scale, scale_2,
            )?);
        }
        let h = anima_cuda_ops::native::fused_swiglu_split_bf16(&x1, &x3)?;
        self.w2.forward(&h)
    }

    pub fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        adaln_input: Option<&Tensor>,
    ) -> Result<Tensor> {
        let eps = NORM_EPS as f32;
        if let Some(ada) = &self.ada_ln {
            let t_in =
                adaln_input.context("NativeZImageBlock modulated block missing adaln_input")?;
            let mods = ada.forward(t_in)?;
            let scale_msa = mods.narrow(1, 0, self.dim)?.contiguous()?;
            let gate_msa = mods.narrow(1, self.dim, self.dim)?.contiguous()?;
            let scale_mlp = mods.narrow(1, 2 * self.dim, self.dim)?.contiguous()?;
            let gate_mlp = mods.narrow(1, 3 * self.dim, self.dim)?.contiguous()?;

            let a_in = anima_cuda_ops::native::fused_modulated_rmsnorm_bf16(
                x,
                self.attn_norm1.weight(),
                Some(&scale_msa),
                None,
                eps,
            )?;
            let a_out = self.run_attention(&a_in, cos, sin)?;
            let x = anima_cuda_ops::native::fused_rmsnorm_tanh_gate_res_bf16(
                x,
                &a_out,
                self.attn_norm2.weight(),
                &gate_msa,
                eps,
            )?;

            let f_in = anima_cuda_ops::native::fused_modulated_rmsnorm_bf16(
                &x,
                self.ffn_norm1.weight(),
                Some(&scale_mlp),
                None,
                eps,
            )?;
            let f_out = self.run_ffn(&f_in)?;
            Ok(anima_cuda_ops::native::fused_rmsnorm_tanh_gate_res_bf16(
                &x,
                &f_out,
                self.ffn_norm2.weight(),
                &gate_mlp,
                eps,
            )?)
        } else {
            let a_in =
                anima_cuda_ops::native::fused_rmsnorm_bf16(x, self.attn_norm1.weight(), eps)?;
            let a_raw = self.run_attention(&a_in, cos, sin)?;
            let a_out =
                anima_cuda_ops::native::fused_rmsnorm_bf16(&a_raw, self.attn_norm2.weight(), eps)?;
            let x = x.add(&a_out)?;
            let f_in =
                anima_cuda_ops::native::fused_rmsnorm_bf16(&x, self.ffn_norm1.weight(), eps)?;
            let f_raw = self.run_ffn(&f_in)?;
            let f_out =
                anima_cuda_ops::native::fused_rmsnorm_bf16(&f_raw, self.ffn_norm2.weight(), eps)?;
            Ok(x.add(&f_out)?)
        }
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.qkv.move_to_device(dev)?;
        self.out.move_to_device(dev)?;
        self.q_norm = self.q_norm.to_device(dev)?;
        self.k_norm = self.k_norm.to_device(dev)?;
        self.w1.move_to_device(dev)?;
        self.w2.move_to_device(dev)?;
        self.w3.move_to_device(dev)?;
        self.attn_norm1 = self.attn_norm1.to_device(dev)?;
        self.attn_norm2 = self.attn_norm2.to_device(dev)?;
        self.ffn_norm1 = self.ffn_norm1.to_device(dev)?;
        self.ffn_norm2 = self.ffn_norm2.to_device(dev)?;
        if let Some(ada) = &mut self.ada_ln {
            ada.move_to_device(dev)?;
        }
        Ok(())
    }

    pub fn estimated_bytes(&self) -> usize {
        self.qkv.estimated_bytes()
            + self.out.estimated_bytes()
            + self.q_norm.weight().nbytes()
            + self.k_norm.weight().nbytes()
            + self.w1.estimated_bytes()
            + self.w2.estimated_bytes()
            + self.w3.estimated_bytes()
            + self.attn_norm1.weight().nbytes()
            + self.attn_norm2.weight().nbytes()
            + self.ffn_norm1.weight().nbytes()
            + self.ffn_norm2.weight().nbytes()
            + self
                .ada_ln
                .as_ref()
                .map(NativeLinearLayer::estimated_bytes)
                .unwrap_or(0)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use anima_tensor::{DType, WeightStore};
    use candle_core::{DType as CDType, Device as CDevice, Tensor as CTensor};
    use candle_nn::VarBuilder;
    use half::bf16;

    use super::*;
    use crate::common::native::default_cuda_device;
    use crate::zimage::dit_blocks::ZImageBlock;

    fn det(n: usize, seed: usize, scale: f32, bias: f32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + seed * 17 + 11) % 97) as f32 / 97.0 - 0.5) * scale + bias)
            .collect()
    }

    fn push_f32(
        storage: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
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
        storage.push((name.to_string(), shape, bytes));
    }

    #[test]
    fn parity_native_zimage_block_vs_candle() {
        let cfg = ZImageConfig {
            dim: 128,
            n_heads: 2,
            n_kv_heads: 2,
            n_layers: 1,
            n_refiner_layers: 0,
            ffn_hidden_dim: 256,
            cap_feat_dim: 128,
            in_channels: 16,
            patch_size: 2,
            pad_tokens_multiple: None,
        };
        let d = cfg.dim;
        let hd = cfg.head_dim();
        let ffn = cfg.ffn_hidden_dim;
        let ada_in = d.min(256);

        let mut raw = Vec::new();
        push_f32(
            &mut raw,
            "attention.qkv.weight",
            vec![3 * d, d],
            1,
            0.2,
            0.0,
        );
        push_f32(&mut raw, "attention.out.weight", vec![d, d], 2, 0.2, 0.0);
        push_f32(&mut raw, "attention.q_norm.weight", vec![hd], 3, 0.3, 1.0);
        push_f32(&mut raw, "attention.k_norm.weight", vec![hd], 4, 0.3, 1.0);
        push_f32(
            &mut raw,
            "feed_forward.w1.weight",
            vec![ffn, d],
            5,
            0.2,
            0.0,
        );
        push_f32(
            &mut raw,
            "feed_forward.w2.weight",
            vec![d, ffn],
            6,
            0.2,
            0.0,
        );
        push_f32(
            &mut raw,
            "feed_forward.w3.weight",
            vec![ffn, d],
            7,
            0.2,
            0.0,
        );
        push_f32(&mut raw, "attention_norm1.weight", vec![d], 8, 0.3, 1.0);
        push_f32(&mut raw, "attention_norm2.weight", vec![d], 9, 0.3, 1.0);
        push_f32(&mut raw, "ffn_norm1.weight", vec![d], 10, 0.3, 1.0);
        push_f32(&mut raw, "ffn_norm2.weight", vec![d], 11, 0.3, 1.0);
        push_f32(
            &mut raw,
            "adaLN_modulation.0.weight",
            vec![4 * d, ada_in],
            12,
            0.2,
            0.0,
        );
        push_f32(
            &mut raw,
            "adaLN_modulation.0.bias",
            vec![4 * d],
            13,
            0.2,
            0.0,
        );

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
            "anima_zimage_block_parity_{}.safetensors",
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
        let c_blk = ZImageBlock::load(c_vb, "", &cfg, true, None).expect("c blk");

        let store = Arc::new(
            WeightStore::from_safetensors_file(&tmp_path, DType::BF16, &a_dev).expect("store"),
        );
        let a_blk = NativeZImageBlock::load(&store.var_prefix(), &cfg, true).expect("a blk");

        let (b, seq) = (1usize, 16usize);
        let x_bf: Vec<bf16> = det(b * seq * d, 21, 1.0, 0.0)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let t_bf: Vec<bf16> = det(b * ada_in, 22, 1.0, 0.0)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let cos_v = det(seq * (hd / 2), 23, 1.0, 0.0);
        let sin_v = det(seq * (hd / 2), 24, 1.0, 0.0);

        let cx = CTensor::from_vec(x_bf, (b, seq, d), &c_dev).expect("cx");
        let ct = CTensor::from_vec(t_bf, (b, ada_in), &c_dev).expect("ct");
        let ccos = CTensor::from_vec(cos_v, (1, seq, hd / 2), &c_dev).expect("ccos");
        let csin = CTensor::from_vec(sin_v, (1, seq, hd / 2), &c_dev).expect("csin");

        let ax = Tensor::from_candle(&cx, Some(&ctx)).expect("ax");
        let at = Tensor::from_candle(&ct, Some(&ctx)).expect("at");
        let acos = Tensor::from_candle(&ccos.reshape((seq, hd / 2)).expect("r"), Some(&ctx))
            .expect("acos");
        let asin = Tensor::from_candle(&csin.reshape((seq, hd / 2)).expect("r"), Some(&ctx))
            .expect("asin");

        let cy = c_blk.forward(&cx, &ccos, &csin, Some(&ct)).expect("c fwd");
        let ay = a_blk.forward(&ax, &acos, &asin, Some(&at)).expect("a fwd");

        let cv = cy.flatten_all().expect("cf").to_vec1::<bf16>().expect("cv");
        let av = ay.to_vec1::<bf16>().expect("av");
        let max_diff = cv
            .iter()
            .zip(av.iter())
            .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
            .fold(0.0f32, f32::max);
        let _ = std::fs::remove_file(&tmp_path);
        assert!(
            max_diff <= 2e-2,
            "NativeZImageBlock parity max_diff={max_diff} exceeds 2e-2"
        );
    }
}
