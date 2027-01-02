use anima_tensor::nn::RmsNorm;
use anima_tensor::{Device, Tensor, VarPrefix};
use anyhow::{Context, Result, bail};

use super::dit::{NORM_EPS, ZImageConfig};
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
        Self::load_with_quant(vb, cfg, with_modulation, None, "")
    }

    pub fn load_with_quant(
        vb: &VarPrefix,
        cfg: &ZImageConfig,
        with_modulation: bool,
        quant: Option<&std::collections::HashMap<String, NativeLinearLayer>>,
        prefix: &str,
    ) -> Result<Self> {
        let hd = cfg.head_dim();
        let q_dim = cfg.n_heads * hd;
        let kv_dim = cfg.n_kv_heads * hd;
        let qkv_out = q_dim + 2 * kv_dim;
        let eps = NORM_EPS as f32;
        let ada_ln = if with_modulation {
            Some(NativeLinearLayer::load_with_quant(
                &vb.pp("adaLN_modulation.0"),
                cfg.dim.min(256),
                4 * cfg.dim,
                true,
                quant,
                &format!("{prefix}adaLN_modulation.0"),
            )?)
        } else {
            None
        };
        Ok(Self {
            qkv: NativeLinearLayer::load_with_quant(
                &vb.pp("attention.qkv"),
                cfg.dim,
                qkv_out,
                false,
                quant,
                &format!("{prefix}attention.qkv"),
            )?,
            out: NativeLinearLayer::load_with_quant(
                &vb.pp("attention.out"),
                q_dim,
                cfg.dim,
                false,
                quant,
                &format!("{prefix}attention.out"),
            )?,
            q_norm: RmsNorm::load(&vb.pp("attention.q_norm"), hd, eps)?,
            k_norm: RmsNorm::load(&vb.pp("attention.k_norm"), hd, eps)?,
            w1: NativeLinearLayer::load_with_quant(
                &vb.pp("feed_forward.w1"),
                cfg.dim,
                cfg.ffn_hidden_dim,
                false,
                quant,
                &format!("{prefix}feed_forward.w1"),
            )?,
            w2: NativeLinearLayer::load_with_quant(
                &vb.pp("feed_forward.w2"),
                cfg.ffn_hidden_dim,
                cfg.dim,
                false,
                quant,
                &format!("{prefix}feed_forward.w2"),
            )?,
            w3: NativeLinearLayer::load_with_quant(
                &vb.pp("feed_forward.w3"),
                cfg.dim,
                cfg.ffn_hidden_dim,
                false,
                quant,
                &format!("{prefix}feed_forward.w3"),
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
