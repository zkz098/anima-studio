use anima_tensor::{Device, Tensor, VarPrefix};
use anyhow::{Context, Result, bail};

use super::AnimaConfig;
use crate::common::native::NativeLinearLayer;

const NORM_EPS: f32 = 1e-6;

/// Zero-Candle AdaLN-LoRA modulation MLP (`emb_silu -> linear_1 -> linear_2`).
#[derive(Clone)]
pub struct NativeAdalnLoraModulation {
    pub linear_1: NativeLinearLayer,
    pub linear_2: NativeLinearLayer,
}

impl NativeAdalnLoraModulation {
    pub fn load(
        hidden_size: usize,
        lora_dim: usize,
        n_chunks: usize,
        vb: &VarPrefix,
    ) -> Result<Self> {
        Self::load_with_quant(hidden_size, lora_dim, n_chunks, vb, None, "")
    }

    pub fn load_with_quant(
        hidden_size: usize,
        lora_dim: usize,
        n_chunks: usize,
        vb: &VarPrefix,
        quant: Option<&std::collections::HashMap<String, NativeLinearLayer>>,
        prefix: &str,
    ) -> Result<Self> {
        Ok(Self {
            linear_1: NativeLinearLayer::load_with_quant(
                &vb.pp("1"),
                hidden_size,
                lora_dim,
                false,
                quant,
                &format!("{prefix}1"),
            )?,
            linear_2: NativeLinearLayer::load_with_quant(
                &vb.pp("2"),
                lora_dim,
                n_chunks * hidden_size,
                false,
                quant,
                &format!("{prefix}2"),
            )?,
        })
    }

    pub fn forward_from_silu(&self, emb_silu: &Tensor) -> Result<Tensor> {
        let h = self.linear_1.forward(emb_silu)?;
        self.linear_2.forward(&h)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.linear_1.move_to_device(dev)?;
        self.linear_2.move_to_device(dev)
    }

    pub fn to_pinned(&mut self) -> Result<()> {
        self.linear_1.to_pinned()?;
        self.linear_2.to_pinned()
    }

    pub fn clone_to_gpu_async(&self, dev: &Device) -> Result<Self> {
        Ok(Self {
            linear_1: self.linear_1.clone_to_gpu_async(dev)?,
            linear_2: self.linear_2.clone_to_gpu_async(dev)?,
        })
    }

    pub fn estimated_bytes(&self) -> usize {
        self.linear_1.estimated_bytes() + self.linear_2.estimated_bytes()
    }
}

/// Zero-Candle GPT-2 style feed-forward network (`layer1 -> gelu -> layer2`).
#[derive(Clone)]
pub struct NativeGPT2FeedForward {
    pub layer1: NativeLinearLayer,
    pub layer2: NativeLinearLayer,
}

impl NativeGPT2FeedForward {
    pub fn load(d_model: usize, d_ff: usize, vb: &VarPrefix) -> Result<Self> {
        Self::load_with_quant(d_model, d_ff, vb, None, "")
    }

    pub fn load_with_quant(
        d_model: usize,
        d_ff: usize,
        vb: &VarPrefix,
        quant: Option<&std::collections::HashMap<String, NativeLinearLayer>>,
        prefix: &str,
    ) -> Result<Self> {
        Ok(Self {
            layer1: NativeLinearLayer::load_with_quant(
                &vb.pp("layer1"),
                d_model,
                d_ff,
                false,
                quant,
                &format!("{prefix}layer1"),
            )?,
            layer2: NativeLinearLayer::load_with_quant(
                &vb.pp("layer2"),
                d_ff,
                d_model,
                false,
                quant,
                &format!("{prefix}layer2"),
            )?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.layer1.forward(x)?.gelu()?;
        self.layer2.forward(&h)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.layer1.move_to_device(dev)?;
        self.layer2.move_to_device(dev)
    }

    pub fn to_pinned(&mut self) -> Result<()> {
        self.layer1.to_pinned()?;
        self.layer2.to_pinned()
    }

    pub fn clone_to_gpu_async(&self, dev: &Device) -> Result<Self> {
        Ok(Self {
            layer1: self.layer1.clone_to_gpu_async(dev)?,
            layer2: self.layer2.clone_to_gpu_async(dev)?,
        })
    }

    pub fn estimated_bytes(&self) -> usize {
        self.layer1.estimated_bytes() + self.layer2.estimated_bytes()
    }
}

/// Zero-Candle Anima DiT self/cross-attention layer running on `anima-tensor` + `anima_cuda_ops::native`.
#[derive(Clone)]
pub struct NativeAnimaAttention {
    pub is_self_attn: bool,
    pub n_heads: usize,
    pub head_dim: usize,
    pub q_proj: NativeLinearLayer,
    pub k_proj: NativeLinearLayer,
    pub v_proj: NativeLinearLayer,
    pub q_norm_w: Tensor,
    pub k_norm_w: Tensor,
    pub output_proj: NativeLinearLayer,
}

impl NativeAnimaAttention {
    pub fn load(
        query_dim: usize,
        context_dim: Option<usize>,
        n_heads: usize,
        head_dim: usize,
        vb: &VarPrefix,
    ) -> Result<Self> {
        Self::load_with_quant(query_dim, context_dim, n_heads, head_dim, vb, None, "")
    }

    pub fn load_with_quant(
        query_dim: usize,
        context_dim: Option<usize>,
        n_heads: usize,
        head_dim: usize,
        vb: &VarPrefix,
        quant: Option<&std::collections::HashMap<String, NativeLinearLayer>>,
        prefix: &str,
    ) -> Result<Self> {
        let is_self_attn = context_dim.is_none();
        let ctx_dim = context_dim.unwrap_or(query_dim);
        let inner_dim = n_heads * head_dim;
        Ok(Self {
            is_self_attn,
            n_heads,
            head_dim,
            q_proj: NativeLinearLayer::load_with_quant(
                &vb.pp("q_proj"),
                query_dim,
                inner_dim,
                false,
                quant,
                &format!("{prefix}q_proj"),
            )?,
            k_proj: NativeLinearLayer::load_with_quant(
                &vb.pp("k_proj"),
                ctx_dim,
                inner_dim,
                false,
                quant,
                &format!("{prefix}k_proj"),
            )?,
            v_proj: NativeLinearLayer::load_with_quant(
                &vb.pp("v_proj"),
                ctx_dim,
                inner_dim,
                false,
                quant,
                &format!("{prefix}v_proj"),
            )?,
            q_norm_w: vb.pp("q_norm").get(head_dim, "weight")?,
            k_norm_w: vb.pp("k_norm").get(head_dim, "weight")?,
            output_proj: NativeLinearLayer::load_with_quant(
                &vb.pp("output_proj"),
                inner_dim,
                query_dim,
                false,
                quant,
                &format!("{prefix}output_proj"),
            )?,
        })
    }

    pub fn precompute_kv_bshd(&self, ctx: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, sk, _) = ctx.dims3()?;
        let k = self
            .k_proj
            .forward(ctx)?
            .reshape((b, sk, self.n_heads, self.head_dim))?;
        let k = anima_cuda_ops::native::fused_rmsnorm_bf16(&k, &self.k_norm_w, NORM_EPS)?;
        let v = self
            .v_proj
            .forward(ctx)?
            .reshape((b, sk, self.n_heads, self.head_dim))?;
        Ok((k, v))
    }

    pub fn forward(
        &self,
        x: &Tensor,
        ctx: Option<&Tensor>,
        cached_kv: Option<&(Tensor, Tensor)>,
        rope: Option<&(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let (b, sq, _) = x.dims3()?;
        let inner = self.n_heads * self.head_dim;
        let scale = (self.head_dim as f64).powf(-0.5) as f32;
        let q_lin = self.q_proj.forward(x)?;

        let (q, k, v) = if self.is_self_attn {
            let (cos, sin) = rope.context("NativeAnimaAttention self-attn requires RoPE")?;
            let k_lin = self.k_proj.forward(x)?;
            let v = self
                .v_proj
                .forward(x)?
                .reshape((b, sq, self.n_heads, self.head_dim))?;
            let q = anima_cuda_ops::native::fused_rmsnorm_rope_3d_bshd_bf16(
                &q_lin,
                &self.q_norm_w,
                cos,
                sin,
                self.n_heads,
                self.head_dim,
                inner,
                0,
                NORM_EPS,
            )?;
            let k = anima_cuda_ops::native::fused_rmsnorm_rope_3d_bshd_bf16(
                &k_lin,
                &self.k_norm_w,
                cos,
                sin,
                self.n_heads,
                self.head_dim,
                inner,
                0,
                NORM_EPS,
            )?;
            (q, k, v)
        } else {
            let q_bshd = q_lin.reshape((b, sq, self.n_heads, self.head_dim))?;
            let q = anima_cuda_ops::native::fused_rmsnorm_bf16(&q_bshd, &self.q_norm_w, NORM_EPS)?;
            let (k, v) = if let Some((k_c, v_c)) = cached_kv {
                (k_c.clone(), v_c.clone())
            } else {
                let ctx_t =
                    ctx.context("NativeAnimaAttention cross-attn requires ctx or cached_kv")?;
                self.precompute_kv_bshd(ctx_t)?
            };
            (q, k, v)
        };

        let qt = q.transpose(1, 2)?.contiguous()?;
        let kt = k.transpose(1, 2)?.contiguous()?;
        let vt = v.transpose(1, 2)?.contiguous()?;
        let out = anima_cuda_ops::native::flash_attn_bf16(&qt, &kt, &vt, scale, false)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, sq, inner))?;
        self.output_proj.forward(&out)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.q_proj.move_to_device(dev)?;
        self.k_proj.move_to_device(dev)?;
        self.v_proj.move_to_device(dev)?;
        self.q_norm_w = self.q_norm_w.to_device(dev)?;
        self.k_norm_w = self.k_norm_w.to_device(dev)?;
        self.output_proj.move_to_device(dev)
    }

    pub fn to_pinned(&mut self) -> Result<()> {
        self.q_proj.to_pinned()?;
        self.k_proj.to_pinned()?;
        self.v_proj.to_pinned()?;
        self.q_norm_w = self.q_norm_w.to_pinned()?;
        self.k_norm_w = self.k_norm_w.to_pinned()?;
        self.output_proj.to_pinned()
    }

    pub fn clone_to_gpu_async(&self, dev: &Device) -> Result<Self> {
        Ok(Self {
            is_self_attn: self.is_self_attn,
            n_heads: self.n_heads,
            head_dim: self.head_dim,
            q_proj: self.q_proj.clone_to_gpu_async(dev)?,
            k_proj: self.k_proj.clone_to_gpu_async(dev)?,
            v_proj: self.v_proj.clone_to_gpu_async(dev)?,
            q_norm_w: self.q_norm_w.to_device_async(dev)?,
            k_norm_w: self.k_norm_w.to_device_async(dev)?,
            output_proj: self.output_proj.clone_to_gpu_async(dev)?,
        })
    }

    pub fn estimated_bytes(&self) -> usize {
        self.q_proj.estimated_bytes()
            + self.k_proj.estimated_bytes()
            + self.v_proj.estimated_bytes()
            + self.q_norm_w.nbytes()
            + self.k_norm_w.nbytes()
            + self.output_proj.estimated_bytes()
    }
}

/// Zero-Candle Anima DiT block running 100% on `anima-tensor` + `anima_cuda_ops::native`.
#[derive(Clone)]
pub struct NativeAnimaDiTBlock {
    pub self_attn: NativeAnimaAttention,
    pub cross_attn: NativeAnimaAttention,
    pub mlp: NativeGPT2FeedForward,
    pub adaln_sa: NativeAdalnLoraModulation,
    pub adaln_ca: NativeAdalnLoraModulation,
    pub adaln_mlp: NativeAdalnLoraModulation,
    pub hidden_size: usize,
}

impl NativeAnimaDiTBlock {
    pub fn load(cfg: &AnimaConfig, vb: &VarPrefix) -> Result<Self> {
        Self::load_with_quant(cfg, vb, None, "")
    }

    pub fn load_with_quant(
        cfg: &AnimaConfig,
        vb: &VarPrefix,
        quant: Option<&std::collections::HashMap<String, NativeLinearLayer>>,
        prefix: &str,
    ) -> Result<Self> {
        let d = cfg.model_channels;
        if cfg.num_heads == 0 || !d.is_multiple_of(cfg.num_heads) {
            bail!(
                "invalid AnimaConfig: model_channels={d} not divisible by num_heads={}",
                cfg.num_heads
            );
        }
        let head_dim = d / cfg.num_heads;
        let d_ff = (d as f64 * cfg.mlp_ratio) as usize;
        Ok(Self {
            self_attn: NativeAnimaAttention::load_with_quant(
                d,
                None,
                cfg.num_heads,
                head_dim,
                &vb.pp("self_attn"),
                quant,
                &format!("{prefix}self_attn."),
            )?,
            cross_attn: NativeAnimaAttention::load_with_quant(
                d,
                Some(cfg.crossattn_emb_channels),
                cfg.num_heads,
                head_dim,
                &vb.pp("cross_attn"),
                quant,
                &format!("{prefix}cross_attn."),
            )?,
            mlp: NativeGPT2FeedForward::load_with_quant(
                d,
                d_ff,
                &vb.pp("mlp"),
                quant,
                &format!("{prefix}mlp."),
            )?,
            adaln_sa: NativeAdalnLoraModulation::load_with_quant(
                d,
                cfg.adaln_lora_dim,
                3,
                &vb.pp("adaln_modulation_self_attn"),
                quant,
                &format!("{prefix}adaln_modulation_self_attn."),
            )?,
            adaln_ca: NativeAdalnLoraModulation::load_with_quant(
                d,
                cfg.adaln_lora_dim,
                3,
                &vb.pp("adaln_modulation_cross_attn"),
                quant,
                &format!("{prefix}adaln_modulation_cross_attn."),
            )?,
            adaln_mlp: NativeAdalnLoraModulation::load_with_quant(
                d,
                cfg.adaln_lora_dim,
                3,
                &vb.pp("adaln_modulation_mlp"),
                quant,
                &format!("{prefix}adaln_modulation_mlp."),
            )?,
            hidden_size: d,
        })
    }

    pub fn precompute_cross_kv(&self, crossattn_emb: &Tensor) -> Result<(Tensor, Tensor)> {
        self.cross_attn.precompute_kv_bshd(crossattn_emb)
    }

    pub fn forward(
        &self,
        x: &Tensor,
        emb_silu: &Tensor,
        adaln_lora: &Tensor,
        crossattn_emb: &Tensor,
        cached_cross_kv: Option<&(Tensor, Tensor)>,
        rope: &(Tensor, Tensor),
    ) -> Result<Tensor> {
        let (b, t, h, w, d) = x.dims5()?;
        let sq = t * h * w;
        let (tb, tt, _) = emb_silu.dims3()?;
        let bt = tb * tt;
        let d3 = 3 * d;

        let mod_sa = self
            .adaln_sa
            .forward_from_silu(emb_silu)?
            .broadcast_add(adaln_lora)?
            .reshape((bt, d3))?;
        let mod_ca = self
            .adaln_ca
            .forward_from_silu(emb_silu)?
            .broadcast_add(adaln_lora)?
            .reshape((bt, d3))?;
        let mod_mlp = self
            .adaln_mlp
            .forward_from_silu(emb_silu)?
            .broadcast_add(adaln_lora)?
            .reshape((bt, d3))?;

        let sa_in =
            anima_cuda_ops::native::fused_adaln_layernorm_packed_bf16(x, &mod_sa, NORM_EPS)?
                .reshape((b, sq, d))?;
        let sa_out = self
            .self_attn
            .forward(&sa_in, None, None, Some(rope))?
            .reshape((b, t, h, w, d))?;

        let (x_after_sa, ca_in) =
            anima_cuda_ops::native::residual_gate_adaln_layernorm_packed_bf16(
                x, &sa_out, &mod_sa, &mod_ca, NORM_EPS,
            )?;
        let ca_in = ca_in.reshape((b, sq, d))?;
        let ca_out = self
            .cross_attn
            .forward(&ca_in, Some(crossattn_emb), cached_cross_kv, None)?
            .reshape((b, t, h, w, d))?;

        let (x_after_ca, mlp_in) =
            anima_cuda_ops::native::residual_gate_adaln_layernorm_packed_bf16(
                &x_after_sa,
                &ca_out,
                &mod_ca,
                &mod_mlp,
                NORM_EPS,
            )?;
        let mlp_out = self.mlp.forward(&mlp_in)?;
        Ok(anima_cuda_ops::native::fused_residual_gate_packed_bf16(
            &x_after_ca,
            &mlp_out,
            &mod_mlp,
        )?)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.self_attn.move_to_device(dev)?;
        self.cross_attn.move_to_device(dev)?;
        self.mlp.move_to_device(dev)?;
        self.adaln_sa.move_to_device(dev)?;
        self.adaln_ca.move_to_device(dev)?;
        self.adaln_mlp.move_to_device(dev)
    }

    pub fn to_pinned(&mut self) -> Result<()> {
        self.self_attn.to_pinned()?;
        self.cross_attn.to_pinned()?;
        self.mlp.to_pinned()?;
        self.adaln_sa.to_pinned()?;
        self.adaln_ca.to_pinned()?;
        self.adaln_mlp.to_pinned()
    }

    pub fn clone_to_gpu_async(&self, dev: &Device) -> Result<Self> {
        Ok(Self {
            self_attn: self.self_attn.clone_to_gpu_async(dev)?,
            cross_attn: self.cross_attn.clone_to_gpu_async(dev)?,
            mlp: self.mlp.clone_to_gpu_async(dev)?,
            adaln_sa: self.adaln_sa.clone_to_gpu_async(dev)?,
            adaln_ca: self.adaln_ca.clone_to_gpu_async(dev)?,
            adaln_mlp: self.adaln_mlp.clone_to_gpu_async(dev)?,
            hidden_size: self.hidden_size,
        })
    }

    pub fn estimated_bytes(&self) -> usize {
        self.self_attn.estimated_bytes()
            + self.cross_attn.estimated_bytes()
            + self.mlp.estimated_bytes()
            + self.adaln_sa.estimated_bytes()
            + self.adaln_ca.estimated_bytes()
            + self.adaln_mlp.estimated_bytes()
    }
}

/// Zero-Candle Anima DiT final projection layer.
#[derive(Clone)]
pub struct NativeAnimaFinalLayer {
    pub adaln_modulation: NativeAdalnLoraModulation,
    pub linear: NativeLinearLayer,
    pub hidden_size: usize,
}

impl NativeAnimaFinalLayer {
    pub fn load(cfg: &AnimaConfig, vb: &VarPrefix) -> Result<Self> {
        let d = cfg.model_channels;
        let out_dim = cfg.patch_spatial * cfg.patch_spatial * cfg.patch_temporal * cfg.out_channels;
        Ok(Self {
            adaln_modulation: NativeAdalnLoraModulation::load(
                d,
                cfg.adaln_lora_dim,
                2,
                &vb.pp("adaln_modulation"),
            )?,
            linear: NativeLinearLayer::load_dense(&vb.pp("linear"), d, out_dim, false)?,
            hidden_size: d,
        })
    }

    pub fn forward(&self, x: &Tensor, emb_silu: &Tensor, adaln_lora: &Tensor) -> Result<Tensor> {
        let d = self.hidden_size;
        let lora_2d = adaln_lora.narrow(2, 0, 2 * d)?.contiguous()?;
        let sum = self
            .adaln_modulation
            .forward_from_silu(emb_silu)?
            .broadcast_add(&lora_2d)?;
        let (b, t, _) = sum.dims3()?;
        let mod_2d = sum.reshape((b * t, 2 * d))?;
        let modulated =
            anima_cuda_ops::native::fused_adaln_layernorm_packed_bf16(x, &mod_2d, NORM_EPS)?;
        self.linear.forward(&modulated)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.adaln_modulation.move_to_device(dev)?;
        self.linear.move_to_device(dev)
    }

    pub fn estimated_bytes(&self) -> usize {
        self.adaln_modulation.estimated_bytes() + self.linear.estimated_bytes()
    }
}
