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
        Ok(Self {
            linear_1: NativeLinearLayer::load_dense(&vb.pp("1"), hidden_size, lora_dim, false)?,
            linear_2: NativeLinearLayer::load_dense(
                &vb.pp("2"),
                lora_dim,
                n_chunks * hidden_size,
                false,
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
        Ok(Self {
            layer1: NativeLinearLayer::load_dense(&vb.pp("layer1"), d_model, d_ff, false)?,
            layer2: NativeLinearLayer::load_dense(&vb.pp("layer2"), d_ff, d_model, false)?,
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
        let is_self_attn = context_dim.is_none();
        let ctx_dim = context_dim.unwrap_or(query_dim);
        let inner_dim = n_heads * head_dim;
        Ok(Self {
            is_self_attn,
            n_heads,
            head_dim,
            q_proj: NativeLinearLayer::load_dense(&vb.pp("q_proj"), query_dim, inner_dim, false)?,
            k_proj: NativeLinearLayer::load_dense(&vb.pp("k_proj"), ctx_dim, inner_dim, false)?,
            v_proj: NativeLinearLayer::load_dense(&vb.pp("v_proj"), ctx_dim, inner_dim, false)?,
            q_norm_w: vb.pp("q_norm").get(head_dim, "weight")?,
            k_norm_w: vb.pp("k_norm").get(head_dim, "weight")?,
            output_proj: NativeLinearLayer::load_dense(
                &vb.pp("output_proj"),
                inner_dim,
                query_dim,
                false,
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
            self_attn: NativeAnimaAttention::load(
                d,
                None,
                cfg.num_heads,
                head_dim,
                &vb.pp("self_attn"),
            )?,
            cross_attn: NativeAnimaAttention::load(
                d,
                Some(cfg.crossattn_emb_channels),
                cfg.num_heads,
                head_dim,
                &vb.pp("cross_attn"),
            )?,
            mlp: NativeGPT2FeedForward::load(d, d_ff, &vb.pp("mlp"))?,
            adaln_sa: NativeAdalnLoraModulation::load(
                d,
                cfg.adaln_lora_dim,
                3,
                &vb.pp("adaln_modulation_self_attn"),
            )?,
            adaln_ca: NativeAdalnLoraModulation::load(
                d,
                cfg.adaln_lora_dim,
                3,
                &vb.pp("adaln_modulation_cross_attn"),
            )?,
            adaln_mlp: NativeAdalnLoraModulation::load(
                d,
                cfg.adaln_lora_dim,
                3,
                &vb.pp("adaln_modulation_mlp"),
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

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use anima_tensor::{DType, WeightStore};
    use candle_core::{DType as CDType, Device as CDevice, Tensor as CTensor};
    use candle_nn::VarBuilder;
    use half::bf16;

    use super::*;
    use crate::anima::dit::block::DiTBlock;
    use crate::anima::dit::final_layer::FinalLayer;
    use crate::common::native::default_cuda_device;

    fn det(n: usize, seed: usize, scale: f32, bias: f32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 29 + seed * 23 + 5) % 97) as f32 / 97.0 - 0.5) * scale + bias)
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

    fn push_attn(
        raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        query_dim: usize,
        ctx_dim: usize,
        head_dim: usize,
        seed: usize,
    ) {
        for (i, (sub, shape, scale, bias)) in [
            ("q_proj", vec![query_dim, query_dim], 0.2, 0.0),
            ("k_proj", vec![query_dim, ctx_dim], 0.2, 0.0),
            ("v_proj", vec![query_dim, ctx_dim], 0.2, 0.0),
            ("output_proj", vec![query_dim, query_dim], 0.2, 0.0),
            ("q_norm", vec![head_dim], 0.3, 1.0),
            ("k_norm", vec![head_dim], 0.3, 1.0),
        ]
        .into_iter()
        .enumerate()
        {
            push_f32(
                raw,
                &format!("{prefix}.{sub}.weight"),
                shape,
                seed + i,
                scale,
                bias,
            );
        }
    }

    fn push_adaln(
        raw: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        prefix: &str,
        d: usize,
        lora_dim: usize,
        n_chunks: usize,
        seed: usize,
    ) {
        push_f32(
            raw,
            &format!("{prefix}.1.weight"),
            vec![lora_dim, d],
            seed,
            0.2,
            0.0,
        );
        push_f32(
            raw,
            &format!("{prefix}.2.weight"),
            vec![n_chunks * d, lora_dim],
            seed + 1,
            0.2,
            0.0,
        );
    }

    fn max_abs_diff(a: &[bf16], b: &[bf16]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn parity_native_anima_dit_block_and_cuda_graph_vs_candle() {
        let cfg = AnimaConfig {
            model_channels: 128,
            num_heads: 2,
            mlp_ratio: 4.0,
            crossattn_emb_channels: 64,
            adaln_lora_dim: 32,
            patch_spatial: 2,
            patch_temporal: 1,
            out_channels: 16,
            ..Default::default()
        };
        let d = cfg.model_channels;
        let head_dim = d / cfg.num_heads;
        let d_ff = (d as f64 * cfg.mlp_ratio) as usize;
        let out_dim = cfg.patch_spatial * cfg.patch_spatial * cfg.patch_temporal * cfg.out_channels;

        let mut raw = Vec::new();
        push_attn(&mut raw, "block.self_attn", d, d, head_dim, 1);
        push_attn(
            &mut raw,
            "block.cross_attn",
            d,
            cfg.crossattn_emb_channels,
            head_dim,
            10,
        );
        push_f32(
            &mut raw,
            "block.mlp.layer1.weight",
            vec![d_ff, d],
            20,
            0.2,
            0.0,
        );
        push_f32(
            &mut raw,
            "block.mlp.layer2.weight",
            vec![d, d_ff],
            21,
            0.2,
            0.0,
        );
        push_adaln(
            &mut raw,
            "block.adaln_modulation_self_attn",
            d,
            cfg.adaln_lora_dim,
            3,
            30,
        );
        push_adaln(
            &mut raw,
            "block.adaln_modulation_cross_attn",
            d,
            cfg.adaln_lora_dim,
            3,
            32,
        );
        push_adaln(
            &mut raw,
            "block.adaln_modulation_mlp",
            d,
            cfg.adaln_lora_dim,
            3,
            34,
        );
        push_adaln(
            &mut raw,
            "final_layer.adaln_modulation",
            d,
            cfg.adaln_lora_dim,
            2,
            40,
        );
        push_f32(
            &mut raw,
            "final_layer.linear.weight",
            vec![out_dim, d],
            42,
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
            "anima_dit_block_parity_{}.safetensors",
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
        let c_blk = DiTBlock::new(&cfg, c_vb.pp("block"), None, "block").expect("c blk");
        let c_final = FinalLayer::new(&cfg, c_vb.pp("final_layer")).expect("c final");

        let store = Arc::new(
            WeightStore::from_safetensors_file(&tmp_path, DType::BF16, &a_dev).expect("store"),
        );
        let a_blk =
            NativeAnimaDiTBlock::load(&cfg, &store.var_prefix().pp("block")).expect("a blk");
        let a_final = NativeAnimaFinalLayer::load(&cfg, &store.var_prefix().pp("final_layer"))
            .expect("a fin");

        let (b, t, h, w) = (1usize, 1usize, 2usize, 4usize);
        let sq = t * h * w;
        let sk = 6usize;

        let x_bf: Vec<bf16> = det(b * t * h * w * d, 50, 1.0, 0.0)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let x2_bf: Vec<bf16> = det(b * t * h * w * d, 55, 1.2, 0.1)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let emb_bf: Vec<bf16> = det(b * t * d, 51, 0.5, 0.0)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let lora_bf: Vec<bf16> = det(b * t * 3 * d, 52, 0.3, 0.0)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let ctx_bf: Vec<bf16> = det(b * sk * cfg.crossattn_emb_channels, 53, 0.8, 0.0)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let angles = det(sq * head_dim, 54, std::f32::consts::TAU, 0.0);
        let cos_bf: Vec<bf16> = angles.iter().map(|a| bf16::from_f32(a.cos())).collect();
        let sin_bf: Vec<bf16> = angles.iter().map(|a| bf16::from_f32(a.sin())).collect();

        let cx = CTensor::from_vec(x_bf.clone(), (b, t, h, w, d), &c_dev).expect("cx");
        let cx2 = CTensor::from_vec(x2_bf, (b, t, h, w, d), &c_dev).expect("cx2");
        let cemb = CTensor::from_vec(emb_bf, (b, t, d), &c_dev).expect("cemb");
        let clora = CTensor::from_vec(lora_bf, (b, t, 3 * d), &c_dev).expect("clora");
        let cctx =
            CTensor::from_vec(ctx_bf, (b, sk, cfg.crossattn_emb_channels), &c_dev).expect("cctx");
        let ccos = CTensor::from_vec(cos_bf, (sq, head_dim), &c_dev).expect("ccos");
        let csin = CTensor::from_vec(sin_bf, (sq, head_dim), &c_dev).expect("csin");
        let crope = (ccos.clone(), csin.clone());

        let ax = Tensor::from_candle(&cx, Some(&ctx)).expect("ax");
        let ax2 = Tensor::from_candle(&cx2, Some(&ctx)).expect("ax2");
        let aemb = Tensor::from_candle(&cemb, Some(&ctx)).expect("aemb");
        let alora = Tensor::from_candle(&clora, Some(&ctx)).expect("alora");
        let actx = Tensor::from_candle(&cctx, Some(&ctx)).expect("actx");
        let acos = Tensor::from_candle(&ccos, Some(&ctx)).expect("acos");
        let asin = Tensor::from_candle(&csin, Some(&ctx)).expect("asin");
        let arope = (acos, asin);

        // 1. Uncached block forward parity vs Candle.
        let cy = c_blk
            .forward(cx.clone(), &cemb, &clora, &cctx, None, &crope)
            .expect("c blk fwd");
        let ay = a_blk
            .forward(&ax, &aemb, &alora, &actx, None, &arope)
            .expect("a blk fwd");
        let cv = cy.flatten_all().expect("cf").to_vec1::<bf16>().expect("cv");
        let av = ay.to_vec1::<bf16>().expect("av");
        let block_diff = max_abs_diff(&cv, &av);
        assert!(
            block_diff <= 2e-2,
            "NativeAnimaDiTBlock parity max_diff={block_diff} exceeds 2e-2"
        );

        // 2. Cached cross-KV forward parity.
        let cached_kv = a_blk.precompute_cross_kv(&actx).expect("precompute kv");
        let ay_cached = a_blk
            .forward(&ax, &aemb, &alora, &actx, Some(&cached_kv), &arope)
            .expect("a blk cached fwd");
        let cached_diff = max_abs_diff(&av, &ay_cached.to_vec1::<bf16>().expect("av cached"));
        assert!(
            cached_diff <= 2e-2,
            "NativeAnimaDiTBlock cached KV diff={cached_diff} exceeds 2e-2"
        );

        // 3. FinalLayer parity vs Candle.
        let cf = c_final.forward(&cy, &cemb, &clora).expect("c final fwd");
        let af = a_final.forward(&ay, &aemb, &alora).expect("a final fwd");
        let final_diff = max_abs_diff(
            &cf.flatten_all()
                .expect("cff")
                .to_vec1::<bf16>()
                .expect("cfv"),
            &af.to_vec1::<bf16>().expect("afv"),
        );
        assert!(
            final_diff <= 2e-2,
            "NativeAnimaFinalLayer parity max_diff={final_diff} exceeds 2e-2"
        );

        // 4. Native pinned offload round-trip must be bit-exact.
        let mut cpu_blk = a_blk.clone();
        cpu_blk.move_to_device(&Device::Cpu).expect("to cpu");
        cpu_blk.to_pinned().expect("to pinned");
        let gpu_blk = cpu_blk.clone_to_gpu_async(&a_dev).expect("async h2d");
        ctx.copy_commit().expect("copy commit");
        ctx.compute_wait_copy().expect("wait copy");
        let ay_streamed = gpu_blk
            .forward(&ax, &aemb, &alora, &actx, Some(&cached_kv), &arope)
            .expect("streamed fwd");
        let ay_cached_v = ay_cached.to_vec1::<bf16>().expect("av cached v");
        assert_eq!(
            ay_streamed.to_vec1::<bf16>().expect("streamed vec"),
            ay_cached_v,
            "streamed pinned offload mismatch"
        );

        // 5. Native CUDA Graph capture & replay (bit-exact vs eager native execution).
        let x_buf = Tensor::from_candle(
            &CTensor::from_vec(x_bf, (b, t, h, w, d), &c_dev).expect("x_buf c"),
            Some(&ctx),
        )
        .expect("x_buf");
        let out_buf = Tensor::from_candle(
            &CTensor::zeros((b, t, h, w, d), CDType::BF16, &c_dev).expect("out_buf c"),
            Some(&ctx),
        )
        .expect("out_buf");

        let _warmup = a_blk
            .forward(&x_buf, &aemb, &alora, &actx, Some(&cached_kv), &arope)
            .expect("warmup");
        ctx.sync_compute().expect("warmup sync");

        let graph = anima_cuda_ops::native::capture_cuda_graph(&ctx, || {
            let y = a_blk
                .forward(&x_buf, &aemb, &alora, &actx, Some(&cached_kv), &arope)
                .map_err(|e| anima_tensor::Error::InvalidArg(e.to_string()))?;
            anima_cuda_ops::native::copy_tensor_inplace(&out_buf, &y)?;
            Ok(())
        })
        .expect("capture cuda graph");

        anima_cuda_ops::native::launch_cuda_graph(&ctx, &graph).expect("launch graph 1");
        ctx.sync_compute().expect("sync graph 1");
        assert_eq!(
            out_buf.to_vec1::<bf16>().expect("graph out 1"),
            ay_cached_v,
            "CUDA graph replay 1 mismatch vs eager"
        );

        let ay2_eager = a_blk
            .forward(&ax2, &aemb, &alora, &actx, Some(&cached_kv), &arope)
            .expect("eager 2")
            .to_vec1::<bf16>()
            .expect("eager 2 v");
        anima_cuda_ops::native::copy_tensor_inplace(&x_buf, &ax2).expect("update x_buf");
        anima_cuda_ops::native::launch_cuda_graph(&ctx, &graph).expect("launch graph 2");
        ctx.sync_compute().expect("sync graph 2");
        assert_eq!(
            out_buf.to_vec1::<bf16>().expect("graph out 2"),
            ay2_eager,
            "CUDA graph replay 2 mismatch vs eager"
        );

        let _ = std::fs::remove_file(&tmp_path);
    }
}
