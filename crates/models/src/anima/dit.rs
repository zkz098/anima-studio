use std::path::Path;

use anima_core::{ConditioningEntry, DenoiserModel, ForwardHooks};
use anima_weights::{AnimaModelMeta, LoraPatch, ModelArchitecture, inspect_safetensors};
use anyhow::bail;
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{Linear, Module, RmsNorm, VarBuilder, linear_no_bias, rms_norm};

use crate::anima::llm_adapter::{LLMAdapter, LLMAdapterConfig};
use crate::common::{
    LayerNormNoAffine, LinearLayer, NativeQuantWeights, VideoRopePosition3DEmb,
    apply_split_half_rope, load_native_blackwell_weights_with_lora_ex,
    load_safetensors_with_quant_and_lora,
};

fn load_linear_layer(
    in_dim: usize,
    out_dim: usize,
    vb: VarBuilder,
    quant: Option<&NativeQuantWeights>,
    full_key: &str,
) -> Result<LinearLayer> {
    if let Some(q) = quant
        && let Some(layer) = q.layers.get(full_key)
    {
        return Ok(layer.clone());
    }
    Ok(LinearLayer::Dense(linear_no_bias(in_dim, out_dim, vb)?))
}

/// Configuration for `AnimaDiT` (Cosmos-Predict2 based DiT + `LLMAdapter`).
#[derive(Debug, Clone)]
pub struct AnimaConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub patch_spatial: usize,
    pub patch_temporal: usize,
    pub concat_padding_mask: bool,
    pub model_channels: usize,
    pub num_blocks: usize,
    pub num_heads: usize,
    pub mlp_ratio: f64,
    pub crossattn_emb_channels: usize,
    pub adaln_lora_dim: usize,
    pub rope_h_extrapolation_ratio: f64,
    pub rope_w_extrapolation_ratio: f64,
    pub rope_t_extrapolation_ratio: f64,
    pub rope_enable_fps_modulation: bool,
    pub adapter: LLMAdapterConfig,
}

impl Default for AnimaConfig {
    fn default() -> Self {
        Self {
            in_channels: 16,
            out_channels: 16,
            patch_spatial: 2,
            patch_temporal: 1,
            concat_padding_mask: true,
            model_channels: 2048,
            num_blocks: 28,
            num_heads: 16,
            mlp_ratio: 4.0,
            crossattn_emb_channels: 1024,
            adaln_lora_dim: 256,
            rope_h_extrapolation_ratio: 4.0,
            rope_w_extrapolation_ratio: 4.0,
            rope_t_extrapolation_ratio: 1.0,
            rope_enable_fps_modulation: true,
            adapter: LLMAdapterConfig::default(),
        }
    }
}

impl AnimaConfig {
    /// Construct an `AnimaConfig` directly from inspected safetensors metadata
    /// (supports both 28-block 2B and 40-block 2.9B Anima checkpoints).
    pub fn from_anima_meta(meta: &AnimaModelMeta) -> Self {
        Self {
            in_channels: meta.in_channels,
            out_channels: meta.out_channels,
            model_channels: meta.model_channels,
            num_blocks: meta.num_blocks,
            num_heads: meta.num_heads,
            ..Self::default()
        }
    }
}

/// Apply a `candle_nn::Linear` over any N-D tensor `[..., in_dim]` -> `[..., out_dim]`,
/// flattening leading dimensions to avoid rank limits in `Tensor::matmul`.
fn apply_linear_nd(layer: &Linear, x: &Tensor) -> Result<Tensor> {
    let dims = x.dims();
    if dims.len() <= 3 {
        return layer.forward(x);
    }
    let last = dims[dims.len() - 1];
    let leading: usize = dims[..dims.len() - 1].iter().product();
    let flat = x.reshape((leading, last))?;
    let out = layer.forward(&flat)?;
    let out_dim = out.dims()[1];
    let mut new_dims = dims[..dims.len() - 1].to_vec();
    new_dims.push(out_dim);
    out.reshape(new_dims)
}

/// Sinusoidal timestep embedder matching `Timesteps` in `predict2.py`.
#[allow(dead_code)]
fn sinusoidal_timesteps(timesteps: &Tensor, num_channels: usize, out_dtype: DType) -> Result<Tensor> {
    let (b, t) = timesteps.dims2()?;
    let device = timesteps.device();
    let flat = timesteps.flatten_all()?.to_dtype(DType::F32)?;
    let half_dim = num_channels / 2;

    let log_10000 = -(10000.0f64.ln());
    let freqs: Vec<f32> = (0..half_dim)
        .map(|i| (log_10000 * (i as f64 / half_dim as f64)).exp() as f32)
        .collect();
    let freqs = Tensor::from_vec(freqs, (1, half_dim), device)?;
    let args = flat.unsqueeze(1)?.broadcast_mul(&freqs)?;
    let emb = Tensor::cat(&[&args.cos()?, &args.sin()?], 1)?;
    emb.reshape((b, t, num_channels))?.to_dtype(out_dtype)
}

#[derive(Debug, Clone)]
struct TimestepEmbedding {
    linear_1: Linear,
    linear_2: Linear,
}

impl TimestepEmbedding {
    fn new(dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            linear_1: linear_no_bias(dim, dim, vb.pp("linear_1"))?,
            linear_2: linear_no_bias(dim, 3 * dim, vb.pp("linear_2"))?,
        })
    }

    /// Returns `(emb_B_T_D, adaln_lora_B_T_3D)` for `use_adaln_lora = true`.
    fn forward(&self, sample: &Tensor) -> Result<(Tensor, Tensor)> {
        let h = self.linear_1.forward(sample)?.silu()?;
        let adaln_lora = self.linear_2.forward(&h)?;
        Ok((sample.clone(), adaln_lora))
    }
}

#[derive(Debug, Clone)]
struct AdalnLoraModulation {
    linear_1: LinearLayer,
    linear_2: LinearLayer,
}

impl AdalnLoraModulation {
    fn new(
        hidden_size: usize,
        lora_dim: usize,
        n_chunks: usize,
        vb: VarBuilder,
        quant: Option<&NativeQuantWeights>,
        key_prefix: &str,
    ) -> Result<Self> {
        Ok(Self {
            linear_1: load_linear_layer(
                hidden_size,
                lora_dim,
                vb.pp("1"),
                quant,
                &format!("{key_prefix}.1"),
            )?,
            linear_2: load_linear_layer(
                lora_dim,
                n_chunks * hidden_size,
                vb.pp("2"),
                quant,
                &format!("{key_prefix}.2"),
            )?,
        })
    }

    fn forward_from_silu(&self, emb_silu: &Tensor) -> Result<Tensor> {
        let h = self.linear_1.forward(emb_silu)?;
        self.linear_2.forward(&h)
    }

    #[allow(dead_code)]
    fn forward(&self, emb: &Tensor) -> Result<Tensor> {
        self.forward_from_silu(&emb.silu()?)
    }
}

fn apply_rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    if anima_cuda_ops::cuda_available() && x.device().is_cuda() && x.dtype() == DType::BF16 {
        return anima_cuda_ops::fused_rmsnorm_bf16(x, weight, eps as f32);
    }
    let orig_dtype = x.dtype();
    let xf = match orig_dtype {
        DType::F32 | DType::F64 => x.clone(),
        _ => x.to_dtype(DType::F32)?,
    };
    let last_dim = xf.rank().saturating_sub(1);
    let norm = (xf.sqr()?.mean_keepdim(last_dim)? + eps)?.sqrt()?;
    let wf = if weight.dtype() != xf.dtype() {
        weight.to_dtype(xf.dtype())?
    } else {
        weight.clone()
    };
    let out = xf.broadcast_div(&norm)?.broadcast_mul(&wf)?;
    if out.dtype() != orig_dtype {
        out.to_dtype(orig_dtype)
    } else {
        Ok(out)
    }
}

#[derive(Debug, Clone)]
enum QkvProj {
    Fused(LinearLayer),
    Separate {
        q: LinearLayer,
        k: LinearLayer,
        v: LinearLayer,
    },
}

#[derive(Debug, Clone)]
struct DiTAttention {
    is_self_attn: bool,
    n_heads: usize,
    head_dim: usize,
    qkv: QkvProj,
    q_norm_w: Tensor,
    k_norm_w: Tensor,
    output_proj: LinearLayer,
}

impl DiTAttention {
    fn new(
        query_dim: usize,
        context_dim: Option<usize>,
        n_heads: usize,
        head_dim: usize,
        vb: VarBuilder,
        quant: Option<&NativeQuantWeights>,
        key_prefix: &str,
    ) -> Result<Self> {
        let is_self_attn = context_dim.is_none();
        let ctx_dim = context_dim.unwrap_or(query_dim);
        let inner_dim = n_heads * head_dim;
        let q_proj = load_linear_layer(
            query_dim,
            inner_dim,
            vb.pp("q_proj"),
            quant,
            &format!("{key_prefix}.q_proj"),
        )?;
        let k_proj = load_linear_layer(
            ctx_dim,
            inner_dim,
            vb.pp("k_proj"),
            quant,
            &format!("{key_prefix}.k_proj"),
        )?;
        let v_proj = load_linear_layer(
            ctx_dim,
            inner_dim,
            vb.pp("v_proj"),
            quant,
            &format!("{key_prefix}.v_proj"),
        )?;
        let qkv = if is_self_attn && std::env::var_os("ANIMA_NO_NVFP4_FUSED_QKV").is_none() {
            match LinearLayer::fuse_three(&q_proj, &k_proj, &v_proj)? {
                Some(fused) => QkvProj::Fused(fused),
                None => QkvProj::Separate {
                    q: q_proj,
                    k: k_proj,
                    v: v_proj,
                },
            }
        } else {
            QkvProj::Separate {
                q: q_proj,
                k: k_proj,
                v: v_proj,
            }
        };
        Ok(Self {
            is_self_attn,
            n_heads,
            head_dim,
            qkv,
            q_norm_w: vb.pp("q_norm").get(head_dim, "weight")?,
            k_norm_w: vb.pp("k_norm").get(head_dim, "weight")?,
            output_proj: load_linear_layer(
                inner_dim,
                query_dim,
                vb.pp("output_proj"),
                quant,
                &format!("{key_prefix}.output_proj"),
            )?,
        })
    }

    fn is_nvfp4_qkv(&self) -> bool {
        match &self.qkv {
            QkvProj::Fused(l) => l.is_nvfp4(),
            QkvProj::Separate { q, k, v } => q.is_nvfp4() && k.is_nvfp4() && v.is_nvfp4(),
        }
    }

    fn is_mxfp8_qkv(&self) -> bool {
        match &self.qkv {
            QkvProj::Fused(l) => l.is_mxfp8(),
            QkvProj::Separate { q, k, v } => q.is_mxfp8() && k.is_mxfp8() && v.is_mxfp8(),
        }
    }

    fn q_nvfp4_parts(&self) -> Option<(&Tensor, &Tensor, f32)> {
        match &self.qkv {
            QkvProj::Separate { q, .. } => q.nvfp4_parts(),
            QkvProj::Fused(_) => None,
        }
    }

    fn q_mxfp8_parts(&self) -> Option<(&Tensor, &Tensor)> {
        match &self.qkv {
            QkvProj::Separate { q, .. } => q.mxfp8_parts(),
            QkvProj::Fused(_) => None,
        }
    }

    fn forward_self_attn_mxfp8_packed(
        &self,
        x: &Tensor,
        mod_sum: &Tensor,
        rope: &(Tensor, Tensor),
        b_sq: (usize, usize),
    ) -> Result<Tensor> {
        let (b, sq) = b_sq;
        let inner = self.n_heads * self.head_dim;
        let scale = (self.head_dim as f64).powf(-0.5) as f32;

        if let QkvProj::Fused(ref qkv_layer) = self.qkv
            && let Some((wqkv, wqkvs)) = qkv_layer.mxfp8_parts()
            && anima_cuda_ops::cuda_available()
            && x.device().is_cuda()
            && x.dtype() == DType::BF16
            && matches!(
                anima_cuda_ops::selected_attn_backend(),
                anima_cuda_ops::AttnBackend::Sage | anima_cuda_ops::AttnBackend::Fa2
            )
            && matches!(self.head_dim, 64 | 128)
            && inner % 8 == 0
        {
            let qkv = anima_cuda_ops::adaln_mxfp8_linear_packed(
                x, mod_sum, wqkv, wqkvs, 1e-6, &[b, sq],
            )?;
            let (cos, sin) = rope;
            let q = anima_cuda_ops::fused_rmsnorm_rope_3d_bshd_bf16(
                &qkv,
                &self.q_norm_w,
                cos,
                sin,
                self.n_heads,
                self.head_dim,
                3 * inner,
                0,
                1e-6,
            )?;
            let k = anima_cuda_ops::fused_rmsnorm_rope_3d_bshd_bf16(
                &qkv,
                &self.k_norm_w,
                cos,
                sin,
                self.n_heads,
                self.head_dim,
                3 * inner,
                inner,
                1e-6,
            )?;
            let out = anima_cuda_ops::attn_bshd_strided_v_auto(
                &q,
                &k,
                &qkv,
                3 * inner,
                2 * inner,
                scale,
                false,
            )?;
            let out = out.reshape((b, sq, inner))?;
            return self.output_proj.forward(&out);
        }

        let sa_in = anima_cuda_ops::fused_adaln_layernorm_packed_bf16(x, mod_sum, 1e-6)?
            .reshape((b, sq, self.n_heads * self.head_dim))?;
        if let Some(fused_out) = self.forward_self_attn_fused_qkv_bshd(&sa_in, rope, (b, sq))? {
            Ok(fused_out)
        } else {
            self.forward_with_prequant(&sa_in, None, None, None, Some(rope), (b, sq))
        }
    }

    fn forward_self_attn_fused_qkv_bshd(
        &self,
        sa_in: &Tensor,
        rope: &(Tensor, Tensor),
        b_sq: (usize, usize),
    ) -> Result<Option<Tensor>> {
        let QkvProj::Fused(ref qkv_layer) = self.qkv else {
            return Ok(None);
        };
        if !anima_cuda_ops::cuda_available()
            || !sa_in.device().is_cuda()
            || sa_in.dtype() != DType::BF16
            || !matches!(
                anima_cuda_ops::selected_attn_backend(),
                anima_cuda_ops::AttnBackend::Sage | anima_cuda_ops::AttnBackend::Fa2
            )
            || !matches!(self.head_dim, 64 | 128)
        {
            return Ok(None);
        }
        let (_b, _sq) = b_sq;
        let inner = self.n_heads * self.head_dim;
        if inner % 8 != 0 {
            return Ok(None);
        }
        let qkv = qkv_layer.forward(sa_in)?; // [B, S, 3*inner]
        let (cos, sin) = rope;
        let q = anima_cuda_ops::fused_rmsnorm_rope_3d_bshd_bf16(
            &qkv,
            &self.q_norm_w,
            cos,
            sin,
            self.n_heads,
            self.head_dim,
            3 * inner,
            0,
            1e-6,
        )?;
        let k = anima_cuda_ops::fused_rmsnorm_rope_3d_bshd_bf16(
            &qkv,
            &self.k_norm_w,
            cos,
            sin,
            self.n_heads,
            self.head_dim,
            3 * inner,
            inner,
            1e-6,
        )?;
        let scale = (self.head_dim as f64).powf(-0.5) as f32;
        let out = anima_cuda_ops::attn_bshd_strided_v_auto(
            &q,
            &k,
            &qkv,
            3 * inner,
            2 * inner,
            scale,
            false,
        )?;
        let out = out.reshape((b_sq.0, b_sq.1, inner))?;
        Ok(Some(self.output_proj.forward(&out)?))
    }

    fn precompute_kv_bshd(&self, ctx: &Tensor) -> Result<(Tensor, Tensor)> {
        let QkvProj::Separate { k: k_proj, v: v_proj, .. } = &self.qkv else {
            candle_core::bail!("precompute_kv_bshd called on fused self-attn QKV layer");
        };
        let (b, sk, _) = ctx.dims3()?;
        let k = k_proj
            .forward(ctx)?
            .reshape((b, sk, self.n_heads, self.head_dim))?;
        let k = apply_rms_norm(&k, &self.k_norm_w, 1e-6)?;
        let v = v_proj
            .forward(ctx)?
            .reshape((b, sk, self.n_heads, self.head_dim))?;
        Ok((k, v))
    }

    fn forward_self_attn_nvfp4_packed(
        &self,
        x: &Tensor,
        mod_sum: &Tensor,
        rope: &(Tensor, Tensor),
        b_sq: (usize, usize),
    ) -> Result<Tensor> {
        let (b, sq) = b_sq;
        let inner = self.n_heads * self.head_dim;
        let scale = (self.head_dim as f64).powf(-0.5) as f32;

        // Fast fused N=6144 QKV GEMM path when NVFP4 Q/K/V weights were unified at load time.
        if let QkvProj::Fused(ref qkv_layer) = self.qkv {
            let (wqkv, wqkvs, s2qkv) = qkv_layer.nvfp4_parts().expect("NVFP4 fused qkv");
            let qkv = anima_cuda_ops::adaln_nvfp4_linear_packed(
                x, mod_sum, wqkv, wqkvs, s2qkv, 1e-6, &[b, sq],
            )?; // [B, S, 3*inner]
            if anima_cuda_ops::cuda_available()
                && x.device().is_cuda()
                && x.dtype() == DType::BF16
                && matches!(
                    anima_cuda_ops::selected_attn_backend(),
                    anima_cuda_ops::AttnBackend::Sage | anima_cuda_ops::AttnBackend::Fa2
                )
                && matches!(self.head_dim, 64 | 128)
                && inner % 8 == 0
            {
                let (cos, sin) = rope;
                let q = anima_cuda_ops::fused_rmsnorm_rope_3d_bshd_bf16(
                    &qkv,
                    &self.q_norm_w,
                    cos,
                    sin,
                    self.n_heads,
                    self.head_dim,
                    3 * inner,
                    0,
                    1e-6,
                )?;
                let k = anima_cuda_ops::fused_rmsnorm_rope_3d_bshd_bf16(
                    &qkv,
                    &self.k_norm_w,
                    cos,
                    sin,
                    self.n_heads,
                    self.head_dim,
                    3 * inner,
                    inner,
                    1e-6,
                )?;
                let out = anima_cuda_ops::attn_bshd_strided_v_auto(
                    &q,
                    &k,
                    &qkv,
                    3 * inner,
                    2 * inner,
                    scale,
                    false,
                )?;
                let out = out.reshape((b, sq, inner))?;
                return self.output_proj.forward(&out);
            }
            let q_bshd = qkv
                .narrow(2, 0, inner)?
                .contiguous()?
                .reshape((b, sq, self.n_heads, self.head_dim))?;
            let k_bshd = qkv
                .narrow(2, inner, inner)?
                .contiguous()?
                .reshape((b, sq, self.n_heads, self.head_dim))?;
            let v_bshd = qkv
                .narrow(2, 2 * inner, inner)?
                .contiguous()?
                .reshape((b, sq, self.n_heads, self.head_dim))?;
            let v = v_bshd.transpose(1, 2)?.contiguous()?;
            let mut q = apply_rms_norm(&q_bshd, &self.q_norm_w, 1e-6)?
                .transpose(1, 2)?
                .contiguous()?;
            let mut k = apply_rms_norm(&k_bshd, &self.k_norm_w, 1e-6)?
                .transpose(1, 2)?
                .contiguous()?;
            let (cos, sin) = rope;
            q = apply_split_half_rope(&q, cos, sin)?;
            k = apply_split_half_rope(&k, cos, sin)?;
            let out = if anima_cuda_ops::supports_flash_attn(&q) {
                anima_cuda_ops::flash_attn_bf16(&q, &k, &v, scale, false)?
            } else {
                let attn = (q.matmul(&k.transpose(2, 3)?)? * (scale as f64))?;
                let attn = candle_nn::ops::softmax_last_dim(&attn)?;
                attn.matmul(&v)?
            };
            let out = out.transpose(1, 2)?.contiguous()?.reshape((b, sq, inner))?;
            return self.output_proj.forward(&out);
        }

        let QkvProj::Separate {
            q: q_proj,
            k: k_proj,
            v: v_proj,
        } = &self.qkv
        else {
            unreachable!()
        };
        let (wq, wqs, s2q) = q_proj.nvfp4_parts().expect("NVFP4 q_proj");
        let (wk, wks, s2k) = k_proj.nvfp4_parts().expect("NVFP4 k_proj");
        let (wv, wvs, s2v) = v_proj.nvfp4_parts().expect("NVFP4 v_proj");
        let (q_lin, k_lin, v_lin) = anima_cuda_ops::adaln_nvfp4_qkv_packed(
            x, mod_sum, wq, wqs, s2q, wk, wks, s2k, wv, wvs, s2v, 1e-6, b, sq,
        )?;
        let q_bshd = q_lin.reshape((b, sq, self.n_heads, self.head_dim))?;
        let k_bshd = k_lin.reshape((b, sq, self.n_heads, self.head_dim))?;
        let v_bshd = v_lin.reshape((b, sq, self.n_heads, self.head_dim))?;
        if anima_cuda_ops::supports_flash_attn_bshd(&q_bshd) {
            let (cos, sin) = rope;
            let q = anima_cuda_ops::fused_rmsnorm_rope_3d_bshd_bf16(
                &q_bshd,
                &self.q_norm_w,
                cos,
                sin,
                self.n_heads,
                self.head_dim,
                inner,
                0,
                1e-6,
            )?;
            let k = anima_cuda_ops::fused_rmsnorm_rope_3d_bshd_bf16(
                &k_bshd,
                &self.k_norm_w,
                cos,
                sin,
                self.n_heads,
                self.head_dim,
                inner,
                0,
                1e-6,
            )?;
            let out = anima_cuda_ops::attn_bshd_auto(&q, &k, &v_bshd, scale, false)?;
            let out = out.reshape((b, sq, inner))?;
            return self.output_proj.forward(&out);
        }
        let v = v_bshd.transpose(1, 2)?.contiguous()?;
        let mut q = apply_rms_norm(&q_bshd, &self.q_norm_w, 1e-6)?
            .transpose(1, 2)?
            .contiguous()?;
        let mut k = apply_rms_norm(&k_bshd, &self.k_norm_w, 1e-6)?
            .transpose(1, 2)?
            .contiguous()?;
        let (cos, sin) = rope;
        q = apply_split_half_rope(&q, cos, sin)?;
        k = apply_split_half_rope(&k, cos, sin)?;
        let out = if anima_cuda_ops::supports_flash_attn(&q) {
            anima_cuda_ops::flash_attn_bf16(&q, &k, &v, scale, false)?
        } else {
            let attn = (q.matmul(&k.transpose(2, 3)?)? * (scale as f64))?;
            let attn = candle_nn::ops::softmax_last_dim(&attn)?;
            attn.matmul(&v)?
        };
        let out = out.transpose(1, 2)?.contiguous()?.reshape((b, sq, inner))?;
        self.output_proj.forward(&out)
    }

    fn forward_with_prequant(
        &self,
        x: &Tensor,
        q_override: Option<Tensor>,
        context: Option<&Tensor>,
        cached_kv: Option<&(Tensor, Tensor)>,
        rope: Option<&(Tensor, Tensor)>,
        b_sq: (usize, usize),
    ) -> Result<Tensor> {
        let (b, sq) = b_sq;
        let sk = cached_kv
            .map(|(k, _)| k.dims()[1])
            .or_else(|| context.map(|c| c.dims()[1]))
            .unwrap_or(sq);
        let inner = self.n_heads * self.head_dim;

        let ctx = context.unwrap_or(x);
        let (q, fused_kv): (Tensor, Option<(Tensor, Tensor)>) = match (&self.qkv, q_override) {
            (QkvProj::Fused(qkv_layer), None) if cached_kv.is_none() => {
                let qkv = qkv_layer.forward(x)?;
                let q = qkv
                    .narrow(2, 0, inner)?
                    .contiguous()?
                    .reshape((b, sq, self.n_heads, self.head_dim))?;
                let k = qkv
                    .narrow(2, inner, inner)?
                    .contiguous()?
                    .reshape((b, sk, self.n_heads, self.head_dim))?;
                let v = qkv
                    .narrow(2, 2 * inner, inner)?
                    .contiguous()?
                    .reshape((b, sk, self.n_heads, self.head_dim))?;
                (q, Some((k, v)))
            }
            (_, Some(q_pre)) => (q_pre.reshape((b, sq, self.n_heads, self.head_dim))?, None),
            (QkvProj::Separate { q: q_proj, .. }, None) => (
                q_proj
                    .forward(x)?
                    .reshape((b, sq, self.n_heads, self.head_dim))?,
                None,
            ),
            (QkvProj::Fused(_), None) => {
                candle_core::bail!("fused QKV layer cannot be used with cached_kv")
            }
        };

        let scale = (self.head_dim as f64).powf(-0.5);

        // Zero-transpose [B, S, H, D] fast path for Official FlashAttention-2 / Sage2++ on CUDA BF16.
        if anima_cuda_ops::supports_flash_attn_bshd(&q) {
            let (q, k, v) = if let Some((k_normed, v_bshd)) = cached_kv
                && !self.is_self_attn
            {
                let qn = apply_rms_norm(&q, &self.q_norm_w, 1e-6)?;
                (qn, k_normed.clone(), v_bshd.clone())
            } else {
                let (k, v) = match fused_kv {
                    Some((fk, fv)) => (fk, fv),
                    None => match &self.qkv {
                        QkvProj::Separate {
                            k: k_proj,
                            v: v_proj,
                            ..
                        } => (
                            k_proj
                                .forward(ctx)?
                                .reshape((b, sk, self.n_heads, self.head_dim))?,
                            v_proj
                                .forward(ctx)?
                                .reshape((b, sk, self.n_heads, self.head_dim))?,
                        ),
                        QkvProj::Fused(_) => unreachable!(),
                    },
                };
                let (qn, kn) = if self.is_self_attn
                    && let Some((cos, sin)) = rope
                {
                    (
                        anima_cuda_ops::fused_rmsnorm_rope_3d_bshd_bf16(
                            &q,
                            &self.q_norm_w,
                            cos,
                            sin,
                            self.n_heads,
                            self.head_dim,
                            inner,
                            0,
                            1e-6,
                        )?,
                        anima_cuda_ops::fused_rmsnorm_rope_3d_bshd_bf16(
                            &k,
                            &self.k_norm_w,
                            cos,
                            sin,
                            self.n_heads,
                            self.head_dim,
                            inner,
                            0,
                            1e-6,
                        )?,
                    )
                } else {
                    (
                        apply_rms_norm(&q, &self.q_norm_w, 1e-6)?,
                        apply_rms_norm(&k, &self.k_norm_w, 1e-6)?,
                    )
                };
                (qn, kn, v)
            };
            let out = anima_cuda_ops::attn_bshd_auto(&q, &k, &v, scale as f32, false)?;
            let out = out.reshape((b, sq, inner))?;
            return self.output_proj.forward(&out);
        }

        let (k_normed, v_bshd) = if let Some((ck, cv)) = cached_kv
            && !self.is_self_attn
        {
            (ck.clone(), cv.clone())
        } else {
            let (k, v) = match fused_kv {
                Some((fk, fv)) => (fk, fv),
                None => match &self.qkv {
                    QkvProj::Separate {
                        k: k_proj,
                        v: v_proj,
                        ..
                    } => (
                        k_proj
                            .forward(ctx)?
                            .reshape((b, sk, self.n_heads, self.head_dim))?,
                        v_proj
                            .forward(ctx)?
                            .reshape((b, sk, self.n_heads, self.head_dim))?,
                    ),
                    QkvProj::Fused(_) => unreachable!(),
                },
            };
            (apply_rms_norm(&k, &self.k_norm_w, 1e-6)?, v)
        };

        let v = v_bshd.transpose(1, 2)?.contiguous()?;
        let mut q = apply_rms_norm(&q, &self.q_norm_w, 1e-6)?
            .transpose(1, 2)?
            .contiguous()?;
        let mut k = k_normed.transpose(1, 2)?.contiguous()?;

        if self.is_self_attn
            && let Some((cos, sin)) = rope
        {
            q = apply_split_half_rope(&q, cos, sin)?;
            k = apply_split_half_rope(&k, cos, sin)?;
        }

        let out = if anima_cuda_ops::supports_flash_attn(&q) {
            anima_cuda_ops::flash_attn_bf16(&q, &k, &v, scale as f32, false)?
        } else {
            let attn = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
            let attn = candle_nn::ops::softmax_last_dim(&attn)?;
            attn.matmul(&v)?
        };
        let out = out
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, sq, self.n_heads * self.head_dim))?;
        self.output_proj.forward(&out)
    }
}

#[derive(Debug, Clone)]
struct GPT2FeedForward {
    layer1: LinearLayer,
    layer2: LinearLayer,
}

impl GPT2FeedForward {
    fn new(
        d_model: usize,
        d_ff: usize,
        vb: VarBuilder,
        quant: Option<&NativeQuantWeights>,
        key_prefix: &str,
    ) -> Result<Self> {
        Ok(Self {
            layer1: load_linear_layer(
                d_model,
                d_ff,
                vb.pp("layer1"),
                quant,
                &format!("{key_prefix}.layer1"),
            )?,
            layer2: load_linear_layer(
                d_ff,
                d_model,
                vb.pp("layer2"),
                quant,
                &format!("{key_prefix}.layer2"),
            )?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.layer1.forward(x)?.gelu_erf()?;
        self.layer2.forward(&h)
    }
}

#[derive(Debug, Clone)]
struct DiTBlock {
    norm_self_attn: LayerNormNoAffine,
    self_attn: DiTAttention,
    norm_cross_attn: LayerNormNoAffine,
    cross_attn: DiTAttention,
    norm_mlp: LayerNormNoAffine,
    mlp: GPT2FeedForward,
    adaln_self_attn: AdalnLoraModulation,
    adaln_cross_attn: AdalnLoraModulation,
    adaln_mlp: AdalnLoraModulation,
    hidden_size: usize,
}

impl DiTBlock {
    fn new(
        cfg: &AnimaConfig,
        vb: VarBuilder,
        quant: Option<&NativeQuantWeights>,
        block_key: &str,
    ) -> Result<Self> {
        let d = cfg.model_channels;
        let head_dim = d / cfg.num_heads;
        let d_ff = (d as f64 * cfg.mlp_ratio) as usize;
        Ok(Self {
            norm_self_attn: LayerNormNoAffine::new(1e-6),
            self_attn: DiTAttention::new(
                d,
                None,
                cfg.num_heads,
                head_dim,
                vb.pp("self_attn"),
                quant,
                &format!("{block_key}.self_attn"),
            )?,
            norm_cross_attn: LayerNormNoAffine::new(1e-6),
            cross_attn: DiTAttention::new(
                d,
                Some(cfg.crossattn_emb_channels),
                cfg.num_heads,
                head_dim,
                vb.pp("cross_attn"),
                quant,
                &format!("{block_key}.cross_attn"),
            )?,
            norm_mlp: LayerNormNoAffine::new(1e-6),
            mlp: GPT2FeedForward::new(d, d_ff, vb.pp("mlp"), quant, &format!("{block_key}.mlp"))?,
            adaln_self_attn: AdalnLoraModulation::new(
                d,
                cfg.adaln_lora_dim,
                3,
                vb.pp("adaln_modulation_self_attn"),
                quant,
                &format!("{block_key}.adaln_modulation_self_attn"),
            )?,
            adaln_cross_attn: AdalnLoraModulation::new(
                d,
                cfg.adaln_lora_dim,
                3,
                vb.pp("adaln_modulation_cross_attn"),
                quant,
                &format!("{block_key}.adaln_modulation_cross_attn"),
            )?,
            adaln_mlp: AdalnLoraModulation::new(
                d,
                cfg.adaln_lora_dim,
                3,
                vb.pp("adaln_modulation_mlp"),
                quant,
                &format!("{block_key}.adaln_modulation_mlp"),
            )?,
            hidden_size: d,
        })
    }

    fn split_mod_2d(&self, raw: &Tensor, adaln_lora: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let sum = raw.broadcast_add(adaln_lora)?;
        let (b, t, _) = sum.dims3()?;
        let d = self.hidden_size;
        let shift = sum.narrow(2, 0, d)?.reshape((b * t, d))?.contiguous()?;
        let scale = sum.narrow(2, d, d)?.reshape((b * t, d))?.contiguous()?;
        let gate = sum.narrow(2, 2 * d, d)?.reshape((b * t, d))?.contiguous()?;
        Ok((shift, scale, gate))
    }

    fn modulate(norm: &LayerNormNoAffine, x: &Tensor, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
        let ones_plus_scale = (scale + 1.0)?;
        norm.forward(x)?
            .broadcast_mul(&ones_plus_scale)?
            .broadcast_add(shift)
    }

    fn forward(
        &self,
        mut x: Tensor,
        emb_silu: &Tensor,
        adaln_lora: &Tensor,
        crossattn_emb: &Tensor,
        cached_cross_kv: Option<&(Tensor, Tensor)>,
        rope: &(Tensor, Tensor),
    ) -> Result<Tensor> {
        let (b, t, h, w, d) = x.dims5()?;
        let sq = t * h * w;
        let residual_dtype = x.dtype();
        let compute_dtype = emb_silu.dtype();
        let use_cuda_fused = anima_cuda_ops::cuda_available()
            && x.device().is_cuda()
            && x.dtype() == DType::BF16
            && compute_dtype == DType::BF16
            && residual_dtype == DType::BF16;

        if use_cuda_fused {
            // 1. Self-Attention (zero-copy packed modulation stride = 3*D)
            let mod_sa = self
                .adaln_self_attn
                .forward_from_silu(emb_silu)?
                .broadcast_add(adaln_lora)?
                .reshape((b * t, 3 * d))?;
            let sa_out = if self.self_attn.is_nvfp4_qkv() {
                self.self_attn
                    .forward_self_attn_nvfp4_packed(&x, &mod_sa, rope, (b, sq))?
                    .reshape((b, t, h, w, d))?
            } else if self.self_attn.is_mxfp8_qkv() && d == 2048 {
                self.self_attn
                    .forward_self_attn_mxfp8_packed(&x, &mod_sa, rope, (b, sq))?
                    .reshape((b, t, h, w, d))?
            } else {
                let sa_in = anima_cuda_ops::fused_adaln_layernorm_packed_bf16(&x, &mod_sa, 1e-6)?
                    .reshape((b, sq, d))?;
                if let Some(fused_out) =
                    self.self_attn
                        .forward_self_attn_fused_qkv_bshd(&sa_in, rope, (b, sq))?
                {
                    fused_out.reshape((b, t, h, w, d))?
                } else {
                    self.self_attn
                        .forward_with_prequant(&sa_in, None, None, None, Some(rope), (b, sq))?
                        .reshape((b, t, h, w, d))?
                }
            };

            // 2. Fused SA ResidualGate + CA AdaLN -> Cross-Attention
            let mod_ca = self
                .adaln_cross_attn
                .forward_from_silu(emb_silu)?
                .broadcast_add(adaln_lora)?
                .reshape((b * t, 3 * d))?;
            let (x_after_sa, ca_out) = if let Some((wq, wqs, s2q)) = self.cross_attn.q_nvfp4_parts() {
                let (x_new, q_pre) = anima_cuda_ops::residual_gate_adaln_nvfp4_linear_packed(
                    &x, &sa_out, &mod_sa, &mod_ca, wq, wqs, s2q, 1e-6, &[b, sq],
                )?;
                let out = self
                    .cross_attn
                    .forward_with_prequant(
                        &x_new,
                        Some(q_pre),
                        Some(crossattn_emb),
                        cached_cross_kv,
                        None,
                        (b, sq),
                    )?
                    .reshape((b, t, h, w, d))?;
                (x_new, out)
            } else if let Some((wq, wqs)) = self.cross_attn.q_mxfp8_parts()
                && d == 2048
            {
                let (x_new, q_pre) = anima_cuda_ops::residual_gate_adaln_mxfp8_linear_packed(
                    &x, &sa_out, &mod_sa, &mod_ca, wq, wqs, 1e-6, &[b, sq],
                )?;
                let out = self
                    .cross_attn
                    .forward_with_prequant(
                        &x_new,
                        Some(q_pre),
                        Some(crossattn_emb),
                        cached_cross_kv,
                        None,
                        (b, sq),
                    )?
                    .reshape((b, t, h, w, d))?;
                (x_new, out)
            } else {
                let (x_new, ca_in) = anima_cuda_ops::residual_gate_adaln_layernorm_packed_bf16(
                    &x, &sa_out, &mod_sa, &mod_ca, 1e-6,
                )?;
                let ca_in = ca_in.reshape((b, sq, d))?;
                let out = self
                    .cross_attn
                    .forward_with_prequant(
                        &ca_in,
                        None,
                        Some(crossattn_emb),
                        cached_cross_kv,
                        None,
                        (b, sq),
                    )?
                    .reshape((b, t, h, w, d))?;
                (x_new, out)
            };
            x = x_after_sa;

            // 3. Fused CA ResidualGate + MLP AdaLN -> MLP (layer1 -> fused GELU -> layer2)
            let mod_mlp = self
                .adaln_mlp
                .forward_from_silu(emb_silu)?
                .broadcast_add(adaln_lora)?
                .reshape((b * t, 3 * d))?;
            let (x_after_ca, mlp_out) = if let Some((w1, w1s, s2_1)) = self.mlp.layer1.nvfp4_parts() {
                let (x_new, h_pre) = anima_cuda_ops::residual_gate_adaln_nvfp4_linear_packed(
                    &x,
                    &ca_out,
                    &mod_ca,
                    &mod_mlp,
                    w1,
                    w1s,
                    s2_1,
                    1e-6,
                    &[b, t, h, w],
                )?;
                let out = self.mlp.layer2.forward_after_gelu(&h_pre)?;
                (x_new, out)
            } else if let Some((w1, w1s)) = self.mlp.layer1.mxfp8_parts()
                && d == 2048
            {
                let (x_new, h_pre) = anima_cuda_ops::residual_gate_adaln_mxfp8_linear_packed(
                    &x,
                    &ca_out,
                    &mod_ca,
                    &mod_mlp,
                    w1,
                    w1s,
                    1e-6,
                    &[b, t, h, w],
                )?;
                let out = self.mlp.layer2.forward_after_gelu(&h_pre)?;
                (x_new, out)
            } else {
                let (x_new, mlp_in) = anima_cuda_ops::residual_gate_adaln_layernorm_packed_bf16(
                    &x, &ca_out, &mod_ca, &mod_mlp, 1e-6,
                )?;
                let out = self.mlp.forward(&mlp_in)?;
                (x_new, out)
            };
            return anima_cuda_ops::fused_residual_gate_packed_bf16(&x_after_ca, &mlp_out, &mod_mlp);
        }

        // Non-CUDA fallback path
        let (shift_sa, scale_sa, gate_sa) =
            self.split_mod_2d(&self.adaln_self_attn.forward_from_silu(emb_silu)?, adaln_lora)?;
        let s5 = shift_sa.reshape((b, t, 1, 1, d))?;
        let c5 = scale_sa.reshape((b, t, 1, 1, d))?;
        let sa_in = Self::modulate(&self.norm_self_attn, &x, &c5, &s5)?
            .to_dtype(compute_dtype)?
            .reshape((b, sq, d))?;
        let sa_out = self
            .self_attn
            .forward_with_prequant(&sa_in, None, None, None, Some(rope), (b, sq))?
            .reshape((b, t, h, w, d))?
            .to_dtype(residual_dtype)?;
        let g5 = gate_sa.reshape((b, t, 1, 1, d))?.to_dtype(residual_dtype)?;
        x = x.broadcast_add(&sa_out.broadcast_mul(&g5)?)?;

        let (shift_ca, scale_ca, gate_ca) =
            self.split_mod_2d(&self.adaln_cross_attn.forward_from_silu(emb_silu)?, adaln_lora)?;
        let s5 = shift_ca.reshape((b, t, 1, 1, d))?;
        let c5 = scale_ca.reshape((b, t, 1, 1, d))?;
        let ca_in = Self::modulate(&self.norm_cross_attn, &x, &c5, &s5)?
            .to_dtype(compute_dtype)?
            .reshape((b, sq, d))?;
        let ca_out = self
            .cross_attn
            .forward_with_prequant(&ca_in, None, Some(crossattn_emb), cached_cross_kv, None, (b, sq))?
            .reshape((b, t, h, w, d))?
            .to_dtype(residual_dtype)?;
        let g5 = gate_ca.reshape((b, t, 1, 1, d))?.to_dtype(residual_dtype)?;
        x = x.broadcast_add(&ca_out.broadcast_mul(&g5)?)?;

        let (shift_mlp, scale_mlp, gate_mlp) =
            self.split_mod_2d(&self.adaln_mlp.forward_from_silu(emb_silu)?, adaln_lora)?;
        let s5 = shift_mlp.reshape((b, t, 1, 1, d))?;
        let c5 = scale_mlp.reshape((b, t, 1, 1, d))?;
        let mlp_in = Self::modulate(&self.norm_mlp, &x, &c5, &s5)?.to_dtype(compute_dtype)?;
        let mlp_out = self.mlp.forward(&mlp_in)?.to_dtype(residual_dtype)?;
        let g5 = gate_mlp.reshape((b, t, 1, 1, d))?.to_dtype(residual_dtype)?;
        x.broadcast_add(&mlp_out.broadcast_mul(&g5)?)
    }
}

#[derive(Debug, Clone)]
struct FinalLayer {
    layer_norm: LayerNormNoAffine,
    adaln_modulation: AdalnLoraModulation,
    linear: Linear,
    hidden_size: usize,
}

impl FinalLayer {
    fn new(cfg: &AnimaConfig, vb: VarBuilder) -> Result<Self> {
        let d = cfg.model_channels;
        let out_dim = cfg.patch_spatial * cfg.patch_spatial * cfg.patch_temporal * cfg.out_channels;
        Ok(Self {
            layer_norm: LayerNormNoAffine::new(1e-6),
            adaln_modulation: AdalnLoraModulation::new(
                d,
                cfg.adaln_lora_dim,
                2,
                vb.pp("adaln_modulation"),
                None,
                "",
            )?,
            linear: linear_no_bias(d, out_dim, vb.pp("linear"))?,
            hidden_size: d,
        })
    }

    fn forward(&self, x: &Tensor, emb_silu: &Tensor, adaln_lora: &Tensor) -> Result<Tensor> {
        let d = self.hidden_size;
        let lora_2d = adaln_lora.narrow(2, 0, 2 * d)?;
        let sum = self
            .adaln_modulation
            .forward_from_silu(emb_silu)?
            .broadcast_add(&lora_2d)?;
        let (b, t, _) = sum.dims3()?;
        let modulated = if anima_cuda_ops::cuda_available()
            && x.device().is_cuda()
            && x.dtype() == DType::BF16
        {
            let mod_2d = sum.reshape((b * t, 2 * d))?;
            anima_cuda_ops::fused_adaln_layernorm_packed_bf16(x, &mod_2d, 1e-6)?
        } else {
            let shift = sum.narrow(2, 0, d)?.unsqueeze(2)?.unsqueeze(3)?;
            let scale = sum.narrow(2, d, d)?.unsqueeze(2)?.unsqueeze(3)?;
            self.layer_norm
                .forward(x)?
                .broadcast_mul(&(scale + 1.0)?)?
                .broadcast_add(&shift)?
        };
        apply_linear_nd(&self.linear, &modulated)
    }
}

/// Precomputed per-run GPU constants reused across every denoising step
/// (required for zero-allocation CUDA Graph capture & replay).
#[derive(Debug, Clone)]
pub struct DiTRunCache {
    pub rope: (Tensor, Tensor),
    pub padding_mask: Option<Tensor>,
    pub sin_freqs: Tensor,
    pub cross_kv: Vec<(Tensor, Tensor)>,
}

impl DiTRunCache {
    /// Derive a `B=1` run cache by slicing batch index 0 from a `B=2` cache
    /// (shares `rope` and `sin_freqs` with zero extra VRAM).
    pub fn slice_batch0(&self) -> Result<Self> {
        let padding_mask = match &self.padding_mask {
            Some(m) => Some(m.narrow(0, 0, 1)?.contiguous()?),
            None => None,
        };
        let mut cross_kv = Vec::with_capacity(self.cross_kv.len());
        for (k, v) in &self.cross_kv {
            cross_kv.push((
                k.narrow(0, 0, 1)?.contiguous()?,
                v.narrow(0, 0, 1)?.contiguous()?,
            ));
        }
        Ok(Self {
            rope: self.rope.clone(),
            padding_mask,
            sin_freqs: self.sin_freqs.clone(),
            cross_kv,
        })
    }
}

impl AdalnLoraModulation {
    fn estimated_bytes(&self) -> usize {
        self.linear_1.estimated_bytes() + self.linear_2.estimated_bytes()
    }

    fn move_to_device(&mut self, device: &Device) -> Result<()> {
        self.linear_1.move_to_device(device)?;
        self.linear_2.move_to_device(device)
    }

    fn pin_cpu_tensors(&self, out: &mut Vec<std::sync::Arc<anima_cuda_ops::PinnedHostGuard>>) {
        self.linear_1.pin_cpu_tensors(out);
        self.linear_2.pin_cpu_tensors(out);
    }

    fn clone_to_gpu_async(&self, gpu: &Device) -> Result<Self> {
        Ok(Self {
            linear_1: self.linear_1.clone_to_gpu_async(gpu)?,
            linear_2: self.linear_2.clone_to_gpu_async(gpu)?,
        })
    }
}

impl DiTAttention {
    fn estimated_bytes(&self) -> usize {
        let qkv_b = match &self.qkv {
            QkvProj::Fused(l) => l.estimated_bytes(),
            QkvProj::Separate { q, k, v } => {
                q.estimated_bytes() + k.estimated_bytes() + v.estimated_bytes()
            }
        };
        qkv_b
            + self.output_proj.estimated_bytes()
            + self.q_norm_w.elem_count() * self.q_norm_w.dtype().size_in_bytes()
            + self.k_norm_w.elem_count() * self.k_norm_w.dtype().size_in_bytes()
    }

    fn move_to_device(&mut self, device: &Device) -> Result<()> {
        match &mut self.qkv {
            QkvProj::Fused(l) => l.move_to_device(device)?,
            QkvProj::Separate { q, k, v } => {
                q.move_to_device(device)?;
                k.move_to_device(device)?;
                v.move_to_device(device)?;
            }
        }
        self.q_norm_w = self.q_norm_w.to_device(device)?;
        self.k_norm_w = self.k_norm_w.to_device(device)?;
        self.output_proj.move_to_device(device)
    }

    fn clone_to_device(&self, device: &Device) -> Result<Self> {
        let qkv = match &self.qkv {
            QkvProj::Fused(l) => QkvProj::Fused(l.clone_to_device(device)?),
            QkvProj::Separate { q, k, v } => QkvProj::Separate {
                q: q.clone_to_device(device)?,
                k: k.clone_to_device(device)?,
                v: v.clone_to_device(device)?,
            },
        };
        Ok(Self {
            is_self_attn: self.is_self_attn,
            n_heads: self.n_heads,
            head_dim: self.head_dim,
            qkv,
            q_norm_w: self.q_norm_w.to_device(device)?,
            k_norm_w: self.k_norm_w.to_device(device)?,
            output_proj: self.output_proj.clone_to_device(device)?,
        })
    }

    fn pin_cpu_tensors(&self, out: &mut Vec<std::sync::Arc<anima_cuda_ops::PinnedHostGuard>>) {
        match &self.qkv {
            QkvProj::Fused(l) => l.pin_cpu_tensors(out),
            QkvProj::Separate { q, k, v } => {
                q.pin_cpu_tensors(out);
                k.pin_cpu_tensors(out);
                v.pin_cpu_tensors(out);
            }
        }
        if let Some(g) = anima_cuda_ops::pin_cpu_tensor(&self.q_norm_w) {
            out.push(std::sync::Arc::new(g));
        }
        if let Some(g) = anima_cuda_ops::pin_cpu_tensor(&self.k_norm_w) {
            out.push(std::sync::Arc::new(g));
        }
        self.output_proj.pin_cpu_tensors(out);
    }

    fn clone_to_gpu_async(&self, gpu: &Device) -> Result<Self> {
        let qkv = match &self.qkv {
            QkvProj::Fused(l) => QkvProj::Fused(l.clone_to_gpu_async(gpu)?),
            QkvProj::Separate { q, k, v } => QkvProj::Separate {
                q: q.clone_to_gpu_async(gpu)?,
                k: k.clone_to_gpu_async(gpu)?,
                v: v.clone_to_gpu_async(gpu)?,
            },
        };
        Ok(Self {
            is_self_attn: self.is_self_attn,
            n_heads: self.n_heads,
            head_dim: self.head_dim,
            qkv,
            q_norm_w: anima_cuda_ops::copy_h2d_async_tensor(&self.q_norm_w, gpu)?,
            k_norm_w: anima_cuda_ops::copy_h2d_async_tensor(&self.k_norm_w, gpu)?,
            output_proj: self.output_proj.clone_to_gpu_async(gpu)?,
        })
    }
}

impl GPT2FeedForward {
    fn estimated_bytes(&self) -> usize {
        self.layer1.estimated_bytes() + self.layer2.estimated_bytes()
    }

    fn move_to_device(&mut self, device: &Device) -> Result<()> {
        self.layer1.move_to_device(device)?;
        self.layer2.move_to_device(device)
    }

    fn pin_cpu_tensors(&self, out: &mut Vec<std::sync::Arc<anima_cuda_ops::PinnedHostGuard>>) {
        self.layer1.pin_cpu_tensors(out);
        self.layer2.pin_cpu_tensors(out);
    }

    fn clone_to_gpu_async(&self, gpu: &Device) -> Result<Self> {
        Ok(Self {
            layer1: self.layer1.clone_to_gpu_async(gpu)?,
            layer2: self.layer2.clone_to_gpu_async(gpu)?,
        })
    }
}

impl DiTBlock {
    fn estimated_bytes(&self) -> usize {
        self.self_attn.estimated_bytes()
            + self.cross_attn.estimated_bytes()
            + self.mlp.estimated_bytes()
            + self.adaln_self_attn.estimated_bytes()
            + self.adaln_cross_attn.estimated_bytes()
            + self.adaln_mlp.estimated_bytes()
    }

    fn move_to_device(&mut self, device: &Device) -> Result<()> {
        self.self_attn.move_to_device(device)?;
        self.cross_attn.move_to_device(device)?;
        self.mlp.move_to_device(device)?;
        self.adaln_self_attn.move_to_device(device)?;
        self.adaln_cross_attn.move_to_device(device)?;
        self.adaln_mlp.move_to_device(device)
    }

    fn pin_cpu_tensors(&self, out: &mut Vec<std::sync::Arc<anima_cuda_ops::PinnedHostGuard>>) {
        self.self_attn.pin_cpu_tensors(out);
        self.cross_attn.pin_cpu_tensors(out);
        self.mlp.pin_cpu_tensors(out);
        self.adaln_self_attn.pin_cpu_tensors(out);
        self.adaln_cross_attn.pin_cpu_tensors(out);
        self.adaln_mlp.pin_cpu_tensors(out);
    }

    fn clone_to_gpu_async(&self, gpu: &Device) -> Result<Self> {
        Ok(Self {
            norm_self_attn: self.norm_self_attn.clone(),
            self_attn: self.self_attn.clone_to_gpu_async(gpu)?,
            norm_cross_attn: self.norm_cross_attn.clone(),
            cross_attn: self.cross_attn.clone_to_gpu_async(gpu)?,
            norm_mlp: self.norm_mlp.clone(),
            mlp: self.mlp.clone_to_gpu_async(gpu)?,
            adaln_self_attn: self.adaln_self_attn.clone_to_gpu_async(gpu)?,
            adaln_cross_attn: self.adaln_cross_attn.clone_to_gpu_async(gpu)?,
            adaln_mlp: self.adaln_mlp.clone_to_gpu_async(gpu)?,
            hidden_size: self.hidden_size,
        })
    }
}

/// Candle port of `Anima(MiniTrainDIT)` from ComfyUI.
#[derive(Debug, Clone)]
pub struct AnimaDiT {
    cfg: AnimaConfig,
    x_embedder: Linear,
    t_embedder: TimestepEmbedding,
    t_embedding_norm: RmsNorm,
    pos_embedder: VideoRopePosition3DEmb,
    // NOTE: Must be declared before `blocks` so Rust unregisters pinned host memory
    // before dropping CPU block tensor storages.
    pinned_regs: Vec<std::sync::Arc<anima_cuda_ops::PinnedHostGuard>>,
    blocks: Vec<DiTBlock>,
    final_layer: FinalLayer,
    llm_adapter: LLMAdapter,
    resident_blocks: usize,
    compute_device: Device,
}

impl AnimaDiT {
    pub fn new(cfg: AnimaConfig, vb: VarBuilder) -> Result<Self> {
        Self::new_with_quant(cfg, vb, None, None, "", None)
    }

    pub fn new_with_quant(
        cfg: AnimaConfig,
        vb: VarBuilder,
        vb_cpu: Option<VarBuilder>,
        quant: Option<&NativeQuantWeights>,
        raw_prefix: &str,
        resident_blocks: Option<usize>,
    ) -> Result<Self> {
        let in_ch = cfg.in_channels + usize::from(cfg.concat_padding_mask);
        let patch_dim = in_ch * cfg.patch_spatial * cfg.patch_spatial * cfg.patch_temporal;
        let head_dim = cfg.model_channels / cfg.num_heads;

        let x_embedder = linear_no_bias(patch_dim, cfg.model_channels, vb.pp("x_embedder.proj.1"))?;
        let t_embedder = TimestepEmbedding::new(cfg.model_channels, vb.pp("t_embedder.1"))?;
        let t_embedding_norm = rms_norm(cfg.model_channels, 1e-6, vb.pp("t_embedding_norm"))?;

        let pos_embedder = VideoRopePosition3DEmb::new(
            head_dim,
            cfg.rope_h_extrapolation_ratio,
            cfg.rope_w_extrapolation_ratio,
            cfg.rope_t_extrapolation_ratio,
            cfg.rope_enable_fps_modulation,
        );

        let keep = resident_blocks
            .map(|k| k.max(1).min(cfg.num_blocks))
            .unwrap_or(cfg.num_blocks);

        let mut blocks = Vec::with_capacity(cfg.num_blocks);
        for i in 0..cfg.num_blocks {
            let block_key = format!("{raw_prefix}blocks.{i}");
            let b_vb = if i >= keep
                && let Some(ref vc) = vb_cpu
            {
                vc.pp(format!("blocks.{i}"))
            } else {
                vb.pp(format!("blocks.{i}"))
            };
            blocks.push(DiTBlock::new(&cfg, b_vb, quant, &block_key)?);
        }

        let final_layer = FinalLayer::new(&cfg, vb.pp("final_layer"))?;
        let llm_adapter = LLMAdapter::new(cfg.adapter.clone(), vb.pp("llm_adapter"))?;
        let compute_device = vb.device().clone();
        let mut pinned_regs = Vec::new();
        if compute_device.is_cuda() && anima_cuda_ops::cuda_available() && keep < blocks.len() {
            for blk in blocks.iter().skip(keep) {
                blk.pin_cpu_tensors(&mut pinned_regs);
            }
        }

        Ok(Self {
            cfg,
            x_embedder,
            t_embedder,
            t_embedding_norm,
            pos_embedder,
            pinned_regs,
            blocks,
            final_layer,
            llm_adapter,
            resident_blocks: if compute_device.is_cuda() { keep } else { 0 },
            compute_device,
        })
    }

    /// Estimate how many DiT blocks can stay GPU-resident within `max_vram_bytes`
    /// without loading the checkpoint first (enabling Direct-to-CPU `LowVram` loading).
    pub fn estimate_lowvram_blocks(path: &Path, max_vram_bytes: usize) -> anyhow::Result<usize> {
        let info = inspect_safetensors(path, "diffusion_models")?;
        let meta = info
            .anima_meta
            .ok_or_else(|| anyhow::anyhow!("missing Anima metadata for {}", path.display()))?;
        let num_blocks = meta.num_blocks.max(1);
        let file_bytes = std::fs::metadata(path)?.len() as usize;
        // Reserve ~2 blocks for non-block layers + 2 blocks for streaming ping-pong buffers.
        let per_blk = file_bytes / (num_blocks + 2);
        let overhead = per_blk * 4;
        let avail = max_vram_bytes.saturating_sub(overhead);
        let keep = if per_blk == 0 {
            num_blocks
        } else {
            (avail / per_blk).max(1).min(num_blocks)
        };
        Ok(keep)
    }

    /// Load a BF16/F16/F32/MXFP8/NVFP4 Anima DiT checkpoint directly from a `.safetensors` file.
    pub fn from_safetensors(path: &Path, device: &Device, dtype: DType) -> anyhow::Result<Self> {
        Self::from_safetensors_with_options(path, &[], device, dtype, None)
    }

    /// Load an Anima DiT checkpoint (including quantized MXFP8/NVFP4 variants) and
    /// optionally merge a lazy stack of `LoraPatch`es into linear weights.
    pub fn from_safetensors_with_patches(
        path: &Path,
        patches: &[LoraPatch],
        device: &Device,
        dtype: DType,
    ) -> anyhow::Result<Self> {
        Self::from_safetensors_with_options(path, patches, device, dtype, None)
    }

    /// Load an Anima DiT checkpoint with optional Direct-to-CPU `resident_blocks`
    /// (blocks `resident_blocks..N` go straight from mmap into pinned CPU RAM without
    /// ever touching GPU VRAM).
    pub fn from_safetensors_with_options(
        path: &Path,
        patches: &[LoraPatch],
        device: &Device,
        dtype: DType,
        resident_blocks: Option<usize>,
    ) -> anyhow::Result<Self> {
        if !path.exists() {
            bail!("Anima DiT checkpoint not found: {}", path.display());
        }
        let info = inspect_safetensors(path, "diffusion_models")?;
        if info.architecture != ModelArchitecture::AnimaDiT {
            bail!(
                "expected AnimaDiT checkpoint at {}, detected {:?}",
                path.display(),
                info.architecture
            );
        }
        let meta = info
            .anima_meta
            .ok_or_else(|| anyhow::anyhow!("missing Anima metadata for {}", path.display()))?;

        let cfg = AnimaConfig::from_anima_meta(&meta);
        let prefix = meta.prefix.trim_end_matches('.');
        let keep_opt = resident_blocks.map(|k| k.max(1).min(cfg.num_blocks));

        if !meta.is_quantized && patches.is_empty() {
            // Fast zero-copy path for unquantized checkpoints with no LoRA patches.
            // SAFETY: read-only memory mapping of local safetensors weights.
            let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], dtype, device)? };
            let vb = if prefix.is_empty() { vb } else { vb.pp(prefix) };
            let vb_cpu = if let Some(keep) = keep_opt
                && keep < cfg.num_blocks
                && device.is_cuda()
            {
                let vc = unsafe { VarBuilder::from_mmaped_safetensors(&[path], dtype, &Device::Cpu)? };
                Some(if prefix.is_empty() { vc } else { vc.pp(prefix) })
            } else {
                None
            };
            return Ok(Self::new_with_quant(
                cfg,
                vb,
                vb_cpu,
                None,
                &meta.prefix,
                keep_opt,
            )?);
        }

        // Blackwell native zero-dequantization path (MXFP8 / NVFP4 Tensor Cores directly on GPU VRAM,
        // with lossless GPU runtime low-rank LoRA Bypass when patches are non-empty,
        // parallel pinned upload, and Direct-to-CPU loading when `resident_blocks` is set).
        if meta.is_quantized
            && anima_cuda_ops::cuda_available()
            && device.is_cuda()
            && dtype == DType::BF16
        {
            let (dense_gpu, dense_cpu, quant) = load_native_blackwell_weights_with_lora_ex(
                path,
                &meta.prefix,
                patches,
                device,
                dtype,
                keep_opt,
            )?;
            let vb = VarBuilder::from_tensors(dense_gpu, dtype, device);
            let vb = if prefix.is_empty() { vb } else { vb.pp(prefix) };
            let vb_cpu = if !dense_cpu.is_empty() {
                let vc = VarBuilder::from_tensors(dense_cpu, dtype, &Device::Cpu);
                Some(if prefix.is_empty() { vc } else { vc.pp(prefix) })
            } else {
                None
            };
            return Ok(Self::new_with_quant(
                cfg,
                vb,
                vb_cpu,
                Some(&quant),
                &meta.prefix,
                keep_opt,
            )?);
        }

        let tensors = load_safetensors_with_quant_and_lora(path, &meta.prefix, patches, device, dtype)?;
        let vb = VarBuilder::from_tensors(tensors, dtype, device);
        let vb = if prefix.is_empty() { vb } else { vb.pp(prefix) };
        let mut model = Self::new(cfg, vb)?;
        if let Some(keep) = keep_opt
            && device.is_cuda()
            && keep < model.blocks.len()
        {
            model.configure_lowvram_blocks(keep, device)?;
        }
        Ok(model)
    }

    /// Precompute the adapted cross-attention embedding once per prompt so the
    /// `LLMAdapter` does not re-execute on every denoising step.
    pub fn preprocess_conditioning(
        &self,
        entry: &ConditioningEntry,
        device: &Device,
        dtype: DType,
    ) -> anyhow::Result<Tensor> {
        let embeds = entry.embeds.to_device(device)?.to_dtype(dtype)?;
        if let Some(ref ids) = entry.t5xxl_ids {
            let ids = ids.to_device(device)?;
            let weights = match entry.t5xxl_weights {
                Some(ref w) => Some(w.to_device(device)?.to_dtype(dtype)?),
                None => None,
            };
            Ok(self
                .llm_adapter
                .preprocess_text_embeds(&embeds, &ids, weights.as_ref())?)
        } else {
            Ok(embeds)
        }
    }

    fn patchify_and_embed(&self, x: &Tensor) -> Result<(Tensor, usize, usize, usize)> {
        let (b, c, t, h, w) = x.dims5()?;
        let pt = self.cfg.patch_temporal;
        let ps = self.cfg.patch_spatial;
        if t % pt != 0 || h % ps != 0 || w % ps != 0 {
            candle_core::bail!(
                "latent dims ({t}, {h}, {w}) must be divisible by patch size ({pt}, {ps}, {ps})"
            );
        }
        let tp = t / pt;
        let hp = h / ps;
        let wp = w / ps;

        // Rearrange: b c (tp pt) (hp ps) (wp ps) -> b tp hp wp (c pt ps ps)
        let x = x
            .reshape(&[b, c, tp, pt, hp, ps, wp, ps])?
            .permute([0, 2, 4, 6, 1, 3, 5, 7])?
            .contiguous()?
            .reshape((b, tp, hp, wp, c * pt * ps * ps))?;
        let emb = apply_linear_nd(&self.x_embedder, &x)?;
        Ok((emb, tp, hp, wp))
    }

    fn unpatchify(&self, x: &Tensor, orig_t: usize, orig_h: usize, orig_w: usize) -> Result<Tensor> {
        let (b, tp, hp, wp, _) = x.dims5()?;
        let pt = self.cfg.patch_temporal;
        let ps = self.cfg.patch_spatial;
        let c = self.cfg.out_channels;

        // Rearrange: b tp hp wp (ps ps pt c) -> b c (tp pt) (hp ps) (wp ps)
        // Matches predict2.py `unpatchify` pattern: `B T H W (p1 p2 t C) -> B C (T t) (H p1) (W p2)`
        let out = x
            .reshape(&[b, tp, hp, wp, ps, ps, pt, c])?
            .permute([0, 7, 1, 6, 2, 4, 3, 5])?
            .contiguous()?
            .reshape((b, c, tp * pt, hp * ps, wp * ps))?;
        out.narrow(2, 0, orig_t)?
            .narrow(3, 0, orig_h)?
            .narrow(4, 0, orig_w)
    }

    /// Precompute RoPE tables, padding mask, sinusoidal frequency vector, and
    /// (optionally) cross-attention K/V projections once on GPU before the denoising loop.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_run_cache(
        &self,
        batch: usize,
        orig_t: usize,
        orig_h: usize,
        orig_w: usize,
        fps: Option<f64>,
        crossattn_emb: Option<&Tensor>,
        device: &Device,
        dtype: DType,
    ) -> Result<DiTRunCache> {
        let pt = self.cfg.patch_temporal;
        let ps = self.cfg.patch_spatial;
        let tp = orig_t / pt;
        let hp = orig_h / ps;
        let wp = orig_w / ps;

        let rope = self
            .pos_embedder
            .generate_cos_sin(tp, hp, wp, fps, device, dtype)?;
        let padding_mask = if self.cfg.concat_padding_mask {
            Some(Tensor::zeros((batch, 1, orig_t, orig_h, orig_w), dtype, device)?)
        } else {
            None
        };

        let half_dim = self.cfg.model_channels / 2;
        let log_10000 = -(10000.0f64.ln());
        let freqs: Vec<f32> = (0..half_dim)
            .map(|i| (log_10000 * (i as f64 / half_dim as f64)).exp() as f32)
            .collect();
        let sin_freqs = Tensor::from_vec(freqs, (1, half_dim), device)?;

        let cross_kv = match crossattn_emb {
            Some(ctx) => {
                let mut kvs = Vec::with_capacity(self.blocks.len());
                for (i, block) in self.blocks.iter().enumerate() {
                    if i < self.resident_blocks {
                        kvs.push(block.cross_attn.precompute_kv_bshd(ctx)?);
                    } else {
                        let ca_gpu = block.cross_attn.clone_to_device(device)?;
                        kvs.push(ca_gpu.precompute_kv_bshd(ctx)?);
                    }
                }
                kvs
            }
            None => Vec::new(),
        };

        Ok(DiTRunCache {
            rope,
            padding_mask,
            sin_freqs,
            cross_kv,
        })
    }

    /// FBCache stage 1 (CUDA-Graph safe): patchify + timestep embedding + block 0.
    /// Returns `(h0, r0, t_emb_silu, adaln_lora)` where `r0 = h0 - h_in`.
    pub fn forward_video_head_cached(
        &self,
        x: &Tensor,
        timesteps: &Tensor,
        _crossattn_emb: &Tensor,
        cache: &DiTRunCache,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let x_in = match &cache.padding_mask {
            Some(mask) => Tensor::cat(&[x, mask], 1)?,
            None => x.clone(),
        };
        let (mut hidden, _tp, _hp, _wp) = self.patchify_and_embed(&x_in)?;

        let ts_2d = match timesteps.rank() {
            1 => timesteps.unsqueeze(1)?,
            2 => timesteps.clone(),
            r => candle_core::bail!("expected timesteps rank 1 or 2, got {r}"),
        };
        let (tb, tt) = ts_2d.dims2()?;
        let flat = ts_2d.flatten_all()?.to_dtype(DType::F32)?;
        let args = flat.unsqueeze(1)?.broadcast_mul(&cache.sin_freqs)?;
        let t_sin = Tensor::cat(&[&args.cos()?, &args.sin()?], 1)?
            .reshape((tb, tt, self.cfg.model_channels))?
            .to_dtype(hidden.dtype())?;
        let (t_emb, adaln_lora) = self.t_embedder.forward(&t_sin)?;
        let t_emb_silu = self.t_embedding_norm.forward(&t_emb)?.silu()?;

        if hidden.dtype() == DType::F16 {
            hidden = hidden.to_dtype(DType::F32)?;
        }

        let h0 = self.blocks[0].forward(
            hidden.clone(),
            &t_emb_silu,
            &adaln_lora,
            _crossattn_emb,
            cache.cross_kv.first(),
            &cache.rope,
        )?;
        let r0 = (&h0 - &hidden)?;
        Ok((h0, r0, t_emb_silu, adaln_lora))
    }

    /// FBCache stage 2: run blocks `1..num_blocks`.
    /// When all blocks are GPU-resident this is zero-allocation and CUDA-Graph safe;
    /// when `LowVram` streaming is active it overlaps 1-block CPU->GPU lookahead prefetch.
    pub fn forward_video_body_cached(
        &self,
        h0: &Tensor,
        t_emb_silu: &Tensor,
        adaln_lora: &Tensor,
        crossattn_emb: &Tensor,
        cache: &DiTRunCache,
    ) -> Result<Tensor> {
        let mut hidden = h0.clone();
        if self.resident_blocks >= self.blocks.len() {
            for (i, block) in self.blocks.iter().enumerate().skip(1) {
                let cached_kv = cache.cross_kv.get(i);
                hidden = block.forward(
                    hidden,
                    t_emb_silu,
                    adaln_lora,
                    crossattn_emb,
                    cached_kv,
                    &cache.rope,
                )?;
            }
            return Ok(hidden);
        }

        // 1. Run GPU-resident blocks 1..resident_blocks
        let split = self.resident_blocks.max(1).min(self.blocks.len());
        for (i, block) in self.blocks.iter().enumerate().take(split).skip(1) {
            hidden = block.forward(
                hidden,
                t_emb_silu,
                adaln_lora,
                crossattn_emb,
                cache.cross_kv.get(i),
                &cache.rope,
            )?;
        }

        // 2. Stream offloaded blocks with 1-block lookahead prefetch on a dedicated
        // non-blocking CUDA copy stream using pinned host memory (DMA overlap).
        let gpu = &self.compute_device;
        let mut cur_gpu = self.blocks[split].clone_to_gpu_async(gpu)?;
        anima_cuda_ops::copy_stream_commit()?;
        anima_cuda_ops::copy_stream_wait(gpu)?;
        for i in split..self.blocks.len() {
            let next_gpu = if let Some(nb) = self.blocks.get(i + 1) {
                let pref = nb.clone_to_gpu_async(gpu)?;
                anima_cuda_ops::copy_stream_commit()?;
                Some(pref)
            } else {
                None
            };
            hidden = cur_gpu.forward(
                hidden,
                t_emb_silu,
                adaln_lora,
                crossattn_emb,
                cache.cross_kv.get(i),
                &cache.rope,
            )?;
            if next_gpu.is_some() {
                anima_cuda_ops::copy_stream_wait(gpu)?;
            }
            drop(cur_gpu);
            if let Some(pref) = next_gpu {
                cur_gpu = pref;
            } else {
                break;
            }
        }
        Ok(hidden)
    }

    /// FBCache stage 3 (CUDA-Graph safe): final AdaLN projection + unpatchify.
    pub fn forward_video_tail_cached(
        &self,
        h_last: &Tensor,
        t_emb_silu: &Tensor,
        adaln_lora: &Tensor,
        compute_dtype: DType,
        orig_t: usize,
        orig_h: usize,
        orig_w: usize,
    ) -> Result<Tensor> {
        let out = self
            .final_layer
            .forward(&h_last.to_dtype(compute_dtype)?, t_emb_silu, adaln_lora)?;
        self.unpatchify(&out, orig_t, orig_h, orig_w)
    }

    /// Zero-host-allocation forward pass using precomputed `DiTRunCache`
    /// and already-adapted `crossattn_emb`. Safe for CUDA Graph capture & replay.
    pub fn forward_video_cached(
        &self,
        x: &Tensor,
        timesteps: &Tensor,
        crossattn_emb: &Tensor,
        cache: &DiTRunCache,
    ) -> Result<Tensor> {
        let (_b, _c, orig_t, orig_h, orig_w) = x.dims5()?;
        let compute_dtype = crossattn_emb.dtype();
        let (h0, _r0, t_emb_silu, adaln_lora) =
            self.forward_video_head_cached(x, timesteps, crossattn_emb, cache)?;
        let h_last =
            self.forward_video_body_cached(&h0, &t_emb_silu, &adaln_lora, crossattn_emb, cache)?;
        self.forward_video_tail_cached(
            &h_last,
            &t_emb_silu,
            &adaln_lora,
            compute_dtype,
            orig_t,
            orig_h,
            orig_w,
        )
    }

    pub fn forward_video(
        &self,
        x: &Tensor,
        timesteps: &Tensor,
        context: &Tensor,
        t5xxl_ids: Option<&Tensor>,
        t5xxl_weights: Option<&Tensor>,
        fps: Option<f64>,
    ) -> Result<Tensor> {
        let (b, _c, orig_t, orig_h, orig_w) = x.dims5()?;
        let compute_dtype = context.dtype();

        let crossattn_emb = match t5xxl_ids {
            Some(ids) => self
                .llm_adapter
                .preprocess_text_embeds(context, ids, t5xxl_weights)?,
            None => context.clone(),
        };

        let cache = self.prepare_run_cache(
            b,
            orig_t,
            orig_h,
            orig_w,
            fps,
            None,
            x.device(),
            compute_dtype,
        )?;
        self.forward_video_cached(x, timesteps, &crossattn_emb, &cache)
    }

    pub fn config(&self) -> &AnimaConfig {
        &self.cfg
    }

    pub fn is_streaming_offload(&self) -> bool {
        self.resident_blocks < self.blocks.len()
    }

    pub fn resident_block_count(&self) -> usize {
        self.resident_blocks
    }

    pub fn total_block_count(&self) -> usize {
        self.blocks.len()
    }

    pub fn estimated_bytes(&self) -> usize {
        let lin_b = |l: &Linear| {
            l.weight().elem_count() * l.weight().dtype().size_in_bytes()
                + l.bias()
                    .map(|b| b.elem_count() * b.dtype().size_in_bytes())
                    .unwrap_or(0)
        };
        let base_b = lin_b(&self.x_embedder)
            + lin_b(&self.t_embedder.linear_1)
            + lin_b(&self.t_embedder.linear_2)
            + self.t_embedding_norm.weight().elem_count()
                * self.t_embedding_norm.weight().dtype().size_in_bytes()
            + self.final_layer.adaln_modulation.estimated_bytes()
            + lin_b(&self.final_layer.linear)
            + self.llm_adapter.estimated_bytes();
        let blocks_b: usize = self.blocks.iter().map(|b| b.estimated_bytes()).sum();
        base_b + blocks_b
    }

    pub fn is_on_gpu(&self) -> bool {
        self.x_embedder.weight().device().is_cuda()
    }

    pub fn move_to_device(&mut self, device: &Device) -> anyhow::Result<()> {
        self.pinned_regs.clear();
        let move_lin = |l: &mut Linear| -> Result<()> {
            let w = l.weight().to_device(device)?;
            let b = match l.bias() {
                Some(b) => Some(b.to_device(device)?),
                None => None,
            };
            *l = Linear::new(w, b);
            Ok(())
        };
        move_lin(&mut self.x_embedder)?;
        move_lin(&mut self.t_embedder.linear_1)?;
        move_lin(&mut self.t_embedder.linear_2)?;
        let tnw = self.t_embedding_norm.weight().to_device(device)?;
        self.t_embedding_norm = RmsNorm::new(tnw, 1e-6);
        self.final_layer.adaln_modulation.move_to_device(device)?;
        move_lin(&mut self.final_layer.linear)?;
        self.llm_adapter.move_to_device(device)?;
        for blk in &mut self.blocks {
            blk.move_to_device(device)?;
        }
        if device.is_cuda() {
            self.compute_device = device.clone();
            self.resident_blocks = self.blocks.len();
        } else {
            self.resident_blocks = 0;
        }
        Ok(())
    }

    /// Pin `blocks[0..resident_count]` (minimum 1 for FBCache head) on `gpu`
    /// and offload `blocks[resident_count..N]` to CPU RAM for streaming.
    pub fn configure_lowvram_blocks(
        &mut self,
        resident_count: usize,
        gpu: &Device,
    ) -> anyhow::Result<()> {
        self.pinned_regs.clear();
        let n = self.blocks.len();
        let keep = resident_count.max(1).min(n);
        // Ensure non-block modules live on GPU.
        let move_lin = |l: &mut Linear| -> Result<()> {
            let w = l.weight().to_device(gpu)?;
            let b = match l.bias() {
                Some(b) => Some(b.to_device(gpu)?),
                None => None,
            };
            *l = Linear::new(w, b);
            Ok(())
        };
        move_lin(&mut self.x_embedder)?;
        move_lin(&mut self.t_embedder.linear_1)?;
        move_lin(&mut self.t_embedder.linear_2)?;
        let tnw = self.t_embedding_norm.weight().to_device(gpu)?;
        self.t_embedding_norm = RmsNorm::new(tnw, 1e-6);
        self.final_layer.adaln_modulation.move_to_device(gpu)?;
        move_lin(&mut self.final_layer.linear)?;
        self.llm_adapter.move_to_device(gpu)?;
        for (i, blk) in self.blocks.iter_mut().enumerate() {
            let target = if i < keep { gpu } else { &Device::Cpu };
            blk.move_to_device(target)?;
        }
        if anima_cuda_ops::cuda_available() {
            for blk in self.blocks.iter().skip(keep) {
                blk.pin_cpu_tensors(&mut self.pinned_regs);
            }
        }
        self.compute_device = gpu.clone();
        self.resident_blocks = keep;
        Ok(())
    }

    /// Automatically pick how many DiT blocks stay GPU-resident within `max_vram_bytes`
    /// (reserving space for 2 streaming ping-pong block buffers).
    pub fn configure_lowvram_budget(
        &mut self,
        max_vram_bytes: usize,
        gpu: &Device,
    ) -> anyhow::Result<usize> {
        let lin_b = |l: &Linear| {
            l.weight().elem_count() * l.weight().dtype().size_in_bytes()
                + l.bias()
                    .map(|b| b.elem_count() * b.dtype().size_in_bytes())
                    .unwrap_or(0)
        };
        let base_b = lin_b(&self.x_embedder)
            + lin_b(&self.t_embedder.linear_1)
            + lin_b(&self.t_embedder.linear_2)
            + self.t_embedding_norm.weight().elem_count()
                * self.t_embedding_norm.weight().dtype().size_in_bytes()
            + self.final_layer.adaln_modulation.estimated_bytes()
            + lin_b(&self.final_layer.linear)
            + self.llm_adapter.estimated_bytes();
        let per_blk = self.blocks.first().map(|b| b.estimated_bytes()).unwrap_or(0);
        let stream_overhead = per_blk * 2;
        let avail_for_blocks = max_vram_bytes.saturating_sub(base_b + stream_overhead);
        let keep = if per_blk == 0 {
            self.blocks.len()
        } else {
            (avail_for_blocks / per_blk).max(1).min(self.blocks.len())
        };
        self.configure_lowvram_blocks(keep, gpu)?;
        Ok(keep)
    }

    pub fn device(&self, fallback: Device) -> Device {
        let _ = fallback;
        self.compute_device.clone()
    }
}

impl DenoiserModel for AnimaDiT {
    fn name(&self) -> &str {
        "anima-dit"
    }

    fn forward(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        cond: &[ConditioningEntry],
        _hooks: &mut ForwardHooks,
    ) -> anyhow::Result<Tensor> {
        let entry = cond
            .first()
            .ok_or_else(|| anyhow::anyhow!("AnimaDiT requires at least one conditioning entry"))?;

        // Support both 4D [B, C, H, W] and 5D [B, C, T, H, W] latents cleanly.
        let (x_5d, was_4d) = match latent.rank() {
            4 => (latent.unsqueeze(2)?, true),
            5 => (latent.clone(), false),
            r => anyhow::bail!("expected latent rank 4 or 5, got {r}"),
        };

        let out = self.forward_video(
            &x_5d,
            timestep,
            &entry.embeds,
            entry.t5xxl_ids.as_ref(),
            entry.t5xxl_weights.as_ref(),
            None,
        )?;
        if was_4d {
            Ok(out.squeeze(2)?)
        } else {
            Ok(out)
        }
    }
}
