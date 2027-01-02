use candle_core::{DType, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear_no_bias};

use super::AnimaConfig;
use super::adaln::{AdalnLoraModulation, AdalnModSet, GPT2FeedForward};
use super::attention::{DiTAttention, QkvProj};
use crate::common::{LayerNormNoAffine, LinearLayer, NativeQuantWeights};

pub(super) fn load_linear_layer(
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
pub(super) fn apply_linear_nd(layer: &Linear, x: &Tensor) -> Result<Tensor> {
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
fn sinusoidal_timesteps(
    timesteps: &Tensor,
    num_channels: usize,
    out_dtype: DType,
) -> Result<Tensor> {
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
pub(super) struct TimestepEmbedding {
    pub(super) linear_1: Linear,
    pub(super) linear_2: Linear,
}

impl TimestepEmbedding {
    pub(super) fn new(dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            linear_1: linear_no_bias(dim, dim, vb.pp("linear_1"))?,
            linear_2: linear_no_bias(dim, 3 * dim, vb.pp("linear_2"))?,
        })
    }

    /// Returns `(emb_B_T_D, adaln_lora_B_T_3D)` for `use_adaln_lora = true`.
    pub(super) fn forward(&self, sample: &Tensor) -> Result<(Tensor, Tensor)> {
        let h = self.linear_1.forward(sample)?.silu()?;
        let adaln_lora = self.linear_2.forward(&h)?;
        Ok((sample.clone(), adaln_lora))
    }
}

#[derive(Debug, Clone)]
pub(super) struct DiTBlock {
    pub(super) norm_self_attn: LayerNormNoAffine,
    pub(super) self_attn: DiTAttention,
    pub(super) norm_cross_attn: LayerNormNoAffine,
    pub(super) cross_attn: DiTAttention,
    pub(super) norm_mlp: LayerNormNoAffine,
    pub(super) mlp: GPT2FeedForward,
    pub(super) adaln: AdalnModSet,
    pub(super) hidden_size: usize,
}

impl DiTBlock {
    pub(super) fn new(
        cfg: &AnimaConfig,
        vb: VarBuilder,
        quant: Option<&NativeQuantWeights>,
        block_key: &str,
    ) -> Result<Self> {
        let d = cfg.model_channels;
        let head_dim = d / cfg.num_heads;
        let d_ff = (d as f64 * cfg.mlp_ratio) as usize;
        let adaln_sa = AdalnLoraModulation::new(
            d,
            cfg.adaln_lora_dim,
            3,
            vb.pp("adaln_modulation_self_attn"),
            quant,
            &format!("{block_key}.adaln_modulation_self_attn"),
        )?;
        let adaln_ca = AdalnLoraModulation::new(
            d,
            cfg.adaln_lora_dim,
            3,
            vb.pp("adaln_modulation_cross_attn"),
            quant,
            &format!("{block_key}.adaln_modulation_cross_attn"),
        )?;
        let adaln_mlp = AdalnLoraModulation::new(
            d,
            cfg.adaln_lora_dim,
            3,
            vb.pp("adaln_modulation_mlp"),
            quant,
            &format!("{block_key}.adaln_modulation_mlp"),
        )?;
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
            adaln: AdalnModSet::from_three(adaln_sa, adaln_ca, adaln_mlp, cfg.adaln_lora_dim)?,
            hidden_size: d,
        })
    }

    pub(super) fn has_timestep_gated_lora(&self) -> bool {
        self.self_attn.has_timestep_gated_lora()
            || self.cross_attn.has_timestep_gated_lora()
            || self.mlp.layer1.has_timestep_gated_lora()
            || self.mlp.layer2.has_timestep_gated_lora()
            || self.adaln.has_timestep_gated_lora()
    }

    pub(super) fn update_lora_strengths(&mut self, strengths: &[f32]) -> Result<bool> {
        Ok(self.self_attn.update_lora_strengths(strengths)?
            && self.cross_attn.update_lora_strengths(strengths)?
            && self.mlp.layer1.update_lora_strengths(strengths)?
            && self.mlp.layer2.update_lora_strengths(strengths)?
            && self.adaln.update_lora_strengths(strengths)?)
    }

    pub(super) fn compute_sa_modulated_input(
        &self,
        x_b1: &Tensor,
        emb_silu_b1: &Tensor,
        adaln_lora_b1: &Tensor,
    ) -> Result<Tensor> {
        let raw_sa = self.adaln.forward_sa_raw(emb_silu_b1)?;
        let (_b, _t, _h, _w, d) = x_b1.dims5()?;
        let (tb, tt, _) = raw_sa.dims3()?;
        if anima_cuda_ops::cuda_available()
            && x_b1.device().is_cuda()
            && x_b1.dtype() == DType::BF16
            && emb_silu_b1.dtype() == DType::BF16
        {
            let mod_sa = raw_sa
                .broadcast_add(adaln_lora_b1)?
                .reshape((tb * tt, 3 * d))?;
            return anima_cuda_ops::fused_adaln_layernorm_packed_bf16(x_b1, &mod_sa, 1e-6);
        }
        let (shift_sa, scale_sa, _gate_sa) = self.split_mod_2d(&raw_sa, adaln_lora_b1)?;
        let s5 = shift_sa.reshape((tb, tt, 1, 1, d))?;
        let c5 = scale_sa.reshape((tb, tt, 1, 1, d))?;
        Self::modulate(&self.norm_self_attn, x_b1, &c5, &s5)?.to_dtype(emb_silu_b1.dtype())
    }

    pub(super) fn split_mod_2d(
        &self,
        raw: &Tensor,
        adaln_lora: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let sum = raw.broadcast_add(adaln_lora)?;
        let (b, t, _) = sum.dims3()?;
        let d = self.hidden_size;
        let shift = sum.narrow(2, 0, d)?.reshape((b * t, d))?.contiguous()?;
        let scale = sum.narrow(2, d, d)?.reshape((b * t, d))?.contiguous()?;
        let gate = sum.narrow(2, 2 * d, d)?.reshape((b * t, d))?.contiguous()?;
        Ok((shift, scale, gate))
    }

    pub(super) fn modulate(
        norm: &LayerNormNoAffine,
        x: &Tensor,
        scale: &Tensor,
        shift: &Tensor,
    ) -> Result<Tensor> {
        let ones_plus_scale = (scale + 1.0)?;
        norm.forward(x)?
            .broadcast_mul(&ones_plus_scale)?
            .broadcast_add(shift)
    }

    pub(super) fn run_pipelined_self_attn_with_prev(
        &self,
        x: &Tensor,
        prev_mlp_out: &Tensor,
        prev_mod_mlp: &Tensor,
        mod_sa: &Tensor,
        rope: &(Tensor, Tensor),
        dims: (usize, usize, usize, usize, usize),
    ) -> Result<(Tensor, Tensor)> {
        let (b, t, h, w, d) = dims;
        let sq = t * h * w;
        if let QkvProj::Fused(ref qkv_layer) = self.self_attn.qkv
            && self.self_attn.can_use_fused_qkv_bshd(x)
        {
            if let Some((wqkv, wqkvs, s2qkv)) = qkv_layer.nvfp4_parts() {
                let (x_new, qkv) = anima_cuda_ops::residual_gate_adaln_nvfp4_linear_packed(
                    x,
                    prev_mlp_out,
                    prev_mod_mlp,
                    mod_sa,
                    wqkv,
                    wqkvs,
                    s2qkv,
                    1e-6,
                    &[b, sq],
                )?;
                let out = self
                    .self_attn
                    .run_fused_qkv_attn_bshd(&qkv, rope, b, sq)?
                    .reshape((b, t, h, w, d))?;
                return Ok((x_new, out));
            }
            if d == 2048
                && let Some((wqkv, wqkvs)) = qkv_layer.mxfp8_parts()
            {
                let (x_new, qkv) = anima_cuda_ops::residual_gate_adaln_mxfp8_linear_packed(
                    x,
                    prev_mlp_out,
                    prev_mod_mlp,
                    mod_sa,
                    wqkv,
                    wqkvs,
                    1e-6,
                    &[b, sq],
                )?;
                let out = self
                    .self_attn
                    .run_fused_qkv_attn_bshd(&qkv, rope, b, sq)?
                    .reshape((b, t, h, w, d))?;
                return Ok((x_new, out));
            }
        }
        let (x_new, sa_in) = anima_cuda_ops::residual_gate_adaln_layernorm_packed_bf16(
            x,
            prev_mlp_out,
            prev_mod_mlp,
            mod_sa,
            1e-6,
        )?;
        let sa_in = sa_in.reshape((b, sq, d))?;
        let out = self.run_self_attn_fallback(&sa_in, rope, dims)?;
        Ok((x_new, out))
    }

    pub(super) fn run_self_attn_fallback(
        &self,
        sa_in: &Tensor,
        rope: &(Tensor, Tensor),
        dims: (usize, usize, usize, usize, usize),
    ) -> Result<Tensor> {
        let (b, t, h, w, d) = dims;
        let sq = t * h * w;
        if let Some(fused_out) =
            self.self_attn
                .forward_self_attn_fused_qkv_bshd(sa_in, rope, (b, sq))?
        {
            return fused_out.reshape((b, t, h, w, d));
        }
        self.self_attn
            .forward_with_prequant(sa_in, None, None, None, Some(rope), (b, sq))?
            .reshape((b, t, h, w, d))
    }

    pub(super) fn run_pipelined_self_attn(
        &self,
        x: Tensor,
        pending_prev: Option<(&Tensor, &Tensor)>,
        mod_sa: &Tensor,
        rope: &(Tensor, Tensor),
        dims: (usize, usize, usize, usize, usize),
    ) -> Result<(Tensor, Tensor)> {
        if let Some((prev_mlp_out, prev_mod_mlp)) = pending_prev {
            return self.run_pipelined_self_attn_with_prev(
                &x,
                prev_mlp_out,
                prev_mod_mlp,
                mod_sa,
                rope,
                dims,
            );
        }
        let (b, t, h, w, d) = dims;
        let sq = t * h * w;
        let out = if self.self_attn.is_nvfp4_qkv() {
            self.self_attn
                .forward_self_attn_nvfp4_packed(&x, mod_sa, rope, (b, sq))?
                .reshape((b, t, h, w, d))?
        } else if self.self_attn.is_mxfp8_qkv() && d == 2048 {
            self.self_attn
                .forward_self_attn_mxfp8_packed(&x, mod_sa, rope, (b, sq))?
                .reshape((b, t, h, w, d))?
        } else {
            let sa_in = anima_cuda_ops::fused_adaln_layernorm_packed_bf16(&x, mod_sa, 1e-6)?
                .reshape((b, sq, d))?;
            self.run_self_attn_fallback(&sa_in, rope, dims)?
        };
        Ok((x, out))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_pipelined_cross_attn(
        &self,
        x: &Tensor,
        sa_out: &Tensor,
        mod_sa: &Tensor,
        mod_ca: &Tensor,
        crossattn_emb: &Tensor,
        cached_cross_kv: Option<&(Tensor, Tensor)>,
        dims: (usize, usize, usize, usize, usize),
    ) -> Result<(Tensor, Tensor)> {
        let (b, t, h, w, d) = dims;
        let sq = t * h * w;
        if let Some((wq, wqs, s2q)) = self.cross_attn.q_nvfp4_parts() {
            let (x_new, q_pre) = anima_cuda_ops::residual_gate_adaln_nvfp4_linear_packed(
                x,
                sa_out,
                mod_sa,
                mod_ca,
                wq,
                wqs,
                s2q,
                1e-6,
                &[b, sq],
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
            return Ok((x_new, out));
        }
        if let Some((wq, wqs)) = self.cross_attn.q_mxfp8_parts()
            && d == 2048
        {
            let (x_new, q_pre) = anima_cuda_ops::residual_gate_adaln_mxfp8_linear_packed(
                x,
                sa_out,
                mod_sa,
                mod_ca,
                wq,
                wqs,
                1e-6,
                &[b, sq],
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
            return Ok((x_new, out));
        }
        let (x_new, ca_in) = anima_cuda_ops::residual_gate_adaln_layernorm_packed_bf16(
            x, sa_out, mod_sa, mod_ca, 1e-6,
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
        Ok((x_new, out))
    }

    pub(super) fn run_pipelined_mlp(
        &self,
        x: &Tensor,
        ca_out: &Tensor,
        mod_ca: &Tensor,
        mod_mlp: &Tensor,
        dims: (usize, usize, usize, usize, usize),
    ) -> Result<(Tensor, Tensor)> {
        let (b, t, h, w, d) = dims;
        if let Some((w1, w1s, s2_1)) = self.mlp.layer1.nvfp4_parts() {
            let (x_new, h_pre) = anima_cuda_ops::residual_gate_adaln_nvfp4_linear_packed(
                x,
                ca_out,
                mod_ca,
                mod_mlp,
                w1,
                w1s,
                s2_1,
                1e-6,
                &[b, t, h, w],
            )?;
            let out = self.mlp.layer2.forward_after_gelu(&h_pre)?;
            return Ok((x_new, out));
        }
        if let Some((w1, w1s)) = self.mlp.layer1.mxfp8_parts()
            && d == 2048
        {
            let (x_new, h_pre) = anima_cuda_ops::residual_gate_adaln_mxfp8_linear_packed(
                x,
                ca_out,
                mod_ca,
                mod_mlp,
                w1,
                w1s,
                1e-6,
                &[b, t, h, w],
            )?;
            let out = self.mlp.layer2.forward_after_gelu(&h_pre)?;
            return Ok((x_new, out));
        }
        let (x_new, mlp_in) = anima_cuda_ops::residual_gate_adaln_layernorm_packed_bf16(
            x, ca_out, mod_ca, mod_mlp, 1e-6,
        )?;
        let out = self.mlp.forward(&mlp_in)?;
        Ok((x_new, out))
    }

    /// Pipelined CUDA BF16 forward pass that fuses the previous block's trailing MLP
    /// `ResidualGate` with this block's opening Self-Attn `AdaLN -> QKV`, and returns
    /// `(x_after_ca, mlp_out, mod_mlp)` without flushing this block's trailing gate.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_cuda_pipelined(
        &self,
        x: Tensor,
        pending_prev: Option<(&Tensor, &Tensor)>,
        emb_silu: &Tensor,
        adaln_lora: &Tensor,
        crossattn_emb: &Tensor,
        cached_cross_kv: Option<&(Tensor, Tensor)>,
        rope: &(Tensor, Tensor),
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let dims @ (_b, _t, _h, _w, d) = x.dims5()?;
        let (tb, tt, _) = emb_silu.dims3()?;
        let (mod_sa, mod_ca, mod_mlp) =
            self.adaln
                .forward_packed(emb_silu, adaln_lora, tb * tt, 3 * d)?;
        let (x, sa_out) = self.run_pipelined_self_attn(x, pending_prev, &mod_sa, rope, dims)?;
        let (x_after_sa, ca_out) = self.run_pipelined_cross_attn(
            &x,
            &sa_out,
            &mod_sa,
            &mod_ca,
            crossattn_emb,
            cached_cross_kv,
            dims,
        )?;
        drop(x);
        drop(sa_out);
        drop(mod_sa);
        let (x_after_ca, mlp_out) =
            self.run_pipelined_mlp(&x_after_sa, &ca_out, &mod_ca, &mod_mlp, dims)?;
        drop(x_after_sa);
        drop(ca_out);
        drop(mod_ca);
        Ok((x_after_ca, mlp_out, mod_mlp))
    }

    pub(super) fn forward(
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
            let (x_after_ca, mlp_out, mod_mlp) = self.forward_cuda_pipelined(
                x,
                None,
                emb_silu,
                adaln_lora,
                crossattn_emb,
                cached_cross_kv,
                rope,
            )?;
            return anima_cuda_ops::fused_residual_gate_packed_bf16(
                &x_after_ca,
                &mlp_out,
                &mod_mlp,
            );
        }

        // Non-CUDA fallback path
        let (tb, tt, _) = emb_silu.dims3()?;
        let (r_sa, r_ca, r_mlp) = self.adaln.forward_raw(emb_silu)?;
        let (shift_sa, scale_sa, gate_sa) = self.split_mod_2d(&r_sa, adaln_lora)?;
        let s5 = shift_sa.reshape((tb, tt, 1, 1, d))?;
        let c5 = scale_sa.reshape((tb, tt, 1, 1, d))?;
        let sa_in = Self::modulate(&self.norm_self_attn, &x, &c5, &s5)?
            .to_dtype(compute_dtype)?
            .reshape((b, sq, d))?;
        let sa_out = self
            .self_attn
            .forward_with_prequant(&sa_in, None, None, None, Some(rope), (b, sq))?
            .reshape((b, t, h, w, d))?
            .to_dtype(residual_dtype)?;
        let g5 = gate_sa
            .reshape((tb, tt, 1, 1, d))?
            .to_dtype(residual_dtype)?;
        x = x.broadcast_add(&sa_out.broadcast_mul(&g5)?)?;

        let (shift_ca, scale_ca, gate_ca) = self.split_mod_2d(&r_ca, adaln_lora)?;
        let s5 = shift_ca.reshape((tb, tt, 1, 1, d))?;
        let c5 = scale_ca.reshape((tb, tt, 1, 1, d))?;
        let ca_in = Self::modulate(&self.norm_cross_attn, &x, &c5, &s5)?
            .to_dtype(compute_dtype)?
            .reshape((b, sq, d))?;
        let ca_out = self
            .cross_attn
            .forward_with_prequant(
                &ca_in,
                None,
                Some(crossattn_emb),
                cached_cross_kv,
                None,
                (b, sq),
            )?
            .reshape((b, t, h, w, d))?
            .to_dtype(residual_dtype)?;
        let g5 = gate_ca
            .reshape((tb, tt, 1, 1, d))?
            .to_dtype(residual_dtype)?;
        x = x.broadcast_add(&ca_out.broadcast_mul(&g5)?)?;

        let (shift_mlp, scale_mlp, gate_mlp) = self.split_mod_2d(&r_mlp, adaln_lora)?;
        let s5 = shift_mlp.reshape((tb, tt, 1, 1, d))?;
        let c5 = scale_mlp.reshape((tb, tt, 1, 1, d))?;
        let mlp_in = Self::modulate(&self.norm_mlp, &x, &c5, &s5)?.to_dtype(compute_dtype)?;
        let mlp_out = self.mlp.forward(&mlp_in)?.to_dtype(residual_dtype)?;
        let g5 = gate_mlp
            .reshape((tb, tt, 1, 1, d))?
            .to_dtype(residual_dtype)?;
        x.broadcast_add(&mlp_out.broadcast_mul(&g5)?)
    }
}
