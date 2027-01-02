use std::collections::HashMap;

use anima_tensor::nn::RmsNorm;
use anima_tensor::{DType, Device, Tensor, VarPrefix};
use anyhow::{Result, bail};

use super::NativeLinearLayer;
use crate::common::{Qwen3OutputMode, Qwen3VariantConfig};

fn rotate_half_last(x: &Tensor) -> Result<Tensor> {
    let last = x.rank() - 1;
    let half = x.dims()[last] / 2;
    let x1 = x.narrow(last, 0, half)?.contiguous()?;
    let x2 = x.narrow(last, half, half)?.contiguous()?;
    Ok(Tensor::cat(&[&x2.neg()?, &x1], last)?)
}

fn apply_rope_1d(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let cos_b = cos.unsqueeze(1)?;
    let sin_b = sin.unsqueeze(1)?;
    let a = x.broadcast_mul(&cos_b)?;
    let b = rotate_half_last(x)?.broadcast_mul(&sin_b)?;
    Ok(a.add(&b)?)
}

fn compute_rope_1d(
    pos_ids: &[u32],
    head_dim: usize,
    rope_theta: f32,
    dev: &Device,
    dtype: DType,
) -> Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / rope_theta.powf((2 * i) as f32 / head_dim as f32))
        .collect();
    let seq = pos_ids.len();
    let mut cos_vals = Vec::with_capacity(seq * head_dim);
    let mut sin_vals = Vec::with_capacity(seq * head_dim);
    for &p in pos_ids {
        let pf = p as f32;
        let start = cos_vals.len();
        for &w in &inv_freq {
            let ang = pf * w;
            cos_vals.push(ang.cos());
            sin_vals.push(ang.sin());
        }
        for j in 0..half {
            cos_vals.push(cos_vals[start + j]);
            sin_vals.push(sin_vals[start + j]);
        }
    }
    let cos = Tensor::from_slice(&cos_vals, (1, seq, head_dim), dev)?.to_dtype(dtype)?;
    let sin = Tensor::from_slice(&sin_vals, (1, seq, head_dim), dev)?.to_dtype(dtype)?;
    Ok((cos, sin))
}

fn build_causal_pad_mask(mask: &[u8], dev: &Device) -> Result<Option<Tensor>> {
    let seq = mask.len();
    let has_pad = mask.contains(&0);
    if seq <= 1 && !has_pad {
        return Ok(None);
    }
    let mut data = vec![0.0f32; seq * seq];
    for q in 0..seq {
        for k in 0..seq {
            if k > q || mask[k] == 0 {
                data[q * seq + k] = f32::NEG_INFINITY;
            }
        }
    }
    Ok(Some(Tensor::from_slice(&data, (1, 1, seq, seq), dev)?))
}

fn repeat_kv_heads(x: &Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x.clone());
    }
    let (b, n_kv, s, d) = x.dims4()?;
    let x1 = x.unsqueeze(2)?;
    let refs: Vec<&Tensor> = std::iter::repeat_n(&x1, n_rep).collect();
    Ok(Tensor::cat(&refs, 2)?
        .contiguous()?
        .reshape((b, n_kv * n_rep, s, d))?)
}

/// Zero-Candle Qwen3 / Qwen3-VL attention layer with GQA, Q/K RMSNorm, and 1D RoPE.
#[derive(Clone)]
pub struct NativeQwen3Attn {
    q_proj: NativeLinearLayer,
    k_proj: NativeLinearLayer,
    v_proj: NativeLinearLayer,
    o_proj: NativeLinearLayer,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rms_eps: f32,
}

impl NativeQwen3Attn {
    pub fn load(vb: &VarPrefix, cfg: &Qwen3VariantConfig) -> Result<Self> {
        Self::load_with_quant(vb, cfg, None, "")
    }

    pub fn load_with_quant(
        vb: &VarPrefix,
        cfg: &Qwen3VariantConfig,
        quant: Option<&HashMap<String, NativeLinearLayer>>,
        prefix: &str,
    ) -> Result<Self> {
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let eps = cfg.rms_norm_eps as f32;
        Ok(Self {
            q_proj: NativeLinearLayer::load_with_quant(
                &vb.pp("q_proj"),
                cfg.hidden_size,
                q_dim,
                false,
                quant,
                &format!("{prefix}q_proj"),
            )?,
            k_proj: NativeLinearLayer::load_with_quant(
                &vb.pp("k_proj"),
                cfg.hidden_size,
                kv_dim,
                false,
                quant,
                &format!("{prefix}k_proj"),
            )?,
            v_proj: NativeLinearLayer::load_with_quant(
                &vb.pp("v_proj"),
                cfg.hidden_size,
                kv_dim,
                false,
                quant,
                &format!("{prefix}v_proj"),
            )?,
            o_proj: NativeLinearLayer::load_with_quant(
                &vb.pp("o_proj"),
                q_dim,
                cfg.hidden_size,
                false,
                quant,
                &format!("{prefix}o_proj"),
            )?,
            q_norm: RmsNorm::load(&vb.pp("q_norm"), cfg.head_dim, eps)?,
            k_norm: RmsNorm::load(&vb.pp("k_norm"), cfg.head_dim, eps)?,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rms_eps: eps,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attn_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, seq, _) = x.dims3()?;
        let q = self
            .q_proj
            .forward(x)?
            .reshape((b, seq, self.num_heads, self.head_dim))?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape((b, seq, self.num_kv_heads, self.head_dim))?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, seq, self.num_kv_heads, self.head_dim))?;

        let q = anima_cuda_ops::native::fused_rmsnorm_bf16(&q, self.q_norm.weight(), self.rms_eps)?
            .transpose(1, 2)?
            .contiguous()?;
        let k = anima_cuda_ops::native::fused_rmsnorm_bf16(&k, self.k_norm.weight(), self.rms_eps)?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;

        let q = apply_rope_1d(&q, cos, sin)?;
        let k = apply_rope_1d(&k, cos, sin)?;

        let n_rep = self.num_heads / self.num_kv_heads;
        let k = repeat_kv_heads(&k, n_rep)?;
        let v = repeat_kv_heads(&v, n_rep)?;

        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let qf = q.to_dtype(DType::F32)?;
        let kf = k.to_dtype(DType::F32)?.transpose(2, 3)?.contiguous()?;
        let mut att = qf.matmul(&kf)?.affine(scale, 0.0)?;
        if let Some(mask) = attn_mask {
            att = att.broadcast_add(mask)?;
        }
        let probs = att.softmax_last_dim()?.to_dtype(v.dtype())?;
        let out = probs.matmul(&v)?.transpose(1, 2)?.contiguous()?.reshape((
            b,
            seq,
            self.num_heads * self.head_dim,
        ))?;
        self.o_proj.forward(&out)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.q_proj.move_to_device(dev)?;
        self.k_proj.move_to_device(dev)?;
        self.v_proj.move_to_device(dev)?;
        self.o_proj.move_to_device(dev)?;
        self.q_norm = self.q_norm.to_device(dev)?;
        self.k_norm = self.k_norm.to_device(dev)?;
        Ok(())
    }

    pub fn estimated_bytes(&self) -> usize {
        self.q_proj.estimated_bytes()
            + self.k_proj.estimated_bytes()
            + self.v_proj.estimated_bytes()
            + self.o_proj.estimated_bytes()
            + self.q_norm.weight().nbytes()
            + self.k_norm.weight().nbytes()
    }
}

/// Zero-Candle Qwen3 / Qwen3-VL transformer block (GQA + SwiGLU MLP).
#[derive(Clone)]
pub struct NativeQwen3Block {
    attn: NativeQwen3Attn,
    gate_proj: NativeLinearLayer,
    up_proj: NativeLinearLayer,
    down_proj: NativeLinearLayer,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    rms_eps: f32,
}

impl NativeQwen3Block {
    pub fn load(vb: &VarPrefix, cfg: &Qwen3VariantConfig) -> Result<Self> {
        Self::load_with_quant(vb, cfg, None, "")
    }

    pub fn load_with_quant(
        vb: &VarPrefix,
        cfg: &Qwen3VariantConfig,
        quant: Option<&HashMap<String, NativeLinearLayer>>,
        prefix: &str,
    ) -> Result<Self> {
        let eps = cfg.rms_norm_eps as f32;
        Ok(Self {
            attn: NativeQwen3Attn::load_with_quant(
                &vb.pp("self_attn"),
                cfg,
                quant,
                &format!("{prefix}self_attn."),
            )?,
            gate_proj: NativeLinearLayer::load_with_quant(
                &vb.pp("mlp.gate_proj"),
                cfg.hidden_size,
                cfg.intermediate_size,
                false,
                quant,
                &format!("{prefix}mlp.gate_proj"),
            )?,
            up_proj: NativeLinearLayer::load_with_quant(
                &vb.pp("mlp.up_proj"),
                cfg.hidden_size,
                cfg.intermediate_size,
                false,
                quant,
                &format!("{prefix}mlp.up_proj"),
            )?,
            down_proj: NativeLinearLayer::load_with_quant(
                &vb.pp("mlp.down_proj"),
                cfg.intermediate_size,
                cfg.hidden_size,
                false,
                quant,
                &format!("{prefix}mlp.down_proj"),
            )?,
            input_layernorm: RmsNorm::load(&vb.pp("input_layernorm"), cfg.hidden_size, eps)?,
            post_attention_layernorm: RmsNorm::load(
                &vb.pp("post_attention_layernorm"),
                cfg.hidden_size,
                eps,
            )?,
            rms_eps: eps,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attn_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let h_in = anima_cuda_ops::native::fused_rmsnorm_bf16(
            x,
            self.input_layernorm.weight(),
            self.rms_eps,
        )?;
        let h = self.attn.forward(&h_in, cos, sin, attn_mask)?;
        let x = x.add(&h)?;

        let m_in = anima_cuda_ops::native::fused_rmsnorm_bf16(
            &x,
            self.post_attention_layernorm.weight(),
            self.rms_eps,
        )?;
        let g = self.gate_proj.forward(&m_in)?.silu()?;
        let u = self.up_proj.forward(&m_in)?;
        let m = self.down_proj.forward(&g.mul(&u)?)?;
        Ok(x.add(&m)?)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.attn.move_to_device(dev)?;
        self.gate_proj.move_to_device(dev)?;
        self.up_proj.move_to_device(dev)?;
        self.down_proj.move_to_device(dev)?;
        self.input_layernorm = self.input_layernorm.to_device(dev)?;
        self.post_attention_layernorm = self.post_attention_layernorm.to_device(dev)?;
        Ok(())
    }

    pub fn estimated_bytes(&self) -> usize {
        self.attn.estimated_bytes()
            + self.gate_proj.estimated_bytes()
            + self.up_proj.estimated_bytes()
            + self.down_proj.estimated_bytes()
            + self.input_layernorm.weight().nbytes()
            + self.post_attention_layernorm.weight().nbytes()
    }
}

fn build_regular_hadamard_f32(size: usize) -> Result<Vec<f32>> {
    if !(size >= 4 && size.is_power_of_two() && size.trailing_zeros().is_multiple_of(2)) {
        bail!("ConvRot Hadamard size must be a power of four, got {size}");
    }
    let h4: [f32; 16] = [
        1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0,
    ];
    let mut cur = h4.to_vec();
    let mut cur_n = 4usize;
    while cur_n < size {
        let next_n = cur_n * 4;
        let mut next = vec![0.0f32; next_n * next_n];
        for r in 0..cur_n {
            for c in 0..cur_n {
                let v = cur[r * cur_n + c];
                for hr in 0..4 {
                    for hc in 0..4 {
                        next[(r * 4 + hr) * next_n + (c * 4 + hc)] = v * h4[hr * 4 + hc];
                    }
                }
            }
        }
        cur = next;
        cur_n = next_n;
    }
    let inv_sqrt = 1.0f32 / (size as f32).sqrt();
    for v in &mut cur {
        *v *= inv_sqrt;
    }
    Ok(cur)
}

fn gather_int8_embed_rows(
    weight: &Tensor,
    scale: &Tensor,
    convrot_groupsize: usize,
    ids: &[u32],
    dev: &Device,
) -> Result<Tensor> {
    let (vocab, hidden) = weight.dims2()?;
    let w_cpu = weight.to_device(&Device::Cpu)?;
    let s_cpu = scale.to_device(&Device::Cpu)?;
    let w_bytes = w_cpu.host_bytes()?;
    let s_vals = s_cpu.to_vec1::<f32>()?;
    let mut out = vec![0.0f32; ids.len() * hidden];
    for (row_i, &tok_id) in ids.iter().enumerate() {
        let idx = tok_id as usize;
        if idx >= vocab {
            bail!("token id {idx} out of bounds for vocab {vocab}");
        }
        let sc = s_vals[idx];
        let src = &w_bytes[idx * hidden..(idx + 1) * hidden];
        let dst = &mut out[row_i * hidden..(row_i + 1) * hidden];
        for (d, &q) in dst.iter_mut().zip(src.iter()) {
            *d = (q as i8) as f32 * sc;
        }
    }
    if convrot_groupsize > 0 {
        if !hidden.is_multiple_of(convrot_groupsize) {
            bail!("embed hidden {hidden} not divisible by convrot_groupsize {convrot_groupsize}");
        }
        let h = build_regular_hadamard_f32(convrot_groupsize)?;
        let g = convrot_groupsize;
        let mut tmp = vec![0.0f32; g];
        for row in out.chunks_exact_mut(hidden) {
            for grp in row.chunks_exact_mut(g) {
                tmp.fill(0.0);
                for (c, dst) in tmp.iter_mut().enumerate() {
                    let mut acc = 0.0f32;
                    for (r, &xv) in grp.iter().enumerate() {
                        acc += xv * h[r * g + c];
                    }
                    *dst = acc;
                }
                grp.copy_from_slice(&tmp);
            }
        }
    }
    Ok(Tensor::from_slice(&out, (1, ids.len(), hidden), dev)?.to_dtype(DType::BF16)?)
}

/// Zero-Candle Qwen3 / Qwen3-VL text encoder backbone supporting
/// `LastHiddenNormed`, `HiddenLayer(idx)`, and `MultiLayerConcat(taps)`.
pub struct NativeQwen3Backbone {
    pub config: Qwen3VariantConfig,
    pub output_mode: Qwen3OutputMode,
    embed_weight: Tensor,
    embed_scale: Option<Tensor>,
    embed_convrot_groupsize: usize,
    layers: Vec<NativeQwen3Block>,
    final_norm: RmsNorm,
    rms_eps: f32,
}

impl NativeQwen3Backbone {
    pub fn from_var_prefix(
        cfg: Qwen3VariantConfig,
        output_mode: Qwen3OutputMode,
        vb: &VarPrefix,
    ) -> Result<Self> {
        Self::from_var_prefix_with_quant(cfg, output_mode, vb, None, "")
    }

    pub fn from_var_prefix_with_quant(
        cfg: Qwen3VariantConfig,
        output_mode: Qwen3OutputMode,
        vb: &VarPrefix,
        quant: Option<&HashMap<String, NativeLinearLayer>>,
        prefix: &str,
    ) -> Result<Self> {
        let eps = cfg.rms_norm_eps as f32;
        let emb_key = format!("{prefix}embed_tokens");
        let (embed_weight, embed_scale, embed_convrot_groupsize) = if let Some(q) = quant
            && let Some(NativeLinearLayer::Int8Rowwise {
                weight,
                scale,
                convrot_groupsize,
            }) = q.get(&emb_key)
        {
            (weight.clone(), Some(scale.clone()), *convrot_groupsize)
        } else {
            (
                vb.get((cfg.vocab_size, cfg.hidden_size), "embed_tokens.weight")?,
                None,
                0,
            )
        };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(NativeQwen3Block::load_with_quant(
                &vb.pp(format!("layers.{i}")),
                &cfg,
                quant,
                &format!("{prefix}layers.{i}."),
            )?);
        }
        let final_norm = RmsNorm::load(&vb.pp("norm"), cfg.hidden_size, eps)?;
        Ok(Self {
            config: cfg,
            output_mode,
            embed_weight,
            embed_scale,
            embed_convrot_groupsize,
            layers,
            final_norm,
            rms_eps: eps,
        })
    }

    pub fn forward_tokens(
        &self,
        ids: &[u32],
        mask: &[u8],
        pos_ids: &[u32],
        dev: &Device,
    ) -> Result<Tensor> {
        let mut x = if let Some(scale) = &self.embed_scale {
            gather_int8_embed_rows(
                &self.embed_weight,
                scale,
                self.embed_convrot_groupsize,
                ids,
                dev,
            )?
        } else {
            let idx = Tensor::from_slice(ids, (ids.len(),), &self.embed_weight.device())?;
            self.embed_weight
                .index_select(&idx, 0)?
                .to_device(dev)?
                .to_dtype(DType::BF16)?
                .unsqueeze(0)?
        };

        let (cos, sin) = compute_rope_1d(
            pos_ids,
            self.config.head_dim,
            self.config.rope_theta,
            dev,
            DType::BF16,
        )?;
        let attn_mask = build_causal_pad_mask(mask, dev)?;
        let n_layers = self.layers.len();
        let target_single = match &self.output_mode {
            Qwen3OutputMode::HiddenLayer(idx) => Some(if *idx < 0 {
                (n_layers as isize + *idx).max(0) as usize
            } else {
                (*idx as usize).min(n_layers.saturating_sub(1))
            }),
            _ => None,
        };
        let mut collected: HashMap<usize, Tensor> = HashMap::new();
        let mut captured_single: Option<Tensor> = None;

        for (i, layer) in self.layers.iter().enumerate() {
            if let Qwen3OutputMode::MultiLayerConcat(ref taps) = self.output_mode
                && taps.contains(&i)
            {
                collected.insert(i, x.clone());
            }
            x = layer.forward(&x, &cos, &sin, attn_mask.as_ref())?;
            if target_single == Some(i) {
                captured_single = Some(x.clone());
                break;
            }
        }

        match &self.output_mode {
            Qwen3OutputMode::LastHiddenNormed => Ok(anima_cuda_ops::native::fused_rmsnorm_bf16(
                &x,
                self.final_norm.weight(),
                self.rms_eps,
            )?),
            Qwen3OutputMode::HiddenLayer(_) => Ok(captured_single.unwrap_or(x)),
            Qwen3OutputMode::MultiLayerConcat(taps) => {
                let mut parts = Vec::with_capacity(taps.len());
                for &ti in taps {
                    let t = collected
                        .get(&ti)
                        .ok_or_else(|| anyhow::anyhow!("missing tapped Qwen3 layer {ti}"))?;
                    parts.push(t);
                }
                if parts.is_empty() {
                    bail!("MultiLayerConcat taps cannot be empty");
                }
                Ok(Tensor::cat(&parts, 2)?)
            }
        }
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.embed_weight = self.embed_weight.to_device(dev)?;
        for l in &mut self.layers {
            l.move_to_device(dev)?;
        }
        self.final_norm = self.final_norm.to_device(dev)?;
        Ok(())
    }

    pub fn estimated_bytes(&self) -> usize {
        self.embed_weight.nbytes()
            + self
                .layers
                .iter()
                .map(NativeQwen3Block::estimated_bytes)
                .sum::<usize>()
            + self.final_norm.weight().nbytes()
    }
}

/// Zero-Candle Qwen3 / Qwen3-VL text encoder wrapping [`NativeQwen3Backbone`] + tokenizer.
pub struct NativeQwen3TextEncoder {
    backbone: NativeQwen3Backbone,
    prompt_profile: crate::common::Qwen3PromptProfile,
    tokenizer: tokenizers::Tokenizer,
    on_gpu: bool,
}

impl NativeQwen3TextEncoder {
    pub fn from_backbone(
        backbone: NativeQwen3Backbone,
        prompt_profile: crate::common::Qwen3PromptProfile,
        tokenizer: tokenizers::Tokenizer,
        on_gpu: bool,
    ) -> Self {
        Self {
            backbone,
            prompt_profile,
            tokenizer,
            on_gpu,
        }
    }

    pub fn load(
        path: &std::path::Path,
        tok_dir: &std::path::Path,
        output_mode: Qwen3OutputMode,
        prompt_profile: crate::common::Qwen3PromptProfile,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let tokenizer = crate::common::qwen3::load_qwen_tokenizer_from_dir(tok_dir)?;
        let ckpt = super::load_native_checkpoint(path, device, dtype, None)?;
        let mut keys = ckpt.store.names();
        for qk in ckpt.quant_layers.keys() {
            keys.push(format!("{qk}.weight"));
        }
        let (prefix, cfg) = crate::common::qwen3::detect_qwen3_prefix_and_config(&keys, &|name| {
            if let Ok(t) = ckpt.store.load_tensor(name, None, None) {
                return Some(t.dims().to_vec());
            }
            if let Some(base) = name.strip_suffix(".weight")
                && let Some(NativeLinearLayer::Int8Rowwise { weight, .. }) =
                    ckpt.quant_layers.get(base)
            {
                return Some(weight.dims().to_vec());
            }
            None
        })?;
        let root = ckpt.var_prefix().pp(prefix.trim_end_matches('.'));
        let backbone = NativeQwen3Backbone::from_var_prefix_with_quant(
            cfg,
            output_mode,
            &root,
            Some(&ckpt.quant_layers),
            &prefix,
        )?;
        Ok(Self::from_backbone(
            backbone,
            prompt_profile,
            tokenizer,
            device.is_cuda(),
        ))
    }

    pub fn encode_token_ids(&self, ids: &[u32], device: &Device) -> Result<Tensor> {
        let mask = vec![1u8; ids.len()];
        let pos_ids: Vec<u32> = (0..ids.len() as u32).collect();
        self.backbone.forward_tokens(ids, &mask, &pos_ids, device)
    }

    pub fn encode_text(&self, text: &str, device: &Device) -> Result<Tensor> {
        let formatted = crate::common::qwen3::format_qwen3_prompt(text, self.prompt_profile);
        let enc = self
            .tokenizer
            .encode(formatted, false)
            .map_err(|e| anyhow::anyhow!("Qwen3 tokenization failed: {e}"))?;
        let (ids, mask, pos_ids) = crate::common::qwen3::build_qwen3_token_inputs(
            enc.get_ids().to_vec(),
            self.prompt_profile,
        );
        self.backbone.forward_tokens(&ids, &mask, &pos_ids, device)
    }
}

impl anima_core::native::NativeOffloadable for NativeQwen3TextEncoder {
    fn name(&self) -> &str {
        self.backbone.config.name
    }

    fn estimated_bytes(&self) -> usize {
        self.backbone.estimated_bytes()
    }

    fn is_on_gpu(&self) -> bool {
        self.on_gpu
    }

    fn move_to_device(&mut self, device: &Device) -> Result<()> {
        self.backbone.move_to_device(device)?;
        self.on_gpu = device.is_cuda();
        Ok(())
    }
}

impl anima_core::native::NativeTextEncoder for NativeQwen3TextEncoder {
    fn name(&self) -> &str {
        self.backbone.config.name
    }

    fn encode(
        &self,
        prompt: &anima_core::ParsedPrompt,
        device: &Device,
    ) -> Result<Vec<anima_core::native::NativeConditioningEntry>> {
        let embeds = self.encode_text(&prompt.raw, device)?;
        Ok(vec![anima_core::native::NativeConditioningEntry::new(
            embeds,
        )])
    }
}
