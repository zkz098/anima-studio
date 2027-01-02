use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::qwen3_blocks::{Qwen3CommonBlock, rms_norm_bytes, rms_norm_to_device};
use anima_core::{ConditioningEntry, Offloadable, ParsedPrompt, TextEncoder};
use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::{Module, RmsNorm, VarBuilder, rms_norm};
use tokenizers::SplitDelimiterBehavior;
use tokenizers::Tokenizer;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence as PreTokSequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};

use crate::common::quant::dequant_int8_rowwise;
use crate::common::{
    LinearLayer, NativeQuantWeights, RotaryEmbedding1D, load_native_blackwell_weights_filtered_ex,
};

const QWEN_PRETOK_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const MAX_QWEN3_TOKENS: usize = 4096;
const PAD_TOKEN_ID: u32 = 151643;
const FLUX3_PAD_MULTIPLE: usize = 80;

/// Architecture hyperparameters for Qwen3 / Qwen3-VL (4B/8B) text backbones.
#[derive(Debug, Clone)]
pub struct Qwen3VariantConfig {
    pub name: &'static str,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    pub is_vl: bool,
}

impl Qwen3VariantConfig {
    pub fn qwen3_4b() -> Self {
        Self {
            name: "qwen3-4b",
            vocab_size: 151936,
            hidden_size: 2560,
            intermediate_size: 9728,
            num_hidden_layers: 36,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            is_vl: false,
        }
    }

    pub fn qwen3vl_4b() -> Self {
        Self {
            name: "qwen3-vl-4b",
            vocab_size: 151936,
            hidden_size: 2560,
            intermediate_size: 9728,
            num_hidden_layers: 36,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            is_vl: true,
        }
    }

    pub fn qwen3vl_8b() -> Self {
        Self {
            name: "qwen3-vl-8b",
            vocab_size: 151936,
            hidden_size: 4096,
            intermediate_size: 12288,
            num_hidden_layers: 36,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            is_vl: true,
        }
    }

    pub fn qwen3_8b() -> Self {
        Self {
            name: "qwen3-8b",
            vocab_size: 151936,
            hidden_size: 4096,
            intermediate_size: 12288,
            num_hidden_layers: 36,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            is_vl: false,
        }
    }
}

/// Which hidden state representation `CommonQwen3TextEncoder` returns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Qwen3OutputMode {
    /// Final RMSNorm-normalized hidden state `[1, seq, hidden]`.
    LastHiddenNormed,
    /// Unnormalized hidden state after layer `idx` (negative counts from `num_hidden_layers`).
    /// For Z-Image, `HiddenLayer(-2)` matches ComfyUI `layer_idx = -2` (after layer 34 of 36).
    HiddenLayer(isize),
    /// Concatenate raw hidden states captured *before* each listed layer runs
    /// (matching ComfyUI `llama.py` `intermediate_output = [...]`).
    /// For FLUX 3, `vec![4, 8, 12, 16, 20, 24, 28, 32]` yields `[1, seq, 8 * 2560 = 20480]`.
    MultiLayerConcat(Vec<usize>),
}

/// Prompt chat-template and padding profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen3PromptProfile {
    /// Z-Image instruct chat template (no padding, standard `0..seq` positions).
    ZImage { thinking: bool },
    /// FLUX 3 instruct chat template, right-padded to a multiple of 80 with pad pos = 1.
    Flux3,
    /// Generic Qwen3-VL instruct chat template without forced multiple-of-80 padding.
    Qwen3VLInstruct,
}

pub(super) fn load_qwen_tokenizer_from_dir(tok_dir: &Path) -> Result<Tokenizer> {
    let candidates = [
        tok_dir.join("qwen25_tokenizer"),
        tok_dir.join("qwen"),
        tok_dir.to_path_buf(),
    ];
    for dir in &candidates {
        let json_path = dir.join("tokenizer.json");
        if json_path.exists() {
            return Tokenizer::from_file(&json_path).map_err(|e| {
                anyhow::anyhow!(
                    "failed to load Qwen tokenizer from {}: {e}",
                    json_path.display()
                )
            });
        }
        let vocab = dir.join("vocab.json");
        let merges = dir.join("merges.txt");
        if vocab.exists() && merges.exists() {
            let bpe = BPE::from_file(
                vocab.to_str().unwrap_or("vocab.json"),
                merges.to_str().unwrap_or("merges.txt"),
            )
            .build()
            .map_err(|e| anyhow::anyhow!("failed to build Qwen BPE tokenizer: {e}"))?;
            let mut tok = Tokenizer::new(bpe);
            let split = Split::new(
                SplitPattern::Regex(QWEN_PRETOK_REGEX.to_string()),
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .map_err(|e| anyhow::anyhow!("invalid Qwen regex: {e}"))?;
            tok.with_pre_tokenizer(Some(PreTokSequence::new(vec![
                split.into(),
                ByteLevel::new(false, false, false).into(),
            ])));
            return Ok(tok);
        }
    }
    bail!(
        "Qwen tokenizer not found under {} (expected qwen25_tokenizer/tokenizer.json)",
        tok_dir.display()
    );
}

pub(super) fn detect_qwen3_prefix_and_config(
    keys: &[String],
    tensor_shape: &dyn Fn(&str) -> Option<Vec<usize>>,
) -> Result<(String, Qwen3VariantConfig)> {
    let has_visual = keys.iter().any(|k| k.contains("visual."));
    let candidates = [
        "model.language_model.",
        "language_model.model.",
        "model.",
        "",
    ];
    for &prefix in &candidates {
        let probe = format!("{prefix}layers.0.self_attn.q_norm.weight");
        if keys.iter().any(|k| k == &probe) {
            let emb_key = format!("{prefix}embed_tokens.weight");
            let hidden = tensor_shape(&emb_key)
                .and_then(|s| s.get(1).copied())
                .or_else(|| {
                    tensor_shape(&format!("{prefix}layers.0.input_layernorm.weight"))
                        .and_then(|s| s.first().copied())
                })
                .unwrap_or(2560);
            let cfg = match (has_visual, hidden) {
                (true, 4096..) => Qwen3VariantConfig::qwen3vl_8b(),
                (true, _) => Qwen3VariantConfig::qwen3vl_4b(),
                (false, 4096..) => Qwen3VariantConfig::qwen3_8b(),
                (false, _) => Qwen3VariantConfig::qwen3_4b(),
            };
            return Ok((prefix.to_string(), cfg));
        }
    }
    bail!("could not detect Qwen3/Qwen3-VL language_model prefix in checkpoint")
}

/// Format a prompt with the appropriate chat template for `profile`.
pub fn format_qwen3_prompt(text: &str, profile: Qwen3PromptProfile) -> String {
    if text.starts_with("<|im_start|>") {
        return text.to_string();
    }
    match profile {
        Qwen3PromptProfile::ZImage { thinking } => {
            if thinking {
                format!("<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n")
            } else {
                format!(
                    "<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                )
            }
        }
        Qwen3PromptProfile::Flux3 | Qwen3PromptProfile::Qwen3VLInstruct => {
            format!("<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n")
        }
    }
}

/// Build `(token_ids, attention_mask_1_0, position_ids)` for `profile`.
///
/// For `Flux3`: right-pads with `151643` to a multiple of 80 tokens, and assigns
/// `position_ids = cumsum(mask) - 1` for valid tokens and `1` for pad tokens
/// (matching `Flux3Tokenizer` & `Flux3Qwen3VL` in ComfyUI `comfy/text_encoders/flux.py`).
pub fn build_qwen3_token_inputs(
    mut ids: Vec<u32>,
    profile: Qwen3PromptProfile,
) -> (Vec<u32>, Vec<u8>, Vec<u32>) {
    if ids.is_empty() {
        ids.push(PAD_TOKEN_ID);
    }
    if ids.len() > MAX_QWEN3_TOKENS {
        ids.truncate(MAX_QWEN3_TOKENS);
    }
    let valid_len = ids.len();
    let pad_count = match profile {
        Qwen3PromptProfile::Flux3 => {
            let rem = valid_len % FLUX3_PAD_MULTIPLE;
            if rem == 0 {
                0
            } else {
                FLUX3_PAD_MULTIPLE - rem
            }
        }
        _ => 0,
    };
    let total_len = valid_len + pad_count;
    ids.resize(total_len, PAD_TOKEN_ID);
    let mut mask = vec![1u8; valid_len];
    mask.resize(total_len, 0u8);
    let mut pos_ids = Vec::with_capacity(total_len);
    for (i, &m) in mask.iter().enumerate() {
        if m == 1 {
            pos_ids.push(i as u32);
        } else {
            // ComfyUI Flux3Qwen3VL puts padding tokens at RoPE position 1.
            pos_ids.push(1u32);
        }
    }
    (ids, mask, pos_ids)
}

fn build_causal_pad_mask(mask: &[u8], device: &Device) -> Result<Option<Tensor>> {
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
    Ok(Some(Tensor::from_vec(data, (1, 1, seq, seq), device)?))
}

fn compute_rope_for_positions(
    pos_ids: &[u32],
    head_dim: usize,
    rope_theta: f32,
    device: &Device,
    dtype: DType,
) -> Result<(Tensor, Tensor)> {
    let is_contiguous = pos_ids.iter().enumerate().all(|(i, &p)| p == i as u32);
    if is_contiguous {
        return Ok(RotaryEmbedding1D::new(head_dim, rope_theta).forward(
            1,
            pos_ids.len(),
            device,
            dtype,
        )?);
    }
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
        // Duplicate half to match [freqs, freqs] convention of RotaryEmbedding1D.
        for j in 0..half {
            cos_vals.push(cos_vals[start + j]);
            sin_vals.push(sin_vals[start + j]);
        }
    }
    let cos = Tensor::from_vec(cos_vals, (1, seq, head_dim), device)?.to_dtype(dtype)?;
    let sin = Tensor::from_vec(sin_vals, (1, seq, head_dim), device)?.to_dtype(dtype)?;
    Ok((cos, sin))
}

/// Shared quantized/BF16 Qwen3 / Qwen3-VL (4B/8B) text encoder.
/// Supports Z-Image (`HiddenLayer(-2)`), FLUX 3 (`MultiLayerConcat`), and generic 8B Instruct.
pub struct CommonQwen3TextEncoder {
    pub config: Qwen3VariantConfig,
    pub output_mode: Qwen3OutputMode,
    pub prompt_profile: Qwen3PromptProfile,
    embed_weight: Tensor,
    embed_scale: Option<Tensor>,
    embed_convrot_groupsize: usize,
    layers: Vec<Qwen3CommonBlock>,
    final_norm: Option<RmsNorm>,
    tokenizer: Option<Tokenizer>,
    compute_device: Device,
    dtype: DType,
    on_gpu: bool,
    resident_blocks: usize,
}

impl CommonQwen3TextEncoder {
    pub fn load_with_options(
        path: &Path,
        tok_dir: Option<&Path>,
        output_mode: Qwen3OutputMode,
        prompt_profile: Qwen3PromptProfile,
        device: &Device,
        dtype: DType,
        resident_blocks: Option<usize>,
    ) -> Result<Self> {
        let info = anima_weights::inspect_safetensors(path, "text_encoders")?;
        let file = std::fs::File::open(path)
            .with_context(|| format!("failed to open Qwen3 checkpoint {}", path.display()))?;
        // SAFETY: read-only mapping used solely to inspect tensor names and shapes.
        let mmap = unsafe { memmap2::MmapOptions::new().map(&file)? };
        let (_hlen, meta) = safetensors::SafeTensors::read_metadata(&mmap)?;
        let tensors = meta.tensors();
        let keys: Vec<String> = tensors.keys().map(|s| s.to_string()).collect();
        let (prefix, cfg) =
            detect_qwen3_prefix_and_config(&keys, &|k| tensors.get(k).map(|t| t.shape.clone()))?;
        drop(mmap);
        drop(file);
        let _ = info;

        let keep_prefix = prefix.clone();
        let keep_fn = move |name: &str| {
            if name.contains("visual.") || name.ends_with("lm_head.weight") {
                return false;
            }
            keep_prefix.is_empty() || name.starts_with(&keep_prefix)
        };
        let emb_name = format!("{prefix}embed_tokens.weight");
        let force_cpu = move |name: &str| name == emb_name;
        let (dense_gpu, dense_cpu, quant) = load_native_blackwell_weights_filtered_ex(
            path,
            device,
            dtype,
            resident_blocks,
            keep_fn,
            force_cpu,
        )?;
        let mut all_dense = dense_gpu;
        all_dense.extend(dense_cpu);
        let vb = VarBuilder::from_tensors(all_dense, dtype, device);
        let tokenizer = tok_dir.map(load_qwen_tokenizer_from_dir).transpose()?;
        let mut enc = Self::from_varbuilder_inner(
            cfg,
            vb,
            Some(&quant),
            &prefix,
            output_mode,
            prompt_profile,
            tokenizer,
            device,
            dtype,
        )?;
        let total = enc.layers.len();
        enc.resident_blocks = if device.is_cuda() {
            resident_blocks.unwrap_or(total).min(total)
        } else {
            0
        };
        Ok(enc)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_varbuilder(
        config: Qwen3VariantConfig,
        vb: VarBuilder,
        quant: Option<&NativeQuantWeights>,
        prefix: &str,
        output_mode: Qwen3OutputMode,
        prompt_profile: Qwen3PromptProfile,
        tokenizer: Option<Tokenizer>,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        Self::from_varbuilder_inner(
            config,
            vb,
            quant,
            prefix,
            output_mode,
            prompt_profile,
            tokenizer,
            device,
            dtype,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_varbuilder_inner(
        config: Qwen3VariantConfig,
        vb: VarBuilder,
        quant: Option<&NativeQuantWeights>,
        prefix: &str,
        output_mode: Qwen3OutputMode,
        prompt_profile: Qwen3PromptProfile,
        tokenizer: Option<Tokenizer>,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let pvb = if prefix.is_empty() {
            vb
        } else {
            vb.pp(prefix.trim_end_matches('.'))
        };
        let emb_key = format!("{prefix}embed_tokens");
        let (embed_weight, embed_scale, embed_convrot_groupsize) = if let Some(q) = quant
            && let Some(LinearLayer::Int8Rowwise {
                weight,
                scale,
                convrot_groupsize,
            }) = q.layers.get(&emb_key)
        {
            (weight.clone(), Some(scale.clone()), *convrot_groupsize)
        } else {
            (
                pvb.pp("embed_tokens")
                    .get((config.vocab_size, config.hidden_size), "weight")?,
                None,
                0,
            )
        };
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(Qwen3CommonBlock::load(
                pvb.pp(format!("layers.{i}")),
                &format!("{prefix}layers.{i}."),
                &config,
                quant,
            )?);
        }
        let final_norm = rms_norm(config.hidden_size, config.rms_norm_eps, pvb.pp("norm")).ok();
        let resident_blocks = if device.is_cuda() { layers.len() } else { 0 };
        Ok(Self {
            config,
            output_mode,
            prompt_profile,
            embed_weight,
            embed_scale,
            embed_convrot_groupsize,
            layers,
            final_norm,
            tokenizer,
            compute_device: device.clone(),
            dtype,
            on_gpu: device.is_cuda(),
            resident_blocks,
        })
    }

    fn embed_tokens(&self, ids: &[u32], device: &Device) -> Result<Tensor> {
        let emb_dev = self.embed_weight.device();
        let idx = Tensor::from_slice(ids, ids.len(), emb_dev)?;
        let rows = if let Some(scale) = &self.embed_scale {
            let w_rows = self.embed_weight.index_select(&idx, 0)?;
            let s_rows = scale.index_select(&idx, 0)?;
            let mut r = dequant_int8_rowwise(&w_rows, &s_rows, DType::F32)?.to_device(device)?;
            if self.embed_convrot_groupsize > 0 {
                // Regular Hadamard H is symmetric orthogonal (H == H.T), so un-rotating
                // W_rot = W @ H.T gives W = W_rot @ H (matching Qwen35Embedding).
                r = crate::common::quant::apply_convrot_activation(
                    &r,
                    self.embed_convrot_groupsize,
                )?;
            }
            r.to_dtype(self.dtype)?
        } else {
            self.embed_weight
                .index_select(&idx, 0)?
                .to_device(device)?
                .to_dtype(self.dtype)?
        };
        Ok(rows.unsqueeze(0)?)
    }

    /// Forward pass returning hidden states according to `self.output_mode`.
    pub fn forward_tokens(
        &self,
        ids: &[u32],
        mask: &[u8],
        pos_ids: &[u32],
        device: &Device,
    ) -> Result<Tensor> {
        let mut x = self.embed_tokens(ids, device)?;
        let (cos, sin) = compute_rope_for_positions(
            pos_ids,
            self.config.head_dim,
            self.config.rope_theta,
            device,
            self.dtype,
        )?;
        let attn_mask = build_causal_pad_mask(mask, device)?;
        let n_layers = self.layers.len();

        let target_single_layer: Option<usize> = match &self.output_mode {
            Qwen3OutputMode::HiddenLayer(idx) => {
                let resolved = if *idx < 0 {
                    (n_layers as isize + *idx).max(0) as usize
                } else {
                    (*idx as usize).min(n_layers.saturating_sub(1))
                };
                Some(resolved)
            }
            _ => None,
        };
        let mut collected: HashMap<usize, Tensor> = HashMap::new();
        let mut captured_single: Option<Tensor> = None;

        for (i, layer) in self.layers.iter().enumerate() {
            if let Qwen3OutputMode::MultiLayerConcat(ref tap_layers) = self.output_mode
                && tap_layers.contains(&i)
            {
                collected.insert(i, x.clone());
            }
            let streaming = i >= self.resident_blocks && device.is_cuda();
            x = if streaming {
                let mut tmp = layer.clone();
                tmp.move_to_device(device)?;
                tmp.forward(&x, &cos, &sin, attn_mask.as_ref())?
            } else {
                layer.forward(&x, &cos, &sin, attn_mask.as_ref())?
            };
            if target_single_layer == Some(i) {
                captured_single = Some(x.clone());
                break;
            }
        }

        match &self.output_mode {
            Qwen3OutputMode::LastHiddenNormed => {
                if let Some(norm) = &self.final_norm {
                    Ok(norm.forward(&x)?)
                } else {
                    Ok(x)
                }
            }
            Qwen3OutputMode::HiddenLayer(_) => Ok(captured_single.unwrap_or(x)),
            Qwen3OutputMode::MultiLayerConcat(tap_layers) => {
                let mut parts: Vec<Tensor> = Vec::with_capacity(tap_layers.len());
                for &li in tap_layers {
                    if let Some(t) = collected.remove(&li) {
                        parts.push(t);
                    } else if li == n_layers {
                        parts.push(x.clone());
                    } else {
                        bail!("missing tapped hidden state for layer {li} (n_layers={n_layers})");
                    }
                }
                let refs: Vec<&Tensor> = parts.iter().collect();
                Ok(Tensor::cat(&refs, 2)?)
            }
        }
    }

    pub fn encode_text(&self, text: &str, device: &Device) -> Result<(Tensor, Tensor)> {
        let tok = self
            .tokenizer
            .as_ref()
            .context("CommonQwen3TextEncoder has no tokenizer loaded")?;
        let formatted = format_qwen3_prompt(text, self.prompt_profile);
        let enc = tok
            .encode(formatted, false)
            .map_err(|e| anyhow::anyhow!("Qwen3 tokenization failed: {e}"))?;
        let (ids, mask, pos_ids) =
            build_qwen3_token_inputs(enc.get_ids().to_vec(), self.prompt_profile);
        let hidden = self.forward_tokens(&ids, &mask, &pos_ids, device)?;
        let mask_f32: Vec<f32> = mask.iter().map(|&m| m as f32).collect();
        let mask_t = Tensor::from_vec(mask_f32, (1, mask.len()), device)?;
        Ok((hidden, mask_t))
    }

    pub fn default_tokenizer_subdir() -> PathBuf {
        PathBuf::from("qwen25_tokenizer")
    }
}

impl TextEncoder for CommonQwen3TextEncoder {
    fn name(&self) -> &str {
        self.config.name
    }

    fn encode(&self, prompt: &ParsedPrompt, device: &Device) -> Result<Vec<ConditioningEntry>> {
        let text: String = prompt.segments.iter().map(|s| s.text.as_str()).collect();
        let target_dev = if self.on_gpu {
            &self.compute_device
        } else {
            device
        };
        let (hidden, mask) = self.encode_text(&text, target_dev)?;
        let hidden = hidden.to_device(device)?;
        let mask = mask.to_device(device)?;
        let mut entry = ConditioningEntry::new(hidden);
        entry.mask = Some(mask);
        Ok(vec![entry])
    }
}

impl Offloadable for CommonQwen3TextEncoder {
    fn name(&self) -> &str {
        self.config.name
    }

    fn is_on_gpu(&self) -> bool {
        self.on_gpu
    }

    fn move_to_device(&mut self, device: &Device) -> Result<()> {
        let to_gpu = device.is_cuda();
        let target_layers = if to_gpu { self.layers.len() } else { 0 };
        for (i, layer) in self.layers.iter_mut().enumerate() {
            if i < target_layers {
                layer.move_to_device(device)?;
            } else {
                layer.move_to_device(&Device::Cpu)?;
            }
        }
        if let Some(norm) = &mut self.final_norm {
            rms_norm_to_device(norm, device, self.config.rms_norm_eps)?;
        }
        self.resident_blocks = target_layers;
        self.on_gpu = to_gpu;
        if to_gpu {
            self.compute_device = device.clone();
        }
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        let emb = self.embed_weight.elem_count() * self.embed_weight.dtype().size_in_bytes();
        let layers: usize = self.layers.iter().map(|l| l.estimated_bytes()).sum();
        let norm = self.final_norm.as_ref().map(rms_norm_bytes).unwrap_or(0);
        emb + layers + norm
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg() -> Qwen3VariantConfig {
        Qwen3VariantConfig {
            name: "qwen3-tiny",
            vocab_size: 64,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 6,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            is_vl: true,
        }
    }

    fn make_tiny_encoder(
        mode: Qwen3OutputMode,
        profile: Qwen3PromptProfile,
    ) -> Result<CommonQwen3TextEncoder> {
        let cfg = tiny_cfg();
        let dev = Device::Cpu;
        let mut tensors = HashMap::new();
        let ones = |n: usize| Tensor::ones(n, DType::F32, &dev);
        let zeros = |shape: &[usize]| Tensor::zeros(shape, DType::F32, &dev);
        tensors.insert(
            "embed_tokens.weight".into(),
            Tensor::from_vec(
                (0..cfg.vocab_size * cfg.hidden_size)
                    .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
                    .collect(),
                (cfg.vocab_size, cfg.hidden_size),
                &dev,
            )?,
        );
        for i in 0..cfg.num_hidden_layers {
            let p = format!("layers.{i}.");
            tensors.insert(format!("{p}input_layernorm.weight"), ones(cfg.hidden_size)?);
            tensors.insert(
                format!("{p}post_attention_layernorm.weight"),
                ones(cfg.hidden_size)?,
            );
            tensors.insert(
                format!("{p}self_attn.q_proj.weight"),
                zeros(&[cfg.hidden_size, cfg.hidden_size])?,
            );
            tensors.insert(
                format!("{p}self_attn.k_proj.weight"),
                zeros(&[16, cfg.hidden_size])?,
            );
            tensors.insert(
                format!("{p}self_attn.v_proj.weight"),
                zeros(&[16, cfg.hidden_size])?,
            );
            tensors.insert(
                format!("{p}self_attn.o_proj.weight"),
                zeros(&[cfg.hidden_size, cfg.hidden_size])?,
            );
            tensors.insert(format!("{p}self_attn.q_norm.weight"), ones(cfg.head_dim)?);
            tensors.insert(format!("{p}self_attn.k_norm.weight"), ones(cfg.head_dim)?);
            tensors.insert(
                format!("{p}mlp.gate_proj.weight"),
                zeros(&[cfg.intermediate_size, cfg.hidden_size])?,
            );
            tensors.insert(
                format!("{p}mlp.up_proj.weight"),
                zeros(&[cfg.intermediate_size, cfg.hidden_size])?,
            );
            tensors.insert(
                format!("{p}mlp.down_proj.weight"),
                zeros(&[cfg.hidden_size, cfg.intermediate_size])?,
            );
        }
        tensors.insert("norm.weight".into(), ones(cfg.hidden_size)?);
        let vb = VarBuilder::from_tensors(tensors, DType::F32, &dev);
        CommonQwen3TextEncoder::from_varbuilder(
            cfg,
            vb,
            None,
            "",
            mode,
            profile,
            None,
            &dev,
            DType::F32,
        )
    }

    #[test]
    fn prompt_profiles_and_flux3_padding() {
        let z_think = format_qwen3_prompt("a cat", Qwen3PromptProfile::ZImage { thinking: true });
        assert_eq!(
            z_think,
            "<|im_start|>user\na cat<|im_end|>\n<|im_start|>assistant\n"
        );
        let z_nothink =
            format_qwen3_prompt("a cat", Qwen3PromptProfile::ZImage { thinking: false });
        assert!(z_nothink.ends_with("<think>\n\n</think>\n\n"));

        let (ids, mask, pos) =
            build_qwen3_token_inputs(vec![10, 20, 30], Qwen3PromptProfile::Flux3);
        assert_eq!(ids.len(), 80);
        assert_eq!(mask.len(), 80);
        assert_eq!(pos.len(), 80);
        assert_eq!(&mask[..4], &[1, 1, 1, 0]);
        assert_eq!(&pos[..5], &[0, 1, 2, 1, 1]);
        assert_eq!(ids[3], PAD_TOKEN_ID);
    }

    #[test]
    fn output_modes_hidden_layer_and_multilayer_concat() -> Result<()> {
        let dev = Device::Cpu;
        let ids = vec![1u32, 2, 3, 4];
        let mask = vec![1u8, 1, 1, 0];
        let pos = vec![0u32, 1, 2, 1];

        let enc_single = make_tiny_encoder(
            Qwen3OutputMode::HiddenLayer(-2),
            Qwen3PromptProfile::ZImage { thinking: true },
        )?;
        let out_s = enc_single.forward_tokens(&ids, &mask, &pos, &dev)?;
        assert_eq!(out_s.dims(), &[1, 4, 32]);

        let enc_multi = make_tiny_encoder(
            Qwen3OutputMode::MultiLayerConcat(vec![1, 3, 5]),
            Qwen3PromptProfile::Flux3,
        )?;
        let out_m = enc_multi.forward_tokens(&ids, &mask, &pos, &dev)?;
        assert_eq!(out_m.dims(), &[1, 4, 96]);
        Ok(())
    }
}
