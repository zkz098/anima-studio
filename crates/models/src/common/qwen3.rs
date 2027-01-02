use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use tokenizers::SplitDelimiterBehavior;
use tokenizers::Tokenizer;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence as PreTokSequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};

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
    pub fn qwen3_06b() -> Self {
        Self {
            name: "qwen3-0.6b",
            vocab_size: 151936,
            hidden_size: 1024,
            intermediate_size: 3072,
            num_hidden_layers: 28,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            is_vl: false,
        }
    }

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

/// Which hidden state representation a Qwen3 text encoder returns.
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

pub fn load_qwen_tokenizer_from_dir(tok_dir: &Path) -> Result<Tokenizer> {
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

pub fn detect_qwen3_prefix_and_config(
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
                (false, ..=1536) => Qwen3VariantConfig::qwen3_06b(),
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
            pos_ids.push(1u32);
        }
    }
    (ids, mask, pos_ids)
}

pub fn default_qwen3_tokenizer_subdir() -> PathBuf {
    PathBuf::from("qwen25_tokenizer")
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
