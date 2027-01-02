use std::path::Path;

use anyhow::{Result, bail};
use tokenizers::SplitDelimiterBehavior;
use tokenizers::Tokenizer;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence as PreTokSequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};

const QWEN_PRETOK_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Configuration matching `Qwen35Config` in `/home/zkz098/ComfyUI/comfy/text_encoders/qwen35.py`.
#[derive(Debug, Clone)]
pub struct Qwen35Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub partial_rotary_factor: f32,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub conv_kernel_size: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    /// `true` for full attention layer, `false` for linear attention (GatedDeltaNet).
    pub is_full_attn: Vec<bool>,
}

impl Qwen35Config {
    pub fn qwen35_9b() -> Self {
        let n = 32usize;
        Self {
            vocab_size: 248320,
            hidden_size: 4096,
            intermediate_size: 12288,
            num_hidden_layers: n,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 256,
            partial_rotary_factor: 0.25,
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            conv_kernel_size: 4,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
            is_full_attn: (0..n).map(|i| (i + 1) % 4 == 0).collect(),
        }
    }

    pub fn rotary_dim(&self) -> usize {
        (self.head_dim as f32 * self.partial_rotary_factor) as usize
    }
}

/// Load a Qwen3.5 tokenizer from `tokenizer.json` or `vocab.json` + `merges.txt`.
pub fn load_qwen35_tokenizer(tok_dir: &Path) -> Result<Tokenizer> {
    let json_path = tok_dir.join("tokenizer.json");
    if json_path.exists() {
        return Tokenizer::from_file(&json_path)
            .map_err(|e| anyhow::anyhow!("failed to load tokenizer {}: {e}", json_path.display()));
    }
    let vocab_path = tok_dir.join("vocab.json");
    let merges_path = tok_dir.join("merges.txt");
    if vocab_path.exists() && merges_path.exists() {
        let bpe = BPE::from_file(
            &vocab_path.to_string_lossy(),
            &merges_path.to_string_lossy(),
        )
        .build()
        .map_err(|e| anyhow::anyhow!("failed to build Qwen3.5 BPE tokenizer: {e}"))?;
        let mut tok = Tokenizer::new(bpe);
        let split = Split::new(
            SplitPattern::Regex(QWEN_PRETOK_REGEX.to_string()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|e| anyhow::anyhow!("failed to build Qwen3.5 regex pre-tokenizer: {e}"))?;
        tok.with_pre_tokenizer(Some(PreTokSequence::new(vec![
            split.into(),
            ByteLevel::new(false, false, false).into(),
        ])));
        let cfg_path = tok_dir.join("tokenizer_config.json");
        if cfg_path.exists()
            && let Ok(text) = std::fs::read_to_string(&cfg_path)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&text)
            && let Some(atd) = val.get("added_tokens_decoder").and_then(|v| v.as_object())
        {
            let mut entries: Vec<(usize, &serde_json::Value)> = atd
                .iter()
                .filter_map(|(k, v)| k.parse::<usize>().ok().map(|id| (id, v)))
                .collect();
            entries.sort_by_key(|(id, _)| *id);
            let mut added_tokens: Vec<tokenizers::AddedToken> = Vec::with_capacity(entries.len());
            for (_id, entry) in entries {
                let Some(content) = entry.get("content").and_then(|v| v.as_str()) else {
                    continue;
                };
                let special = entry
                    .get("special")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let lstrip = entry
                    .get("lstrip")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let rstrip = entry
                    .get("rstrip")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let normalized = entry
                    .get("normalized")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let single_word = entry
                    .get("single_word")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let tok_entry = tokenizers::AddedToken::from(content, special)
                    .lstrip(lstrip)
                    .rstrip(rstrip)
                    .normalized(normalized)
                    .single_word(single_word);
                added_tokens.push(tok_entry);
            }
            let _ = tok.add_tokens(added_tokens);
        } else {
            let added = [
                "<|endoftext|>",
                "<|im_start|>",
                "<|im_end|>",
                "<think>",
                "</think>",
            ];
            let specials: Vec<tokenizers::AddedToken> = added
                .iter()
                .map(|t| tokenizers::AddedToken::from(*t, true))
                .collect();
            let _ = tok.add_special_tokens(specials);
        }
        return Ok(tok);
    }
    bail!(
        "Qwen3.5 tokenizer files not found in {} (expected tokenizer.json or vocab.json+merges.txt)",
        tok_dir.display()
    )
}

/// Apply the MOSS-Image chat template from `comfy/text_encoders/moss_image.py`.
pub fn format_moss_prompt(text: &str) -> String {
    if text.starts_with("<|im_start|>") {
        text.to_string()
    } else {
        format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n",
            text.trim()
        )
    }
}
