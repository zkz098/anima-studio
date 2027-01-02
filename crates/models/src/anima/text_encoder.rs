use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use tokenizers::SplitDelimiterBehavior;
use tokenizers::Tokenizer;
use tokenizers::models::bpe::BPE;
use tokenizers::normalizers::unicode::NFC;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence as PreTokSequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};

const QWEN_PRETOK_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const MAX_QWEN_TOKENS: usize = 1024;
const MAX_T5_CONTENT_TOKENS: usize = 511;

/// Configuration matching `Qwen3_06BConfig` in `/home/zkz098/ComfyUI/comfy/text_encoders/llama.py`.
#[derive(Debug, Clone)]
pub struct Qwen3Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
}

impl Qwen3Config {
    pub fn qwen3_06b() -> Self {
        Self {
            vocab_size: 151936,
            hidden_size: 1024,
            intermediate_size: 3072,
            num_hidden_layers: 28,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
        }
    }
}

fn flush_segment(buf: &mut String, weight_stack: &[f32], out: &mut Vec<(String, f32)>) {
    if !buf.is_empty() {
        let w = *weight_stack.last().unwrap_or(&1.0);
        out.push((std::mem::take(buf), w));
    }
}

fn find_matching_delim(
    chars: &[char],
    open_idx: usize,
    open_ch: char,
    close_ch: char,
) -> (usize, usize) {
    let mut depth = 1usize;
    let mut j = open_idx + 1;
    while j < chars.len() && depth > 0 {
        if chars[j] == '\\' && j + 1 < chars.len() {
            j += 2;
            continue;
        }
        if chars[j] == open_ch {
            depth += 1;
        } else if chars[j] == close_ch {
            depth -= 1;
        }
        j += 1;
    }
    let inner_end = if depth == 0 { j - 1 } else { chars.len() };
    (inner_end, j)
}

fn split_top_level_weight(inner: &[char]) -> Option<(String, f32)> {
    let mut sub_depth = 0usize;
    let mut colon_idx: Option<usize> = None;
    for (k, &ic) in inner.iter().enumerate() {
        match ic {
            '\\' => continue,
            '(' => sub_depth += 1,
            ')' => sub_depth = sub_depth.saturating_sub(1),
            ':' if sub_depth == 0 => colon_idx = Some(k),
            _ => {}
        }
    }
    let ci = colon_idx?;
    let w_str: String = inner[ci + 1..].iter().collect();
    let parsed_w = w_str.trim().parse::<f32>().ok()?;
    let content: String = inner[..ci].iter().collect();
    Some((content, parsed_w))
}

/// Parse ComfyUI-style prompt emphasis syntax into `(text_segment, weight)` pairs.
pub fn parse_prompt_emphasis(input: &str) -> Vec<(String, f32)> {
    let chars: Vec<char> = input.chars().collect();
    let mut out: Vec<(String, f32)> = Vec::new();
    let mut buf = String::new();
    let mut weight_stack: Vec<f32> = vec![1.0];
    let mut delim_stack: Vec<char> = Vec::new();
    let mut i = 0;

    while i < chars.len() {
        let c = chars[i];
        if c == '\\' && i + 1 < chars.len() && matches!(chars[i + 1], '(' | ')' | '[' | ']' | '\\')
        {
            buf.push(chars[i + 1]);
            i += 2;
            continue;
        }
        if c == '(' {
            flush_segment(&mut buf, &weight_stack, &mut out);
            let (inner_end, next_i) = find_matching_delim(&chars, i, '(', ')');
            let cur_w = *weight_stack.last().unwrap_or(&1.0);
            if let Some((content, parsed_w)) = split_top_level_weight(&chars[i + 1..inner_end]) {
                let combined = cur_w * parsed_w;
                for (seg, sw) in parse_prompt_emphasis(&content) {
                    out.push((seg, sw * combined));
                }
                i = next_i;
            } else {
                weight_stack.push(cur_w * 1.1);
                delim_stack.push(')');
                i += 1;
            }
            continue;
        }
        if c == '[' {
            flush_segment(&mut buf, &weight_stack, &mut out);
            let cur_w = *weight_stack.last().unwrap_or(&1.0);
            weight_stack.push(cur_w / 1.1);
            delim_stack.push(']');
            i += 1;
            continue;
        }
        if let Some(&expected_close) = delim_stack.last()
            && c == expected_close
            && weight_stack.len() > 1
        {
            flush_segment(&mut buf, &weight_stack, &mut out);
            weight_stack.pop();
            delim_stack.pop();
            i += 1;
            continue;
        }
        buf.push(c);
        i += 1;
    }

    flush_segment(&mut buf, &weight_stack, &mut out);
    out.into_iter().filter(|(s, _)| !s.is_empty()).collect()
}

/// Dual tokenizer used by Anima: Qwen3-0.6B (from `qwen25_tokenizer`) + T5XXL (from `t5_tokenizer`).
pub struct AnimaTokenizer {
    qwen: Tokenizer,
    t5: Tokenizer,
}

fn find_tokenizer_subdir(root: &Path, candidates: &[&str]) -> PathBuf {
    for name in candidates {
        let p = root.join(name);
        if p.exists() {
            return p;
        }
    }
    root.join(candidates[0])
}

impl AnimaTokenizer {
    pub fn from_dir(tok_dir: &Path) -> Result<Self> {
        let qwen_dir = find_tokenizer_subdir(tok_dir, &["qwen25_tokenizer", "qwen"]);
        let qwen_json = qwen_dir.join("tokenizer.json");
        anima_core::diag::stage(format!(
            "tokenizer: loading qwen from {}",
            qwen_dir.display()
        ));
        let qwen = if qwen_json.exists() {
            Tokenizer::from_file(&qwen_json).map_err(|e| {
                anyhow::anyhow!(
                    "failed to load Qwen tokenizer from {}: {e}",
                    qwen_json.display()
                )
            })?
        } else {
            let vocab = qwen_dir.join("vocab.json");
            let merges = qwen_dir.join("merges.txt");
            let bpe = BPE::from_file(
                vocab.to_str().context("non-utf8 qwen vocab path")?,
                merges.to_str().context("non-utf8 qwen merges path")?,
            )
            .build()
            .map_err(|e| {
                anyhow::anyhow!(
                    "failed to build Qwen BPE tokenizer from {}: {e}",
                    qwen_dir.display()
                )
            })?;
            let mut tok = Tokenizer::new(bpe);
            tok.with_normalizer(Some(NFC))
                .map_err(|e| anyhow::anyhow!("failed to set Qwen NFC normalizer: {e}"))?;
            let regex_split = Split::new(
                SplitPattern::Regex(QWEN_PRETOK_REGEX.to_string()),
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .map_err(|e| anyhow::anyhow!("failed to compile Qwen pre-tokenizer regex: {e}"))?;
            let pre_tok = PreTokSequence::new(vec![
                regex_split.into(),
                ByteLevel::new(false, false, false).into(),
            ]);
            tok.with_pre_tokenizer(Some(pre_tok));
            tok.with_decoder(Some(ByteLevel::new(false, false, false)));
            tok
        };

        let t5_dir = find_tokenizer_subdir(tok_dir, &["t5_tokenizer", "t5"]);
        let t5_path = t5_dir.join("tokenizer.json");
        anima_core::diag::stage(format!("tokenizer: loading t5 from {}", t5_path.display()));
        let t5 = Tokenizer::from_file(&t5_path).map_err(|e| {
            anyhow::anyhow!(
                "failed to load T5XXL tokenizer from {}: {e}",
                t5_path.display()
            )
        })?;

        anima_core::diag::stage("tokenizer: loaded");
        Ok(Self { qwen, t5 })
    }

    pub fn resolve_dir(models_dir: Option<&Path>) -> PathBuf {
        if let Some(dir) = crate::anima::tokenizer_dir_override() {
            return dir;
        }
        if let Ok(dir) = std::env::var("ANIMA_TOKENIZER_DIR") {
            let trimmed = dir.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
        if let Some(mdir) = models_dir {
            let candidate = mdir.join("tokenizers");
            if candidate.exists() {
                return candidate;
            }
        }
        let cwd_tok = PathBuf::from("tokenizers");
        if cwd_tok.exists() {
            return cwd_tok;
        }
        if let Ok(exe) = std::env::current_exe()
            && let Some(exe_dir) = exe.parent()
        {
            let exe_tok = exe_dir.join("tokenizers");
            if exe_tok.exists() {
                return exe_tok;
            }
        }
        if let Some(data_dir) = anima_weights::platform_data_dir() {
            let data_tok = data_dir.join("tokenizers");
            if data_tok.exists() {
                return data_tok;
            }
        }
        models_dir.map(|d| d.join("tokenizers")).unwrap_or(cwd_tok)
    }

    /// Encode prompt into `(qwen_ids, t5_ids, t5_weights)`.
    pub fn encode(&self, text: &str) -> Result<(Vec<u32>, Vec<u32>, Vec<f32>)> {
        anima_core::diag::stage("tokenizer: encode start");
        let segments = parse_prompt_emphasis(text);
        let clean_text = if segments.is_empty() {
            text.to_string()
        } else {
            segments.iter().map(|(s, _)| s.as_str()).collect::<String>()
        };

        let qwen_enc = self
            .qwen
            .encode(clean_text.as_str(), false)
            .map_err(|e| anyhow::anyhow!("qwen tokenize error: {e}"))?;
        let mut qwen_ids = qwen_enc.get_ids().to_vec();
        if qwen_ids.is_empty() {
            qwen_ids.push(151643);
        }
        qwen_ids.truncate(MAX_QWEN_TOKENS);

        let mut t5_ids: Vec<u32> = Vec::new();
        let mut t5_weights: Vec<f32> = Vec::new();
        for (seg_text, weight) in &segments {
            let t5_enc = self
                .t5
                .encode(seg_text.as_str(), false)
                .map_err(|e| anyhow::anyhow!("t5 tokenize error: {e}"))?;
            for &id in t5_enc.get_ids() {
                if t5_ids.len() >= MAX_T5_CONTENT_TOKENS {
                    break;
                }
                t5_ids.push(id);
                t5_weights.push(*weight);
            }
            if t5_ids.len() >= MAX_T5_CONTENT_TOKENS {
                break;
            }
        }
        t5_ids.push(1);
        t5_weights.push(1.0);
        anima_core::diag::stage(format!(
            "tokenizer: encode done (qwen={}, t5={})",
            qwen_ids.len(),
            t5_ids.len()
        ));
        Ok((qwen_ids, t5_ids, t5_weights))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_emphasis_weights_and_escapes() {
        let segs = parse_prompt_emphasis("a (cat:1.4), ((dog)), [bird], \\(lit\\)");
        assert_eq!(segs[0].0, "a ");
        assert!((segs[0].1 - 1.0).abs() < 1e-5);
        assert_eq!(segs[1].0, "cat");
        assert!((segs[1].1 - 1.4).abs() < 1e-5);
        assert_eq!(segs[3].0, "dog");
        assert!((segs[3].1 - 1.21).abs() < 1e-4);
        assert_eq!(segs[5].0, "bird");
        assert!((segs[5].1 - (1.0 / 1.1)).abs() < 1e-4);
        assert_eq!(segs[6].0, ", (lit)");
    }
}
