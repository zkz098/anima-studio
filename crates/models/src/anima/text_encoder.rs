use std::path::{Path, PathBuf};

use anima_core::{ConditioningEntry, Offloadable, ParsedPrompt, TextEncoder};
use anima_weights::LoraPatch;
use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{
    Embedding, Linear, Module, RmsNorm, VarBuilder, embedding, linear_no_bias, rms_norm,
};
use tokenizers::SplitDelimiterBehavior;
use tokenizers::Tokenizer;
use tokenizers::models::bpe::BPE;
use tokenizers::normalizers::unicode::NFC;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence as PreTokSequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};

use crate::common::{RotaryEmbedding1D, apply_rotary_pos_emb};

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

/// Parse ComfyUI-style prompt emphasis syntax into `(text_segment, weight)` pairs:
/// - `(foo)` -> `1.1`, `((foo))` -> `1.21`
/// - `[foo]` -> `1.0 / 1.1`, `[[foo]]` -> `1.0 / 1.21`
/// - `(foo:1.4)` -> `1.4`, `(foo:0.7)` -> `0.7`
/// - `\(`, `\)`, `\[`, `\]`, and `\\` are preserved as literal characters.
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
                    "failed to load Qwen tokenizer from {}: {e} (place qwen25_tokenizer/ and t5_tokenizer/ under <models_dir>/tokenizers or set ANIMA_TOKENIZER_DIR)",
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
                    "failed to build Qwen BPE tokenizer from {}: {e} (place qwen25_tokenizer/ and t5_tokenizer/ under <models_dir>/tokenizers or set ANIMA_TOKENIZER_DIR)",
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
                "failed to load T5XXL tokenizer from {}: {e} (place qwen25_tokenizer/ and t5_tokenizer/ under <models_dir>/tokenizers or set ANIMA_TOKENIZER_DIR)",
                t5_path.display()
            )
        })?;

        anima_core::diag::stage("tokenizer: loaded");
        Ok(Self { qwen, t5 })
    }

    /// Resolve the tokenizer directory independently of any external UI installation.
    ///
    /// Search order:
    /// 1. `ANIMA_TOKENIZER_DIR` env var
    /// 2. `<models_dir>/tokenizers` (if exists)
    /// 3. `./tokenizers` (if exists)
    /// 4. `<exe_dir>/tokenizers` (if exists)
    /// 5. Platform data dir (`<data_dir>/tokenizers`, if exists)
    /// 6. Fallback `<models_dir>/tokenizers` or `./tokenizers`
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
    /// Mirrors ComfyUI `AnimaTokenizer.tokenize_with_weights`:
    /// - Qwen gets clean un-emphasized text with `min_length = 1` (padded with `151643` if empty).
    /// - T5XXL receives emphasis weights from `(tag:1.2)` / `((tag))` syntax.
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
        // Append T5XXL EOS token (1) with neutral weight 1.0 (total length always <= 512).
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

fn repeat_kv(x: &Tensor, n_rep: usize) -> candle_core::Result<Tensor> {
    if n_rep == 1 {
        return Ok(x.clone());
    }
    let (b, n_kv, s, d) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((b, n_kv, n_rep, s, d))?
        .reshape((b, n_kv * n_rep, s, d))
}

#[derive(Debug, Clone)]
struct Qwen3Attention {
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rms_norm_eps: f64,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    q_norm_w: Tensor,
    k_norm: RmsNorm,
    k_norm_w: Tensor,
}

impl Qwen3Attention {
    fn new(cfg: &Qwen3Config, vb: VarBuilder) -> candle_core::Result<Self> {
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let q_norm_w = vb.pp("q_norm").get(cfg.head_dim, "weight")?;
        let k_norm_w = vb.pp("k_norm").get(cfg.head_dim, "weight")?;
        Ok(Self {
            n_heads: cfg.num_attention_heads,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rms_norm_eps: cfg.rms_norm_eps,
            q_proj: linear_no_bias(h, q_dim, vb.pp("q_proj"))?,
            k_proj: linear_no_bias(h, kv_dim, vb.pp("k_proj"))?,
            v_proj: linear_no_bias(h, kv_dim, vb.pp("v_proj"))?,
            o_proj: linear_no_bias(q_dim, h, vb.pp("o_proj"))?,
            q_norm: rms_norm(cfg.head_dim, cfg.rms_norm_eps, vb.pp("q_norm"))?,
            q_norm_w,
            k_norm: rms_norm(cfg.head_dim, cfg.rms_norm_eps, vb.pp("k_norm"))?,
            k_norm_w,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        causal_mask: Option<&Tensor>,
    ) -> candle_core::Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let q = self
            .q_proj
            .forward(x)?
            .reshape((b, s, self.n_heads, self.head_dim))?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape((b, s, self.n_kv_heads, self.head_dim))?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, s, self.n_kv_heads, self.head_dim))?;
        let scale = (self.head_dim as f64).powf(-0.5);

        // Zero-transpose [B, S, H, D] FA2 fast path with native GQA (zero repeat_kv, zero causal mask!).
        if b == 1 && anima_cuda_ops::supports_flash_attn_bshd(&q) {
            static FIRST_BSHD_ATTN: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(true);
            let trace = FIRST_BSHD_ATTN.swap(false, std::sync::atomic::Ordering::Relaxed);
            if trace {
                anima_core::diag::stage("qwen3_attn: bshd fused_rmsnorm_rope");
            }
            let cos_s = cos.narrow(0, 0, 1)?;
            let sin_s = sin.narrow(0, 0, 1)?;
            let q = anima_cuda_ops::fused_rmsnorm_rope_3d_bshd_bf16(
                &q,
                &self.q_norm_w,
                &cos_s,
                &sin_s,
                self.n_heads,
                self.head_dim,
                self.n_heads * self.head_dim,
                0,
                self.rms_norm_eps as f32,
            )?;
            let k = anima_cuda_ops::fused_rmsnorm_rope_3d_bshd_bf16(
                &k,
                &self.k_norm_w,
                &cos_s,
                &sin_s,
                self.n_kv_heads,
                self.head_dim,
                self.n_kv_heads * self.head_dim,
                0,
                self.rms_norm_eps as f32,
            )?;
            if trace {
                anima_core::diag::stage("qwen3_attn: bshd flash_attn_fa2_bshd");
            }
            let out = anima_cuda_ops::flash_attn_fa2_bshd(&q, &k, &v, scale as f32, true)?;
            if trace {
                anima_core::diag::stage("qwen3_attn: bshd done");
            }
            let out = out.reshape((b, s, self.n_heads * self.head_dim))?;
            return self.o_proj.forward(&out);
        }

        static FIRST_FALLBACK_ATTN: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(true);
        let trace_fb = FIRST_FALLBACK_ATTN.swap(false, std::sync::atomic::Ordering::Relaxed);
        if trace_fb {
            anima_core::diag::stage("qwen3_attn: fallback start");
        }
        let q = self.q_norm.forward(&q)?.transpose(1, 2)?.contiguous()?;
        let k = self.k_norm.forward(&k)?.transpose(1, 2)?.contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;

        let q = apply_rotary_pos_emb(&q, cos, sin)?;
        let k = apply_rotary_pos_emb(&k, cos, sin)?;

        let n_rep = self.n_heads / self.n_kv_heads;
        let k = repeat_kv(&k, n_rep)?;
        let v = repeat_kv(&v, n_rep)?;

        let out = if anima_cuda_ops::supports_flash_attn(&q) {
            if trace_fb {
                anima_core::diag::stage("qwen3_attn: fallback flash_attn_bf16");
            }
            anima_cuda_ops::flash_attn_bf16(&q, &k, &v, scale as f32, true)?
        } else {
            if trace_fb {
                anima_core::diag::stage("qwen3_attn: fallback sdpa");
            }
            let mut attn = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
            if let Some(mask) = causal_mask {
                attn = attn.broadcast_add(mask)?;
            }
            let attn = candle_nn::ops::softmax_last_dim(&attn)?;
            attn.matmul(&v)?
        };
        if trace_fb {
            anima_core::diag::stage("qwen3_attn: fallback done");
        }
        let out =
            out.transpose(1, 2)?
                .contiguous()?
                .reshape((b, s, self.n_heads * self.head_dim))?;
        self.o_proj.forward(&out)
    }
}

#[derive(Debug, Clone)]
struct Qwen3Mlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl Qwen3Mlp {
    fn new(cfg: &Qwen3Config, vb: VarBuilder) -> candle_core::Result<Self> {
        Ok(Self {
            gate_proj: linear_no_bias(cfg.hidden_size, cfg.intermediate_size, vb.pp("gate_proj"))?,
            up_proj: linear_no_bias(cfg.hidden_size, cfg.intermediate_size, vb.pp("up_proj"))?,
            down_proj: linear_no_bias(cfg.intermediate_size, cfg.hidden_size, vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let h = (self.gate_proj.forward(x)?.silu()? * self.up_proj.forward(x)?)?;
        self.down_proj.forward(&h)
    }
}

#[derive(Debug, Clone)]
struct Qwen3Layer {
    input_layernorm: RmsNorm,
    self_attn: Qwen3Attention,
    post_attention_layernorm: RmsNorm,
    mlp: Qwen3Mlp,
}

impl Qwen3Layer {
    fn new(cfg: &Qwen3Config, vb: VarBuilder) -> candle_core::Result<Self> {
        Ok(Self {
            input_layernorm: rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
            self_attn: Qwen3Attention::new(cfg, vb.pp("self_attn"))?,
            post_attention_layernorm: rms_norm(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            mlp: Qwen3Mlp::new(cfg, vb.pp("mlp"))?,
        })
    }

    fn forward(
        &self,
        mut x: Tensor,
        cos: &Tensor,
        sin: &Tensor,
        causal_mask: Option<&Tensor>,
    ) -> candle_core::Result<Tensor> {
        let h = self.input_layernorm.forward(&x)?;
        let h = self.self_attn.forward(&h, cos, sin, causal_mask)?;
        x = (x + h)?;
        let h = self.post_attention_layernorm.forward(&x)?;
        let h = self.mlp.forward(&h)?;
        x + h
    }
}

/// Pure-Candle Qwen3-0.6B text encoder for Anima.
pub struct Qwen3TextEncoder {
    embed_tokens: Embedding,
    layers: Vec<Qwen3Layer>,
    norm: RmsNorm,
    rope: RotaryEmbedding1D,
    tokenizer: AnimaTokenizer,
    dtype: DType,
    device: Device,
}

impl Qwen3TextEncoder {
    pub fn from_safetensors(
        model_path: &Path,
        tokenizer_dir: &Path,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        if !model_path.exists() {
            bail!("Qwen3 text encoder not found: {}", model_path.display());
        }
        let tokenizer = AnimaTokenizer::from_dir(tokenizer_dir)?;
        let cfg = Qwen3Config::qwen3_06b();
        if let Ok(file) = std::fs::File::open(model_path)
            // SAFETY: best-effort read-only mmap to trigger async OS page-cache prefetch.
            && let Ok(mmap) = unsafe { memmap2::MmapOptions::new().map(&file) }
        {
            anima_core::diag::stage("qwen3_te: madvise_willneed");
            anima_cuda_ops::madvise_willneed(&mmap);
        }
        anima_core::diag::stage("qwen3_te: from_mmaped_safetensors");
        // SAFETY: read-only memory mapping of local safetensors weights.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[model_path], dtype, device)? };
        anima_core::diag::stage("qwen3_te: build_from_vb");
        let model = Self::build_from_vb(vb.pp("model"), cfg, tokenizer, dtype, device)?;
        anima_core::diag::stage("qwen3_te: loaded");
        Ok(model)
    }

    pub fn from_safetensors_with_patches(
        model_path: &Path,
        tokenizer_dir: &Path,
        patches: &[LoraPatch],
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let has_clip_patch = patches.iter().any(|p| p.strength_clip.abs() >= 1e-6);
        if !has_clip_patch {
            return Self::from_safetensors(model_path, tokenizer_dir, device, dtype);
        }
        if !model_path.exists() {
            bail!("Qwen3 text encoder not found: {}", model_path.display());
        }
        let tokenizer = AnimaTokenizer::from_dir(tokenizer_dir)?;
        let cfg = Qwen3Config::qwen3_06b();
        let mut tensors = crate::common::load_safetensors_with_quant_and_lora(
            model_path,
            "model",
            &[],
            device,
            dtype,
        )?;
        let applied =
            crate::common::apply_text_encoder_lora_patches(&mut tensors, patches, device, dtype)?;
        if applied > 0 {
            println!("applied {applied} LoRA/LyCORIS patches to Qwen3 text encoder");
        }
        let vb = VarBuilder::from_tensors(tensors, dtype, device);
        Self::build_from_vb(vb.pp("model"), cfg, tokenizer, dtype, device)
    }

    fn build_from_vb(
        vb: VarBuilder,
        cfg: Qwen3Config,
        tokenizer: AnimaTokenizer,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let embed_tokens = embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("embed_tokens"))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Qwen3Layer::new(&cfg, vb.pp(format!("layers.{i}")))?);
        }
        let norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))?;

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            rope: RotaryEmbedding1D::new(cfg.head_dim, cfg.rope_theta),
            tokenizer,
            dtype,
            device: device.clone(),
        })
    }

    fn build_causal_mask(
        seq_len: usize,
        dtype: DType,
        device: &Device,
    ) -> candle_core::Result<Option<Tensor>> {
        if seq_len <= 1 {
            return Ok(None);
        }
        let mut mask = vec![0.0f32; seq_len * seq_len];
        for i in 0..seq_len {
            for j in (i + 1)..seq_len {
                mask[i * seq_len + j] = f32::NEG_INFINITY;
            }
        }
        let t = Tensor::from_vec(mask, (1, 1, seq_len, seq_len), device)?.to_dtype(dtype)?;
        Ok(Some(t))
    }

    pub fn forward_ids(&self, input_ids: &Tensor) -> Result<Tensor> {
        let (b, s) = input_ids.dims2()?;
        let use_fa2 = anima_cuda_ops::cuda_available()
            && input_ids.device().is_cuda()
            && self.dtype == DType::BF16
            && anima_cuda_ops::selected_attn_backend() != anima_cuda_ops::AttnBackend::Sdpa;
        anima_core::diag::stage(format!(
            "qwen3_te: forward_ids start (b={b}, s={s}, use_fa2={use_fa2})"
        ));
        let mut x = self.embed_tokens.forward(input_ids)?;
        let (cos, sin) = self.rope.forward(b, s, x.device(), self.dtype)?;
        let mask = if use_fa2 {
            None
        } else {
            Self::build_causal_mask(s, self.dtype, x.device())?
        };

        for (i, layer) in self.layers.iter().enumerate() {
            if i == 0 {
                anima_core::diag::stage("qwen3_te: layer 0 start");
            }
            x = layer.forward(x, &cos, &sin, mask.as_ref())?;
            if i == 0 {
                anima_core::diag::stage("qwen3_te: layer 0 done");
            }
        }
        let out = self.norm.forward(&x)?;
        anima_core::diag::stage("qwen3_te: forward_ids done");
        Ok(out)
    }

    /// Encode plain prompt text directly into an `Anima` `ConditioningEntry`.
    pub fn encode_prompt(&self, text: &str) -> Result<ConditioningEntry> {
        let (qwen_ids, t5_ids, t5_weights) = self.tokenizer.encode(text)?;
        let q_len = qwen_ids.len();
        let t_len = t5_ids.len();

        let q_tensor = Tensor::from_vec(qwen_ids, (1, q_len), &self.device)?;
        let embeds = self.forward_ids(&q_tensor)?;

        let t5_ids_t = Tensor::from_vec(t5_ids, (1, t_len), &self.device)?;
        let t5_weights_t =
            Tensor::from_vec(t5_weights, (1, t_len, 1), &self.device)?.to_dtype(embeds.dtype())?;

        let mut entry = ConditioningEntry::new(embeds);
        entry.t5xxl_ids = Some(t5_ids_t);
        entry.t5xxl_weights = Some(t5_weights_t);
        let _ = input_check(&entry.embeds);
        Ok(entry)
    }
}

fn input_check(t: &Tensor) -> usize {
    let _ = t.i(0);
    t.rank()
}

impl TextEncoder for Qwen3TextEncoder {
    fn name(&self) -> &str {
        "qwen3-0.6b-anima"
    }

    fn encode(&self, prompt: &ParsedPrompt, _device: &Device) -> Result<Vec<ConditioningEntry>> {
        let entry = self.encode_prompt(&prompt.raw)?;
        Ok(vec![entry])
    }
}

fn move_linear_to(l: &mut Linear, device: &Device) -> candle_core::Result<()> {
    let w = l.weight().to_device(device)?;
    let b = match l.bias() {
        Some(b) => Some(b.to_device(device)?),
        None => None,
    };
    *l = Linear::new(w, b);
    Ok(())
}

fn linear_bytes(l: &Linear) -> usize {
    l.weight().elem_count() * l.weight().dtype().size_in_bytes()
        + l.bias()
            .map(|b| b.elem_count() * b.dtype().size_in_bytes())
            .unwrap_or(0)
}

impl Offloadable for Qwen3TextEncoder {
    fn name(&self) -> &str {
        "qwen3-0.6b-anima"
    }

    fn estimated_bytes(&self) -> usize {
        let emb_b = self.embed_tokens.embeddings().elem_count()
            * self.embed_tokens.embeddings().dtype().size_in_bytes();
        let norm_b = self.norm.weight().elem_count() * self.norm.weight().dtype().size_in_bytes();
        let layers_b: usize = self
            .layers
            .iter()
            .map(|l| {
                linear_bytes(&l.self_attn.q_proj)
                    + linear_bytes(&l.self_attn.k_proj)
                    + linear_bytes(&l.self_attn.v_proj)
                    + linear_bytes(&l.self_attn.o_proj)
                    + l.self_attn.q_norm_w.elem_count()
                        * l.self_attn.q_norm_w.dtype().size_in_bytes()
                    + l.self_attn.k_norm_w.elem_count()
                        * l.self_attn.k_norm_w.dtype().size_in_bytes()
                    + linear_bytes(&l.mlp.gate_proj)
                    + linear_bytes(&l.mlp.up_proj)
                    + linear_bytes(&l.mlp.down_proj)
                    + l.input_layernorm.weight().elem_count()
                        * l.input_layernorm.weight().dtype().size_in_bytes()
                    + l.post_attention_layernorm.weight().elem_count()
                        * l.post_attention_layernorm.weight().dtype().size_in_bytes()
            })
            .sum();
        emb_b + norm_b + layers_b
    }

    fn is_on_gpu(&self) -> bool {
        self.device.is_cuda()
    }

    fn move_to_device(&mut self, device: &Device) -> Result<()> {
        let emb_w = self.embed_tokens.embeddings().to_device(device)?;
        let emb_dim = emb_w.dims()[1];
        self.embed_tokens = Embedding::new(emb_w, emb_dim);
        for l in &mut self.layers {
            let iln_w = l.input_layernorm.weight().to_device(device)?;
            l.input_layernorm = RmsNorm::new(iln_w, 1e-6);
            let pln_w = l.post_attention_layernorm.weight().to_device(device)?;
            l.post_attention_layernorm = RmsNorm::new(pln_w, 1e-6);
            move_linear_to(&mut l.self_attn.q_proj, device)?;
            move_linear_to(&mut l.self_attn.k_proj, device)?;
            move_linear_to(&mut l.self_attn.v_proj, device)?;
            move_linear_to(&mut l.self_attn.o_proj, device)?;
            let qnw = l.self_attn.q_norm_w.to_device(device)?;
            l.self_attn.q_norm = RmsNorm::new(qnw.clone(), l.self_attn.rms_norm_eps);
            l.self_attn.q_norm_w = qnw;
            let knw = l.self_attn.k_norm_w.to_device(device)?;
            l.self_attn.k_norm = RmsNorm::new(knw.clone(), l.self_attn.rms_norm_eps);
            l.self_attn.k_norm_w = knw;
            move_linear_to(&mut l.mlp.gate_proj, device)?;
            move_linear_to(&mut l.mlp.up_proj, device)?;
            move_linear_to(&mut l.mlp.down_proj, device)?;
        }
        let nw = self.norm.weight().to_device(device)?;
        self.norm = RmsNorm::new(nw, 1e-6);
        self.device = device.clone();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_emphasis_parsing() {
        let segs = parse_prompt_emphasis("1girl, (silver hair:1.3), ((blue eyes)), \\(escaped\\)");
        assert_eq!(segs[0], ("1girl, ".to_string(), 1.0));
        assert_eq!(segs[1].0, "silver hair");
        assert!((segs[1].1 - 1.3).abs() < 1e-5);
        assert_eq!(segs[3].0, "blue eyes");
        assert!((segs[3].1 - 1.21).abs() < 1e-5);
        assert_eq!(segs[4].0, ", (escaped)");
        assert!((segs[4].1 - 1.0).abs() < 1e-5);
    }

    #[test]
    fn prompt_deemphasis_brackets_and_escapes() {
        let segs = parse_prompt_emphasis("[blurry], [[lowres]], \\[tag\\]");
        assert_eq!(segs[0].0, "blurry");
        assert!((segs[0].1 - (1.0 / 1.1)).abs() < 1e-5);
        assert_eq!(segs[2].0, "lowres");
        assert!((segs[2].1 - (1.0 / 1.21)).abs() < 1e-5);
        assert_eq!(segs[3].0, ", [tag]");
        assert!((segs[3].1 - 1.0).abs() < 1e-5);
    }

    #[test]
    fn real_tokenizer_splits_digits_and_truncates_t5() -> Result<()> {
        let tok_dir = AnimaTokenizer::resolve_dir(None);
        if !tok_dir.join("qwen25_tokenizer").join("vocab.json").exists()
            || !tok_dir.join("t5_tokenizer").join("tokenizer.json").exists()
        {
            return Ok(());
        }
        let tok = AnimaTokenizer::from_dir(&tok_dir)?;
        let (q_ids, _, _) = tok.encode("2026")?;
        assert_eq!(
            q_ids.len(),
            4,
            "Qwen regex pre-tokenizer must split digits individually, got {q_ids:?}"
        );
        let long_prompt = "anime girl ".repeat(700);
        let (q_long, t5_long, t5_w) = tok.encode(&long_prompt)?;
        assert!(q_long.len() <= MAX_QWEN_TOKENS);
        assert_eq!(t5_long.len(), 512);
        assert_eq!(t5_w.len(), 512);
        assert_eq!(*t5_long.last().unwrap(), 1);
        assert!((t5_w.last().unwrap() - 1.0).abs() < 1e-6);
        Ok(())
    }
}
