use std::path::{Path, PathBuf};

use anima_core::{ConditioningEntry, Offloadable, ParsedPrompt, TextEncoder};
use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{
    Embedding, Linear, Module, RmsNorm, VarBuilder, embedding, linear_no_bias, rms_norm,
};
use tokenizers::Tokenizer;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;

use crate::common::{RotaryEmbedding1D, apply_rotary_pos_emb};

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

/// Parse ComfyUI-style prompt emphasis syntax into `(text_segment, weight)` pairs:
/// - `(foo)` -> `1.1`, `((foo))` -> `1.21`
/// - `(foo:1.4)` -> `1.4`, `(foo:0.7)` -> `0.7`
/// - `\(` and `\)` are preserved as literal parentheses.
pub fn parse_prompt_emphasis(input: &str) -> Vec<(String, f32)> {
    let chars: Vec<char> = input.chars().collect();
    let mut out: Vec<(String, f32)> = Vec::new();
    let mut buf = String::new();
    let mut weight_stack: Vec<f32> = vec![1.0];
    let mut i = 0;

    while i < chars.len() {
        let c = chars[i];
        if c == '\\' && i + 1 < chars.len() && matches!(chars[i + 1], '(' | ')' | '\\') {
            buf.push(chars[i + 1]);
            i += 2;
            continue;
        }
        if c == '(' {
            if !buf.is_empty() {
                let w = *weight_stack.last().unwrap_or(&1.0);
                out.push((std::mem::take(&mut buf), w));
            }
            // Scan matching ')' to check if an explicit `:weight` suffix is present.
            let mut depth = 1usize;
            let mut j = i + 1;
            while j < chars.len() && depth > 0 {
                if chars[j] == '\\' && j + 1 < chars.len() {
                    j += 2;
                    continue;
                }
                if chars[j] == '(' {
                    depth += 1;
                } else if chars[j] == ')' {
                    depth -= 1;
                }
                j += 1;
            }
            let inner_end = if depth == 0 { j - 1 } else { chars.len() };
            let inner: String = chars[i + 1..inner_end].iter().collect();

            // Check top-level `:float` suffix inside this parenthesis group.
            let mut sub_depth = 0usize;
            let mut colon_idx: Option<usize> = None;
            let inner_chars: Vec<char> = inner.chars().collect();
            for (k, &ic) in inner_chars.iter().enumerate() {
                if ic == '\\' {
                    continue;
                }
                if ic == '(' {
                    sub_depth += 1;
                } else if ic == ')' {
                    sub_depth = sub_depth.saturating_sub(1);
                } else if ic == ':' && sub_depth == 0 {
                    colon_idx = Some(k);
                }
            }
            if let Some(ci) = colon_idx {
                let w_str: String = inner_chars[ci + 1..].iter().collect();
                if let Ok(parsed_w) = w_str.trim().parse::<f32>() {
                    let content: String = inner_chars[..ci].iter().collect();
                    let cur_w = *weight_stack.last().unwrap_or(&1.0);
                    let combined = cur_w * parsed_w;
                    // Recursively parse nested groups inside `content` with `combined` baseline.
                    for (seg, sw) in parse_prompt_emphasis(&content) {
                        out.push((seg, sw * combined));
                    }
                    i = j;
                    continue;
                }
            }

            let cur_w = *weight_stack.last().unwrap_or(&1.0);
            weight_stack.push(cur_w * 1.1);
            i += 1;
            continue;
        }
        if c == ')' && weight_stack.len() > 1 {
            if !buf.is_empty() {
                let w = *weight_stack.last().unwrap_or(&1.0);
                out.push((std::mem::take(&mut buf), w));
            }
            weight_stack.pop();
            i += 1;
            continue;
        }
        buf.push(c);
        i += 1;
    }

    if !buf.is_empty() {
        let w = *weight_stack.last().unwrap_or(&1.0);
        out.push((buf, w));
    }

    out.into_iter().filter(|(s, _)| !s.is_empty()).collect()
}

/// Dual tokenizer used by Anima: Qwen3-0.6B (from `qwen25_tokenizer`) + T5XXL (from `t5_tokenizer`).
pub struct AnimaTokenizer {
    qwen: Tokenizer,
    t5: Tokenizer,
}

impl AnimaTokenizer {
    pub fn from_comfy_dir(te_dir: &Path) -> Result<Self> {
        let qwen_dir = te_dir.join("qwen25_tokenizer");
        let vocab = qwen_dir.join("vocab.json");
        let merges = qwen_dir.join("merges.txt");
        let bpe = BPE::from_file(
            vocab.to_str().context("non-utf8 qwen vocab path")?,
            merges.to_str().context("non-utf8 qwen merges path")?,
        )
        .build()
        .map_err(|e| anyhow::anyhow!("failed to build Qwen BPE tokenizer: {e}"))?;
        let mut qwen = Tokenizer::new(bpe);
        qwen.with_pre_tokenizer(Some(ByteLevel::new(false, false, false)));
        qwen.with_decoder(Some(ByteLevel::new(false, false, false)));

        let t5_path = te_dir.join("t5_tokenizer").join("tokenizer.json");
        let t5 = Tokenizer::from_file(&t5_path)
            .map_err(|e| anyhow::anyhow!("failed to load T5XXL tokenizer from {}: {e}", t5_path.display()))?;

        Ok(Self { qwen, t5 })
    }

    pub fn default_comfy_dir() -> PathBuf {
        if let Ok(dir) = std::env::var("ANIMA_TOKENIZER_DIR") {
            return PathBuf::from(dir);
        }
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(home).join("ComfyUI/comfy/text_encoders");
        }
        PathBuf::from("/home/zkz098/ComfyUI/comfy/text_encoders")
    }

    /// Encode prompt into `(qwen_ids, t5_ids, t5_weights)`.
    /// Mirrors ComfyUI `AnimaTokenizer.tokenize_with_weights`:
    /// - Qwen gets clean un-emphasized text with `min_length = 1` (padded with `151643` if empty).
    /// - T5XXL receives emphasis weights from `(tag:1.2)` / `((tag))` syntax.
    pub fn encode(&self, text: &str) -> Result<(Vec<u32>, Vec<u32>, Vec<f32>)> {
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

        let mut t5_ids: Vec<u32> = Vec::new();
        let mut t5_weights: Vec<f32> = Vec::new();
        for (seg_text, weight) in &segments {
            let t5_enc = self
                .t5
                .encode(seg_text.as_str(), false)
                .map_err(|e| anyhow::anyhow!("t5 tokenize error: {e}"))?;
            for &id in t5_enc.get_ids() {
                t5_ids.push(id);
                t5_weights.push(*weight);
            }
        }
        // Append T5XXL EOS token (1) with neutral weight 1.0.
        t5_ids.push(1);
        t5_weights.push(1.0);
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
            let out = anima_cuda_ops::flash_attn_fa2_bshd(&q, &k, &v, scale as f32, true)?;
            let out = out.reshape((b, s, self.n_heads * self.head_dim))?;
            return self.o_proj.forward(&out);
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
            anima_cuda_ops::flash_attn_bf16(&q, &k, &v, scale as f32, true)?
        } else {
            let mut attn = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
            if let Some(mask) = causal_mask {
                attn = attn.broadcast_add(mask)?;
            }
            let attn = candle_nn::ops::softmax_last_dim(&attn)?;
            attn.matmul(&v)?
        };
        let out = out
            .transpose(1, 2)?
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
        let tokenizer = AnimaTokenizer::from_comfy_dir(tokenizer_dir)?;
        let cfg = Qwen3Config::qwen3_06b();
        // SAFETY: read-only memory mapping of local safetensors weights.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[model_path], dtype, device)? };
        let vb = vb.pp("model");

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
        let mut x = self.embed_tokens.forward(input_ids)?;
        let (cos, sin) = self.rope.forward(b, s, x.device(), self.dtype)?;
        let use_fa2 = anima_cuda_ops::cuda_available()
            && x.device().is_cuda()
            && self.dtype == DType::BF16
            && anima_cuda_ops::selected_attn_backend() != anima_cuda_ops::AttnBackend::Sdpa;
        let mask = if use_fa2 {
            None
        } else {
            Self::build_causal_mask(s, self.dtype, x.device())?
        };

        for layer in &self.layers {
            x = layer.forward(x, &cos, &sin, mask.as_ref())?;
        }
        Ok(self.norm.forward(&x)?)
    }

    /// Encode plain prompt text directly into an `Anima` `ConditioningEntry`.
    pub fn encode_prompt(&self, text: &str) -> Result<ConditioningEntry> {
        let (qwen_ids, t5_ids, t5_weights) = self.tokenizer.encode(text)?;
        let q_len = qwen_ids.len();
        let t_len = t5_ids.len();

        let q_tensor = Tensor::from_vec(qwen_ids, (1, q_len), &self.device)?;
        let embeds = self.forward_ids(&q_tensor)?;

        let t5_ids_t = Tensor::from_vec(t5_ids, (1, t_len), &self.device)?;
        let t5_weights_t = Tensor::from_vec(t5_weights, (1, t_len, 1), &self.device)?
            .to_dtype(embeds.dtype())?;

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
                    + l.self_attn.q_norm_w.elem_count() * l.self_attn.q_norm_w.dtype().size_in_bytes()
                    + l.self_attn.k_norm_w.elem_count() * l.self_attn.k_norm_w.dtype().size_in_bytes()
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
}
