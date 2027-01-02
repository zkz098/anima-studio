use std::path::{Path, PathBuf};

use anima_core::{ConditioningEntry, Offloadable, ParsedPrompt, TextEncoder};
use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::{Embedding, Module, VarBuilder, embedding};
use tokenizers::SplitDelimiterBehavior;
use tokenizers::Tokenizer;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence as PreTokSequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};

use crate::common::quant::dequant_int8_rowwise;
use crate::common::{LinearLayer, NativeQuantWeights, load_native_blackwell_weights_filtered_ex};

const QWEN_PRETOK_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const MAX_QWEN35_TOKENS: usize = 4096;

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

pub use super::qwen35_attn::chunk_gated_delta_rule;
use super::qwen35_attn::{
    GatedAttention, GatedDeltaNet, Qwen35RmsNorm, compute_rope_1d, load_linear_layer,
};

#[derive(Debug, Clone)]
pub(crate) enum Qwen35AttnKind {
    Linear(GatedDeltaNet),
    Full(GatedAttention),
}

#[derive(Debug, Clone)]
pub(crate) struct Qwen35Mlp {
    gate_proj: LinearLayer,
    up_proj: LinearLayer,
    down_proj: LinearLayer,
}

impl Qwen35Mlp {
    fn load(
        vb: VarBuilder,
        full_prefix: &str,
        cfg: &Qwen35Config,
        quant: Option<&NativeQuantWeights>,
    ) -> Result<Self> {
        Ok(Self {
            gate_proj: load_linear_layer(
                vb.pp("gate_proj"),
                cfg.hidden_size,
                cfg.intermediate_size,
                quant,
                &format!("{full_prefix}gate_proj"),
            )?,
            up_proj: load_linear_layer(
                vb.pp("up_proj"),
                cfg.hidden_size,
                cfg.intermediate_size,
                quant,
                &format!("{full_prefix}up_proj"),
            )?,
            down_proj: load_linear_layer(
                vb.pp("down_proj"),
                cfg.intermediate_size,
                cfg.hidden_size,
                quant,
                &format!("{full_prefix}down_proj"),
            )?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let g = self.gate_proj.forward(x)?.silu()?;
        let u = self.up_proj.forward(x)?;
        Ok(self.down_proj.forward(&(g * u)?)?)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.gate_proj.move_to_device(dev)?;
        self.up_proj.move_to_device(dev)?;
        self.down_proj.move_to_device(dev)?;
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        self.gate_proj.estimated_bytes()
            + self.up_proj.estimated_bytes()
            + self.down_proj.estimated_bytes()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Qwen35Block {
    attn: Qwen35AttnKind,
    mlp: Qwen35Mlp,
    input_layernorm: Qwen35RmsNorm,
    post_attention_layernorm: Qwen35RmsNorm,
}

impl Qwen35Block {
    fn load(
        vb: VarBuilder,
        full_prefix: &str,
        cfg: &Qwen35Config,
        layer_idx: usize,
        quant: Option<&NativeQuantWeights>,
    ) -> Result<Self> {
        let attn = if cfg.is_full_attn[layer_idx] {
            Qwen35AttnKind::Full(GatedAttention::load(
                vb.pp("self_attn"),
                &format!("{full_prefix}self_attn."),
                cfg,
                quant,
            )?)
        } else {
            Qwen35AttnKind::Linear(GatedDeltaNet::load(
                vb.pp("linear_attn"),
                &format!("{full_prefix}linear_attn."),
                cfg,
                quant,
            )?)
        };
        let mlp = Qwen35Mlp::load(vb.pp("mlp"), &format!("{full_prefix}mlp."), cfg, quant)?;
        let iln_w = vb.pp("input_layernorm").get(cfg.hidden_size, "weight")?;
        let pln_w = vb
            .pp("post_attention_layernorm")
            .get(cfg.hidden_size, "weight")?;
        Ok(Self {
            attn,
            mlp,
            input_layernorm: Qwen35RmsNorm::new(iln_w, cfg.rms_norm_eps, true),
            post_attention_layernorm: Qwen35RmsNorm::new(pln_w, cfg.rms_norm_eps, true),
        })
    }

    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let normed = self.input_layernorm.forward(x)?;
        let h = match &self.attn {
            Qwen35AttnKind::Linear(l) => l.forward(&normed)?,
            Qwen35AttnKind::Full(a) => a.forward(&normed, cos, sin)?,
        };
        let x = (x + h)?;
        let mlp_out = self
            .mlp
            .forward(&self.post_attention_layernorm.forward(&x)?)?;
        Ok((x + mlp_out)?)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        match &mut self.attn {
            Qwen35AttnKind::Linear(l) => l.move_to_device(dev)?,
            Qwen35AttnKind::Full(a) => a.move_to_device(dev)?,
        }
        self.mlp.move_to_device(dev)?;
        self.input_layernorm.move_to_device(dev)?;
        self.post_attention_layernorm.move_to_device(dev)
    }

    fn estimated_bytes(&self) -> usize {
        let ab = match &self.attn {
            Qwen35AttnKind::Linear(l) => l.estimated_bytes(),
            Qwen35AttnKind::Full(a) => a.estimated_bytes(),
        };
        ab + self.mlp.estimated_bytes()
            + self.input_layernorm.estimated_bytes()
            + self.post_attention_layernorm.estimated_bytes()
    }

    fn is_on_gpu(&self) -> bool {
        self.input_layernorm.is_on_gpu()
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
        // Load exact added tokens in ID order from tokenizer_config.json so IDs match HuggingFace/ComfyUI.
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

enum Qwen35Embedding {
    Dense(Embedding),
    Int8Rowwise {
        weight: Tensor,
        scale: Tensor,
        convrot_groupsize: usize,
        hidden_size: usize,
    },
}

impl Qwen35Embedding {
    fn device(&self) -> &Device {
        match self {
            Self::Dense(e) => e.embeddings().device(),
            Self::Int8Rowwise { weight, .. } => weight.device(),
        }
    }

    fn forward(&self, input_ids: &Tensor, out_dtype: DType) -> Result<Tensor> {
        let target_dev = input_ids.device();
        let emb_dev = self.device();
        let ids_emb = if target_dev.same_device(emb_dev) {
            input_ids.clone()
        } else {
            input_ids.to_device(emb_dev)?
        };
        match self {
            Self::Dense(e) => Ok(e
                .forward(&ids_emb)?
                .to_device(target_dev)?
                .to_dtype(out_dtype)?),
            Self::Int8Rowwise {
                weight,
                scale,
                convrot_groupsize,
                hidden_size,
            } => {
                let (b, s) = ids_emb.dims2()?;
                let flat_ids = ids_emb.flatten_all()?;
                // Select only the rows needed for this prompt (keeps 248320x4096 table packed in INT8 on CPU!).
                let w_sel = weight.index_select(&flat_ids, 0)?; // [B*S, H] U8
                let s_sel = scale.index_select(&flat_ids, 0)?; // [B*S, 1] F32
                let mut rows = dequant_int8_rowwise(&w_sel, &s_sel, DType::F32)?;
                if !target_dev.same_device(emb_dev) {
                    rows = rows.to_device(target_dev)?;
                }
                if *convrot_groupsize > 0 {
                    // Since regular Hadamard H is symmetric orthogonal (H == H.T),
                    // un-rotating W_rot = W @ H.T gives W = W_rot @ H.
                    rows =
                        crate::common::quant::apply_convrot_activation(&rows, *convrot_groupsize)?;
                }
                Ok(rows.reshape((b, s, *hidden_size))?.to_dtype(out_dtype)?)
            }
        }
    }

    #[allow(dead_code)]
    fn estimated_bytes(&self) -> usize {
        match self {
            Self::Dense(e) => e.embeddings().elem_count() * e.embeddings().dtype().size_in_bytes(),
            Self::Int8Rowwise { weight, scale, .. } => {
                weight.elem_count() * weight.dtype().size_in_bytes()
                    + scale.elem_count() * scale.dtype().size_in_bytes()
            }
        }
    }

    /// Always keep the 1–2 GiB embedding lookup table in CPU RAM.
    fn move_to_cpu(&mut self) -> Result<()> {
        match self {
            Self::Dense(e) => {
                if e.embeddings().device().is_cuda() {
                    let hidden = e.embeddings().dims()[1];
                    let ew = e.embeddings().to_device(&Device::Cpu)?;
                    *self = Self::Dense(Embedding::new(ew, hidden));
                }
            }
            Self::Int8Rowwise { weight, scale, .. } => {
                if weight.device().is_cuda() {
                    *weight = weight.to_device(&Device::Cpu)?;
                    *scale = scale.to_device(&Device::Cpu)?;
                }
            }
        }
        Ok(())
    }
}

/// Qwen3.5-9B hybrid text encoder backbone (`GatedDeltaNet` + `GatedAttention`).
pub struct Qwen35TextEncoder {
    pub config: Qwen35Config,
    embed_tokens: Qwen35Embedding,
    layers: Vec<Qwen35Block>,
    norm: Qwen35RmsNorm,
    tokenizer: Option<Tokenizer>,
    on_gpu: bool,
    compute_device: Device,
    dtype: DType,
}

impl Qwen35TextEncoder {
    pub fn from_varbuilder(
        cfg: Qwen35Config,
        vb: VarBuilder,
        quant: Option<&NativeQuantWeights>,
        full_prefix: &str,
        tokenizer: Option<Tokenizer>,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        Self::from_varbuilder_with_cpu(
            cfg,
            vb,
            None,
            quant,
            full_prefix,
            tokenizer,
            device,
            dtype,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_varbuilder_with_cpu(
        cfg: Qwen35Config,
        vb_gpu: VarBuilder,
        vb_cpu: Option<VarBuilder>,
        quant: Option<&NativeQuantWeights>,
        full_prefix: &str,
        tokenizer: Option<Tokenizer>,
        device: &Device,
        dtype: DType,
        resident_blocks: Option<usize>,
    ) -> Result<Self> {
        let emb_key = format!("{full_prefix}embed_tokens");
        let mut embed_tokens = if let Some(q) = quant
            && let Some(LinearLayer::Int8Rowwise {
                weight,
                scale,
                convrot_groupsize,
            }) = q.layers.get(&emb_key)
        {
            Qwen35Embedding::Int8Rowwise {
                weight: weight.clone(),
                scale: scale.clone(),
                convrot_groupsize: *convrot_groupsize,
                hidden_size: cfg.hidden_size,
            }
        } else {
            let emb_vb = vb_cpu.as_ref().unwrap_or(&vb_gpu);
            Qwen35Embedding::Dense(embedding(
                cfg.vocab_size,
                cfg.hidden_size,
                emb_vb.pp("embed_tokens"),
            )?)
        };
        embed_tokens.move_to_cpu()?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let layer_vb = if device.is_cuda()
                && resident_blocks.is_some_and(|k| i >= k)
                && let Some(ref vc) = vb_cpu
            {
                vc.pp(format!("layers.{i}"))
            } else {
                vb_gpu.pp(format!("layers.{i}"))
            };
            layers.push(Qwen35Block::load(
                layer_vb,
                &format!("{full_prefix}layers.{i}."),
                &cfg,
                i,
                quant,
            )?);
        }
        let norm_w = vb_gpu.pp("norm").get(cfg.hidden_size, "weight")?;
        let norm = Qwen35RmsNorm::new(norm_w, cfg.rms_norm_eps, true);
        Ok(Self {
            config: cfg,
            embed_tokens,
            layers,
            norm,
            tokenizer,
            on_gpu: device.is_cuda(),
            compute_device: device.clone(),
            dtype,
        })
    }

    pub fn load(
        path: &Path,
        tok_dir: Option<&Path>,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        Self::load_with_options(path, tok_dir, device, dtype, None)
    }

    pub fn load_with_options(
        path: &Path,
        tok_dir: Option<&Path>,
        device: &Device,
        dtype: DType,
        resident_blocks: Option<usize>,
    ) -> Result<Self> {
        // Skip vision tower, lm_head, and MTP head before GPU allocation (~1.8 GiB savings!).
        // Keep embed_tokens (1-2 GiB) directly on CPU RAM without ever touching GPU VRAM.
        let (dense_gpu, dense_cpu, quant_store) = load_native_blackwell_weights_filtered_ex(
            path,
            device,
            dtype,
            resident_blocks,
            |name| {
                !name.starts_with("model.visual.")
                    && !name.starts_with("visual.")
                    && !name.starts_with("lm_head.")
                    && !name.starts_with("mtp.")
            },
            |name| name.contains("embed_tokens."),
        )?;
        let has_key = |k: &str| dense_cpu.contains_key(k) || dense_gpu.contains_key(k);
        let prefix = if has_key("model.language_model.embed_tokens.weight")
            || quant_store
                .layers
                .contains_key("model.language_model.embed_tokens")
        {
            "model.language_model."
        } else if has_key("model.embed_tokens.weight")
            || quant_store.layers.contains_key("model.embed_tokens")
        {
            "model."
        } else {
            ""
        };
        let emb_dense_key = format!("{prefix}embed_tokens.weight");
        let embed_shape = if let Some(t) = dense_cpu
            .get(&emb_dense_key)
            .or_else(|| dense_gpu.get(&emb_dense_key))
        {
            t.dims2()?
        } else if let Some(LinearLayer::Int8Rowwise { weight, .. }) =
            quant_store.layers.get(&format!("{prefix}embed_tokens"))
        {
            weight.dims2()?
        } else {
            bail!("Qwen3.5 checkpoint missing embed_tokens.weight");
        };
        let mut cfg = Qwen35Config::qwen35_9b();
        cfg.vocab_size = embed_shape.0;
        cfg.hidden_size = embed_shape.1;

        let vb_gpu_all = VarBuilder::from_tensors(dense_gpu, dtype, device);
        let root_gpu = if prefix.is_empty() {
            vb_gpu_all
        } else {
            vb_gpu_all.pp(prefix.trim_end_matches('.'))
        };
        let vb_cpu_opt = if dense_cpu.is_empty() {
            None
        } else {
            let vb_cpu_all = VarBuilder::from_tensors(dense_cpu, dtype, &Device::Cpu);
            Some(if prefix.is_empty() {
                vb_cpu_all
            } else {
                vb_cpu_all.pp(prefix.trim_end_matches('.'))
            })
        };

        let tokenizer = match tok_dir {
            Some(dir) => Some(load_qwen35_tokenizer(dir)?),
            None => {
                let fallback =
                    PathBuf::from("/home/zkz098/ComfyUI/comfy/text_encoders/qwen35_tokenizer");
                if fallback.exists() {
                    Some(load_qwen35_tokenizer(&fallback)?)
                } else {
                    None
                }
            }
        };

        Self::from_varbuilder_with_cpu(
            cfg,
            root_gpu,
            vb_cpu_opt,
            Some(&quant_store),
            prefix,
            tokenizer,
            device,
            dtype,
            resident_blocks,
        )
    }

    pub fn total_block_count(&self) -> usize {
        self.layers.len()
    }

    pub fn gpu_block_count(&self) -> usize {
        self.layers.iter().filter(|l| l.is_on_gpu()).count()
    }

    pub fn all_blocks_on_gpu(&self) -> bool {
        self.layers.iter().all(Qwen35Block::is_on_gpu)
    }

    pub fn estimated_block_bytes(&self) -> usize {
        self.layers
            .first()
            .map(Qwen35Block::estimated_bytes)
            .unwrap_or(0)
    }

    /// Re-budget GPU-resident transformer layers without spiking VRAM:
    /// offloads `keep..N` and trims the mempool before loading missing layers in `0..keep`.
    pub fn configure_gpu_blocks(&mut self, keep: usize, device: &Device) -> Result<()> {
        let keep = keep.min(self.layers.len());
        self.embed_tokens.move_to_cpu()?;
        if device.is_cuda() && !self.norm.is_on_gpu() {
            self.norm.move_to_device(device)?;
        } else if !device.is_cuda() && self.norm.is_on_gpu() {
            self.norm.move_to_device(&Device::Cpu)?;
        }
        let mut offloaded_any = false;
        for layer in self.layers.iter_mut().skip(keep) {
            if layer.is_on_gpu() {
                layer.move_to_device(&Device::Cpu)?;
                offloaded_any = true;
            }
        }
        if offloaded_any {
            let _ = anima_cuda_ops::cuda_mempool_trim(0);
        }
        for layer in self.layers.iter_mut().take(keep) {
            if !layer.is_on_gpu() {
                layer.move_to_device(device)?;
            }
        }
        self.on_gpu = device.is_cuda();
        self.compute_device = device.clone();
        Ok(())
    }

    /// Forward pass returning last hidden state `[B, S, hidden_size]` after final `norm`.
    pub fn forward_ids(&self, input_ids: &Tensor) -> Result<Tensor> {
        let (_b, seq_len) = input_ids.dims2()?;
        let dev = input_ids.device();
        let (cos, sin) = compute_rope_1d(
            seq_len,
            self.config.rotary_dim(),
            self.config.rope_theta,
            dev,
        )?;
        let mut x = self.embed_tokens.forward(input_ids, self.dtype)?;
        let needs_stream = !self.all_blocks_on_gpu() && dev.is_cuda();
        for layer in &self.layers {
            if needs_stream && !layer.is_on_gpu() {
                let mut temp = layer.clone();
                temp.move_to_device(dev)?;
                x = temp.forward(&x, &cos, &sin)?;
            } else {
                x = layer.forward(&x, &cos, &sin)?;
            }
        }
        if self.norm.is_on_gpu() || !dev.is_cuda() {
            self.norm.forward(&x)
        } else {
            let mut norm_gpu = self.norm.clone();
            norm_gpu.move_to_device(dev)?;
            norm_gpu.forward(&x)
        }
    }

    /// Tokenize with the MOSS chat template and encode, returning `(token_ids, hidden_states)`.
    pub fn encode_prompt_with_ids(
        &self,
        prompt: &str,
        device: &Device,
    ) -> Result<(Vec<u32>, Tensor)> {
        let tok = self
            .tokenizer
            .as_ref()
            .context("Qwen35TextEncoder has no tokenizer loaded")?;
        let formatted = format_moss_prompt(prompt);
        let enc = tok
            .encode(formatted, false)
            .map_err(|e| anyhow::anyhow!("Qwen3.5 tokenization failed: {e}"))?;
        let mut ids: Vec<u32> = enc.get_ids().to_vec();
        if ids.is_empty() {
            ids.push(248044); // <|endoftext|>
        }
        if ids.len() > MAX_QWEN35_TOKENS {
            ids.truncate(MAX_QWEN35_TOKENS);
        }
        let ids_t = Tensor::from_vec(ids.clone(), (1, ids.len()), device)?;
        let hidden = self.forward_ids(&ids_t)?;
        Ok((ids, hidden))
    }
}

impl TextEncoder for Qwen35TextEncoder {
    fn name(&self) -> &str {
        "qwen3.5-9b-moss"
    }

    fn encode(&self, prompt: &ParsedPrompt, device: &Device) -> Result<Vec<ConditioningEntry>> {
        let (_ids, hidden) = self.encode_prompt_with_ids(&prompt.raw, device)?;
        Ok(vec![ConditioningEntry::new(hidden)])
    }
}

impl Offloadable for Qwen35TextEncoder {
    fn name(&self) -> &str {
        "qwen3.5-9b-moss"
    }

    fn estimated_bytes(&self) -> usize {
        // Only GPU-eligible weights (embed_tokens always stays on CPU RAM).
        let lb: usize = self.layers.iter().map(Qwen35Block::estimated_bytes).sum();
        lb + self.norm.estimated_bytes()
    }

    fn is_on_gpu(&self) -> bool {
        self.on_gpu
    }

    fn move_to_device(&mut self, device: &Device) -> Result<()> {
        self.embed_tokens.move_to_cpu()?;
        for layer in &mut self.layers {
            layer.move_to_device(device)?;
        }
        self.norm.move_to_device(device)?;
        self.on_gpu = device.is_cuda();
        self.compute_device = device.clone();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen35_embedding_stays_on_cpu_and_streams_layers() -> Result<()> {
        let cfg = Qwen35Config {
            vocab_size: 32,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 8,
            partial_rotary_factor: 0.5,
            linear_num_key_heads: 1,
            linear_num_value_heads: 2,
            linear_key_head_dim: 8,
            linear_value_head_dim: 8,
            conv_kernel_size: 4,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            is_full_attn: vec![false, true],
        };
        let dev = Device::new_cuda(0).unwrap_or(Device::Cpu);
        let dtype = if dev.is_cuda() {
            DType::BF16
        } else {
            DType::F32
        };
        let varmap = candle_nn::VarMap::new();
        let vb_gpu = VarBuilder::from_varmap(&varmap, dtype, &dev);
        // Materialize embedding on CPU by letting from_varbuilder_with_cpu demote it.
        let mut enc = Qwen35TextEncoder::from_varbuilder_with_cpu(
            cfg,
            vb_gpu,
            None,
            None,
            "",
            None,
            &dev,
            dtype,
            Some(1),
        )?;
        assert!(enc.embed_tokens.device().is_cpu());

        let ids = Tensor::from_vec(vec![1u32, 2, 3, 4], (1, 4), &dev)?;
        let out_full = enc.forward_ids(&ids)?;
        assert_eq!(out_full.dims(), &[1, 4, 16]);
        assert!(out_full.device().same_device(&dev));

        enc.configure_gpu_blocks(1, &dev)?;
        assert!(enc.embed_tokens.device().is_cpu());
        if dev.is_cuda() {
            assert_eq!(enc.gpu_block_count(), 1);
            assert!(!enc.all_blocks_on_gpu());
        }
        let out_stream = enc.forward_ids(&ids)?;
        assert_eq!(out_stream.dims(), &[1, 4, 16]);
        let diff = (out_full.to_dtype(DType::F32)? - out_stream.to_dtype(DType::F32)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff < 1e-3, "stream vs full diff={diff}");
        Ok(())
    }
}
