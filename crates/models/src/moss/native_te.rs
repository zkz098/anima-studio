use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anima_core::ParsedPrompt;
use anima_core::native::{NativeConditioningEntry, NativeOffloadable, NativeTextEncoder};
use anima_tensor::{DType, Device, Tensor, VarPrefix};
use anyhow::{Context, Result, bail};
use tokenizers::Tokenizer;

use super::native_qwen35_attn::{
    NativeGatedAttention, NativeGatedDeltaNet, NativeQwen35RmsNorm, compute_rope_1d,
};
use super::text_encoder::{Qwen35Config, format_moss_prompt, load_qwen35_tokenizer};
use crate::common::native::{NativeLinearLayer, load_native_checkpoint};

const MAX_QWEN35_TOKENS: usize = 4096;

#[derive(Clone)]
enum NativeQwen35AttnKind {
    Linear(Box<NativeGatedDeltaNet>),
    Full(Box<NativeGatedAttention>),
}

#[derive(Clone)]
struct NativeQwen35Mlp {
    gate_proj: NativeLinearLayer,
    up_proj: NativeLinearLayer,
    down_proj: NativeLinearLayer,
}

impl NativeQwen35Mlp {
    fn load(
        vb: &VarPrefix,
        full_prefix: &str,
        cfg: &Qwen35Config,
        quant: Option<&HashMap<String, NativeLinearLayer>>,
    ) -> Result<Self> {
        Ok(Self {
            gate_proj: NativeLinearLayer::load_with_quant(
                &vb.pp("gate_proj"),
                cfg.hidden_size,
                cfg.intermediate_size,
                false,
                quant,
                &format!("{full_prefix}gate_proj"),
            )?,
            up_proj: NativeLinearLayer::load_with_quant(
                &vb.pp("up_proj"),
                cfg.hidden_size,
                cfg.intermediate_size,
                false,
                quant,
                &format!("{full_prefix}up_proj"),
            )?,
            down_proj: NativeLinearLayer::load_with_quant(
                &vb.pp("down_proj"),
                cfg.intermediate_size,
                cfg.hidden_size,
                false,
                quant,
                &format!("{full_prefix}down_proj"),
            )?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let g = self.gate_proj.forward(x)?.silu()?;
        let u = self.up_proj.forward(x)?;
        self.down_proj.forward(&g.mul(&u)?)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.gate_proj.move_to_device(dev)?;
        self.up_proj.move_to_device(dev)?;
        self.down_proj.move_to_device(dev)
    }

    fn estimated_bytes(&self) -> usize {
        self.gate_proj.estimated_bytes()
            + self.up_proj.estimated_bytes()
            + self.down_proj.estimated_bytes()
    }
}

#[derive(Clone)]
struct NativeQwen35Block {
    attn: NativeQwen35AttnKind,
    mlp: NativeQwen35Mlp,
    input_layernorm: NativeQwen35RmsNorm,
    post_attention_layernorm: NativeQwen35RmsNorm,
}

impl NativeQwen35Block {
    fn load(
        vb: &VarPrefix,
        full_prefix: &str,
        cfg: &Qwen35Config,
        layer_idx: usize,
        quant: Option<&HashMap<String, NativeLinearLayer>>,
    ) -> Result<Self> {
        let attn = if cfg.is_full_attn[layer_idx] {
            NativeQwen35AttnKind::Full(Box::new(NativeGatedAttention::load(
                &vb.pp("self_attn"),
                &format!("{full_prefix}self_attn."),
                cfg,
                quant,
            )?))
        } else {
            NativeQwen35AttnKind::Linear(Box::new(NativeGatedDeltaNet::load(
                &vb.pp("linear_attn"),
                &format!("{full_prefix}linear_attn."),
                cfg,
                quant,
            )?))
        };
        let mlp = NativeQwen35Mlp::load(&vb.pp("mlp"), &format!("{full_prefix}mlp."), cfg, quant)?;
        let iln_w = vb.pp("input_layernorm").get((cfg.hidden_size,), "weight")?;
        let pln_w = vb
            .pp("post_attention_layernorm")
            .get((cfg.hidden_size,), "weight")?;
        Ok(Self {
            attn,
            mlp,
            input_layernorm: NativeQwen35RmsNorm::new(iln_w, cfg.rms_norm_eps as f32, true),
            post_attention_layernorm: NativeQwen35RmsNorm::new(
                pln_w,
                cfg.rms_norm_eps as f32,
                true,
            ),
        })
    }

    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let normed = self.input_layernorm.forward(x)?;
        let h = match &self.attn {
            NativeQwen35AttnKind::Linear(l) => l.forward(&normed)?,
            NativeQwen35AttnKind::Full(a) => a.forward(&normed, cos, sin)?,
        };
        let x = x.add(&h)?;
        let mlp_out = self
            .mlp
            .forward(&self.post_attention_layernorm.forward(&x)?)?;
        Ok(x.add(&mlp_out)?)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        match &mut self.attn {
            NativeQwen35AttnKind::Linear(l) => l.move_to_device(dev)?,
            NativeQwen35AttnKind::Full(a) => a.move_to_device(dev)?,
        }
        self.mlp.move_to_device(dev)?;
        self.input_layernorm.move_to_device(dev)?;
        self.post_attention_layernorm.move_to_device(dev)
    }

    fn estimated_bytes(&self) -> usize {
        let ab = match &self.attn {
            NativeQwen35AttnKind::Linear(l) => l.estimated_bytes(),
            NativeQwen35AttnKind::Full(a) => a.estimated_bytes(),
        };
        ab + self.mlp.estimated_bytes()
            + self.input_layernorm.estimated_bytes()
            + self.post_attention_layernorm.estimated_bytes()
    }
}

fn gather_embeddings(
    table: &Tensor,
    ids: &Tensor,
    target_dev: &Device,
    out_dtype: DType,
) -> Result<Tensor> {
    if table.device().is_cuda() {
        let ids_dev = ids.to_device(&table.device())?;
        return Ok(table
            .index_select(&ids_dev, 0)?
            .to_device(target_dev)?
            .to_dtype(out_dtype)?);
    }
    let (vocab, hidden) = table.dims2()?;
    let elem_bytes = table
        .dtype()
        .size_in_bytes()
        .ok_or_else(|| anyhow::anyhow!("unsupported embed dtype {}", table.dtype().name()))?;
    let row_bytes = hidden * elem_bytes;
    let raw = table.host_bytes()?;
    let id_vec: Vec<usize> = match ids.dtype() {
        DType::U32 => ids
            .to_vec1::<u32>()?
            .into_iter()
            .map(|v| v as usize)
            .collect(),
        DType::I64 => ids
            .to_vec1::<i64>()?
            .into_iter()
            .map(|v| v as usize)
            .collect(),
        other => bail!("unsupported token id dtype {}", other.name()),
    };
    let mut gathered = Vec::with_capacity(id_vec.len() * row_bytes);
    for idx in id_vec {
        if idx >= vocab {
            bail!("token id {idx} out of bounds for vocab {vocab}");
        }
        let start = idx * row_bytes;
        gathered.extend_from_slice(&raw[start..start + row_bytes]);
    }
    let mut out_dims = ids.dims().to_vec();
    out_dims.push(hidden);
    let cpu_t = Tensor::from_bytes(
        gathered,
        anima_tensor::Shape::from_dims(&out_dims),
        table.dtype(),
        &Device::Cpu,
    )?;
    Ok(cpu_t.to_device(target_dev)?.to_dtype(out_dtype)?)
}

/// Zero-Candle Qwen3.5-9B hybrid text encoder (`GatedDeltaNet` + `GatedAttention`)
/// running 100% on `anima-tensor`.
pub struct NativeQwen35TextEncoder {
    pub config: Qwen35Config,
    embed_tokens: Tensor,
    layers: Vec<NativeQwen35Block>,
    norm: NativeQwen35RmsNorm,
    tokenizer: Option<Tokenizer>,
    compute_device: Device,
    dtype: DType,
    on_gpu: bool,
}

impl NativeQwen35TextEncoder {
    pub fn from_var_prefix(
        cfg: Qwen35Config,
        vb: &VarPrefix,
        quant: Option<&HashMap<String, NativeLinearLayer>>,
        full_prefix: &str,
        tokenizer: Option<Tokenizer>,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let embed_tokens = vb
            .pp("embed_tokens")
            .get((cfg.vocab_size, cfg.hidden_size), "weight")?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(NativeQwen35Block::load(
                &vb.pp(format!("layers.{i}")),
                &format!("{full_prefix}layers.{i}."),
                &cfg,
                i,
                quant,
            )?);
        }
        let norm_w = vb.pp("norm").get((cfg.hidden_size,), "weight")?;
        let norm = NativeQwen35RmsNorm::new(norm_w, cfg.rms_norm_eps as f32, true);
        Ok(Self {
            config: cfg,
            embed_tokens,
            layers,
            norm,
            tokenizer,
            compute_device: device.clone(),
            dtype,
            on_gpu: device.is_cuda(),
        })
    }

    pub fn load(
        path: &Path,
        tok_dir: Option<&Path>,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let ckpt = load_native_checkpoint(path, device, dtype, None)?;
        let root = ckpt.var_prefix();
        let (prefix, sub_vb) = if root
            .pp("model.language_model.embed_tokens")
            .contains_tensor("weight")
        {
            ("model.language_model.", root.pp("model.language_model"))
        } else if root.pp("model.embed_tokens").contains_tensor("weight") {
            ("model.", root.pp("model"))
        } else {
            ("", root)
        };
        let (vocab_size, hidden_size) = sub_vb.pp("embed_tokens").get_raw("weight")?.dims2()?;
        let mut cfg = Qwen35Config::qwen35_9b();
        cfg.vocab_size = vocab_size;
        cfg.hidden_size = hidden_size;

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
        Self::from_var_prefix(
            cfg,
            &sub_vb,
            Some(&ckpt.quant_layers),
            prefix,
            tokenizer,
            device,
            dtype,
        )
    }

    pub fn forward_ids(&self, input_ids: &Tensor) -> Result<Tensor> {
        let (_b, seq_len) = input_ids.dims2()?;
        let dev = input_ids.device();
        let (cos, sin) = compute_rope_1d(
            seq_len,
            self.config.rotary_dim(),
            self.config.rope_theta,
            &dev,
        )?;
        let mut x = gather_embeddings(&self.embed_tokens, input_ids, &dev, self.dtype)?;
        for layer in &self.layers {
            x = layer.forward(&x, &cos, &sin)?;
        }
        self.norm.forward(&x)
    }

    pub fn encode_prompt_with_ids(
        &self,
        prompt: &str,
        device: &Device,
    ) -> Result<(Vec<u32>, Tensor)> {
        let tok = self
            .tokenizer
            .as_ref()
            .context("NativeQwen35TextEncoder has no tokenizer loaded")?;
        let formatted = format_moss_prompt(prompt);
        let enc = tok
            .encode(formatted, false)
            .map_err(|e| anyhow::anyhow!("Qwen3.5 tokenization failed: {e}"))?;
        let mut ids: Vec<u32> = enc.get_ids().to_vec();
        if ids.is_empty() {
            ids.push(248044);
        }
        if ids.len() > MAX_QWEN35_TOKENS {
            ids.truncate(MAX_QWEN35_TOKENS);
        }
        let ids_t = Tensor::from_slice(&ids, (1, ids.len()), device)?;
        let hidden = self.forward_ids(&ids_t)?;
        Ok((ids, hidden))
    }
}

impl NativeOffloadable for NativeQwen35TextEncoder {
    fn name(&self) -> &str {
        "qwen3.5-9b-moss"
    }

    fn estimated_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(NativeQwen35Block::estimated_bytes)
            .sum::<usize>()
            + self.norm.estimated_bytes()
    }

    fn is_on_gpu(&self) -> bool {
        self.on_gpu
    }

    fn move_to_device(&mut self, device: &Device) -> Result<()> {
        for layer in &mut self.layers {
            layer.move_to_device(device)?;
        }
        self.norm.move_to_device(device)?;
        self.on_gpu = device.is_cuda();
        self.compute_device = device.clone();
        Ok(())
    }
}

impl NativeTextEncoder for NativeQwen35TextEncoder {
    fn name(&self) -> &str {
        "qwen3.5-9b-moss"
    }

    fn encode(
        &self,
        prompt: &ParsedPrompt,
        device: &Device,
    ) -> Result<Vec<NativeConditioningEntry>> {
        let (_ids, hidden) = self.encode_prompt_with_ids(&prompt.raw, device)?;
        Ok(vec![NativeConditioningEntry::new(hidden)])
    }
}
