use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result};
use memmap2::MmapOptions;
use safetensors::tensor::SafeTensors;
use serde::{Deserialize, Serialize};

/// High-level model family detected from `.safetensors` header metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelArchitecture {
    AnimaDiT,
    CosmosPredict2DiT,
    Qwen3TextEncoder,
    Wan21Vae,
    FluxDiT,
    Lora,
    Upscaler,
    Unknown,
}

/// Structural hyperparameters extracted from an Anima / Cosmos-Predict2 header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnimaModelMeta {
    pub prefix: String,
    pub model_channels: usize,
    pub num_blocks: usize,
    pub num_heads: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub has_llm_adapter: bool,
    pub is_quantized: bool,
}

/// Lightweight metadata summary returned by model scanning.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub category: String,
    pub path: String,
    pub filename: String,
    pub architecture: ModelArchitecture,
    pub dtype: String,
    pub tensor_count: usize,
    pub file_size_bytes: u64,
    pub anima_meta: Option<AnimaModelMeta>,
}

#[derive(Debug, Clone, Default)]
pub struct ScannedModels {
    pub diffusion_models: Vec<ModelInfo>,
    pub text_encoders: Vec<ModelInfo>,
    pub vae: Vec<ModelInfo>,
    pub loras: Vec<ModelInfo>,
    pub upscale_models: Vec<ModelInfo>,
}

/// Zero-copy inspect a `.safetensors` file header without loading tensor payloads.
pub fn inspect_safetensors(path: &Path, category: &str) -> Result<ModelInfo> {
    let file = File::open(path)
        .with_context(|| format!("failed to open safetensors file {}", path.display()))?;
    let file_size_bytes = file.metadata()?.len();

    // SAFETY: read-only mapping of a local model file solely to parse header metadata.
    let mmap = unsafe { MmapOptions::new().map(&file)? };
    let (_header_len, metadata) = SafeTensors::read_metadata(&mmap)
        .with_context(|| format!("failed to parse safetensors metadata in {}", path.display()))?;

    let tensors = metadata.tensors();
    let tensor_count = tensors.len();

    // Count dominant dtype across tensors.
    let mut dtype_counts: HashMap<String, usize> = HashMap::new();
    let mut shapes: HashMap<&str, &[usize]> = HashMap::with_capacity(tensor_count);
    for (name, info) in &tensors {
        let dt = format!("{:?}", info.dtype);
        *dtype_counts.entry(dt).or_insert(0) += 1;
        shapes.insert(name.as_str(), info.shape.as_slice());
    }
    let dtype = dtype_counts
        .into_iter()
        .max_by_key(|(_, count)| *count)
        .map(|(dt, _)| dt)
        .unwrap_or_else(|| "Unknown".to_string());

    let (architecture, anima_meta) = detect_architecture(&shapes, &metadata);

    Ok(ModelInfo {
        category: category.to_string(),
        path: path.to_string_lossy().into_owned(),
        filename: path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        architecture,
        dtype,
        tensor_count,
        file_size_bytes,
        anima_meta,
    })
}

fn find_prefix_ending_with<'a>(
    shapes: &HashMap<&'a str, &[usize]>,
    suffix: &str,
) -> Option<&'a str> {
    shapes.keys().find_map(|k| k.strip_suffix(suffix))
}

fn count_unique_blocks(shapes: &HashMap<&str, &[usize]>, prefix: &str) -> usize {
    let needle = format!("{prefix}blocks.");
    let mut indices = BTreeSet::new();
    for key in shapes.keys() {
        if let Some(rest) = key.strip_prefix(&needle)
            && let Some(idx_str) = rest.split('.').next()
            && let Ok(idx) = idx_str.parse::<usize>()
        {
            indices.insert(idx);
        }
    }
    indices.len()
}

fn detect_architecture(
    shapes: &HashMap<&str, &[usize]>,
    metadata: &safetensors::tensor::Metadata,
) -> (ModelArchitecture, Option<AnimaModelMeta>) {
    // 1. Anima / Cosmos-Predict2 DiT (matching ComfyUI comfy/model_detection.py)
    // Actual ComfyUI checkpoints typically use prefix `net.` (or `model.diffusion_model.` / empty).
    if let Some(prefix) = find_prefix_ending_with(shapes, "blocks.0.mlp.layer1.weight") {
        let adapter_key = format!("{prefix}llm_adapter.blocks.0.cross_attn.q_proj.weight");
        let has_llm_adapter = shapes.contains_key(adapter_key.as_str());

        let x_embed_key = format!("{prefix}x_embedder.proj.1.weight");
        let (model_channels, in_channels) = shapes
            .get(x_embed_key.as_str())
            .map(|shape| {
                let mc = shape.first().copied().unwrap_or(2048);
                let ic = shape
                    .get(1)
                    .copied()
                    .map(|c| (c / 4).saturating_sub(1))
                    .unwrap_or(16);
                (mc, ic)
            })
            .unwrap_or((2048, 16));

        let num_blocks = count_unique_blocks(shapes, prefix);
        let num_heads = match model_channels {
            2048 => 16,
            5120 => 40,
            other if other >= 128 && other % 128 == 0 => other / 128,
            _ => 16,
        };

        // Quantized variants (e.g. NVFP4 / MXFP8) include extra scale/metadata tensors
        // such as `.weight_scale`, `.input_scale`, or `.comfy_quant`.
        let is_quantized = shapes.keys().any(|k| {
            k.ends_with(".weight_scale")
                || k.ends_with(".weight_scale_2")
                || k.ends_with(".comfy_quant")
        }) || metadata
            .metadata()
            .as_ref()
            .is_some_and(|m| m.contains_key("quantization_config"));

        let arch = if has_llm_adapter {
            ModelArchitecture::AnimaDiT
        } else {
            ModelArchitecture::CosmosPredict2DiT
        };

        return (
            arch,
            Some(AnimaModelMeta {
                prefix: prefix.to_string(),
                model_channels,
                num_blocks,
                num_heads,
                in_channels,
                out_channels: 16,
                has_llm_adapter,
                is_quantized,
            }),
        );
    }

    // 2. Qwen3 text encoder
    if shapes.contains_key("model.embed_tokens.weight")
        && shapes.contains_key("model.layers.0.self_attn.q_norm.weight")
    {
        return (ModelArchitecture::Qwen3TextEncoder, None);
    }

    // 3. Wan2.1 / Qwen-Image 16ch VAE
    if shapes.contains_key("conv1.weight")
        && shapes.contains_key("decoder.conv1.weight")
        && shapes.contains_key("decoder.head.0.gamma")
    {
        return (ModelArchitecture::Wan21Vae, None);
    }

    // 4. Flux MMDiT
    if shapes
        .keys()
        .any(|k| k.ends_with("double_blocks.0.img_attn.qkv.weight"))
    {
        return (ModelArchitecture::FluxDiT, None);
    }

    // 5. LoRA heuristic
    if shapes
        .keys()
        .any(|k| k.contains("lora_up") || k.contains("lora_A") || k.contains("lora_down"))
    {
        return (ModelArchitecture::Lora, None);
    }

    // 6. Neural Upscaler (Real-ESRGAN RRDBNet / legacy ESRGAN / SRVGGNetCompact)
    if (shapes.contains_key("conv_first.weight") && shapes.contains_key("body.0.rdb1.conv1.weight"))
        || (shapes.contains_key("model.0.weight")
            && shapes.contains_key("model.1.sub.0.RDB1.conv1.0.weight"))
        || (shapes.contains_key("body.0.weight")
            && shapes.contains_key("body.1.weight")
            && shapes
                .get("body.0.weight")
                .is_some_and(|s| s.len() == 4 && s[1] == 3))
    {
        return (ModelArchitecture::Upscaler, None);
    }

    (ModelArchitecture::Unknown, None)
}

/// Scan standard ComfyUI-style model subdirectories under `root`.
pub fn scan_models_dir(root: &Path) -> Vec<ModelInfo> {
    let categories = [
        "diffusion_models",
        "text_encoders",
        "vae",
        "loras",
        "upscale_models",
    ];
    let mut results = Vec::new();

    for category in categories {
        let dir = root.join(category);
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };

        let mut paths: Vec<_> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|ext| ext.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
            })
            .collect();
        paths.sort();

        for path in paths {
            match inspect_safetensors(&path, category) {
                Ok(info) => results.push(info),
                Err(_) => {
                    // Skip unreadable or malformed files cleanly while listing valid ones.
                    continue;
                }
            }
        }
    }

    results
}
