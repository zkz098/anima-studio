use std::collections::BTreeSet;
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result};
use foldhash::{HashMap, HashMapExt};
use memmap2::MmapOptions;
use safetensors::tensor::SafeTensors;
use serde::{Deserialize, Serialize};

/// High-level model family detected from `.safetensors` header metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelArchitecture {
    AnimaDiT,
    CosmosPredict2DiT,
    MossImageDiT,
    Flux3DiT,
    ZImageDiT,
    Qwen3TextEncoder,
    Qwen34BTextEncoder,
    Qwen3VLTextEncoder,
    Qwen35TextEncoder,
    Wan21Vae,
    Flux1Vae,
    Flux2Vae,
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

/// Structural hyperparameters extracted from a MOSS-Image DiT header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MossModelMeta {
    pub prefix: String,
    pub dim: usize,
    pub ffn_dim: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub text_dim: usize,
    pub latent_channels: usize,
    pub fused_qkv: bool,
    pub is_quantized: bool,
}

/// Structural hyperparameters extracted from a FLUX 3 Image Klein DiT header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Flux3ModelMeta {
    pub prefix: String,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub depth: usize,
    pub depth_single_blocks: usize,
    pub fused_qkv: bool,
    pub flow_map: bool,
    pub is_quantized: bool,
}

/// Structural hyperparameters extracted from a Z-Image / NextDiT header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZImageModelMeta {
    pub prefix: String,
    pub dim: usize,
    pub n_layers: usize,
    pub n_refiner_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub cap_feat_dim: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub pad_tokens_multiple: Option<usize>,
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
    #[serde(default)]
    pub moss_meta: Option<MossModelMeta>,
    #[serde(default)]
    pub flux3_meta: Option<Flux3ModelMeta>,
    #[serde(default)]
    pub zimage_meta: Option<ZImageModelMeta>,
}

impl ModelInfo {
    pub fn is_quantized(&self) -> bool {
        self.anima_meta.as_ref().is_some_and(|a| a.is_quantized)
            || self.moss_meta.as_ref().is_some_and(|m| m.is_quantized)
            || self.flux3_meta.as_ref().is_some_and(|f| f.is_quantized)
            || self.zimage_meta.as_ref().is_some_and(|z| z.is_quantized)
    }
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

    let detected = detect_architecture(&shapes, &metadata);

    Ok(ModelInfo {
        category: category.to_string(),
        path: path.to_string_lossy().into_owned(),
        filename: path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        architecture: detected.arch,
        dtype,
        tensor_count,
        file_size_bytes,
        anima_meta: detected.anima,
        moss_meta: detected.moss,
        flux3_meta: detected.flux3,
        zimage_meta: detected.zimage,
    })
}

struct DetectedArch {
    arch: ModelArchitecture,
    anima: Option<AnimaModelMeta>,
    moss: Option<MossModelMeta>,
    flux3: Option<Flux3ModelMeta>,
    zimage: Option<ZImageModelMeta>,
}

impl DetectedArch {
    fn plain(arch: ModelArchitecture) -> Self {
        Self {
            arch,
            anima: None,
            moss: None,
            flux3: None,
            zimage: None,
        }
    }
}

fn has_quant_markers(
    shapes: &HashMap<&str, &[usize]>,
    metadata: &safetensors::tensor::Metadata,
) -> bool {
    shapes.keys().any(|k| {
        k.ends_with(".weight_scale")
            || k.ends_with(".weight_scale_2")
            || k.ends_with(".comfy_quant")
    }) || metadata.metadata().as_ref().is_some_and(|m| {
        m.contains_key("quantization_config") || m.contains_key("_quantization_metadata")
    })
}

fn detect_flux3_meta(
    shapes: &HashMap<&str, &[usize]>,
    metadata: &safetensors::tensor::Metadata,
) -> Option<Flux3ModelMeta> {
    let prefix = find_prefix_ending_with(shapes, "content_mode_blocks.image.0.attn_out.weight")?;
    let hidden_size = shapes
        .get(format!("{prefix}content_mode_blocks.image.0.attn_out.weight").as_str())
        .and_then(|s| s.first().copied())
        .unwrap_or(3072);
    let num_heads = if hidden_size >= 128 && hidden_size.is_multiple_of(128) {
        hidden_size / 128
    } else {
        24
    };
    let fused_qkv = shapes.contains_key(format!("{prefix}single_blocks.0.qkv.weight").as_str());
    let flow_map = shapes.contains_key(format!("{prefix}ref_time_in.in_layer.weight").as_str());
    let depth = count_unique_prefixed(shapes, &format!("{prefix}txt_mode_blocks."));
    let depth_single_blocks = count_unique_prefixed(shapes, &format!("{prefix}single_blocks."));
    Some(Flux3ModelMeta {
        prefix: prefix.to_string(),
        hidden_size,
        num_heads,
        depth,
        depth_single_blocks,
        fused_qkv,
        flow_map,
        is_quantized: has_quant_markers(shapes, metadata),
    })
}

fn detect_zimage_meta(
    shapes: &HashMap<&str, &[usize]>,
    metadata: &safetensors::tensor::Metadata,
) -> Option<ZImageModelMeta> {
    let prefix = find_prefix_ending_with(shapes, "cap_embedder.0.weight")?;
    if !shapes.contains_key(format!("{prefix}noise_refiner.0.attention.qkv.weight").as_str())
        || !shapes.contains_key(format!("{prefix}context_refiner.0.attention.qkv.weight").as_str())
        || !shapes.contains_key(format!("{prefix}layers.0.adaLN_modulation.0.weight").as_str())
    {
        return None;
    }
    let cap_feat_dim = shapes
        .get(format!("{prefix}cap_embedder.0.weight").as_str())
        .and_then(|s| s.first().copied())
        .unwrap_or(2560);
    let dim = shapes
        .get(format!("{prefix}cap_embedder.1.weight").as_str())
        .and_then(|s| s.first().copied())
        .unwrap_or(3840);
    let n_layers = count_unique_prefixed(shapes, &format!("{prefix}layers."));
    let n_refiner_layers = count_unique_prefixed(shapes, &format!("{prefix}noise_refiner."));
    let n_heads = if dim >= 128 && dim.is_multiple_of(128) {
        dim / 128
    } else {
        30
    };
    let qkv_out = shapes
        .get(format!("{prefix}context_refiner.0.attention.qkv.weight").as_str())
        .and_then(|s| s.first().copied())
        .unwrap_or(dim * 3);
    let head_dim = dim / n_heads.max(1);
    let n_kv_heads = if qkv_out >= dim && head_dim > 0 {
        (qkv_out - dim) / (2 * head_dim)
    } else {
        n_heads
    };
    let x_in = shapes
        .get(format!("{prefix}x_embedder.weight").as_str())
        .and_then(|s| s.get(1).copied())
        .unwrap_or(64);
    let patch_size = 2usize;
    let in_channels = (x_in / (patch_size * patch_size)).max(1);
    let pad_tokens_multiple = shapes
        .contains_key(format!("{prefix}cap_pad_token").as_str())
        .then_some(32);
    Some(ZImageModelMeta {
        prefix: prefix.to_string(),
        dim,
        n_layers,
        n_refiner_layers,
        n_heads,
        n_kv_heads,
        cap_feat_dim,
        in_channels,
        patch_size,
        pad_tokens_multiple,
        is_quantized: has_quant_markers(shapes, metadata),
    })
}

fn find_prefix_ending_with<'a>(
    shapes: &HashMap<&'a str, &[usize]>,
    suffix: &str,
) -> Option<&'a str> {
    shapes.keys().find_map(|k| k.strip_suffix(suffix))
}

fn count_unique_prefixed(shapes: &HashMap<&str, &[usize]>, needle: &str) -> usize {
    let mut indices = BTreeSet::new();
    for key in shapes.keys() {
        if let Some(rest) = key.strip_prefix(needle)
            && let Some(idx_str) = rest.split('.').next()
            && let Ok(idx) = idx_str.parse::<usize>()
        {
            indices.insert(idx);
        }
    }
    indices.len()
}

fn count_unique_blocks(shapes: &HashMap<&str, &[usize]>, prefix: &str) -> usize {
    count_unique_prefixed(shapes, &format!("{prefix}blocks."))
}

fn detect_moss_meta(shapes: &HashMap<&str, &[usize]>) -> Option<MossModelMeta> {
    let prefix = find_prefix_ending_with(shapes, "shared_block_modulation.weight")?;
    if !shapes.contains_key(format!("{prefix}layers.0.proj.ffn_up_gate.weight").as_str()) {
        return None;
    }
    let dim = shapes
        .get(format!("{prefix}shared_block_modulation.weight").as_str())
        .and_then(|s| s.first().copied())
        .map(|v| v / 6)
        .unwrap_or(3072);
    let ffn_dim = shapes
        .get(format!("{prefix}layers.0.proj.ffn_up_gate.weight").as_str())
        .and_then(|s| s.first().copied())
        .map(|v| v / 2)
        .unwrap_or(8192);
    let num_heads = if dim >= 128 && dim.is_multiple_of(128) {
        dim / 128
    } else {
        24
    };
    let num_layers = count_unique_prefixed(shapes, &format!("{prefix}layers."));
    let fused_qkv = shapes.contains_key(format!("{prefix}layers.0.proj.qkv.weight").as_str());
    let text_dim = shapes
        .get(format!("{prefix}text_embedder.proj.weight").as_str())
        .and_then(|s| s.get(1).copied())
        .unwrap_or(4096);
    let latent_channels = shapes
        .get(format!("{prefix}video_embedder.weight").as_str())
        .and_then(|s| s.get(1).copied())
        .unwrap_or(128);
    let is_quantized = shapes.keys().any(|k| {
        k.ends_with(".weight_scale")
            || k.ends_with(".weight_scale_2")
            || k.ends_with(".comfy_quant")
    });
    Some(MossModelMeta {
        prefix: prefix.to_string(),
        dim,
        ffn_dim,
        num_heads,
        num_layers,
        text_dim,
        latent_channels,
        fused_qkv,
        is_quantized,
    })
}

fn is_upscaler_arch(shapes: &HashMap<&str, &[usize]>) -> bool {
    let has_key = |k: &str| shapes.contains_key(k);
    // Real-ESRGAN RRDBNet
    if has_key("conv_first.weight") && has_key("body.0.rdb1.conv1.weight") {
        return true;
    }
    // Legacy ESRGAN
    if has_key("model.0.weight") && has_key("model.1.sub.0.RDB1.conv1.0.weight") {
        return true;
    }
    // SRVGGNetCompact
    if has_key("body.0.weight")
        && has_key("body.1.weight")
        && shapes
            .get("body.0.weight")
            .is_some_and(|s| s.len() == 4 && s[1] == 3)
    {
        return true;
    }
    // SPAN
    if has_key("conv_1.sk.weight")
        && has_key("block_1.c1_r.sk.weight")
        && has_key("conv_cat.weight")
        && has_key("upsampler.0.weight")
    {
        return true;
    }
    // PLKSR / RealPLKSR
    let has_plk_lk = has_key("feats.1.lk.conv.weight")
        || has_key("feats.1.lk.convs.0.weight")
        || has_key("feats.1.lk.mn_conv.weight");
    let has_plk_mixer =
        has_key("feats.1.channe_mixer.0.weight") || has_key("feats.1.channel_mixer.0.weight");
    if has_key("feats.0.weight") && has_key("feats.1.refine.weight") && has_plk_lk && has_plk_mixer
    {
        return true;
    }
    // SwinIR
    let has_swin_first = has_key("conv_first.weight") || has_key("conv_first.1.weight");
    has_swin_first
        && has_key("layers.0.residual_group.blocks.0.norm1.weight")
        && has_key("layers.0.residual_group.blocks.0.attn.relative_position_index")
}

fn detect_anima_meta(
    shapes: &HashMap<&str, &[usize]>,
    metadata: &safetensors::tensor::Metadata,
) -> Option<(ModelArchitecture, AnimaModelMeta)> {
    let prefix = find_prefix_ending_with(shapes, "blocks.0.mlp.layer1.weight")?;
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

    let is_quantized = has_quant_markers(shapes, metadata);
    let arch = if has_llm_adapter {
        ModelArchitecture::AnimaDiT
    } else {
        ModelArchitecture::CosmosPredict2DiT
    };
    Some((
        arch,
        AnimaModelMeta {
            prefix: prefix.to_string(),
            model_channels,
            num_blocks,
            num_heads,
            in_channels,
            out_channels: 16,
            has_llm_adapter,
            is_quantized,
        },
    ))
}

fn detect_architecture(
    shapes: &HashMap<&str, &[usize]>,
    metadata: &safetensors::tensor::Metadata,
) -> DetectedArch {
    // 0. MOSS-Image single-stream DiT (matching ComfyUI comfy/model_detection.py)
    if let Some(moss_meta) = detect_moss_meta(shapes) {
        return DetectedArch {
            arch: ModelArchitecture::MossImageDiT,
            moss: Some(moss_meta),
            ..DetectedArch::plain(ModelArchitecture::MossImageDiT)
        };
    }

    // 0b. FLUX 3 Image Klein DiT
    if let Some(flux3_meta) = detect_flux3_meta(shapes, metadata) {
        return DetectedArch {
            arch: ModelArchitecture::Flux3DiT,
            flux3: Some(flux3_meta),
            ..DetectedArch::plain(ModelArchitecture::Flux3DiT)
        };
    }

    // 0c. Z-Image / NextDiT
    if let Some(zimage_meta) = detect_zimage_meta(shapes, metadata) {
        return DetectedArch {
            arch: ModelArchitecture::ZImageDiT,
            zimage: Some(zimage_meta),
            ..DetectedArch::plain(ModelArchitecture::ZImageDiT)
        };
    }

    // 1. Anima / Cosmos-Predict2 DiT (matching ComfyUI comfy/model_detection.py)
    if let Some((arch, meta)) = detect_anima_meta(shapes, metadata) {
        return DetectedArch {
            arch,
            anima: Some(meta),
            ..DetectedArch::plain(arch)
        };
    }

    // 2. Qwen3.5 hybrid text encoder (Gated DeltaNet linear attention)
    if shapes.keys().any(|k| {
        k.ends_with("layers.0.linear_attn.in_proj_qkv.weight")
            || k.ends_with("layers.0.linear_attn.A_log")
    }) {
        return DetectedArch::plain(ModelArchitecture::Qwen35TextEncoder);
    }

    // 2b. Qwen3-VL text encoder (has visual tower + q_norm, no linear_attn)
    let has_visual = shapes.keys().any(|k| k.contains("visual."));
    if has_visual
        && shapes
            .keys()
            .any(|k| k.ends_with("layers.0.self_attn.q_norm.weight"))
    {
        return DetectedArch::plain(ModelArchitecture::Qwen3VLTextEncoder);
    }

    // 3. Qwen3 text encoder (distinguish 0.6B Anima vs 4B/8B Z-Image/FLUX.2 Klein)
    if let Some(prefix) = find_prefix_ending_with(shapes, "layers.0.self_attn.q_norm.weight") {
        let hidden = shapes
            .get(format!("{prefix}embed_tokens.weight").as_str())
            .and_then(|s| s.get(1).copied())
            .or_else(|| {
                shapes
                    .get(format!("{prefix}layers.0.input_layernorm.weight").as_str())
                    .and_then(|s| s.first().copied())
            })
            .unwrap_or(1024);
        let arch = if hidden >= 2048 {
            ModelArchitecture::Qwen34BTextEncoder
        } else {
            ModelArchitecture::Qwen3TextEncoder
        };
        return DetectedArch::plain(arch);
    }

    // 4. FLUX.2 VAE (AutoencoderKLFlux2 with 128ch BatchNorm latent)
    if shapes.contains_key("bn.running_mean") && shapes.contains_key("decoder.conv_in.weight") {
        return DetectedArch::plain(ModelArchitecture::Flux2Vae);
    }

    // 4b. FLUX.1 16ch VAE (`ae.safetensors`)
    if !shapes.contains_key("bn.running_mean")
        && shapes
            .get("decoder.conv_in.weight")
            .is_some_and(|s| s.len() == 4 && s[0] == 512 && s[1] == 16)
    {
        return DetectedArch::plain(ModelArchitecture::Flux1Vae);
    }

    // 5. Wan2.1 / Qwen-Image 16ch VAE
    if shapes.contains_key("conv1.weight")
        && shapes.contains_key("decoder.conv1.weight")
        && shapes.contains_key("decoder.head.0.gamma")
    {
        return DetectedArch::plain(ModelArchitecture::Wan21Vae);
    }

    // 6. Flux MMDiT
    if shapes
        .keys()
        .any(|k| k.ends_with("double_blocks.0.img_attn.qkv.weight"))
    {
        return DetectedArch::plain(ModelArchitecture::FluxDiT);
    }

    // 7. LoRA heuristic
    if shapes
        .keys()
        .any(|k| k.contains("lora_up") || k.contains("lora_A") || k.contains("lora_down"))
    {
        return DetectedArch::plain(ModelArchitecture::Lora);
    }

    // 8. Neural Upscaler (RRDBNet / legacy ESRGAN / SRVGGNetCompact / SPAN / PLKSR / RealPLKSR / SwinIR)
    if is_upscaler_arch(shapes) {
        return DetectedArch::plain(ModelArchitecture::Upscaler);
    }

    DetectedArch::plain(ModelArchitecture::Unknown)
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

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[test]
    fn is_upscaler_arch_detects_all_supported_layouts() {
        let check = |keys: &[(&str, &[usize])]| -> bool {
            let mut m: HashMap<&str, &[usize]> = HashMap::new();
            for &(k, s) in keys {
                m.insert(k, s);
            }
            is_upscaler_arch(&m)
        };

        // RRDBNet
        assert!(check(&[
            ("conv_first.weight", &[64, 3, 3, 3]),
            ("body.0.rdb1.conv1.weight", &[32, 64, 3, 3]),
        ]));
        // Legacy ESRGAN
        assert!(check(&[
            ("model.0.weight", &[64, 3, 3, 3]),
            ("model.1.sub.0.RDB1.conv1.0.weight", &[32, 64, 3, 3]),
        ]));
        // SRVGGNetCompact
        assert!(check(&[
            ("body.0.weight", &[64, 3, 3, 3]),
            ("body.1.weight", &[64]),
        ]));
        // SPAN
        assert!(check(&[
            ("conv_1.sk.weight", &[48, 3, 1, 1]),
            ("block_1.c1_r.sk.weight", &[48, 48, 1, 1]),
            ("conv_cat.weight", &[48, 192, 1, 1]),
            ("upsampler.0.weight", &[48, 48, 3, 3]),
        ]));
        // PLKSR
        assert!(check(&[
            ("feats.0.weight", &[64, 3, 3, 3]),
            ("feats.1.channe_mixer.0.weight", &[128, 64, 3, 3]),
            ("feats.1.lk.conv.weight", &[16, 16, 17, 17]),
            ("feats.1.refine.weight", &[64, 64, 1, 1]),
        ]));
        // RealPLKSR
        assert!(check(&[
            ("feats.0.weight", &[64, 3, 3, 3]),
            ("feats.1.channel_mixer.0.weight", &[128, 64, 3, 3]),
            ("feats.1.lk.conv.weight", &[16, 16, 17, 17]),
            ("feats.1.refine.weight", &[64, 64, 1, 1]),
        ]));
        // SwinIR
        assert!(check(&[
            ("conv_first.weight", &[60, 3, 3, 3]),
            ("layers.0.residual_group.blocks.0.norm1.weight", &[60]),
            (
                "layers.0.residual_group.blocks.0.attn.relative_position_index",
                &[64, 64],
            ),
        ]));
        // Non-upscaler rejected
        assert!(!check(&[("random.weight", &[10, 10])]));
    }

    #[test]
    fn inspect_real_moss_dit_and_flux2_vae() -> Result<()> {
        let moss_path = Path::new(
            "/home/zkz098/ComfyUI/models/diffusion_models/MiaoMiao RealSkin MOSS SFT 1.0 INT8.safetensors",
        );
        if moss_path.exists() {
            let info = inspect_safetensors(moss_path, "diffusion_models")?;
            assert_eq!(info.architecture, ModelArchitecture::MossImageDiT);
            let meta = info.moss_meta.expect("moss_meta should be present");
            assert_eq!(meta.prefix, "");
            assert_eq!(meta.dim, 3072);
            assert_eq!(meta.ffn_dim, 8192);
            assert_eq!(meta.num_heads, 24);
            assert_eq!(meta.num_layers, 42);
            assert_eq!(meta.text_dim, 4096);
            assert_eq!(meta.latent_channels, 128);
            assert!(meta.fused_qkv);
            assert!(meta.is_quantized);
        }

        let vae_path = Path::new("/home/zkz098/ComfyUI/models/vae/flux2-vae_small.safetensors");
        if vae_path.exists() {
            let info = inspect_safetensors(vae_path, "vae")?;
            assert_eq!(info.architecture, ModelArchitecture::Flux2Vae);
        }

        let te_path = Path::new(
            "/home/zkz098/ComfyUI/models/text_encoders/qwen3.5_9b_int8_convrot.safetensors",
        );
        if te_path.exists() {
            let info = inspect_safetensors(te_path, "text_encoders")?;
            assert_eq!(info.architecture, ModelArchitecture::Qwen35TextEncoder);
        }

        let z_path = Path::new(
            "/home/zkz098/ComfyUI/models/diffusion_models/z_image_turbo_nvfp4.safetensors",
        );
        if z_path.exists() {
            let info = inspect_safetensors(z_path, "diffusion_models")?;
            assert_eq!(info.architecture, ModelArchitecture::ZImageDiT);
            let meta = info.zimage_meta.expect("zimage_meta should be present");
            assert_eq!(meta.dim, 3840);
            assert_eq!(meta.n_layers, 30);
            assert_eq!(meta.n_refiner_layers, 2);
            assert_eq!(meta.n_heads, 30);
            assert_eq!(meta.n_kv_heads, 30);
            assert_eq!(meta.cap_feat_dim, 2560);
            assert_eq!(meta.in_channels, 16);
            assert_eq!(meta.pad_tokens_multiple, Some(32));
            assert!(meta.is_quantized);
        }

        let ae_path = Path::new("/home/zkz098/ComfyUI/models/vae/ae.safetensors");
        if ae_path.exists() {
            let info = inspect_safetensors(ae_path, "vae")?;
            assert_eq!(info.architecture, ModelArchitecture::Flux1Vae);
        }

        let q4b_path = Path::new("/home/zkz098/ComfyUI/models/text_encoders/qwen_3_4b.safetensors");
        if q4b_path.exists() {
            let info = inspect_safetensors(q4b_path, "text_encoders")?;
            assert_eq!(info.architecture, ModelArchitecture::Qwen34BTextEncoder);
        }

        let q3vl_path = Path::new(
            "/home/zkz098/ComfyUI/models/text_encoders/qwen3vl_4b_int8_convrot.safetensors",
        );
        if q3vl_path.exists() {
            let info = inspect_safetensors(q3vl_path, "text_encoders")?;
            assert_eq!(info.architecture, ModelArchitecture::Qwen3VLTextEncoder);
        }

        let f3_path = Path::new(
            "/home/zkz098/ComfyUI/models/diffusion_models/flux3-image-klein-nvfp4.safetensors",
        );
        if f3_path.exists() {
            let info = inspect_safetensors(f3_path, "diffusion_models")?;
            assert_eq!(info.architecture, ModelArchitecture::Flux3DiT);
            let meta = info.flux3_meta.expect("flux3_meta should be present");
            assert_eq!(meta.hidden_size, 3072);
            assert_eq!(meta.num_heads, 24);
            assert_eq!(meta.depth, 5);
            assert_eq!(meta.depth_single_blocks, 28);
            assert!(meta.flow_map);
            assert!(meta.is_quantized);
        }
        Ok(())
    }
}
