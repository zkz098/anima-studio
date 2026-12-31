use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::Path;

use anima_weights::LoraPatch;
use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use memmap2::MmapOptions;
use safetensors::SafeTensors;
use safetensors::tensor::TensorView;

use super::dequant::{dequantize_mxfp8, dequantize_nvfp4, view_to_tensor};
use super::linear::{LinearLayer, LoraBypass, NativeQuantWeights};
use super::loader::{
    LoadedBlackwellWeights, is_quant_meta_key, load_native_blackwell_weights_ex, parse_quant_format,
};

/// Normalize a LoRA tensor key prefix (supporting Kohya `lora_unet_*` / `diffusion_model.*` / `net.*`)
/// into the stripped module path matching `AnimaDiT` weights (e.g. `blocks.0.self_attn.q_proj`).
fn normalize_lora_base_key(raw: &str) -> String {
    let mut s = raw;
    for prefix in [
        "diffusion_model.",
        "transformer.",
        "model.diffusion_model.",
        "lora_unet_",
        "lora_te_",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest;
        }
    }
    s.to_string()
}

fn collect_lora_bases(st: &SafeTensors<'_>) -> HashSet<String> {
    let mut bases = HashSet::new();
    for name in st.names() {
        for suffix in [".lora_down.weight", ".lora_A.weight"] {
            if let Some(base) = name.strip_suffix(suffix) {
                bases.insert(base.to_string());
            }
        }
    }
    bases
}

fn extract_lora_tensors<'a>(
    st: &'a SafeTensors<'a>,
    base: &str,
) -> Option<(TensorView<'a>, TensorView<'a>, Option<f64>)> {
    let (down_key, up_key) = if st.tensor(&format!("{base}.lora_down.weight")).is_ok() {
        (
            format!("{base}.lora_down.weight"),
            format!("{base}.lora_up.weight"),
        )
    } else {
        (
            format!("{base}.lora_A.weight"),
            format!("{base}.lora_B.weight"),
        )
    };
    let down_v = st.tensor(&down_key).ok()?;
    let up_v = st.tensor(&up_key).ok()?;
    let alpha = st
        .tensor(&format!("{base}.alpha"))
        .ok()
        .and_then(|v| view_to_tensor(&v, &Device::Cpu, DType::F32).ok())
        .and_then(|t| t.to_scalar::<f32>().ok())
        .map(|a| a as f64);
    Some((down_v, up_v, alpha))
}

fn apply_single_dense_lora_patch(
    tensors: &mut HashMap<String, Tensor>,
    clean_prefix: &str,
    patch: &LoraPatch,
    device: &Device,
    dtype: DType,
) -> Result<()> {
    let file = File::open(&patch.path)
        .with_context(|| format!("failed to open LoRA {}", patch.path.display()))?;
    // SAFETY: read-only memory mapping of local safetensors LoRA file.
    let mmap = unsafe { MmapOptions::new().map(&file)? };
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("failed to deserialize LoRA {}", patch.path.display()))?;

    let mut applied = 0usize;
    for base in collect_lora_bases(&st) {
        let Some((down_v, up_v, alpha)) = extract_lora_tensors(&st, &base) else {
            continue;
        };
        let down = view_to_tensor(&down_v, device, DType::F32)?;
        let up = view_to_tensor(&up_v, device, DType::F32)?;
        let rank = down.dims()[0] as f64;
        let scale = (patch.strength_model as f64) * (alpha.unwrap_or(rank) / rank.max(1.0));

        let norm_base = normalize_lora_base_key(&base);
        let candidates = [
            format!("{clean_prefix}.{norm_base}.weight"),
            format!("{norm_base}.weight"),
            format!("{clean_prefix}.{}.weight", norm_base.replace('_', ".")),
        ];
        if let Some(target_key) = candidates
            .iter()
            .find(|k| tensors.contains_key(*k))
            .cloned()
            && let Some(orig) = tensors.get(&target_key)
        {
            let delta = (up.matmul(&down)? * scale)?;
            if orig.dims() == delta.dims() {
                let merged = (orig.to_dtype(DType::F32)? + delta)?.to_dtype(dtype)?;
                tensors.insert(target_key, merged);
                applied += 1;
            }
        }
    }
    if applied == 0 {
        eprintln!(
            "warning: LoRA {} matched 0 layers in model (prefix={clean_prefix})",
            patch.path.display()
        );
    }
    Ok(())
}

/// Apply all `LoraPatch`es in order directly onto a loaded `HashMap<String, Tensor>`.
/// Supports standard `lora_up` / `lora_down` (+ optional `.alpha`) and `lora_A` / `lora_B` formats.
pub fn apply_lora_patches(
    tensors: &mut HashMap<String, Tensor>,
    prefix: &str,
    patches: &[LoraPatch],
    device: &Device,
    dtype: DType,
) -> Result<()> {
    let clean_prefix = prefix.trim_end_matches('.');
    for patch in patches {
        if patch.strength_model.abs() < 1e-6 {
            continue;
        }
        apply_single_dense_lora_patch(tensors, clean_prefix, patch, device, dtype)?;
    }
    Ok(())
}

/// Load a quantized Blackwell checkpoint keeping all MXFP8/NVFP4 weights packed on GPU,
/// and attach any `LoraPatch`es as zero-dequantization GPU runtime low-rank `Bypass` adapters
/// (while merging any matching dense weights directly).
pub fn load_native_blackwell_weights_with_lora(
    path: &Path,
    prefix: &str,
    patches: &[LoraPatch],
    device: &Device,
    dtype: DType,
) -> Result<(HashMap<String, Tensor>, NativeQuantWeights)> {
    let (dense_gpu, _dense_cpu, quant_store) =
        load_native_blackwell_weights_with_lora_ex(path, prefix, patches, device, dtype, None)?;
    Ok((dense_gpu, quant_store))
}

#[allow(clippy::too_many_arguments)]
fn attach_quant_lora_adapter(
    qkey: String,
    down_v: &TensorView<'_>,
    up_v: &TensorView<'_>,
    alpha: Option<f64>,
    strength: f32,
    on_gpu: bool,
    device: &Device,
    dtype: DType,
    quant_adapters: &mut HashMap<String, Vec<(Tensor, Tensor)>>,
) -> Result<()> {
    let target_dev = if on_gpu { device } else { &Device::Cpu };
    let down = view_to_tensor(down_v, target_dev, dtype)?;
    let up = view_to_tensor(up_v, target_dev, dtype)?;
    let rank = down.dims()[0] as f64;
    let scale = (strength as f64) * (alpha.unwrap_or(rank) / rank.max(1.0));
    let down_t = down.transpose(0, 1)?.contiguous()?;
    let up_scaled = (up.to_dtype(DType::F32)? * scale)?.to_dtype(dtype)?;
    let up_t = up_scaled.transpose(0, 1)?.contiguous()?;
    quant_adapters.entry(qkey).or_default().push((down_t, up_t));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn merge_dense_lora_weight(
    dkey: String,
    down_v: &TensorView<'_>,
    up_v: &TensorView<'_>,
    alpha: Option<f64>,
    strength: f32,
    on_cpu: bool,
    device: &Device,
    dtype: DType,
    dense_gpu: &mut HashMap<String, Tensor>,
    dense_cpu: &mut HashMap<String, Tensor>,
) -> Result<bool> {
    let target_dev = if on_cpu { &Device::Cpu } else { device };
    let down = view_to_tensor(down_v, target_dev, dtype)?;
    let up = view_to_tensor(up_v, target_dev, dtype)?;
    let rank = down.dims()[0] as f64;
    let scale = (strength as f64) * (alpha.unwrap_or(rank) / rank.max(1.0));
    let map = if on_cpu { dense_cpu } else { dense_gpu };
    let Some(orig) = map.get(&dkey) else {
        return Ok(false);
    };
    let delta = (up
        .to_dtype(DType::F32)?
        .matmul(&down.to_dtype(DType::F32)?)?
        * scale)?;
    if orig.dims() != delta.dims() {
        return Ok(false);
    }
    let merged = (orig.to_dtype(DType::F32)? + delta)?.to_dtype(dtype)?;
    map.insert(dkey, merged);
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn apply_blackwell_lora_patch(
    clean_prefix: &str,
    patch: &LoraPatch,
    device: &Device,
    dtype: DType,
    dense_gpu: &mut HashMap<String, Tensor>,
    dense_cpu: &mut HashMap<String, Tensor>,
    quant_store: &NativeQuantWeights,
    quant_adapters: &mut HashMap<String, Vec<(Tensor, Tensor)>>,
) -> Result<usize> {
    let file = File::open(&patch.path)
        .with_context(|| format!("failed to open LoRA {}", patch.path.display()))?;
    // SAFETY: read-only memory mapping of local safetensors LoRA file.
    let mmap = unsafe { MmapOptions::new().map(&file)? };
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("failed to deserialize LoRA {}", patch.path.display()))?;

    let mut matched = 0usize;
    let mut dense_merged = 0usize;
    for base in collect_lora_bases(&st) {
        let Some((down_v, up_v, alpha)) = extract_lora_tensors(&st, &base) else {
            continue;
        };
        let norm_base = normalize_lora_base_key(&base);
        let quant_candidates = [
            format!("{clean_prefix}.{norm_base}"),
            norm_base.clone(),
            format!("{clean_prefix}.{}", norm_base.replace('_', ".")),
        ];
        if let Some(qkey) = quant_candidates
            .iter()
            .find(|k| quant_store.layers.contains_key(*k))
            .cloned()
        {
            let on_gpu = quant_store.layers[&qkey].is_on_gpu();
            attach_quant_lora_adapter(
                qkey,
                &down_v,
                &up_v,
                alpha,
                patch.strength_model,
                on_gpu,
                device,
                dtype,
                quant_adapters,
            )?;
            matched += 1;
            continue;
        }

        let dense_candidates = [
            format!("{clean_prefix}.{norm_base}.weight"),
            format!("{norm_base}.weight"),
            format!("{clean_prefix}.{}.weight", norm_base.replace('_', ".")),
        ];
        if let Some(dkey) = dense_candidates
            .iter()
            .find(|k| dense_gpu.contains_key(*k) || dense_cpu.contains_key(*k))
            .cloned()
        {
            let on_cpu = dense_cpu.contains_key(&dkey);
            if merge_dense_lora_weight(
                dkey,
                &down_v,
                &up_v,
                alpha,
                patch.strength_model,
                on_cpu,
                device,
                dtype,
                dense_gpu,
                dense_cpu,
            )? {
                dense_merged += 1;
                matched += 1;
            }
        }
    }
    if matched == 0 {
        eprintln!(
            "warning: LoRA {} matched 0 layers in quantized model (prefix={clean_prefix})",
            patch.path.display()
        );
    }
    Ok(dense_merged)
}

/// Direct-to-CPU-aware parallel Blackwell loader with LoRA Bypass support.
pub fn load_native_blackwell_weights_with_lora_ex(
    path: &Path,
    prefix: &str,
    patches: &[LoraPatch],
    device: &Device,
    dtype: DType,
    resident_blocks: Option<usize>,
) -> Result<LoadedBlackwellWeights> {
    let (mut dense_gpu, mut dense_cpu, mut quant_store) =
        load_native_blackwell_weights_ex(path, device, dtype, resident_blocks)?;
    if patches.is_empty() {
        return Ok((dense_gpu, dense_cpu, quant_store));
    }

    let clean_prefix = prefix.trim_end_matches('.');
    let mut quant_adapters: HashMap<String, Vec<(Tensor, Tensor)>> = HashMap::new();
    let mut dense_merged = 0usize;

    for patch in patches {
        if patch.strength_model.abs() < 1e-6 {
            continue;
        }
        dense_merged += apply_blackwell_lora_patch(
            clean_prefix,
            patch,
            device,
            dtype,
            &mut dense_gpu,
            &mut dense_cpu,
            &quant_store,
            &mut quant_adapters,
        )?;
    }

    let quant_attached = quant_adapters.len();
    for (qkey, pairs) in quant_adapters {
        if let Some(orig) = quant_store.layers.remove(&qkey) {
            let lora = LoraBypass::from_pairs(&pairs)?;
            quant_store.layers.insert(
                qkey,
                LinearLayer::Bypass {
                    base: Box::new(orig),
                    lora,
                },
            );
        }
    }
    println!(
        "attached GPU LoRA bypass to {quant_attached} quantized layers (merged {dense_merged} dense layers)"
    );
    Ok((dense_gpu, dense_cpu, quant_store))
}

/// Load a safetensors checkpoint into a `HashMap<String, Tensor>`, transparently
/// dequantizing ComfyUI `MXFP8` and `NVFP4` weights (with cuBLAS `to_blocked` swizzle)
/// and merging optional `LoraPatch`es.
pub fn load_safetensors_with_quant_and_lora(
    path: &Path,
    prefix: &str,
    patches: &[LoraPatch],
    device: &Device,
    dtype: DType,
) -> Result<HashMap<String, Tensor>> {
    let file = File::open(path)
        .with_context(|| format!("failed to open checkpoint {}", path.display()))?;
    // SAFETY: read-only memory mapping of local safetensors file.
    let mmap = unsafe { MmapOptions::new().map(&file)? };
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("failed to deserialize checkpoint {}", path.display()))?;

    let names: Vec<String> = st.names().into_iter().map(str::to_string).collect();
    let quant_bases: HashSet<String> = names
        .iter()
        .filter_map(|n| n.strip_suffix(".comfy_quant").map(str::to_string))
        .collect();

    let mut tensors: HashMap<String, Tensor> = HashMap::with_capacity(names.len());
    for name in &names {
        if is_quant_meta_key(name) {
            continue;
        }
        if let Some(base) = name.strip_suffix(".weight")
            && quant_bases.contains(base)
        {
            let (is_mxfp8, scale_2) = parse_quant_format(&st, base)?;
            let w_view = st.tensor(name)?;
            let s_view = st.tensor(&format!("{base}.weight_scale"))?;
            let rows = w_view.shape()[0];
            let deq = if is_mxfp8 {
                let cols = w_view.shape()[1];
                dequantize_mxfp8(
                    w_view.data(),
                    s_view.data(),
                    rows,
                    cols,
                    true,
                    device,
                    dtype,
                )?
            } else {
                let cols = w_view.shape()[1] * 2;
                dequantize_nvfp4(
                    w_view.data(),
                    s_view.data(),
                    scale_2,
                    rows,
                    cols,
                    true,
                    device,
                    dtype,
                )?
            };
            tensors.insert(name.clone(), deq);
            continue;
        }
        let view = st.tensor(name)?;
        tensors.insert(name.clone(), view_to_tensor(&view, device, dtype)?);
    }

    if !patches.is_empty() {
        apply_lora_patches(&mut tensors, prefix, patches, device, dtype)?;
    }
    Ok(tensors)
}
