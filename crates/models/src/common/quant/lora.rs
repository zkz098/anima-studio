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
use super::linear::{LinearLayer, NativeQuantWeights};
use super::loader::{
    LoadedBlackwellWeights, is_quant_meta_key, load_native_blackwell_weights_ex, parse_quant_format,
};
use super::lora_bypass::{LoraAdapterEntry, LoraBypass};
use super::lycoris::{
    apply_dora_or_delta, collect_lycoris_bases, compute_lycoris_delta, has_dora_scale,
};

/// Normalize a LoRA/LyCORIS tensor key prefix into the stripped module path
/// matching `AnimaDiT` weights (e.g. `blocks.0.self_attn.q_proj`).
fn normalize_lora_base_key(raw: &str) -> String {
    let mut s = raw;
    for prefix in [
        "diffusion_model.",
        "transformer.",
        "model.diffusion_model.",
        "lora_unet_",
        "lora_te1_",
        "lora_te_",
        "text_encoder.",
        "qwen.",
        "model.",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest;
        }
    }
    s.to_string()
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
    strength: f32,
    device: &Device,
    dtype: DType,
) -> Result<usize> {
    let file = File::open(&patch.path)
        .with_context(|| format!("failed to open LoRA {}", patch.path.display()))?;
    // SAFETY: read-only memory mapping of local safetensors LoRA file.
    let mmap = unsafe { MmapOptions::new().map(&file)? };
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("failed to deserialize LoRA {}", patch.path.display()))?;

    let mut applied = 0usize;
    for base in collect_lycoris_bases(&st) {
        let Some((delta, dora_scale)) = compute_lycoris_delta(&st, &base, strength, device)? else {
            continue;
        };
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
            && orig.dims() == delta.dims()
        {
            let merged = apply_dora_or_delta(orig, &delta, dora_scale.as_ref(), dtype)?;
            tensors.insert(target_key, merged);
            applied += 1;
        }
    }
    Ok(applied)
}

/// Apply all `LoraPatch`es in order directly onto a loaded `HashMap<String, Tensor>`.
/// Supports standard LoRA, DoRA, LoHa, and LoKr formats.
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
        let applied = apply_single_dense_lora_patch(
            tensors,
            clean_prefix,
            patch,
            patch.strength_model,
            device,
            dtype,
        )?;
        if applied == 0 {
            eprintln!(
                "warning: LoRA {} matched 0 layers in model (prefix={clean_prefix})",
                patch.path.display()
            );
        }
    }
    Ok(())
}

/// Apply all `LoraPatch`es with non-zero `strength_clip` onto Qwen3 text encoder tensors.
pub fn apply_text_encoder_lora_patches(
    tensors: &mut HashMap<String, Tensor>,
    patches: &[LoraPatch],
    device: &Device,
    dtype: DType,
) -> Result<usize> {
    let mut total = 0usize;
    for patch in patches {
        if patch.strength_clip.abs() < 1e-6 {
            continue;
        }
        total += apply_single_dense_lora_patch(
            tensors,
            "model",
            patch,
            patch.strength_clip,
            device,
            dtype,
        )?;
    }
    Ok(total)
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
    patch_idx: usize,
    qkey: String,
    down_v: &TensorView<'_>,
    up_v: &TensorView<'_>,
    alpha: Option<f64>,
    strength: f32,
    timestep_range: Option<(f32, f32)>,
    on_gpu: bool,
    device: &Device,
    dtype: DType,
    quant_adapters: &mut HashMap<String, Vec<LoraAdapterEntry>>,
) -> Result<()> {
    let target_dev = if on_gpu { device } else { &Device::Cpu };
    let down = view_to_tensor(down_v, target_dev, dtype)?;
    let up = view_to_tensor(up_v, target_dev, dtype)?;
    let rank = down.dims()[0] as f64;
    let alpha_scale = alpha.unwrap_or(rank) / rank.max(1.0);
    let down_t = down.transpose(0, 1)?.contiguous()?;
    let raw_up = (up.to_dtype(DType::F32)? * alpha_scale)?.to_dtype(dtype)?;
    let raw_up_t = raw_up.transpose(0, 1)?.contiguous()?;
    quant_adapters
        .entry(qkey)
        .or_default()
        .push(LoraAdapterEntry {
            patch_idx,
            down_t,
            raw_up_t,
            strength,
            timestep_range,
        });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn merge_dense_lora_weight(
    dkey: String,
    delta: &Tensor,
    dora_scale: Option<&Tensor>,
    on_cpu: bool,
    device: &Device,
    dtype: DType,
    dense_gpu: &mut HashMap<String, Tensor>,
    dense_cpu: &mut HashMap<String, Tensor>,
) -> Result<bool> {
    let target_dev = if on_cpu { &Device::Cpu } else { device };
    let map = if on_cpu { dense_cpu } else { dense_gpu };
    let Some(orig) = map.get(&dkey) else {
        return Ok(false);
    };
    let delta_dev = delta.to_device(target_dev)?;
    if orig.dims() != delta_dev.dims() {
        return Ok(false);
    }
    let dora_dev = dora_scale.map(|t| t.to_device(target_dev)).transpose()?;
    let merged = apply_dora_or_delta(orig, &delta_dev, dora_dev.as_ref(), dtype)?;
    map.insert(dkey, merged);
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn apply_blackwell_lora_patch(
    patch_idx: usize,
    clean_prefix: &str,
    patch: &LoraPatch,
    device: &Device,
    dtype: DType,
    dense_gpu: &mut HashMap<String, Tensor>,
    dense_cpu: &mut HashMap<String, Tensor>,
    quant_store: &NativeQuantWeights,
    quant_adapters: &mut HashMap<String, Vec<LoraAdapterEntry>>,
) -> Result<usize> {
    let file = File::open(&patch.path)
        .with_context(|| format!("failed to open LoRA {}", patch.path.display()))?;
    // SAFETY: read-only memory mapping of local safetensors LoRA file.
    let mmap = unsafe { MmapOptions::new().map(&file)? };
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("failed to deserialize LoRA {}", patch.path.display()))?;

    let mut matched = 0usize;
    let mut dense_merged = 0usize;
    let mut dora_quant_warned = false;
    for base in collect_lycoris_bases(&st) {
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
            if let Some((down_v, up_v, alpha)) = extract_lora_tensors(&st, &base) {
                if !dora_quant_warned && has_dora_scale(&st, &base) {
                    eprintln!(
                        "warning: DoRA {} applied to quantized layer via LoRA bypass (dora_scale ignored)",
                        patch.path.display()
                    );
                    dora_quant_warned = true;
                }
                let on_gpu = quant_store.layers[&qkey].is_on_gpu();
                attach_quant_lora_adapter(
                    patch_idx,
                    qkey,
                    &down_v,
                    &up_v,
                    alpha,
                    patch.strength_model,
                    patch.timestep_range,
                    on_gpu,
                    device,
                    dtype,
                    quant_adapters,
                )?;
                matched += 1;
            }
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
            && let Some((delta, dora_scale)) =
                compute_lycoris_delta(&st, &base, patch.strength_model, &Device::Cpu)?
        {
            let on_cpu = dense_cpu.contains_key(&dkey);
            if merge_dense_lora_weight(
                dkey,
                &delta,
                dora_scale.as_ref(),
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
    let mut quant_adapters: HashMap<String, Vec<LoraAdapterEntry>> = HashMap::new();
    let mut dense_merged = 0usize;

    for (patch_idx, patch) in patches.iter().enumerate() {
        if patch.strength_model.abs() < 1e-6 && patch.timestep_range.is_none() {
            continue;
        }
        dense_merged += apply_blackwell_lora_patch(
            patch_idx,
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
    for (qkey, entries) in quant_adapters {
        if let Some(orig) = quant_store.layers.remove(&qkey) {
            let lora = LoraBypass::from_entries(entries)?;
            quant_store.layers.insert(
                qkey,
                LinearLayer::Bypass {
                    base: Box::new(orig),
                    lora,
                },
            );
        }
    }
    if quant_attached > 0 {
        println!(
            "attached GPU LoRA bypass to {quant_attached} quantized layers (merged {dense_merged} dense layers)"
        );
    } else {
        println!("merged LoRA into {dense_merged} dense layers (Direct-to-CPU)");
    }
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
    let meta_formats = super::loader::parse_header_quant_metadata(&mmap);
    let mut quant_bases: HashSet<String> = names
        .iter()
        .filter_map(|n| n.strip_suffix(".comfy_quant").map(str::to_string))
        .collect();
    for base in meta_formats.keys() {
        quant_bases.insert(base.clone());
    }

    let mut tensors: HashMap<String, Tensor> = HashMap::with_capacity(names.len());
    for name in &names {
        if is_quant_meta_key(name) {
            continue;
        }
        if let Some(base) = name.strip_suffix(".weight")
            && quant_bases.contains(base)
        {
            let fmt = parse_quant_format(&st, base, &meta_formats)?;
            let w_view = st.tensor(name)?;
            let s_view = st.tensor(&format!("{base}.weight_scale"))?;
            let rows = w_view.shape()[0];
            let mut deq = match fmt {
                super::loader::QuantFormat::Mxfp8 => {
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
                }
                super::loader::QuantFormat::Nvfp4 { scale_2 } => {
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
                }
                super::loader::QuantFormat::Int8Rowwise { .. } => {
                    let w_u8 =
                        Tensor::from_raw_buffer(w_view.data(), DType::U8, w_view.shape(), device)?;
                    let s_f32 = super::dequant::view_to_tensor(&s_view, device, DType::F32)?;
                    super::linear::dequant_int8_rowwise(&w_u8, &s_f32, dtype)?
                }
            };
            if let (Ok(d_view), Ok(u_view)) = (
                st.tensor(&format!("{base}.svd_down")),
                st.tensor(&format!("{base}.svd_up")),
            ) {
                let down_t = view_to_tensor(&d_view, device, DType::F32)?;
                let up_t = view_to_tensor(&u_view, device, DType::F32)?;
                let lr = down_t
                    .matmul(&up_t)?
                    .transpose(0, 1)?
                    .contiguous()?
                    .to_dtype(dtype)?;
                deq = (deq + lr)?;
            }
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
