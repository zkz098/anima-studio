use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use foldhash::HashSet as FastSet;
use memmap2::MmapOptions;
use safetensors::SafeTensors;

use super::dequant::view_to_tensor;
use super::linear::{LinearLayer, NativeQuantWeights};

/// Parse the transformer block index from a tensor name
/// (e.g. `net.blocks.12.mlp.layer1.weight` -> `Some(12)`, `layers.7.proj.o.weight` -> `Some(7)`).
pub fn tensor_block_index(name: &str) -> Option<usize> {
    for needle in ["blocks.", "layers."] {
        if let Some(pos) = name.find(needle) {
            let rest = &name[pos + needle.len()..];
            if let Some(dot) = rest.find('.')
                && let Ok(idx) = rest[..dot].parse::<usize>()
            {
                return Some(idx);
            }
        }
    }
    None
}

pub(super) fn is_quant_meta_key(name: &str) -> bool {
    name.ends_with(".comfy_quant")
        || name.ends_with(".weight_scale")
        || name.ends_with(".weight_scale_2")
        || name.ends_with(".input_scale")
        || name.ends_with(".svd_down")
        || name.ends_with(".svd_up")
        || name.ends_with(".comfy_attention.config")
        || name == "rope.bands"
        || name.ends_with(".rope.bands")
}

#[derive(Debug, Clone, Copy)]
pub(super) enum QuantFormat {
    Mxfp8,
    Nvfp4 { scale_2: f32 },
    Int8Rowwise { convrot_groupsize: usize },
}

/// Extract per-layer quantization formats from safetensors header `_quantization_metadata`.
pub(super) fn parse_header_quant_metadata(mmap: &[u8]) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let Ok((_len, metadata)) = SafeTensors::read_metadata(mmap) else {
        return out;
    };
    let Some(raw) = metadata
        .metadata()
        .as_ref()
        .and_then(|m| m.get("_quantization_metadata"))
    else {
        return out;
    };
    let Ok(parsed) = serde_json::from_str::<serde_json::Value>(raw) else {
        return out;
    };
    let Some(layers) = parsed.get("layers").and_then(|v| v.as_object()) else {
        return out;
    };
    for (name, spec) in layers {
        if let Some(fmt) = spec.get("format").and_then(|v| v.as_str()) {
            out.insert(name.clone(), fmt.to_string());
        }
    }
    out
}

/// Parse quantization format metadata for a `.comfy_quant` layer base name
/// or header `_quantization_metadata` entry.
pub(super) fn parse_quant_format(
    st: &SafeTensors<'_>,
    base: &str,
    meta_formats: &HashMap<String, String>,
) -> Result<QuantFormat> {
    let cq_json = if let Ok(cq_view) = st.tensor(&format!("{base}.comfy_quant")) {
        std::str::from_utf8(cq_view.data())
            .unwrap_or("{}")
            .to_string()
    } else if let Some(fmt) = meta_formats.get(base) {
        format!("{{\"format\": \"{fmt}\"}}")
    } else {
        bail!("missing quantization metadata for {base}");
    };
    if cq_json.contains("\"mxfp8\"") {
        return Ok(QuantFormat::Mxfp8);
    }
    if cq_json.contains("\"nvfp4\"") {
        let s2_view = st.tensor(&format!("{base}.weight_scale_2"))?;
        let s2_bytes: [u8; 4] = s2_view
            .data()
            .try_into()
            .context("weight_scale_2 is not 4 bytes (F32)")?;
        return Ok(QuantFormat::Nvfp4 {
            scale_2: f32::from_le_bytes(s2_bytes),
        });
    }
    if cq_json.contains("\"int8_tensorwise\"") {
        let parsed: serde_json::Value = serde_json::from_str(&cq_json).unwrap_or_default();
        let convrot = parsed
            .get("convrot")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let convrot_groupsize = if convrot {
            parsed
                .get("convrot_groupsize")
                .and_then(|v| v.as_u64())
                .unwrap_or(256) as usize
        } else {
            0
        };
        return Ok(QuantFormat::Int8Rowwise { convrot_groupsize });
    }
    bail!("unsupported comfy_quant format for {base}: {cq_json}");
}

fn is_cpu_target(name: &str, device: &Device, resident_blocks: Option<usize>) -> bool {
    if !device.is_cuda() {
        return true;
    }
    if let Some(keep) = resident_blocks
        && let Some(idx) = tensor_block_index(name)
    {
        return idx >= keep;
    }
    false
}

/// Load a safetensors checkpoint for zero-dequantization Blackwell execution:
/// - Quantized `MXFP8`/`NVFP4` linear weights stay packed as `U8`.
/// - Non-quantized tensors are loaded normally into `VarBuilder`.
pub fn load_native_blackwell_weights(
    path: &Path,
    device: &Device,
    dtype: DType,
) -> Result<(HashMap<String, Tensor>, NativeQuantWeights)> {
    let (dense_gpu, _dense_cpu, quant_store) =
        load_native_blackwell_weights_ex(path, device, dtype, None)?;
    Ok((dense_gpu, quant_store))
}

pub type LoadedBlackwellWeights = (
    HashMap<String, Tensor>,
    HashMap<String, Tensor>,
    NativeQuantWeights,
);

/// Parallelized, Direct-to-CPU-aware Blackwell checkpoint loader.
/// When `resident_blocks = Some(keep)` and `device` is CUDA, all tensors belonging to
/// `blocks.<idx>.*` with `idx >= keep` are loaded directly from mmap into CPU RAM
/// (zero GPU allocation / HtoD / DtoH round-trip).
pub fn load_native_blackwell_weights_ex(
    path: &Path,
    device: &Device,
    dtype: DType,
    resident_blocks: Option<usize>,
) -> Result<LoadedBlackwellWeights> {
    load_native_blackwell_weights_filtered(path, device, dtype, resident_blocks, |_| true)
}

/// Same as `load_native_blackwell_weights_ex`, skipping any tensor for which `keep_key(name)` is `false`
/// before allocating GPU/CPU buffers.
pub fn load_native_blackwell_weights_filtered<F>(
    path: &Path,
    device: &Device,
    dtype: DType,
    resident_blocks: Option<usize>,
    keep_key: F,
) -> Result<LoadedBlackwellWeights>
where
    F: Fn(&str) -> bool,
{
    load_native_blackwell_weights_filtered_ex(
        path,
        device,
        dtype,
        resident_blocks,
        keep_key,
        |_| false,
    )
}

/// Same as `load_native_blackwell_weights_filtered`, with an extra `force_cpu(name)` predicate
/// to keep specific tensors (e.g. large embedding tables) directly on CPU RAM.
pub fn load_native_blackwell_weights_filtered_ex<FK, FC>(
    path: &Path,
    device: &Device,
    dtype: DType,
    resident_blocks: Option<usize>,
    keep_key: FK,
    force_cpu: FC,
) -> Result<LoadedBlackwellWeights>
where
    FK: Fn(&str) -> bool,
    FC: Fn(&str) -> bool,
{
    let file = File::open(path)
        .with_context(|| format!("failed to open checkpoint {}", path.display()))?;
    // SAFETY: read-only memory mapping of local safetensors file.
    let mmap = unsafe { MmapOptions::new().map(&file)? };
    anima_core::diag::stage("quant_loader: madvise_willneed");
    anima_cuda_ops::madvise_willneed(&mmap);
    anima_core::diag::stage("quant_loader: SafeTensors::deserialize");
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("failed to deserialize checkpoint {}", path.display()))?;

    let names: Vec<String> = st
        .names()
        .into_iter()
        .filter(|n| keep_key(n))
        .map(str::to_string)
        .collect();
    let meta_formats = parse_header_quant_metadata(&mmap);
    let mut quant_bases: FastSet<String> = names
        .iter()
        .filter_map(|n| n.strip_suffix(".comfy_quant").map(str::to_string))
        .collect();
    for base in meta_formats.keys() {
        if keep_key(&format!("{base}.weight")) {
            quant_bases.insert(base.clone());
        }
    }

    #[cfg(feature = "cuda")]
    if device.is_cuda() && anima_cuda_ops::cuda_available() {
        return load_native_blackwell_cuda(
            &st,
            &names,
            &quant_bases,
            &meta_formats,
            device,
            dtype,
            resident_blocks,
            &force_cpu,
        );
    }

    load_native_blackwell_sequential(
        &st,
        &names,
        &quant_bases,
        &meta_formats,
        device,
        dtype,
        resident_blocks,
        &force_cpu,
    )
}

#[allow(clippy::too_many_arguments)]
fn load_native_blackwell_sequential(
    st: &SafeTensors<'_>,
    names: &[String],
    quant_bases: &FastSet<String>,
    meta_formats: &HashMap<String, String>,
    device: &Device,
    dtype: DType,
    resident_blocks: Option<usize>,
    force_cpu: &dyn Fn(&str) -> bool,
) -> Result<LoadedBlackwellWeights> {
    let mut dense_gpu: HashMap<String, Tensor> = HashMap::with_capacity(names.len());
    let mut dense_cpu: HashMap<String, Tensor> = HashMap::new();
    let mut quant_store = NativeQuantWeights::default();

    for name in names {
        if is_quant_meta_key(name) {
            continue;
        }
        let to_cpu = is_cpu_target(name, device, resident_blocks) || force_cpu(name);
        let target_dev = if to_cpu { &Device::Cpu } else { device };

        if let Some(base) = name.strip_suffix(".weight")
            && quant_bases.contains(base)
        {
            let fmt = parse_quant_format(st, base, meta_formats)?;
            let w_view = st.tensor(name)?;
            let s_view = st.tensor(&format!("{base}.weight_scale"))?;
            let weight =
                Tensor::from_raw_buffer(w_view.data(), DType::U8, w_view.shape(), target_dev)?;
            let mut layer = match fmt {
                QuantFormat::Mxfp8 => LinearLayer::Mxfp8 {
                    weight,
                    scale: Tensor::from_raw_buffer(
                        s_view.data(),
                        DType::U8,
                        s_view.shape(),
                        target_dev,
                    )?,
                },
                QuantFormat::Nvfp4 { scale_2 } => LinearLayer::Nvfp4 {
                    weight,
                    scale: Tensor::from_raw_buffer(
                        s_view.data(),
                        DType::U8,
                        s_view.shape(),
                        target_dev,
                    )?,
                    scale_2,
                },
                QuantFormat::Int8Rowwise { convrot_groupsize } => LinearLayer::Int8Rowwise {
                    weight,
                    scale: view_to_tensor(&s_view, target_dev, DType::F32)?,
                    convrot_groupsize,
                },
            };
            if let (Ok(d_view), Ok(u_view)) = (
                st.tensor(&format!("{base}.svd_down")),
                st.tensor(&format!("{base}.svd_up")),
            ) {
                let down_t = view_to_tensor(&d_view, target_dev, dtype)?;
                let up_t = view_to_tensor(&u_view, target_dev, dtype)?;
                layer = LinearLayer::Bypass {
                    base: Box::new(layer),
                    lora: super::lora_bypass::LoraBypass::Dense {
                        down_t,
                        up_t,
                        entries: Vec::new(),
                    },
                };
            }
            quant_store.layers.insert(base.to_string(), layer);
            continue;
        }

        let view = st.tensor(name)?;
        let t = view_to_tensor(&view, target_dev, dtype)?;
        if to_cpu {
            dense_cpu.insert(name.clone(), t);
        } else {
            dense_gpu.insert(name.clone(), t);
        }
    }

    Ok((dense_gpu, dense_cpu, quant_store))
}

#[cfg(feature = "cuda")]
mod cuda_loader {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use anyhow::{Context, Result};
    use candle_core::{DType, Device, Tensor};
    use foldhash::HashSet as FastSet;
    use safetensors::SafeTensors;

    use super::{
        LoadedBlackwellWeights, QuantFormat, is_cpu_target, is_quant_meta_key, parse_quant_format,
    };
    use crate::common::quant::dequant::{st_dtype_to_candle, view_to_tensor};
    use crate::common::quant::linear::{LinearLayer, NativeQuantWeights};

    #[derive(Clone, Copy)]
    enum CpuKind {
        Dense,
        QuantWeight,
        QuantScale,
        SvdDown,
        SvdUp,
    }

    enum WorkItem<'a> {
        GpuUpload {
            dst_ptr: u64,
            src: &'a [u8],
        },
        CpuRaw {
            kind: CpuKind,
            key: String,
            src: &'a [u8],
            shape: Vec<usize>,
            dtype: DType,
        },
    }

    struct PendingQuant {
        base: String,
        format: QuantFormat,
        weight_gpu: Option<Tensor>,
        scale_gpu: Option<Tensor>,
        svd_down_gpu: Option<Tensor>,
        svd_up_gpu: Option<Tensor>,
    }

    fn enqueue_svd_pair<'a>(
        st: &'a SafeTensors<'a>,
        base: &str,
        to_cpu: bool,
        device: &Device,
        dtype: DType,
        work: &mut Vec<WorkItem<'a>>,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let (Ok(d_view), Ok(u_view)) = (
            st.tensor(&format!("{base}.svd_down")),
            st.tensor(&format!("{base}.svd_up")),
        ) else {
            return Ok((None, None));
        };
        let d_dt = st_dtype_to_candle(d_view.dtype())
            .with_context(|| format!("unsupported svd_down dtype {:?}", d_view.dtype()))?;
        let u_dt = st_dtype_to_candle(u_view.dtype())
            .with_context(|| format!("unsupported svd_up dtype {:?}", u_view.dtype()))?;
        if to_cpu {
            if d_dt == dtype && u_dt == dtype {
                work.push(WorkItem::CpuRaw {
                    kind: CpuKind::SvdDown,
                    key: base.to_string(),
                    src: d_view.data(),
                    shape: d_view.shape().to_vec(),
                    dtype: d_dt,
                });
                work.push(WorkItem::CpuRaw {
                    kind: CpuKind::SvdUp,
                    key: base.to_string(),
                    src: u_view.data(),
                    shape: u_view.shape().to_vec(),
                    dtype: u_dt,
                });
                return Ok((None, None));
            }
            return Ok((
                Some(view_to_tensor(&d_view, &Device::Cpu, dtype)?),
                Some(view_to_tensor(&u_view, &Device::Cpu, dtype)?),
            ));
        }
        if d_dt == dtype && u_dt == dtype {
            let (d_t, d_ptr) = anima_cuda_ops::ParallelUploadPool::alloc_uninit_tensor(
                dtype,
                d_view.shape(),
                device,
            )?;
            let (u_t, u_ptr) = anima_cuda_ops::ParallelUploadPool::alloc_uninit_tensor(
                dtype,
                u_view.shape(),
                device,
            )?;
            work.push(WorkItem::GpuUpload {
                dst_ptr: d_ptr,
                src: d_view.data(),
            });
            work.push(WorkItem::GpuUpload {
                dst_ptr: u_ptr,
                src: u_view.data(),
            });
            return Ok((Some(d_t), Some(u_t)));
        }
        Ok((
            Some(view_to_tensor(&d_view, device, dtype)?),
            Some(view_to_tensor(&u_view, device, dtype)?),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_quant_tensor<'a>(
        st: &'a SafeTensors<'a>,
        name: &str,
        base: &str,
        meta_formats: &HashMap<String, String>,
        to_cpu: bool,
        device: &Device,
        dtype: DType,
        work: &mut Vec<WorkItem<'a>>,
        pending_quants: &mut Vec<PendingQuant>,
    ) -> Result<()> {
        let format = parse_quant_format(st, base, meta_formats)?;
        let w_view = st.tensor(name)?;
        let s_view = st.tensor(&format!("{base}.weight_scale"))?;
        let (svd_down_gpu, svd_up_gpu) = enqueue_svd_pair(st, base, to_cpu, device, dtype, work)?;
        let scale_dt = match format {
            QuantFormat::Int8Rowwise { .. } => DType::F32,
            QuantFormat::Mxfp8 | QuantFormat::Nvfp4 { .. } => DType::U8,
        };

        if to_cpu {
            work.push(WorkItem::CpuRaw {
                kind: CpuKind::QuantWeight,
                key: base.to_string(),
                src: w_view.data(),
                shape: w_view.shape().to_vec(),
                dtype: DType::U8,
            });
            work.push(WorkItem::CpuRaw {
                kind: CpuKind::QuantScale,
                key: base.to_string(),
                src: s_view.data(),
                shape: s_view.shape().to_vec(),
                dtype: scale_dt,
            });
            pending_quants.push(PendingQuant {
                base: base.to_string(),
                format,
                weight_gpu: None,
                scale_gpu: None,
                svd_down_gpu,
                svd_up_gpu,
            });
            return Ok(());
        }

        let (w_t, w_ptr) = anima_cuda_ops::ParallelUploadPool::alloc_uninit_tensor(
            DType::U8,
            w_view.shape(),
            device,
        )?;
        let (s_t, s_ptr) = anima_cuda_ops::ParallelUploadPool::alloc_uninit_tensor(
            scale_dt,
            s_view.shape(),
            device,
        )?;
        work.push(WorkItem::GpuUpload {
            dst_ptr: w_ptr,
            src: w_view.data(),
        });
        work.push(WorkItem::GpuUpload {
            dst_ptr: s_ptr,
            src: s_view.data(),
        });
        pending_quants.push(PendingQuant {
            base: base.to_string(),
            format,
            weight_gpu: Some(w_t),
            scale_gpu: Some(s_t),
            svd_down_gpu,
            svd_up_gpu,
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_dense_tensor<'a>(
        st: &'a SafeTensors<'a>,
        name: &str,
        to_cpu: bool,
        device: &Device,
        dtype: DType,
        work: &mut Vec<WorkItem<'a>>,
        dense_gpu: &mut HashMap<String, Tensor>,
        dense_cpu: &mut HashMap<String, Tensor>,
    ) -> Result<()> {
        let view = st.tensor(name)?;
        let dt = st_dtype_to_candle(view.dtype())
            .with_context(|| format!("unsupported safetensors dtype {:?}", view.dtype()))?;
        if to_cpu {
            if dt.is_float() && dt != dtype {
                dense_cpu.insert(
                    name.to_string(),
                    view_to_tensor(&view, &Device::Cpu, dtype)?,
                );
            } else {
                work.push(WorkItem::CpuRaw {
                    kind: CpuKind::Dense,
                    key: name.to_string(),
                    src: view.data(),
                    shape: view.shape().to_vec(),
                    dtype: dt,
                });
            }
            return Ok(());
        }

        let can_raw_upload = (dt == dtype || dt == DType::U8)
            && matches!(dt, DType::U8 | DType::BF16 | DType::F16 | DType::F32);
        if can_raw_upload {
            let (t, ptr) =
                anima_cuda_ops::ParallelUploadPool::alloc_uninit_tensor(dt, view.shape(), device)?;
            work.push(WorkItem::GpuUpload {
                dst_ptr: ptr,
                src: view.data(),
            });
            dense_gpu.insert(name.to_string(), t);
        } else {
            dense_gpu.insert(name.to_string(), view_to_tensor(&view, device, dtype)?);
        }
        Ok(())
    }

    fn run_upload_workers(
        pool: &anima_cuda_ops::ParallelUploadPool,
        work: &[WorkItem<'_>],
        n_workers: usize,
    ) -> Result<Vec<(CpuKind, String, Tensor)>> {
        let next_idx = AtomicUsize::new(0);
        let worker_results: Vec<Result<Vec<(CpuKind, String, Tensor)>>> =
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..n_workers)
                    .map(|wid| {
                        let next_idx = &next_idx;
                        scope.spawn(move || -> Result<Vec<(CpuKind, String, Tensor)>> {
                            let mut local_cpu = Vec::new();
                            loop {
                                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                                let Some(item) = work.get(idx) else {
                                    break;
                                };
                                match item {
                                    WorkItem::GpuUpload { dst_ptr, src } => {
                                        pool.upload_raw(wid, *dst_ptr, src)?;
                                    }
                                    WorkItem::CpuRaw {
                                        kind,
                                        key,
                                        src,
                                        shape,
                                        dtype: dt,
                                    } => {
                                        let t = Tensor::from_raw_buffer(
                                            src,
                                            *dt,
                                            shape.as_slice(),
                                            &Device::Cpu,
                                        )?;
                                        local_cpu.push((*kind, key.clone(), t));
                                    }
                                }
                            }
                            Ok(local_cpu)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("model loader worker panicked"))
                    .collect()
            });

        let mut collected = Vec::new();
        for res in worker_results {
            collected.extend(res?);
        }
        Ok(collected)
    }

    fn assemble_results(
        cpu_items: Vec<(CpuKind, String, Tensor)>,
        pending_quants: Vec<PendingQuant>,
        dense_cpu: &mut HashMap<String, Tensor>,
    ) -> Result<NativeQuantWeights> {
        let mut cpu_q_weights: HashMap<String, Tensor> = HashMap::new();
        let mut cpu_q_scales: HashMap<String, Tensor> = HashMap::new();
        let mut cpu_svd_down: HashMap<String, Tensor> = HashMap::new();
        let mut cpu_svd_up: HashMap<String, Tensor> = HashMap::new();
        for (kind, key, t) in cpu_items {
            match kind {
                CpuKind::Dense => {
                    dense_cpu.insert(key, t);
                }
                CpuKind::QuantWeight => {
                    cpu_q_weights.insert(key, t);
                }
                CpuKind::QuantScale => {
                    cpu_q_scales.insert(key, t);
                }
                CpuKind::SvdDown => {
                    cpu_svd_down.insert(key, t);
                }
                CpuKind::SvdUp => {
                    cpu_svd_up.insert(key, t);
                }
            }
        }

        let mut quant_store = NativeQuantWeights::default();
        for pq in pending_quants {
            let (weight, scale) = match (pq.weight_gpu, pq.scale_gpu) {
                (Some(w), Some(s)) => (w, s),
                _ => {
                    let w = cpu_q_weights
                        .remove(&pq.base)
                        .with_context(|| format!("missing CPU weight for {}", pq.base))?;
                    let s = cpu_q_scales
                        .remove(&pq.base)
                        .with_context(|| format!("missing CPU scale for {}", pq.base))?;
                    (w, s)
                }
            };
            let mut layer = match pq.format {
                QuantFormat::Mxfp8 => LinearLayer::Mxfp8 { weight, scale },
                QuantFormat::Nvfp4 { scale_2 } => LinearLayer::Nvfp4 {
                    weight,
                    scale,
                    scale_2,
                },
                QuantFormat::Int8Rowwise { convrot_groupsize } => LinearLayer::Int8Rowwise {
                    weight,
                    scale,
                    convrot_groupsize,
                },
            };
            let svd_down = pq.svd_down_gpu.or_else(|| cpu_svd_down.remove(&pq.base));
            let svd_up = pq.svd_up_gpu.or_else(|| cpu_svd_up.remove(&pq.base));
            if let (Some(down_t), Some(up_t)) = (svd_down, svd_up) {
                layer = LinearLayer::Bypass {
                    base: Box::new(layer),
                    lora: crate::common::quant::lora_bypass::LoraBypass::Dense {
                        down_t,
                        up_t,
                        entries: Vec::new(),
                    },
                };
            }
            quant_store.layers.insert(pq.base, layer);
        }
        Ok(quant_store)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_native_blackwell_cuda(
        st: &SafeTensors<'_>,
        names: &[String],
        quant_bases: &FastSet<String>,
        meta_formats: &HashMap<String, String>,
        device: &Device,
        dtype: DType,
        resident_blocks: Option<usize>,
        force_cpu: &dyn Fn(&str) -> bool,
    ) -> Result<LoadedBlackwellWeights> {
        let n_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 8);
        anima_core::diag::stage(format!(
            "quant_loader: ParallelUploadPool::new ({n_workers})"
        ));
        let pool = anima_cuda_ops::ParallelUploadPool::new(n_workers, 32 * 1024 * 1024)?;

        let mut dense_gpu: HashMap<String, Tensor> = HashMap::with_capacity(names.len());
        let mut dense_cpu: HashMap<String, Tensor> = HashMap::new();
        let mut work: Vec<WorkItem<'_>> = Vec::with_capacity(names.len() * 2);
        let mut pending_quants: Vec<PendingQuant> = Vec::new();

        for name in names {
            if is_quant_meta_key(name) {
                continue;
            }
            let to_cpu = is_cpu_target(name, device, resident_blocks) || force_cpu(name);
            if let Some(base) = name.strip_suffix(".weight")
                && quant_bases.contains(base)
            {
                enqueue_quant_tensor(
                    st,
                    name,
                    base,
                    meta_formats,
                    to_cpu,
                    device,
                    dtype,
                    &mut work,
                    &mut pending_quants,
                )?;
            } else {
                enqueue_dense_tensor(
                    st,
                    name,
                    to_cpu,
                    device,
                    dtype,
                    &mut work,
                    &mut dense_gpu,
                    &mut dense_cpu,
                )?;
            }
        }

        // Record event on compute stream after ALL GPU allocations, so worker streams wait safely.
        anima_core::diag::stage("quant_loader: pool.mark_allocs");
        pool.mark_allocs(device)?;
        anima_core::diag::stage("quant_loader: run_upload_workers");
        let cpu_items = run_upload_workers(&pool, &work, n_workers)?;
        anima_core::diag::stage("quant_loader: pool.finish");
        pool.finish()?;
        drop(pool);

        anima_core::diag::stage("quant_loader: assemble_results");
        let quant_store = assemble_results(cpu_items, pending_quants, &mut dense_cpu)?;
        Ok((dense_gpu, dense_cpu, quant_store))
    }
}

#[cfg(feature = "cuda")]
use self::cuda_loader::load_native_blackwell_cuda;
