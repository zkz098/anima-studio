use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use anima_tensor::{DType, Device, Shape, Tensor, VarPrefix, WeightStore, from_safetensors_dtype};
use anyhow::{Context, Result, bail};
use foldhash::{HashMap as FastMap, HashSet as FastSet};
use memmap2::MmapOptions;
use safetensors::SafeTensors;

use super::NativeLinearLayer;

/// Zero-Candle loaded checkpoint holding dense weights in a [`WeightStore`] and
/// Blackwell-quantized linear layers (`MXFP8` / `NVFP4` / `INT8`) ready for execution.
pub struct NativeCheckpoint {
    pub store: Arc<WeightStore>,
    pub quant_layers: HashMap<String, NativeLinearLayer>,
}

impl NativeCheckpoint {
    pub fn var_prefix(&self) -> VarPrefix {
        self.store.var_prefix()
    }
}

fn block_index_of(name: &str) -> Option<usize> {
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

fn is_quant_meta_key(name: &str) -> bool {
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
enum NativeQuantFmt {
    Mxfp8,
    Nvfp4 { scale_2: f32 },
    Int8Rowwise { convrot_groupsize: usize },
}

fn parse_header_quant_meta(mmap: &[u8]) -> HashMap<String, String> {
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

fn parse_quant_fmt(
    st: &SafeTensors<'_>,
    base: &str,
    meta: &HashMap<String, String>,
) -> Result<NativeQuantFmt> {
    let cq_json = if let Ok(cq) = st.tensor(&format!("{base}.comfy_quant")) {
        std::str::from_utf8(cq.data()).unwrap_or("{}").to_string()
    } else if let Some(fmt) = meta.get(base) {
        format!("{{\"format\": \"{fmt}\"}}")
    } else {
        bail!("missing quantization metadata for {base}");
    };
    if cq_json.contains("\"mxfp8\"") {
        return Ok(NativeQuantFmt::Mxfp8);
    }
    if cq_json.contains("\"nvfp4\"") {
        let s2_view = st.tensor(&format!("{base}.weight_scale_2"))?;
        let s2_bytes: [u8; 4] = s2_view
            .data()
            .try_into()
            .context("weight_scale_2 is not 4 bytes (F32)")?;
        return Ok(NativeQuantFmt::Nvfp4 {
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
        return Ok(NativeQuantFmt::Int8Rowwise { convrot_groupsize });
    }
    bail!("unsupported comfy_quant format for {base}: {cq_json}");
}

fn load_raw_tensor(st: &SafeTensors<'_>, name: &str, target_dev: &Device) -> Result<Tensor> {
    let view = st.tensor(name)?;
    let dt = from_safetensors_dtype(view.dtype())?;
    let shape = Shape::from_dims(view.shape());
    let t = Tensor::from_bytes(view.data().to_vec(), shape, dt, &Device::Cpu)?;
    Ok(t.to_device(target_dev)?)
}

fn load_dense_tensor(
    st: &SafeTensors<'_>,
    name: &str,
    dtype: DType,
    target_dev: &Device,
) -> Result<Tensor> {
    let view = st.tensor(name)?;
    let file_dt = from_safetensors_dtype(view.dtype())?;
    let shape = Shape::from_dims(view.shape());
    let t = Tensor::from_bytes(view.data().to_vec(), shape, file_dt, &Device::Cpu)?;
    let t = if file_dt == dtype {
        t
    } else {
        t.to_dtype(dtype)?
    };
    Ok(t.to_device(target_dev)?)
}

fn maybe_wrap_svd_branch(
    st: &SafeTensors<'_>,
    base: &str,
    layer: NativeLinearLayer,
    dtype: DType,
    target: &Device,
    consumed: &mut FastSet<String>,
) -> Result<NativeLinearLayer> {
    let svd_down_key = format!("{base}.svd_down");
    let svd_up_key = format!("{base}.svd_up");
    match (
        st.tensor(&svd_down_key).is_ok(),
        st.tensor(&svd_up_key).is_ok(),
    ) {
        (true, true) => {
            let down_t = load_dense_tensor(st, &svd_down_key, dtype, target)?;
            let up_t = load_dense_tensor(st, &svd_up_key, dtype, target)?;
            consumed.insert(svd_down_key);
            consumed.insert(svd_up_key);
            Ok(NativeLinearLayer::SvdBranch {
                base: Box::new(layer),
                down_t,
                up_t,
            })
        }
        (true, false) | (false, true) => {
            bail!("incomplete SVD branch for {base}: expected both .svd_down and .svd_up");
        }
        (false, false) => Ok(layer),
    }
}

/// Load a safetensors checkpoint directly into `anima-tensor` without touching Candle.
/// Preserves quantized `MXFP8` / `NVFP4` / `INT8` weights in packed form.
pub fn load_native_checkpoint(
    path: &Path,
    device: &Device,
    dtype: DType,
    resident_blocks: Option<usize>,
) -> Result<NativeCheckpoint> {
    let file = File::open(path)
        .with_context(|| format!("failed to open checkpoint {}", path.display()))?;
    // SAFETY: File is read-only mapped for weight loading; callers ensure it is not truncated externally.
    let mmap = unsafe { MmapOptions::new().map(&file)? };
    let meta = parse_header_quant_meta(&mmap);
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("failed to parse safetensors {}", path.display()))?;

    let mut quant_bases: Vec<String> = Vec::new();
    let mut seen_bases = FastSet::default();
    for name in st.names() {
        if let Some(base) = name.strip_suffix(".comfy_quant")
            && seen_bases.insert(base.to_string())
        {
            quant_bases.push(base.to_string());
        }
    }
    for base in meta.keys() {
        if st.tensor(&format!("{base}.weight")).is_ok()
            && st.tensor(&format!("{base}.weight_scale")).is_ok()
            && seen_bases.insert(base.clone())
        {
            quant_bases.push(base.clone());
        }
    }

    if quant_bases.is_empty() && resident_blocks.is_none() {
        let store = Arc::new(WeightStore::from_safetensors_file(path, dtype, device)?);
        return Ok(NativeCheckpoint {
            store,
            quant_layers: HashMap::new(),
        });
    }

    let mut consumed = FastSet::default();
    let mut quant_layers = HashMap::with_capacity(quant_bases.len());
    for base in &quant_bases {
        let w_key = format!("{base}.weight");
        let s_key = format!("{base}.weight_scale");
        let on_cpu = !device.is_cuda()
            || resident_blocks
                .zip(block_index_of(base))
                .is_some_and(|(keep, idx)| idx >= keep);
        let target = if on_cpu { &Device::Cpu } else { device };
        let fmt = parse_quant_fmt(&st, base, &meta)?;
        let weight = load_raw_tensor(&st, &w_key, target)?;
        let scale = load_raw_tensor(&st, &s_key, target)?;
        let layer = match fmt {
            NativeQuantFmt::Mxfp8 => NativeLinearLayer::Mxfp8 { weight, scale },
            NativeQuantFmt::Nvfp4 { scale_2 } => NativeLinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            },
            NativeQuantFmt::Int8Rowwise { convrot_groupsize } => NativeLinearLayer::Int8Rowwise {
                weight,
                scale,
                convrot_groupsize,
            },
        };
        let layer = maybe_wrap_svd_branch(&st, base, layer, dtype, target, &mut consumed)?;
        consumed.insert(w_key);
        consumed.insert(s_key);
        quant_layers.insert(base.clone(), layer);
    }

    let mut dense = FastMap::default();
    for name in st.names() {
        if consumed.contains(name) || is_quant_meta_key(name) {
            continue;
        }
        let on_cpu = !device.is_cuda()
            || resident_blocks
                .zip(block_index_of(name))
                .is_some_and(|(keep, idx)| idx >= keep);
        let target = if on_cpu { &Device::Cpu } else { device };
        dense.insert(
            name.to_string(),
            load_dense_tensor(&st, name, dtype, target)?,
        );
    }

    let store = Arc::new(WeightStore::from_tensors(dense, dtype, device));
    Ok(NativeCheckpoint {
        store,
        quant_layers,
    })
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use safetensors::tensor::TensorView;

    use super::*;
    use crate::common::native::default_cuda_device;

    #[test]
    fn load_native_checkpoint_dense_and_quant() -> Result<()> {
        let dev = default_cuda_device()?;
        let pid = std::process::id();

        // 1. Dense BF16 checkpoint
        let dense_path = std::env::temp_dir().join(format!("anima_qload_dense_{pid}.safetensors"));
        let w_bytes: Vec<u8> = (0..16f32 as u32)
            .flat_map(|i| ((i as f32) * 0.25).to_le_bytes())
            .collect();
        let mut views = HashMap::new();
        views.insert(
            "linear.weight".to_string(),
            TensorView::new(safetensors::Dtype::F32, vec![4, 4], &w_bytes)?,
        );
        std::fs::write(&dense_path, safetensors::serialize(&views, None)?)?;
        let ckpt = load_native_checkpoint(&dense_path, &dev, DType::BF16, None)?;
        assert!(ckpt.quant_layers.is_empty());
        let lin = NativeLinearLayer::load_with_quant(
            &ckpt.var_prefix().pp("linear"),
            4,
            4,
            false,
            Some(&ckpt.quant_layers),
            "linear",
        )?;
        assert!(lin.estimated_bytes() == 4 * 4 * 2);
        let _ = std::fs::remove_file(&dense_path);

        // 2. MXFP8 quantized checkpoint
        let q_path = std::env::temp_dir().join(format!("anima_qload_mxfp8_{pid}.safetensors"));
        let qw = vec![0x38u8; 4 * 32];
        let qs = vec![127u8; 4];
        let cq = br#"{"format":"mxfp8"}"#.to_vec();
        let mut qviews = HashMap::new();
        qviews.insert(
            "blocks.0.proj.weight".to_string(),
            TensorView::new(safetensors::Dtype::U8, vec![4, 32], &qw)?,
        );
        qviews.insert(
            "blocks.0.proj.weight_scale".to_string(),
            TensorView::new(safetensors::Dtype::U8, vec![4, 1], &qs)?,
        );
        qviews.insert(
            "blocks.0.proj.comfy_quant".to_string(),
            TensorView::new(safetensors::Dtype::U8, vec![cq.len()], &cq)?,
        );
        let bias = vec![0u8; 4 * 4];
        qviews.insert(
            "norm.weight".to_string(),
            TensorView::new(safetensors::Dtype::F32, vec![4], &bias)?,
        );
        std::fs::write(&q_path, safetensors::serialize(&qviews, None)?)?;
        let qckpt = load_native_checkpoint(&q_path, &dev, DType::BF16, Some(1))?;
        assert!(matches!(
            qckpt.quant_layers.get("blocks.0.proj"),
            Some(NativeLinearLayer::Mxfp8 { .. })
        ));
        assert!(qckpt.store.contains_tensor("norm.weight"));
        let _ = std::fs::remove_file(&q_path);
        Ok(())
    }

    #[test]
    fn load_native_checkpoint_nvfp4_svd_branch_applies_low_rank_residual() -> Result<()> {
        let dev = default_cuda_device()?;
        let pid = std::process::id();
        let (rows, cols, rank) = (128usize, 64usize, 4usize);
        let svd_path =
            std::env::temp_dir().join(format!("anima_qload_nvfp4_svd_{pid}.safetensors"));

        // Zero NVFP4 residual so forward output isolates the SVD branch `x @ down_t @ up_t`.
        let qw = vec![0u8; rows * (cols / 2)];
        let qs = vec![0u8; rows * (cols / 16)];
        let s2 = 1.0f32.to_le_bytes().to_vec();
        let cq = br#"{"format":"nvfp4"}"#.to_vec();

        let mut down_f32 = vec![0.0f32; cols * rank];
        for r in 0..rank {
            down_f32[r * rank + r] = 1.0;
        }
        let mut up_f32 = vec![0.0f32; rank * rows];
        for r in 0..rank {
            up_f32[r * rows + r] = 2.0;
        }
        let down_bytes: Vec<u8> = down_f32
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect();
        let up_bytes: Vec<u8> = up_f32
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect();

        let mut views = HashMap::new();
        views.insert(
            "blocks.0.proj.weight".to_string(),
            TensorView::new(safetensors::Dtype::U8, vec![rows, cols / 2], &qw)?,
        );
        views.insert(
            "blocks.0.proj.weight_scale".to_string(),
            TensorView::new(safetensors::Dtype::F8_E4M3, vec![rows, cols / 16], &qs)?,
        );
        views.insert(
            "blocks.0.proj.weight_scale_2".to_string(),
            TensorView::new(safetensors::Dtype::F32, Vec::new(), &s2)?,
        );
        views.insert(
            "blocks.0.proj.comfy_quant".to_string(),
            TensorView::new(safetensors::Dtype::U8, vec![cq.len()], &cq)?,
        );
        views.insert(
            "blocks.0.proj.svd_down".to_string(),
            TensorView::new(safetensors::Dtype::BF16, vec![cols, rank], &down_bytes)?,
        );
        views.insert(
            "blocks.0.proj.svd_up".to_string(),
            TensorView::new(safetensors::Dtype::BF16, vec![rank, rows], &up_bytes)?,
        );
        std::fs::write(&svd_path, safetensors::serialize(&views, None)?)?;

        let ckpt = load_native_checkpoint(&svd_path, &dev, DType::BF16, None)?;
        let layer = ckpt
            .quant_layers
            .get("blocks.0.proj")
            .expect("missing nvfp4 svd layer");
        assert!(matches!(layer, NativeLinearLayer::SvdBranch { .. }));
        assert!(
            layer.nvfp4_parts().is_none(),
            "fused nvfp4 fast-path must not bypass SvdBranch"
        );

        let x_vals: Vec<f32> = (0..cols).map(|i| (i as f32) + 1.0).collect();
        let x = Tensor::from_slice(&x_vals, (1, 1, cols), &dev)?.to_dtype(DType::BF16)?;
        let y = layer.forward(&x)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        for (r, &val) in y.iter().enumerate().take(rank) {
            let expected = 2.0 * ((r as f32) + 1.0);
            assert!(
                (val - expected).abs() < 1e-2,
                "y[{r}]={val} expected={expected}",
            );
        }
        for (i, &val) in y.iter().enumerate().skip(rank) {
            assert!(val.abs() < 1e-2, "y[{i}]={val} expected 0");
        }
        let _ = std::fs::remove_file(&svd_path);

        // Fail-fast on incomplete SVD pair (.svd_down without .svd_up).
        let bad_path = std::env::temp_dir().join(format!("anima_qload_bad_svd_{pid}.safetensors"));
        views.remove("blocks.0.proj.svd_up");
        std::fs::write(&bad_path, safetensors::serialize(&views, None)?)?;
        let err = load_native_checkpoint(&bad_path, &dev, DType::BF16, None)
            .err()
            .expect("incomplete SVD branch must fail");
        assert!(err.to_string().contains("incomplete SVD branch"));
        let _ = std::fs::remove_file(&bad_path);
        Ok(())
    }
}
