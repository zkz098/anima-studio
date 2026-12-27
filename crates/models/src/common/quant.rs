use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::Path;

use anima_weights::LoraPatch;
use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::{Linear, Module};
use memmap2::MmapOptions;
use safetensors::{Dtype as StDtype, SafeTensors};

/// Unified linear layer supporting dense BF16/F16/F32 weights as well as
/// GPU-resident Blackwell native `MXFP8` and `NVFP4` Tensor Core weights.
#[derive(Debug, Clone)]
pub enum LinearLayer {
    Dense(Linear),
    Mxfp8 {
        weight: Tensor,
        scale: Tensor,
    },
    Nvfp4 {
        weight: Tensor,
        scale: Tensor,
        scale_2: f32,
    },
}

impl LinearLayer {
    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            LinearLayer::Dense(l) => {
                let dims = x.dims();
                if dims.len() <= 3 {
                    return l.forward(x);
                }
                let last = dims[dims.len() - 1];
                let leading: usize = dims[..dims.len() - 1].iter().product();
                let flat = x.reshape((leading, last))?;
                let out = l.forward(&flat)?;
                let out_dim = out.dims()[1];
                let mut new_dims = dims[..dims.len() - 1].to_vec();
                new_dims.push(out_dim);
                out.reshape(new_dims)
            }
            LinearLayer::Mxfp8 { weight, scale } => anima_cuda_ops::mxfp8_linear(x, weight, scale),
            LinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => anima_cuda_ops::nvfp4_linear(x, weight, scale, *scale_2),
        }
    }

    pub fn is_nvfp4(&self) -> bool {
        matches!(self, LinearLayer::Nvfp4 { .. })
    }

    pub fn nvfp4_parts(&self) -> Option<(&Tensor, &Tensor, f32)> {
        match self {
            LinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => Some((weight, scale, *scale_2)),
            _ => None,
        }
    }

    pub fn forward_after_gelu(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        if let LinearLayer::Nvfp4 {
            weight,
            scale,
            scale_2,
        } = self
            && anima_cuda_ops::cuda_available()
            && x.device().is_cuda()
            && x.dtype() == DType::BF16
        {
            return anima_cuda_ops::gelu_nvfp4_linear(x, weight, scale, *scale_2);
        }
        self.forward(&x.gelu_erf()?)
    }

    /// Fuse 3 parallel projections (e.g. Q/K/V sharing the same input) into one GEMM
    /// for Dense (bias-free), MXFP8, and NVFP4 (when `out_dim % 128 == 0` so `to_blocked` rows align).
    pub fn fuse_three(a: &Self, b: &Self, c: &Self) -> candle_core::Result<Option<Self>> {
        match (a, b, c) {
            (LinearLayer::Dense(la), LinearLayer::Dense(lb), LinearLayer::Dense(lc)) => {
                if la.bias().is_some() || lb.bias().is_some() || lc.bias().is_some() {
                    return Ok(None);
                }
                let w = Tensor::cat(&[la.weight(), lb.weight(), lc.weight()], 0)?.contiguous()?;
                Ok(Some(LinearLayer::Dense(Linear::new(w, None))))
            }
            (
                LinearLayer::Mxfp8 {
                    weight: wa,
                    scale: sa,
                },
                LinearLayer::Mxfp8 {
                    weight: wb,
                    scale: sb,
                },
                LinearLayer::Mxfp8 {
                    weight: wc,
                    scale: sc,
                },
            ) => {
                let ra = wa.dims()[0];
                let rb = wb.dims()[0];
                let rc = wc.dims()[0];
                if ra % 128 != 0 || rb % 128 != 0 || rc % 128 != 0 {
                    return Ok(None);
                }
                let w = Tensor::cat(&[wa, wb, wc], 0)?.contiguous()?;
                let s = Tensor::cat(&[sa, sb, sc], 0)?.contiguous()?;
                Ok(Some(LinearLayer::Mxfp8 { weight: w, scale: s }))
            }
            (
                LinearLayer::Nvfp4 {
                    weight: wa,
                    scale: sa,
                    scale_2: s2a,
                },
                LinearLayer::Nvfp4 {
                    weight: wb,
                    scale: sb,
                    scale_2: s2b,
                },
                LinearLayer::Nvfp4 {
                    weight: wc,
                    scale: sc,
                    scale_2: s2c,
                },
            ) => {
                let ra = wa.dims()[0];
                let rb = wb.dims()[0];
                let rc = wc.dims()[0];
                if ra % 128 != 0 || rb % 128 != 0 || rc % 128 != 0 {
                    return Ok(None);
                }
                let s2_fused = s2a.max(*s2b).max(*s2c);
                if s2_fused <= 0.0 || !s2_fused.is_finite() {
                    return Ok(None);
                }
                // Check max ratio so rescaling FP8 E4M3 block scales does not lose precision excessively.
                let min_s2 = s2a.min(*s2b).min(*s2c);
                if min_s2 <= 0.0 || (s2_fused / min_s2) > 4.0 {
                    return Ok(None);
                }
                let rescale_fp8 = |t: &Tensor, s2: f32| -> candle_core::Result<Tensor> {
                    let ratio = s2 / s2_fused;
                    if (ratio - 1.0).abs() < 1e-7 {
                        return Ok(t.clone());
                    }
                    if anima_cuda_ops::cuda_available() && t.device().is_cuda() {
                        return anima_cuda_ops::rescale_fp8_e4m3_u8(t, ratio);
                    }
                    let mut lut = [0u8; 256];
                    for byte in 0u16..256u16 {
                        let b = byte as u8;
                        lut[byte as usize] = if b == 0 || b == 0x80 || (b & 0x7F) == 0x7F {
                            b
                        } else {
                            f32_to_fp8_e4m3(fp8_e4m3_to_f32(b) * ratio)
                        };
                    }
                    let shape = t.shape().clone();
                    let dev = t.device();
                    let raw = t.flatten_all()?.to_vec1::<u8>()?;
                    let scaled: Vec<u8> = raw.into_iter().map(|b| lut[b as usize]).collect();
                    Tensor::from_vec(scaled, shape, dev)
                };
                let sa_r = rescale_fp8(sa, *s2a)?;
                let sb_r = rescale_fp8(sb, *s2b)?;
                let sc_r = rescale_fp8(sc, *s2c)?;
                let w = Tensor::cat(&[wa, wb, wc], 0)?.contiguous()?;
                let s = Tensor::cat(&[&sa_r, &sb_r, &sc_r], 0)?.contiguous()?;
                Ok(Some(LinearLayer::Nvfp4 {
                    weight: w,
                    scale: s,
                    scale_2: s2_fused,
                }))
            }
            _ => Ok(None),
        }
    }

    pub fn forward_nvfp4_prequant(
        &self,
        xq: &anima_cuda_ops::Nvfp4Quantized,
        leading_dims: &[usize],
    ) -> candle_core::Result<Tensor> {
        match self {
            LinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => anima_cuda_ops::nvfp4_linear_prequant(xq, weight, scale, *scale_2, leading_dims),
            _ => candle_core::bail!("forward_nvfp4_prequant called on non-NVFP4 LinearLayer"),
        }
    }
}

/// Native GPU quantized weight store that keeps `.comfy_quant` MXFP8/NVFP4 linear
/// weights directly in raw packed format on CUDA (zero CPU dequantization!).
#[derive(Default)]
pub struct NativeQuantWeights {
    pub layers: HashMap<String, LinearLayer>,
}

/// Load a safetensors checkpoint for zero-dequantization Blackwell execution:
/// - Quantized `MXFP8`/`NVFP4` linear weights stay packed as `U8` directly on GPU VRAM.
/// - Non-quantized tensors are loaded normally into `VarBuilder`.
pub fn load_native_blackwell_weights(
    path: &Path,
    device: &Device,
    dtype: DType,
) -> Result<(HashMap<String, Tensor>, NativeQuantWeights)> {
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

    let mut dense_tensors: HashMap<String, Tensor> = HashMap::with_capacity(names.len());
    let mut quant_store = NativeQuantWeights::default();

    for name in &names {
        if name.ends_with(".comfy_quant")
            || name.ends_with(".weight_scale")
            || name.ends_with(".weight_scale_2")
            || name.ends_with(".input_scale")
        {
            continue;
        }

        if let Some(base) = name.strip_suffix(".weight")
            && quant_bases.contains(base)
        {
            let cq_view = st.tensor(&format!("{base}.comfy_quant"))?;
            let cq_json = std::str::from_utf8(cq_view.data()).unwrap_or("{}");
            let w_view = st.tensor(name)?;
            let s_view = st.tensor(&format!("{base}.weight_scale"))?;
            let w_u8 = Tensor::from_raw_buffer(w_view.data(), DType::U8, w_view.shape(), device)?;
            let s_u8 = Tensor::from_raw_buffer(s_view.data(), DType::U8, s_view.shape(), device)?;

            let layer = if cq_json.contains("\"mxfp8\"") {
                LinearLayer::Mxfp8 {
                    weight: w_u8,
                    scale: s_u8,
                }
            } else if cq_json.contains("\"nvfp4\"") {
                let s2_view = st.tensor(&format!("{base}.weight_scale_2"))?;
                let s2_bytes: [u8; 4] = s2_view
                    .data()
                    .try_into()
                    .context("weight_scale_2 is not 4 bytes (F32)")?;
                let scale_2 = f32::from_le_bytes(s2_bytes);
                LinearLayer::Nvfp4 {
                    weight: w_u8,
                    scale: s_u8,
                    scale_2,
                }
            } else {
                bail!("unsupported comfy_quant format for {base}: {cq_json}");
            };
            quant_store.layers.insert(base.to_string(), layer);
            continue;
        }

        let view = st.tensor(name)?;
        dense_tensors.insert(name.clone(), view_to_tensor(&view, device, dtype)?);
    }

    Ok((dense_tensors, quant_store))
}

/// Exact OCP FP4 E2M1 lookup table (sign in bit 3, exp in bits 2..1, mantissa in bit 0).
pub const FP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Exact OCP FP8 E4M3FN lookup table.
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 0 {
        sign * (mant / 8.0) * 2.0f32.powi(-6)
    } else if exp == 15 && (b & 0x07) == 7 {
        f32::NAN
    } else {
        sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    }
}

/// Exact OCP FP8 E4M3FN encoder using a static ascending magnitude table (binary search, ~7 ops).
pub fn f32_to_fp8_e4m3(v: f32) -> u8 {
    if v == 0.0 || v.is_nan() {
        return 0;
    }
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0x00u8 };
    let a = v.abs().min(448.0);
    // All non-negative E4M3FN finite codes (0..=126) are strictly monotonically ordered!
    let mut lo = 0u8;
    let mut hi = 126u8;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if fp8_e4m3_to_f32(mid) < a {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let best = if lo > 0 && (a - fp8_e4m3_to_f32(lo - 1)).abs() <= (fp8_e4m3_to_f32(lo) - a).abs() {
        lo - 1
    } else {
        lo
    };
    sign | best
}

/// Exact OCP E8M0 unsigned exponent-only scale lookup.
pub fn e8m0_to_f32(b: u8) -> f32 {
    if b == 255 {
        f32::NAN
    } else if b == 0 {
        2.0f32.powi(-127)
    } else {
        2.0f32.powi(b as i32 - 127)
    }
}

/// Inverse of ComfyUI `comfy/float.py::to_blocked` (cuBLAS 128×4 block-scaling swizzle).
///
/// Maps a padded swizzled buffer of shape `[32*ceil_div(rows,128), 16*ceil_div(cols,4)]`
/// back to row-major `[rows, cols]`.
pub fn from_blocked(blocked: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>> {
    let n_rb = rows.div_ceil(128);
    let n_cb = cols.div_ceil(4);
    let expected = n_rb * 128 * n_cb * 4;
    if blocked.len() < expected {
        bail!(
            "blocked scale buffer too small: got {} bytes, need at least {} for ({rows}, {cols})",
            blocked.len(),
            expected
        );
    }

    // Forward layout in to_blocked:
    //   padded[r, c] where r = rb*128 + g*32 + r_in (g in 0..4, r_in in 0..32), c = cb*4 + c_in (c_in in 0..4)
    //   goes to flat index (((rb * n_cb + cb) * 32 + r_in) * 4 + g) * 4 + c_in.
    let mut out = vec![0u8; rows * cols];
    for rb in 0..n_rb {
        for r_local in 0..128 {
            let r = rb * 128 + r_local;
            if r >= rows {
                break;
            }
            let g = r_local / 32;
            let r_in = r_local % 32;
            for cb in 0..n_cb {
                for c_in in 0..4 {
                    let c = cb * 4 + c_in;
                    if c >= cols {
                        break;
                    }
                    let src = (((rb * n_cb + cb) * 32 + r_in) * 4 + g) * 4 + c_in;
                    out[r * cols + c] = blocked[src];
                }
            }
        }
    }
    Ok(out)
}

/// Dequantize a ComfyUI MXFP8 linear weight (`F8_E4M3` data + swizzled `U8` E8M0 scales, group size 32).
pub fn dequantize_mxfp8(
    weight_bytes: &[u8],
    scale_bytes: &[u8],
    rows: usize,
    cols: usize,
    is_blocked: bool,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let scale_cols = cols / 32;
    let scales = if is_blocked {
        from_blocked(scale_bytes, rows, scale_cols)?
    } else {
        scale_bytes[..rows * scale_cols].to_vec()
    };

    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let w_row = &weight_bytes[r * cols..(r + 1) * cols];
        let s_row = &scales[r * scale_cols..(r + 1) * scale_cols];
        for (sc_idx, &sb) in s_row.iter().enumerate() {
            let s = e8m0_to_f32(sb);
            let start = sc_idx * 32;
            for &qb in &w_row[start..start + 32] {
                out.push(fp8_e4m3_to_f32(qb) * s);
            }
        }
    }

    Ok(Tensor::from_vec(out, (rows, cols), device)?.to_dtype(dtype)?)
}

/// Dequantize a ComfyUI NVFP4 linear weight (packed `U8` high-nibble-even + swizzled `F8_E4M3` block scales + `F32` tensor scale, group size 16).
pub fn dequantize_nvfp4(
    weight_bytes: &[u8],
    scale_bytes: &[u8],
    scale_2: f32,
    rows: usize,
    cols: usize,
    is_blocked: bool,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let packed_cols = cols / 2;
    let scale_cols = cols / 16;
    let scales = if is_blocked {
        from_blocked(scale_bytes, rows, scale_cols)?
    } else {
        scale_bytes[..rows * scale_cols].to_vec()
    };

    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let w_row = &weight_bytes[r * packed_cols..(r + 1) * packed_cols];
        let s_row = &scales[r * scale_cols..(r + 1) * scale_cols];
        for (sc_idx, &sb) in s_row.iter().enumerate() {
            let s = fp8_e4m3_to_f32(sb) * scale_2;
            let p_start = sc_idx * 8; // 8 packed bytes = 16 FP4 values
            for &pb in &w_row[p_start..p_start + 8] {
                let hi = ((pb >> 4) & 0x0F) as usize;
                let lo = (pb & 0x0F) as usize;
                out.push(FP4_E2M1_LUT[hi] * s);
                out.push(FP4_E2M1_LUT[lo] * s);
            }
        }
    }

    Ok(Tensor::from_vec(out, (rows, cols), device)?.to_dtype(dtype)?)
}

fn st_dtype_to_candle(dt: StDtype) -> Option<DType> {
    match dt {
        StDtype::BF16 => Some(DType::BF16),
        StDtype::F16 => Some(DType::F16),
        StDtype::F32 => Some(DType::F32),
        StDtype::F64 => Some(DType::F64),
        StDtype::U8 => Some(DType::U8),
        StDtype::U32 => Some(DType::U32),
        StDtype::I64 => Some(DType::I64),
        _ => None,
    }
}

fn view_to_tensor(view: &safetensors::tensor::TensorView<'_>, device: &Device, target_dtype: DType) -> Result<Tensor> {
    let dt = st_dtype_to_candle(view.dtype())
        .with_context(|| format!("unsupported safetensors dtype {:?}", view.dtype()))?;
    let t = Tensor::from_raw_buffer(view.data(), dt, view.shape(), device)?;
    if dt.is_float() && dt != target_dtype {
        Ok(t.to_dtype(target_dtype)?)
    } else {
        Ok(t)
    }
}

/// Normalize a LoRA tensor key prefix (supporting Kohya `lora_unet_*` / `diffusion_model.*` / `net.*`)
/// into the stripped module path matching `AnimaDiT` weights (e.g. `blocks.0.self_attn.q_proj`).
fn normalize_lora_base_key(raw: &str) -> String {
    let mut s = raw
        .trim_start_matches("diffusion_model.")
        .trim_start_matches("model.diffusion_model.")
        .trim_start_matches("net.")
        .trim_start_matches("transformer.");
    if let Some(rest) = s.strip_prefix("lora_unet_") {
        s = rest;
    }
    s.to_string()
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
        let file = File::open(&patch.path)
            .with_context(|| format!("failed to open LoRA {}", patch.path.display()))?;
        // SAFETY: read-only memory mapping of local safetensors LoRA file.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let st = SafeTensors::deserialize(&mmap)
            .with_context(|| format!("failed to deserialize LoRA {}", patch.path.display()))?;

        let names: Vec<String> = st.names().into_iter().map(str::to_string).collect();
        let mut bases: HashSet<String> = HashSet::new();
        for name in &names {
            for suffix in [".lora_down.weight", ".lora_A.weight"] {
                if let Some(base) = name.strip_suffix(suffix) {
                    bases.insert(base.to_string());
                }
            }
        }

        let mut applied = 0usize;
        for base in bases {
            let (down_key, up_key) = if st.tensor(&format!("{base}.lora_down.weight")).is_ok() {
                (format!("{base}.lora_down.weight"), format!("{base}.lora_up.weight"))
            } else {
                (format!("{base}.lora_A.weight"), format!("{base}.lora_B.weight"))
            };
            let Ok(down_v) = st.tensor(&down_key) else {
                continue;
            };
            let Ok(up_v) = st.tensor(&up_key) else {
                continue;
            };

            let down = view_to_tensor(&down_v, device, DType::F32)?;
            let up = view_to_tensor(&up_v, device, DType::F32)?;
            let rank = down.dims()[0] as f64;
            let alpha = st
                .tensor(&format!("{base}.alpha"))
                .ok()
                .and_then(|v| view_to_tensor(&v, &Device::Cpu, DType::F32).ok())
                .and_then(|t| t.to_scalar::<f32>().ok())
                .map(|a| a as f64)
                .unwrap_or(rank);
            let scale = (patch.strength_model as f64) * (alpha / rank.max(1.0));

            let norm_base = normalize_lora_base_key(&base);
            let candidates = [
                format!("{clean_prefix}.{norm_base}.weight"),
                format!("{norm_base}.weight"),
                format!("{clean_prefix}.{}.weight", norm_base.replace('_', ".")),
            ];
            if let Some(target_key) = candidates.iter().find(|k| tensors.contains_key(*k)).cloned()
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
    }
    Ok(())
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
        if name.ends_with(".comfy_quant")
            || name.ends_with(".weight_scale")
            || name.ends_with(".weight_scale_2")
            || name.ends_with(".input_scale")
        {
            continue;
        }

        if let Some(base) = name.strip_suffix(".weight")
            && quant_bases.contains(base)
        {
            let cq_view = st.tensor(&format!("{base}.comfy_quant"))?;
            let cq_json = std::str::from_utf8(cq_view.data())
                .unwrap_or("{}");
            let w_view = st.tensor(name)?;
            let s_view = st.tensor(&format!("{base}.weight_scale"))?;
            let rows = w_view.shape()[0];

            let deq = if cq_json.contains("\"mxfp8\"") {
                let cols = w_view.shape()[1];
                dequantize_mxfp8(w_view.data(), s_view.data(), rows, cols, true, device, dtype)?
            } else if cq_json.contains("\"nvfp4\"") {
                let cols = w_view.shape()[1] * 2;
                let s2_view = st.tensor(&format!("{base}.weight_scale_2"))?;
                let s2_bytes: [u8; 4] = s2_view
                    .data()
                    .try_into()
                    .context("weight_scale_2 is not 4 bytes (F32)")?;
                let scale_2 = f32::from_le_bytes(s2_bytes);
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
            } else {
                bail!("unsupported comfy_quant format for {base}: {cq_json}");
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

#[cfg(test)]
mod tests {
    use super::*;

    fn to_blocked(input: &[u8], rows: usize, cols: usize) -> Vec<u8> {
        let n_rb = rows.div_ceil(128);
        let n_cb = cols.div_ceil(4);
        let mut out = vec![0u8; n_rb * 128 * n_cb * 4];
        for rb in 0..n_rb {
            for r_local in 0..128 {
                let r = rb * 128 + r_local;
                let g = r_local / 32;
                let r_in = r_local % 32;
                for cb in 0..n_cb {
                    for c_in in 0..4 {
                        let c = cb * 4 + c_in;
                        let val = if r < rows && c < cols {
                            input[r * cols + c]
                        } else {
                            0
                        };
                        let dst = (((rb * n_cb + cb) * 32 + r_in) * 4 + g) * 4 + c_in;
                        out[dst] = val;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn from_blocked_roundtrip_padded_and_aligned() -> Result<()> {
        for &(rows, cols) in &[(128, 4), (256, 8), (130, 6)] {
            let input: Vec<u8> = (0..(rows * cols)).map(|i| (i % 251) as u8).collect();
            let blocked = to_blocked(&input, rows, cols);
            let recovered = from_blocked(&blocked, rows, cols)?;
            assert_eq!(recovered, input);
        }
        Ok(())
    }

    #[test]
    fn fp8_and_e8m0_and_nvfp4_sanity() -> Result<()> {
        // 1.0 in E4M3FN: exp=7 (0b0111), mant=0 => 0x38
        assert!((fp8_e4m3_to_f32(0x38) - 1.0).abs() < 1e-6);
        assert!((fp8_e4m3_to_f32(0xB8) + 1.0).abs() < 1e-6);
        assert!((e8m0_to_f32(127) - 1.0).abs() < 1e-6);
        assert!((e8m0_to_f32(128) - 2.0).abs() < 1e-6);

        // NVFP4: byte 0x32 -> high=3 (1.5), low=2 (1.0)
        let w = vec![0x32u8; 16]; // 1 row x 32 cols
        let s = vec![0x38u8; 2]; // scale = 1.0 for both groups of 16
        let t = dequantize_nvfp4(&w, &s, 0.5, 1, 32, false, &Device::Cpu, DType::F32)?;
        let vals = t.flatten_all()?.to_vec1::<f32>()?;
        assert!((vals[0] - 0.75).abs() < 1e-6);
        assert!((vals[1] - 0.50).abs() < 1e-6);

        // MXFP8: 1 row x 32 cols, all 1.0 with scale 2.0 (128)
        let mw = vec![0x38u8; 32];
        let ms = vec![128u8; 1];
        let mt = dequantize_mxfp8(&mw, &ms, 1, 32, false, &Device::Cpu, DType::F32)?;
        let mvals = mt.flatten_all()?.to_vec1::<f32>()?;
        assert!((mvals[0] - 2.0).abs() < 1e-6);
        Ok(())
    }
}
