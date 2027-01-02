use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::path::Path;
use std::time::Instant;

use anima_tensor::Device;
use anyhow::{Context, Result, bail};
use memmap2::MmapOptions;
use safetensors::tensor::TensorView;
use safetensors::{Dtype as StDtype, SafeTensors, View};

use super::calibrate::{CalibrationDataset, LayerCalibration};
use super::gptq::{quantize_mxfp8_f32_calibrated, quantize_nvfp4_f32_calibrated};
use super::quantize_ops::{
    Mxfp8QuantizedWeight, Nvfp4QuantizedWeight, ScaleCalibration, eval_mxfp8_metrics,
    eval_nvfp4_metrics,
};
use super::svdquant::{SvdBranch, decompose_svd_alternating_nvfp4};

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

const DEFAULT_KEEP_PATTERNS: &[&str] = &["x_embedder", "t_embedder", "final_layer", "llm_adapter"];

/// Target low-precision weight quantization format compatible with ComfyUI `.comfy_quant`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantFormat {
    Mxfp8,
    Nvfp4,
}

impl QuantFormat {
    pub fn as_str(&self) -> &'static str {
        match self {
            QuantFormat::Mxfp8 => "mxfp8",
            QuantFormat::Nvfp4 => "nvfp4",
        }
    }

    pub fn block_size(&self) -> usize {
        match self {
            QuantFormat::Mxfp8 => 32,
            QuantFormat::Nvfp4 => 16,
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mxfp8" => Ok(QuantFormat::Mxfp8),
            "nvfp4" => Ok(QuantFormat::Nvfp4),
            other => {
                bail!("unsupported quantization format '{other}' (expected 'mxfp8' or 'nvfp4')")
            }
        }
    }
}

/// Configuration for offline safetensors model quantization.
#[derive(Debug, Clone)]
pub struct QuantizeConfig {
    pub format: QuantFormat,
    /// When true, only quantize 2D weights under `blocks.<idx>.` (matches `AnimaDiT::load`).
    pub only_blocks: bool,
    /// When true, keep `adaln_modulation` weights dense.
    pub skip_adaln: bool,
    /// Substring patterns of layer base names to keep in their original precision.
    pub keep_patterns: Vec<String>,
    /// Optional minimum reconstruction SQNR (in dB); layers below this fall back to MXFP8/dense.
    pub min_sqnr_db: Option<f32>,
    /// Preserve existing safetensors `__metadata__` entries in the output file.
    pub preserve_metadata: bool,
    /// Block scale calibration strategy (`Amax` or `MseSearch`).
    pub scale_calibration: ScaleCalibration,
    /// When `format == Nvfp4` and `min_sqnr_db` triggers, try MXFP8 before falling back to dense.
    pub fallback_to_mxfp8: bool,
    /// Substring patterns routed directly to MXFP8 when `format == Nvfp4`.
    pub mxfp8_patterns: Vec<String>,
    /// Route the first and last `N` transformer blocks directly to MXFP8 when `format == Nvfp4`.
    pub edge_blocks_mxfp8: usize,
    /// Optional low-rank BF16 SVDQuant bypass rank for NVFP4 layers (`0` disables SVDQuant).
    pub svd_rank: usize,
    /// Number of alternating SVD-NVFP4 residual refinement iterations (when `svd_rank > 0`).
    pub svd_iters: usize,
}

impl QuantizeConfig {
    pub fn new(format: QuantFormat) -> Self {
        Self {
            format,
            only_blocks: true,
            skip_adaln: false,
            keep_patterns: DEFAULT_KEEP_PATTERNS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            min_sqnr_db: None,
            preserve_metadata: true,
            scale_calibration: ScaleCalibration::Amax,
            fallback_to_mxfp8: false,
            mxfp8_patterns: Vec::new(),
            edge_blocks_mxfp8: 0,
            svd_rank: 0,
            svd_iters: 3,
        }
    }

    /// Recommended Anima DiT three-tier mixed-precision preset (NVFP4 + MXFP8 + BF16).
    pub fn anima_nvfp4_mixed() -> Self {
        let mut cfg = Self::new(QuantFormat::Nvfp4);
        cfg.scale_calibration = ScaleCalibration::MseSearch;
        cfg.fallback_to_mxfp8 = true;
        cfg.mxfp8_patterns = vec!["adaln_modulation".to_string(), "output_proj".to_string()];
        cfg.edge_blocks_mxfp8 = 2;
        cfg
    }
}

/// Reason a layer was kept in dense precision instead of being quantized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeepReason {
    NotLinearWeight,
    ExcludedByPattern,
    IncompatibleShape,
    BelowSqnrThreshold,
    AlreadyQuantized,
}

impl KeepReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            KeepReason::NotLinearWeight => "not_linear_weight",
            KeepReason::ExcludedByPattern => "excluded_by_pattern",
            KeepReason::IncompatibleShape => "incompatible_shape",
            KeepReason::BelowSqnrThreshold => "below_sqnr_threshold",
            KeepReason::AlreadyQuantized => "already_quantized",
        }
    }
}

/// Final precision disposition for a single layer tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerQuantStatus {
    Quantized(QuantFormat),
    KeptDense(KeepReason),
}

/// Per-layer size and reconstruction quality metrics emitted by quantization.
#[derive(Debug, Clone)]
pub struct LayerQuantMetrics {
    pub name: String,
    pub shape: [usize; 2],
    pub status: LayerQuantStatus,
    pub sqnr_db: Option<f32>,
    pub rmse: Option<f32>,
    pub max_abs_err: Option<f32>,
    pub orig_bytes: usize,
    pub out_bytes: usize,
}

/// Aggregated report for a full checkpoint quantization run.
#[derive(Debug, Clone)]
pub struct QuantizeReport {
    pub format: QuantFormat,
    pub layers: Vec<LayerQuantMetrics>,
    pub quantized_layers: usize,
    pub mxfp8_layers: usize,
    pub nvfp4_layers: usize,
    pub kept_dense_layers: usize,
    pub total_orig_bytes: usize,
    pub total_out_bytes: usize,
    pub mean_sqnr_db: f32,
    pub min_sqnr_db: f32,
    pub worst_layer: Option<String>,
    pub elapsed_secs: f32,
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let (mut m, mut e) = (mant, -14i32);
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        f32::from_bits(sign | (((e + 127) as u32) << 23) | ((m & 0x03FF) << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
    }
}

fn view_to_f32_vec(view: &TensorView<'_>) -> Result<Vec<f32>> {
    let raw = view.data();
    match view.dtype() {
        StDtype::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f32::from_bits((u16::from_le_bytes(c) as u32) << 16))
            .collect()),
        StDtype::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16_bits_to_f32(u16::from_le_bytes(c)))
            .collect()),
        StDtype::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()),
        other => bail!("unsupported floating-point dtype for quantization: {other:?}"),
    }
}

fn choose_initial_format(
    name: &str,
    base: &str,
    cfg: &QuantizeConfig,
    max_block_idx: Option<usize>,
) -> QuantFormat {
    if cfg.format != QuantFormat::Nvfp4 {
        return cfg.format;
    }
    if cfg.mxfp8_patterns.iter().any(|pat| base.contains(pat)) {
        return QuantFormat::Mxfp8;
    }
    if cfg.edge_blocks_mxfp8 > 0
        && let (Some(idx), Some(max_idx)) = (tensor_block_index(name), max_block_idx)
        && (idx < cfg.edge_blocks_mxfp8 || idx + cfg.edge_blocks_mxfp8 > max_idx)
    {
        return QuantFormat::Mxfp8;
    }
    QuantFormat::Nvfp4
}

fn check_layer_eligibility(
    name: &str,
    view: &TensorView<'_>,
    quant_bases: &HashSet<String>,
    cfg: &QuantizeConfig,
    max_block_idx: Option<usize>,
) -> std::result::Result<(String, usize, usize, QuantFormat), KeepReason> {
    let Some(base) = name.strip_suffix(".weight") else {
        return Err(KeepReason::NotLinearWeight);
    };
    if quant_bases.contains(base) {
        return Err(KeepReason::AlreadyQuantized);
    }
    if view.shape().len() != 2
        || !matches!(view.dtype(), StDtype::BF16 | StDtype::F16 | StDtype::F32)
    {
        return Err(KeepReason::NotLinearWeight);
    }
    if cfg.only_blocks && tensor_block_index(name).is_none() {
        return Err(KeepReason::ExcludedByPattern);
    }
    if cfg.skip_adaln && base.contains("adaln_modulation") {
        return Err(KeepReason::ExcludedByPattern);
    }
    if cfg.keep_patterns.iter().any(|pat| base.contains(pat)) {
        return Err(KeepReason::ExcludedByPattern);
    }
    let (rows, cols) = (view.shape()[0], view.shape()[1]);
    let target_fmt = choose_initial_format(name, base, cfg, max_block_idx);
    if rows == 0 || cols == 0 || !cols.is_multiple_of(target_fmt.block_size()) {
        return Err(KeepReason::IncompatibleShape);
    }
    Ok((base.to_string(), rows, cols, target_fmt))
}

struct OutputTensor<'a> {
    dtype: StDtype,
    shape: Vec<usize>,
    data: Cow<'a, [u8]>,
}

impl<'a> OutputTensor<'a> {
    fn borrowed(view: &TensorView<'a>) -> Self {
        Self {
            dtype: view.dtype(),
            shape: view.shape().to_vec(),
            data: Cow::Borrowed(view.data()),
        }
    }

    fn owned(dtype: StDtype, shape: Vec<usize>, data: Vec<u8>) -> Self {
        Self {
            dtype,
            shape,
            data: Cow::Owned(data),
        }
    }
}

impl View for OutputTensor<'_> {
    fn dtype(&self) -> StDtype {
        self.dtype
    }
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(self.data.as_ref())
    }
    fn data_len(&self) -> usize {
        self.data.len()
    }
}

pub(crate) enum QuantizedEntry {
    Mxfp8(Mxfp8QuantizedWeight),
    Nvfp4(Nvfp4QuantizedWeight, Option<Box<SvdBranch>>),
}

fn quantize_and_eval(
    weights_f32: &[f32],
    rows: usize,
    cols: usize,
    format: QuantFormat,
    cfg: &QuantizeConfig,
    calib: Option<&LayerCalibration>,
    svd_device: &Device,
) -> Result<(QuantizedEntry, (f32, f32, f32))> {
    let cal = cfg.scale_calibration;
    match format {
        QuantFormat::Mxfp8 => {
            let q = quantize_mxfp8_f32_calibrated(weights_f32, rows, cols, cal, calib)?;
            let metrics = eval_mxfp8_metrics(weights_f32, &q);
            Ok((QuantizedEntry::Mxfp8(q), metrics))
        }
        QuantFormat::Nvfp4 if cfg.svd_rank > 0 && rows >= 32 && cols >= 32 => {
            let (q, branch, metrics) = decompose_svd_alternating_nvfp4(
                weights_f32,
                rows,
                cols,
                cfg.svd_rank,
                cfg.svd_iters,
                cal,
                calib,
                svd_device,
            )?;
            Ok((QuantizedEntry::Nvfp4(q, Some(Box::new(branch))), metrics))
        }
        QuantFormat::Nvfp4 => {
            let q = quantize_nvfp4_f32_calibrated(weights_f32, rows, cols, cal, calib)?;
            let metrics = eval_nvfp4_metrics(weights_f32, &q);
            Ok((QuantizedEntry::Nvfp4(q, None), metrics))
        }
    }
}

fn emit_quantized_tensors(
    out_tensors: &mut BTreeMap<String, OutputTensor<'_>>,
    name: &str,
    base: &str,
    entry: QuantizedEntry,
) -> usize {
    match entry {
        QuantizedEntry::Mxfp8(q) => {
            let cq = br#"{"format":"mxfp8"}"#.to_vec();
            let bytes = q.weight.len() + q.scale_blocked.len() + cq.len();
            out_tensors.insert(
                name.to_string(),
                OutputTensor::owned(StDtype::F8_E4M3, vec![q.rows, q.cols], q.weight),
            );
            out_tensors.insert(
                format!("{base}.weight_scale"),
                OutputTensor::owned(StDtype::U8, q.scale_shape.to_vec(), q.scale_blocked),
            );
            out_tensors.insert(
                format!("{base}.comfy_quant"),
                OutputTensor::owned(StDtype::U8, vec![cq.len()], cq),
            );
            bytes
        }
        QuantizedEntry::Nvfp4(q, svd_opt) => {
            let cq = br#"{"format":"nvfp4"}"#.to_vec();
            let s2 = q.scale_2.to_le_bytes().to_vec();
            let mut bytes = q.weight.len() + q.scale_blocked.len() + s2.len() + cq.len();
            out_tensors.insert(
                name.to_string(),
                OutputTensor::owned(StDtype::U8, vec![q.rows, q.cols / 2], q.weight),
            );
            out_tensors.insert(
                format!("{base}.weight_scale"),
                OutputTensor::owned(StDtype::F8_E4M3, q.scale_shape.to_vec(), q.scale_blocked),
            );
            out_tensors.insert(
                format!("{base}.weight_scale_2"),
                OutputTensor::owned(StDtype::F32, Vec::new(), s2),
            );
            out_tensors.insert(
                format!("{base}.comfy_quant"),
                OutputTensor::owned(StDtype::U8, vec![cq.len()], cq),
            );
            if let Some(svd) = svd_opt {
                bytes += svd.down_t_bf16.len() + svd.up_t_bf16.len();
                out_tensors.insert(
                    format!("{base}.svd_down"),
                    OutputTensor::owned(StDtype::BF16, vec![svd.in_dim, svd.rank], svd.down_t_bf16),
                );
                out_tensors.insert(
                    format!("{base}.svd_up"),
                    OutputTensor::owned(StDtype::BF16, vec![svd.rank, svd.out_dim], svd.up_t_bf16),
                );
            }
            bytes
        }
    }
}

struct QuantStats {
    layers: Vec<LayerQuantMetrics>,
    quantized_layers: usize,
    mxfp8_layers: usize,
    nvfp4_layers: usize,
    kept_dense_layers: usize,
    total_orig_bytes: usize,
    total_out_bytes: usize,
    sqnr_sum: f64,
    sqnr_count: usize,
    min_sqnr_db: f32,
    worst_layer: Option<String>,
}

impl QuantStats {
    fn new() -> Self {
        Self {
            layers: Vec::new(),
            quantized_layers: 0,
            mxfp8_layers: 0,
            nvfp4_layers: 0,
            kept_dense_layers: 0,
            total_orig_bytes: 0,
            total_out_bytes: 0,
            sqnr_sum: 0.0,
            sqnr_count: 0,
            min_sqnr_db: f32::INFINITY,
            worst_layer: None,
        }
    }

    fn record_kept<'a>(
        &mut self,
        out_tensors: &mut BTreeMap<String, OutputTensor<'a>>,
        name: &str,
        view: &TensorView<'a>,
        reason: KeepReason,
        metrics: Option<(f32, f32, f32)>,
    ) {
        let orig_bytes = view.data().len();
        out_tensors.insert(name.to_string(), OutputTensor::borrowed(view));
        self.total_out_bytes += orig_bytes;
        if name.ends_with(".weight") && view.shape().len() == 2 {
            self.kept_dense_layers += 1;
            self.layers.push(LayerQuantMetrics {
                name: name.to_string(),
                shape: [view.shape()[0], view.shape()[1]],
                status: LayerQuantStatus::KeptDense(reason),
                sqnr_db: metrics.map(|m| m.0),
                rmse: metrics.map(|m| m.1),
                max_abs_err: metrics.map(|m| m.2),
                orig_bytes,
                out_bytes: orig_bytes,
            });
        }
    }

    fn record_quantized(
        &mut self,
        name: &str,
        shape: [usize; 2],
        fmt: QuantFormat,
        metrics: (f32, f32, f32),
        orig_bytes: usize,
        out_bytes: usize,
    ) {
        let (sqnr_db, rmse, max_abs_err) = metrics;
        self.total_out_bytes += out_bytes;
        self.quantized_layers += 1;
        match fmt {
            QuantFormat::Mxfp8 => self.mxfp8_layers += 1,
            QuantFormat::Nvfp4 => self.nvfp4_layers += 1,
        }
        if sqnr_db.is_finite() {
            self.sqnr_sum += sqnr_db as f64;
            self.sqnr_count += 1;
        }
        if sqnr_db < self.min_sqnr_db {
            self.min_sqnr_db = sqnr_db;
            self.worst_layer = Some(name.to_string());
        }
        self.layers.push(LayerQuantMetrics {
            name: name.to_string(),
            shape,
            status: LayerQuantStatus::Quantized(fmt),
            sqnr_db: Some(sqnr_db),
            rmse: Some(rmse),
            max_abs_err: Some(max_abs_err),
            orig_bytes,
            out_bytes,
        });
    }

    fn finish(self, format: QuantFormat, elapsed_secs: f32) -> QuantizeReport {
        let mean_sqnr_db = if self.sqnr_count > 0 {
            (self.sqnr_sum / self.sqnr_count as f64) as f32
        } else {
            0.0
        };
        QuantizeReport {
            format,
            layers: self.layers,
            quantized_layers: self.quantized_layers,
            mxfp8_layers: self.mxfp8_layers,
            nvfp4_layers: self.nvfp4_layers,
            kept_dense_layers: self.kept_dense_layers,
            total_orig_bytes: self.total_orig_bytes,
            total_out_bytes: self.total_out_bytes,
            mean_sqnr_db,
            min_sqnr_db: if self.min_sqnr_db.is_finite() {
                self.min_sqnr_db
            } else {
                0.0
            },
            worst_layer: self.worst_layer,
            elapsed_secs,
        }
    }
}

pub(crate) type QuantChoice = (Option<(QuantizedEntry, QuantFormat)>, (f32, f32, f32));

fn quantize_with_fallback(
    weights_f32: &[f32],
    rows: usize,
    cols: usize,
    initial_fmt: QuantFormat,
    cfg: &QuantizeConfig,
    calib: Option<&LayerCalibration>,
    svd_device: &Device,
) -> Result<QuantChoice> {
    let (entry, metrics) =
        quantize_and_eval(weights_f32, rows, cols, initial_fmt, cfg, calib, svd_device)?;
    let Some(min_sqnr) = cfg.min_sqnr_db else {
        return Ok((Some((entry, initial_fmt)), metrics));
    };
    if metrics.0 >= min_sqnr {
        return Ok((Some((entry, initial_fmt)), metrics));
    }
    if initial_fmt == QuantFormat::Nvfp4 && cfg.fallback_to_mxfp8 && cols.is_multiple_of(32) {
        let (m8_entry, m8_metrics) = quantize_and_eval(
            weights_f32,
            rows,
            cols,
            QuantFormat::Mxfp8,
            cfg,
            calib,
            svd_device,
        )?;
        return if m8_metrics.0 >= min_sqnr {
            Ok((Some((m8_entry, QuantFormat::Mxfp8)), m8_metrics))
        } else {
            Ok((None, m8_metrics))
        };
    }
    Ok((None, metrics))
}

fn select_quant_device() -> Device {
    #[cfg(feature = "cuda")]
    if anima_cuda_ops::cuda_available()
        && let Ok(dev) = crate::common::native::default_cuda_device()
    {
        return dev;
    }
    Device::Cpu
}

fn write_quantized_file(
    out_tensors: BTreeMap<String, OutputTensor<'_>>,
    orig_meta: Option<HashMap<String, String>>,
    output: &Path,
    cfg: &QuantizeConfig,
    mxfp8_layers: usize,
    nvfp4_layers: usize,
) -> Result<()> {
    let mut metadata: HashMap<String, String> = if cfg.preserve_metadata {
        orig_meta.unwrap_or_default()
    } else {
        HashMap::new()
    };
    metadata.insert(
        "quantization_config".to_string(),
        format!(
            "{{\"format\":\"{}\",\"block_size\":{},\"scale_calibration\":\"{}\",\"svd_rank\":{},\"svd_iters\":{},\"mxfp8_layers\":{},\"nvfp4_layers\":{},\"quantizer\":\"anima-studio\",\"version\":\"{}\"}}",
            cfg.format.as_str(),
            cfg.format.block_size(),
            cfg.scale_calibration.as_str(),
            cfg.svd_rank,
            cfg.svd_iters,
            mxfp8_layers,
            nvfp4_layers,
            env!("CARGO_PKG_VERSION")
        ),
    );
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create output directory {}", parent.display()))?;
    }
    safetensors::tensor::serialize_to_file(out_tensors, Some(metadata), output)
        .with_context(|| format!("failed to write quantized checkpoint {}", output.display()))
}

/// Progress update emitted during offline checkpoint quantization.
#[derive(Debug, Clone)]
pub struct QuantizeProgress {
    pub processed: usize,
    pub total: usize,
    pub current_layer: String,
    pub mxfp8_layers: usize,
    pub nvfp4_layers: usize,
    pub kept_dense_layers: usize,
}

/// Quantize a safetensors checkpoint file to MXFP8 or NVFP4 in ComfyUI `.comfy_quant` format.
pub fn quantize_safetensors_file(
    input: &Path,
    output: &Path,
    cfg: &QuantizeConfig,
) -> Result<QuantizeReport> {
    quantize_safetensors_file_with_calibration(input, output, cfg, None)
}

/// Quantize a safetensors checkpoint file using optional activation calibration statistics.
pub fn quantize_safetensors_file_with_calibration(
    input: &Path,
    output: &Path,
    cfg: &QuantizeConfig,
    calibration: Option<&CalibrationDataset>,
) -> Result<QuantizeReport> {
    quantize_safetensors_file_with_progress(input, output, cfg, calibration, |_| true)
}

/// Quantize a safetensors checkpoint file with a progress and cancellation callback.
///
/// Returning `false` from `on_progress` aborts quantization before writing the output file.
pub fn quantize_safetensors_file_with_progress<F>(
    input: &Path,
    output: &Path,
    cfg: &QuantizeConfig,
    calibration: Option<&CalibrationDataset>,
    mut on_progress: F,
) -> Result<QuantizeReport>
where
    F: FnMut(QuantizeProgress) -> bool,
{
    let t0 = Instant::now();
    let file =
        File::open(input).with_context(|| format!("failed to open input {}", input.display()))?;
    // SAFETY: read-only memory mapping of local safetensors file.
    let mmap = unsafe { MmapOptions::new().map(&file)? };
    let (_, meta) = SafeTensors::read_metadata(&mmap)
        .with_context(|| format!("failed to read metadata from {}", input.display()))?;
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("failed to deserialize {}", input.display()))?;

    let mut names: Vec<String> = st.names().into_iter().map(str::to_string).collect();
    names.sort();
    let total = names.len();
    let max_block_idx = names.iter().filter_map(|n| tensor_block_index(n)).max();
    let quant_bases: HashSet<String> = names
        .iter()
        .filter_map(|n| n.strip_suffix(".comfy_quant").map(str::to_string))
        .collect();

    let mut out_tensors: BTreeMap<String, OutputTensor<'_>> = BTreeMap::new();
    let mut stats = QuantStats::new();
    let quant_device = select_quant_device();

    for (idx, name) in names.iter().enumerate() {
        if !on_progress(QuantizeProgress {
            processed: idx,
            total,
            current_layer: name.clone(),
            mxfp8_layers: stats.mxfp8_layers,
            nvfp4_layers: stats.nvfp4_layers,
            kept_dense_layers: stats.kept_dense_layers,
        }) {
            bail!("quantization cancelled");
        }
        let view = st.tensor(name)?;
        let orig_bytes = view.data().len();
        stats.total_orig_bytes += orig_bytes;

        let (base, rows, cols, initial_fmt) =
            match check_layer_eligibility(name, &view, &quant_bases, cfg, max_block_idx) {
                Ok(v) => v,
                Err(reason) => {
                    stats.record_kept(&mut out_tensors, name, &view, reason, None);
                    continue;
                }
            };

        let layer_calib = calibration.and_then(|ds| ds.lookup(&base));
        #[cfg(feature = "cuda")]
        let (choice, metrics) = if quant_device.is_cuda() {
            let w_gpu =
                crate::common::native::quantize_gpu::view_to_native_gpu_f32(&view, &quant_device)?;
            crate::common::native::quantize_gpu::native_quantize_with_fallback_gpu(
                &w_gpu,
                rows,
                cols,
                initial_fmt,
                cfg,
                layer_calib,
            )?
        } else {
            let weights_f32 = view_to_f32_vec(&view)?;
            quantize_with_fallback(
                &weights_f32,
                rows,
                cols,
                initial_fmt,
                cfg,
                layer_calib,
                &quant_device,
            )?
        };
        #[cfg(not(feature = "cuda"))]
        let (choice, metrics) = {
            let weights_f32 = view_to_f32_vec(&view)?;
            quantize_with_fallback(
                &weights_f32,
                rows,
                cols,
                initial_fmt,
                cfg,
                layer_calib,
                &quant_device,
            )?
        };
        let Some((entry, final_fmt)) = choice else {
            stats.record_kept(
                &mut out_tensors,
                name,
                &view,
                KeepReason::BelowSqnrThreshold,
                Some(metrics),
            );
            continue;
        };
        let out_bytes = emit_quantized_tensors(&mut out_tensors, name, &base, entry);
        stats.record_quantized(
            name,
            [rows, cols],
            final_fmt,
            metrics,
            orig_bytes,
            out_bytes,
        );
    }

    if !on_progress(QuantizeProgress {
        processed: total,
        total,
        current_layer: "writing safetensors...".to_string(),
        mxfp8_layers: stats.mxfp8_layers,
        nvfp4_layers: stats.nvfp4_layers,
        kept_dense_layers: stats.kept_dense_layers,
    }) {
        bail!("quantization cancelled");
    }

    write_quantized_file(
        out_tensors,
        meta.metadata().clone(),
        output,
        cfg,
        stats.mxfp8_layers,
        stats.nvfp4_layers,
    )?;
    Ok(stats.finish(cfg.format, t0.elapsed().as_secs_f32()))
}

#[cfg(test)]
#[path = "quantize_tests.rs"]
mod tests;
