use anyhow::{Result, bail};

use super::dequant::{
    FP4_E2M1_LUT, e8m0_to_f32, f32_to_e8m0_scale, f32_to_fp4_e2m1, f32_to_fp8_e4m3,
    fp8_e4m3_to_f32, to_blocked,
};

pub(super) const FP8_E4M3_MAX: f32 = 448.0;
pub(super) const FP4_E2M1_MAX: f32 = 6.0;
const PARALLEL_ELEM_THRESHOLD: usize = 65_536;

/// Scale selection strategy used when quantizing each block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScaleCalibration {
    /// Use the exact block `amax` scale (fastest RTN baseline).
    #[default]
    Amax,
    /// Search discrete scale candidates around `amax` to minimize block reconstruction MSE.
    MseSearch,
    /// Search discrete scale candidates weighted by activation channel RMS^2 (AWQ-style).
    AwqMse,
    /// Block-diagonal Cholesky GPTQ error compensation with AWQ-weighted scale search.
    Gptq,
}

impl ScaleCalibration {
    pub fn as_str(&self) -> &'static str {
        match self {
            ScaleCalibration::Amax => "amax",
            ScaleCalibration::MseSearch => "mse_search",
            ScaleCalibration::AwqMse => "awq_mse",
            ScaleCalibration::Gptq => "gptq",
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "amax" => Ok(ScaleCalibration::Amax),
            "mse" | "mse_search" => Ok(ScaleCalibration::MseSearch),
            "awq" | "awq_mse" => Ok(ScaleCalibration::AwqMse),
            "gptq" => Ok(ScaleCalibration::Gptq),
            other => {
                bail!("unsupported scale calibration '{other}' (expected amax, mse, awq, or gptq)")
            }
        }
    }
}

/// Quantized MXFP8 weight buffer in ComfyUI/cuBLASLt blocked-scale layout.
#[derive(Debug, Clone)]
pub struct Mxfp8QuantizedWeight {
    pub weight: Vec<u8>,
    pub scale_blocked: Vec<u8>,
    pub rows: usize,
    pub cols: usize,
    pub scale_shape: [usize; 2],
}

/// Quantized NVFP4 weight buffer in ComfyUI/cuBLASLt blocked-scale layout.
#[derive(Debug, Clone)]
pub struct Nvfp4QuantizedWeight {
    pub weight: Vec<u8>,
    pub scale_blocked: Vec<u8>,
    pub scale_2: f32,
    pub rows: usize,
    pub cols: usize,
    pub scale_shape: [usize; 2],
}

pub(super) struct RowBufs<'a> {
    pub(super) w_out: &'a mut [u8],
    pub(super) w_stride: usize,
    pub(super) s_out: &'a mut [u8],
    pub(super) s_stride: usize,
}

fn num_threads_for(elems: usize) -> usize {
    if elems < PARALLEL_ELEM_THRESHOLD {
        return 1;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16)
}

pub(super) fn parallel_quant_rows(
    weights: &[f32],
    rows: usize,
    cols: usize,
    bufs: RowBufs<'_>,
    quant_row: impl Fn(&[f32], &mut [u8], &mut [u8]) + Sync,
) {
    let threads = num_threads_for(weights.len());
    let rows_per_chunk = rows.div_ceil(threads);
    let (w_stride, s_stride) = (bufs.w_stride, bufs.s_stride);
    std::thread::scope(|scope| {
        let (mut w_rest, mut s_rest, mut row_start) = (bufs.w_out, bufs.s_out, 0usize);
        while row_start < rows {
            let chunk_rows = (rows - row_start).min(rows_per_chunk);
            let src = &weights[row_start * cols..(row_start + chunk_rows) * cols];
            let (w_chunk, w_tail) = w_rest.split_at_mut(chunk_rows * w_stride);
            let (s_chunk, s_tail) = s_rest.split_at_mut(chunk_rows * s_stride);
            w_rest = w_tail;
            s_rest = s_tail;
            row_start += chunk_rows;
            let qref = &quant_row;
            let mut run = move || {
                for r in 0..chunk_rows {
                    qref(
                        &src[r * cols..(r + 1) * cols],
                        &mut w_chunk[r * w_stride..(r + 1) * w_stride],
                        &mut s_chunk[r * s_stride..(r + 1) * s_stride],
                    );
                }
            };
            if threads == 1 {
                run();
            } else {
                scope.spawn(run);
            }
        }
    });
}

fn select_mxfp8_scale(group: &[f32], amax: f32, cal: ScaleCalibration) -> u8 {
    let sb_amax = f32_to_e8m0_scale(amax);
    if cal != ScaleCalibration::MseSearch || amax <= 0.0 || sb_amax <= 1 {
        return sb_amax;
    }
    let mut best_sb = sb_amax;
    let mut best_sse = f32::INFINITY;
    for sb in [sb_amax, sb_amax - 1] {
        let s = e8m0_to_f32(sb);
        let inv_s = 1.0f32 / s;
        let mut sse = 0.0f32;
        for &v in group {
            let q = f32_to_fp8_e4m3(v * inv_s);
            let diff = v - fp8_e4m3_to_f32(q) * s;
            sse += diff * diff;
        }
        if sse < best_sse {
            best_sse = sse;
            best_sb = sb;
        }
    }
    best_sb
}

fn select_nvfp4_scale(group: &[f32], amax: f32, scale_2: f32, cal: ScaleCalibration) -> u8 {
    let bs_amax = f32_to_fp8_e4m3(((amax / FP4_E2M1_MAX) / scale_2).min(FP8_E4M3_MAX));
    if cal != ScaleCalibration::MseSearch || amax <= 0.0 || bs_amax == 0 {
        return bs_amax;
    }
    let lo = bs_amax.saturating_sub(6).max(1);
    let hi = bs_amax.saturating_add(1).min(126);
    let mut best_bs = bs_amax;
    let mut best_sse = f32::INFINITY;
    for cand in lo..=hi {
        let eff_scale = scale_2 * fp8_e4m3_to_f32(cand);
        if eff_scale <= 0.0 || !eff_scale.is_finite() {
            continue;
        }
        let inv_s = 1.0f32 / eff_scale;
        let mut sse = 0.0f32;
        for &v in group {
            let q = f32_to_fp4_e2m1(v * inv_s);
            let diff = v - FP4_E2M1_LUT[(q & 0x0F) as usize] * eff_scale;
            sse += diff * diff;
        }
        if sse < best_sse {
            best_sse = sse;
            best_bs = cand;
        }
    }
    best_bs
}

/// Quantize a row-major `[rows, cols]` `f32` weight matrix to MXFP8 using the exact `amax` scale.
pub fn quantize_mxfp8_f32(
    weights: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Mxfp8QuantizedWeight> {
    quantize_mxfp8_f32_with_calibration(weights, rows, cols, ScaleCalibration::Amax)
}

/// Quantize a row-major `[rows, cols]` `f32` weight matrix to MXFP8 with configurable scale calibration.
pub fn quantize_mxfp8_f32_with_calibration(
    weights: &[f32],
    rows: usize,
    cols: usize,
    cal: ScaleCalibration,
) -> Result<Mxfp8QuantizedWeight> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(32) {
        bail!("MXFP8 requires rows > 0 and cols > 0 divisible by 32, got ({rows}, {cols})");
    }
    if weights.len() != rows * cols {
        bail!(
            "MXFP8 weight length mismatch: expected {}, got {}",
            rows * cols,
            weights.len()
        );
    }
    let scale_cols = cols / 32;
    let mut weight = vec![0u8; rows * cols];
    let mut raw_scales = vec![0u8; rows * scale_cols];
    let bufs = RowBufs {
        w_out: &mut weight,
        w_stride: cols,
        s_out: &mut raw_scales,
        s_stride: scale_cols,
    };
    parallel_quant_rows(weights, rows, cols, bufs, |w_src, w_dst, s_dst| {
        for (sc, s_slot) in s_dst.iter_mut().enumerate().take(scale_cols) {
            let start = sc * 32;
            let group = &w_src[start..start + 32];
            let amax = group.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let sb = select_mxfp8_scale(group, amax, cal);
            let inv_s = 1.0f32 / e8m0_to_f32(sb);
            *s_slot = sb;
            for (dst, &v) in w_dst[start..start + 32].iter_mut().zip(group.iter()) {
                *dst = f32_to_fp8_e4m3(v * inv_s);
            }
        }
    });
    let scale_blocked = to_blocked(&raw_scales, rows, scale_cols);
    let scale_shape = [rows.div_ceil(128) * 128, scale_cols.div_ceil(4) * 4];
    Ok(Mxfp8QuantizedWeight {
        weight,
        scale_blocked,
        rows,
        cols,
        scale_shape,
    })
}

/// Quantize a row-major `[rows, cols]` `f32` weight matrix to NVFP4 using exact `amax` scales.
pub fn quantize_nvfp4_f32(
    weights: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Nvfp4QuantizedWeight> {
    quantize_nvfp4_f32_with_calibration(weights, rows, cols, ScaleCalibration::Amax)
}

fn search_nvfp4_scale_2(weights: &[f32], rows: usize, cols: usize, base_s2: f32) -> f32 {
    let scale_cols = cols / 16;
    let step = (rows / 32).max(1);
    let mut best_s2 = base_s2;
    let mut best_sse = f64::INFINITY;
    for mult in [0.85f32, 0.92, 1.00, 1.06, 1.12] {
        let s2 = (base_s2 * mult).max(1e-12);
        let mut sse = 0.0f64;
        for r in (0..rows).step_by(step) {
            let row = &weights[r * cols..(r + 1) * cols];
            for sc in 0..scale_cols {
                let group = &row[sc * 16..(sc + 1) * 16];
                let amax = group.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let bs = select_nvfp4_scale(group, amax, s2, ScaleCalibration::MseSearch);
                let eff = s2 * fp8_e4m3_to_f32(bs);
                let inv_s = if eff > 0.0 && eff.is_finite() {
                    1.0 / eff
                } else {
                    0.0
                };
                for &v in group {
                    let q = f32_to_fp4_e2m1(v * inv_s) & 0x0F;
                    let diff = (v - FP4_E2M1_LUT[q as usize] * eff) as f64;
                    sse += diff * diff;
                }
            }
        }
        if sse < best_sse {
            best_sse = sse;
            best_s2 = s2;
        }
    }
    best_s2
}

/// Quantize a row-major `[rows, cols]` `f32` weight matrix to NVFP4 with configurable scale calibration.
pub fn quantize_nvfp4_f32_with_calibration(
    weights: &[f32],
    rows: usize,
    cols: usize,
    cal: ScaleCalibration,
) -> Result<Nvfp4QuantizedWeight> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(16) {
        bail!("NVFP4 requires rows > 0 and cols > 0 divisible by 16, got ({rows}, {cols})");
    }
    if weights.len() != rows * cols {
        bail!(
            "NVFP4 weight length mismatch: expected {}, got {}",
            rows * cols,
            weights.len()
        );
    }
    let global_amax = weights
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f32, |m, &v| m.max(v.abs()));
    let base_scale_2 = (global_amax / (FP8_E4M3_MAX * FP4_E2M1_MAX)).max(1e-12);
    let scale_2 = if cal == ScaleCalibration::MseSearch {
        search_nvfp4_scale_2(weights, rows, cols, base_scale_2)
    } else {
        base_scale_2
    };
    let packed_cols = cols / 2;
    let scale_cols = cols / 16;
    let mut weight = vec![0u8; rows * packed_cols];
    let mut raw_scales = vec![0u8; rows * scale_cols];
    let bufs = RowBufs {
        w_out: &mut weight,
        w_stride: packed_cols,
        s_out: &mut raw_scales,
        s_stride: scale_cols,
    };
    parallel_quant_rows(weights, rows, cols, bufs, |w_src, w_dst, s_dst| {
        for (sc, s_slot) in s_dst.iter_mut().enumerate().take(scale_cols) {
            let start = sc * 16;
            let group = &w_src[start..start + 16];
            let amax = group.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let bs_byte = select_nvfp4_scale(group, amax, scale_2, cal);
            let eff_scale = scale_2 * fp8_e4m3_to_f32(bs_byte);
            let inv_s = if eff_scale > 0.0 && eff_scale.is_finite() {
                1.0 / eff_scale
            } else {
                0.0
            };
            *s_slot = bs_byte;
            let p_start = sc * 8;
            for k in 0..8 {
                let hi = f32_to_fp4_e2m1(group[2 * k] * inv_s) & 0x0F;
                let lo = f32_to_fp4_e2m1(group[2 * k + 1] * inv_s) & 0x0F;
                w_dst[p_start + k] = (hi << 4) | lo;
            }
        }
    });
    let scale_blocked = to_blocked(&raw_scales, rows, scale_cols);
    let scale_shape = [rows.div_ceil(128) * 128, scale_cols.div_ceil(4) * 4];
    Ok(Nvfp4QuantizedWeight {
        weight,
        scale_blocked,
        scale_2,
        rows,
        cols,
        scale_shape,
    })
}

fn finalize_metrics(n: usize, sig: f64, noise: f64, max_err: f32) -> (f32, f32, f32) {
    if n == 0 {
        return (f32::INFINITY, 0.0, 0.0);
    }
    let sqnr_db = if noise == 0.0 {
        f32::INFINITY
    } else if sig == 0.0 {
        0.0
    } else {
        (10.0 * (sig / noise).log10()) as f32
    };
    (sqnr_db, (noise / n as f64).sqrt() as f32, max_err)
}

/// Compute `(sqnr_db, rmse, max_abs_err)` between original and reconstructed weights.
pub fn compute_weight_quant_metrics(orig: &[f32], deq: &[f32]) -> (f32, f32, f32) {
    let (mut sig, mut noise, mut max_err) = (0.0f64, 0.0f64, 0.0f32);
    for (&o, &d) in orig.iter().zip(deq.iter()) {
        let diff = (o as f64) - (d as f64);
        sig += (o as f64) * (o as f64);
        noise += diff * diff;
        max_err = max_err.max((o - d).abs());
    }
    finalize_metrics(orig.len().min(deq.len()), sig, noise, max_err)
}

pub(super) fn eval_mxfp8_metrics(orig: &[f32], q: &Mxfp8QuantizedWeight) -> (f32, f32, f32) {
    let scale_cols = q.cols / 32;
    let n_cb = scale_cols.div_ceil(4);
    let (mut sig, mut noise, mut max_err) = (0.0f64, 0.0f64, 0.0f32);
    for r in 0..q.rows {
        let (rb, rl) = (r / 128, r % 128);
        let (g, r_in) = (rl / 32, rl % 32);
        let o_row = &orig[r * q.cols..(r + 1) * q.cols];
        let w_row = &q.weight[r * q.cols..(r + 1) * q.cols];
        for sc in 0..scale_cols {
            let s_idx = (((rb * n_cb + sc / 4) * 32 + r_in) * 4 + g) * 4 + (sc % 4);
            let s = e8m0_to_f32(q.scale_blocked[s_idx]);
            let start = sc * 32;
            for i in 0..32 {
                let (o, d) = (o_row[start + i], fp8_e4m3_to_f32(w_row[start + i]) * s);
                let diff = (o as f64) - (d as f64);
                sig += (o as f64) * (o as f64);
                noise += diff * diff;
                max_err = max_err.max((o - d).abs());
            }
        }
    }
    finalize_metrics(orig.len(), sig, noise, max_err)
}

pub(super) fn eval_nvfp4_metrics(orig: &[f32], q: &Nvfp4QuantizedWeight) -> (f32, f32, f32) {
    let (scale_cols, packed_cols) = (q.cols / 16, q.cols / 2);
    let n_cb = scale_cols.div_ceil(4);
    let (mut sig, mut noise, mut max_err) = (0.0f64, 0.0f64, 0.0f32);
    for r in 0..q.rows {
        let (rb, rl) = (r / 128, r % 128);
        let (g, r_in) = (rl / 32, rl % 32);
        let o_row = &orig[r * q.cols..(r + 1) * q.cols];
        let w_row = &q.weight[r * packed_cols..(r + 1) * packed_cols];
        for sc in 0..scale_cols {
            let s_idx = (((rb * n_cb + sc / 4) * 32 + r_in) * 4 + g) * 4 + (sc % 4);
            let s = fp8_e4m3_to_f32(q.scale_blocked[s_idx]) * q.scale_2;
            let (o_start, p_start) = (sc * 16, sc * 8);
            for k in 0..8 {
                let pb = w_row[p_start + k];
                let d0 = FP4_E2M1_LUT[((pb >> 4) & 0x0F) as usize] * s;
                let d1 = FP4_E2M1_LUT[(pb & 0x0F) as usize] * s;
                let (o0, o1) = (o_row[o_start + 2 * k], o_row[o_start + 2 * k + 1]);
                let (diff0, diff1) = ((o0 as f64) - (d0 as f64), (o1 as f64) - (d1 as f64));
                sig += (o0 as f64) * (o0 as f64) + (o1 as f64) * (o1 as f64);
                noise += diff0 * diff0 + diff1 * diff1;
                max_err = max_err.max((o0 - d0).abs()).max((o1 - d1).abs());
            }
        }
    }
    finalize_metrics(orig.len(), sig, noise, max_err)
}
