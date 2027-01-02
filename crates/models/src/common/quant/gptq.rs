use std::sync::Once;

use anyhow::{Result, bail};
use faer::linalg::solvers::Solve;
use faer::{Mat, Par, Side};
use rayon::prelude::*;

use super::calibrate::LayerCalibration;
use super::dequant::{
    FP4_E2M1_LUT, e8m0_to_f32, f32_to_e8m0_scale, f32_to_fp4_e2m1, f32_to_fp8_e4m3,
    fp8_e4m3_to_f32, to_blocked,
};
use super::quantize_ops::{
    FP4_E2M1_MAX, FP8_E4M3_MAX, Mxfp8QuantizedWeight, Nvfp4QuantizedWeight, RowBufs,
    ScaleCalibration, parallel_quant_rows, quantize_mxfp8_f32_with_calibration,
    quantize_nvfp4_f32_with_calibration,
};

static FAER_SEQ_INIT: Once = Once::new();

/// Ensure `faer`'s global parallelism defaults to sequential so small decompositions
/// (`40x40` eigen, `128x128` Cholesky) do not suffer rayon spin overhead.
pub(crate) fn ensure_faer_seq_global() {
    FAER_SEQ_INIT.call_once(|| {
        faer::set_global_parallelism(Par::Seq);
    });
}

pub(crate) fn cholesky_lower(mat: &[f64], n: usize) -> Option<Vec<f64>> {
    if n == 0 {
        return Some(Vec::new());
    }
    ensure_faer_seq_global();
    let h = Mat::from_fn(n, n, |i, j| mat[i * n + j]);
    let llt = h.llt(Side::Lower).ok()?;
    let l_mat = llt.L();
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        let diag = l_mat[(i, i)];
        if diag <= 1e-6 || !diag.is_finite() {
            return None;
        }
        for j in 0..=i {
            l[i * n + j] = l_mat[(i, j)];
        }
    }
    Some(l)
}

pub(crate) fn invert_lower(l: &[f64], n: usize) -> Vec<f64> {
    let mut inv = vec![0.0f64; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0 / l[i * n + i];
    }
    for j in 0..n {
        for i in (j + 1)..n {
            let mut s = 0.0f64;
            for k in j..i {
                s += l[i * n + k] * inv[k * n + j];
            }
            inv[i * n + j] = -s / l[i * n + i];
        }
    }
    inv
}

fn positive_median_f64(vals: &[f64]) -> Option<f64> {
    let mut pos: Vec<f64> = vals
        .iter()
        .copied()
        .filter(|&v| v > 0.0 && v.is_finite())
        .collect();
    if pos.is_empty() {
        return None;
    }
    pos.sort_by(f64::total_cmp);
    Some(pos[pos.len() / 2])
}

pub(crate) fn tempered_channel_importance(calib: &LayerCalibration) -> Vec<f32> {
    let rms: Vec<f64> = calib
        .channel_rms_sq()
        .into_iter()
        .map(|v| (v.max(0.0) as f64).sqrt())
        .collect();
    let med = positive_median_f64(&rms).unwrap_or(1.0).max(1e-12);
    rms.into_iter()
        .map(|r| (r / med).clamp(0.25, 4.0) as f32)
        .collect()
}

fn factor_damped_corr(corr: &[f64], scales: &[f64], tile: usize, damp: f64) -> Option<Vec<f64>> {
    ensure_faer_seq_global();
    let keep = 1.0 - damp;
    let h = Mat::from_fn(tile, tile, |i, j| {
        let c = if i == j {
            1.0
        } else {
            keep * corr[i * tile + j]
        };
        scales[i] * c * scales[j]
    });
    let llt = h.llt(Side::Lower).ok()?;
    let mut h_inv = Mat::identity(tile, tile);
    llt.solve_in_place(h_inv.as_mut());
    for i in 0..tile {
        for j in (i + 1)..tile {
            let v = 0.5 * (h_inv[(i, j)] + h_inv[(j, i)]);
            h_inv[(i, j)] = v;
            h_inv[(j, i)] = v;
        }
    }
    let llt_inv = h_inv.llt(Side::Lower).ok()?;
    let l_mat = llt_inv.L();
    let mut u = vec![0.0f64; tile * tile];
    for i in 0..tile {
        let diag = l_mat[(i, i)];
        if diag <= 1e-6 || !diag.is_finite() {
            return None;
        }
        for j in i..tile {
            u[i * tile + j] = l_mat[(j, i)];
        }
    }
    Some(u)
}

/// Compute upper-triangular Cholesky factor `U` of correlation-damped `H^{-1}` (`U^T U = H^{-1}`).
pub(super) fn compute_gptq_cholesky_upper(tile_h: &[f64], tile: usize) -> Option<Vec<f64>> {
    if tile == 0 || tile_h.len() != tile * tile {
        return None;
    }
    let diag: Vec<f64> = (0..tile)
        .map(|i| tile_h[i * tile + i].max(0.0).sqrt())
        .collect();
    let med_d = positive_median_f64(&diag)?;
    if med_d <= 1e-12 || !med_d.is_finite() {
        return None;
    }
    let scales: Vec<f64> = diag.iter().map(|&d| (d / med_d).clamp(0.25, 4.0)).collect();
    let mut corr = vec![0.0f64; tile * tile];
    for i in 0..tile {
        corr[i * tile + i] = 1.0;
        for j in (i + 1)..tile {
            let denom = diag[i] * diag[j];
            let c = if denom > 1e-24 {
                (0.5 * (tile_h[i * tile + j] + tile_h[j * tile + i]) / denom).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            corr[i * tile + j] = c;
            corr[j * tile + i] = c;
        }
    }
    [0.10f64, 0.20, 0.35]
        .into_iter()
        .find_map(|damp| factor_damped_corr(&corr, &scales, tile, damp))
}

fn select_mxfp8_scale_weighted(group: &[f32], weights: &[f32], amax: f32) -> u8 {
    let sb_amax = f32_to_e8m0_scale(amax);
    if amax <= 0.0 || sb_amax <= 1 {
        return sb_amax;
    }
    let (mut best_sb, mut best_sse) = (sb_amax, f64::INFINITY);
    for sb in [sb_amax, sb_amax - 1] {
        let s = e8m0_to_f32(sb);
        let inv_s = 1.0f32 / s;
        let sse = group
            .iter()
            .zip(weights.iter())
            .fold(0.0f64, |acc, (&v, &w)| {
                let diff = (v - fp8_e4m3_to_f32(f32_to_fp8_e4m3(v * inv_s)) * s) as f64;
                acc + (w as f64) * diff * diff
            });
        if sse < best_sse {
            best_sse = sse;
            best_sb = sb;
        }
    }
    best_sb
}

fn select_nvfp4_scale_weighted(group: &[f32], weights: &[f32], amax: f32, scale_2: f32) -> u8 {
    let bs_amax = f32_to_fp8_e4m3(((amax / FP4_E2M1_MAX) / scale_2).min(FP8_E4M3_MAX));
    if amax <= 0.0 || bs_amax == 0 {
        return bs_amax;
    }
    let (lo, hi) = (
        bs_amax.saturating_sub(6).max(1),
        bs_amax.saturating_add(1).min(126),
    );
    let (mut best_bs, mut best_sse) = (bs_amax, f64::INFINITY);
    for cand in lo..=hi {
        let eff_scale = scale_2 * fp8_e4m3_to_f32(cand);
        if eff_scale <= 0.0 || !eff_scale.is_finite() {
            continue;
        }
        let inv_s = 1.0f32 / eff_scale;
        let sse = group
            .iter()
            .zip(weights.iter())
            .fold(0.0f64, |acc, (&v, &w)| {
                let q = f32_to_fp4_e2m1(v * inv_s);
                let diff = (v - FP4_E2M1_LUT[(q & 0x0F) as usize] * eff_scale) as f64;
                acc + (w as f64) * diff * diff
            });
        if sse < best_sse {
            best_sse = sse;
            best_bs = cand;
        }
    }
    best_bs
}

pub(crate) fn precompute_tile_factors(calib: &LayerCalibration) -> Vec<Option<Vec<f64>>> {
    let n_tiles = calib.n_tiles();
    if n_tiles >= 4 {
        (0..n_tiles)
            .into_par_iter()
            .map(|t| compute_gptq_cholesky_upper(&calib.normalized_tile_h(t), calib.tile_size))
            .collect()
    } else {
        (0..n_tiles)
            .map(|t| compute_gptq_cholesky_upper(&calib.normalized_tile_h(t), calib.tile_size))
            .collect()
    }
}

fn validate_shape(
    weights: &[f32],
    rows: usize,
    cols: usize,
    block: usize,
    label: &str,
) -> Result<()> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(block) {
        bail!("{label} requires rows > 0 and cols > 0 divisible by {block}, got ({rows}, {cols})");
    }
    if weights.len() != rows * cols {
        bail!(
            "{label} weight length mismatch: expected {}, got {}",
            rows * cols,
            weights.len()
        );
    }
    Ok(())
}

fn nvfp4_inv_scale(eff: f32) -> f32 {
    if eff > 0.0 && eff.is_finite() {
        1.0 / eff
    } else {
        0.0
    }
}

fn propagate_error(buf: &mut [f32], u_opt: Option<&[f64]>, tile: usize, col: usize, diff: f32) {
    let Some(u) = u_opt else { return };
    let u_diag = u[col * tile + col];
    if u_diag <= 1e-12 || !diff.is_finite() {
        return;
    }
    let err = diff / u_diag as f32;
    let max_step = 2.0 * diff.abs();
    for k in (col + 1)..tile {
        let delta = (err * (u[col * tile + k] as f32)).clamp(-max_step, max_step);
        buf[k] -= delta;
    }
}

fn quantize_mxfp8_row_awq(w_src: &[f32], w_dst: &mut [u8], s_dst: &mut [u8], imp: &[f32]) {
    for (sc, s_slot) in s_dst.iter_mut().enumerate() {
        let start = sc * 32;
        let group = &w_src[start..start + 32];
        let amax = group.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let sb = select_mxfp8_scale_weighted(group, &imp[start..start + 32], amax);
        let inv_s = 1.0 / e8m0_to_f32(sb);
        *s_slot = sb;
        for (dst, &v) in w_dst[start..start + 32].iter_mut().zip(group.iter()) {
            *dst = f32_to_fp8_e4m3(v * inv_s);
        }
    }
}

fn quantize_mxfp8_row_gptq(
    w_src: &[f32],
    w_dst: &mut [u8],
    s_dst: &mut [u8],
    imp: &[f32],
    factors: &[Option<Vec<f64>>],
    tile: usize,
) {
    let mut buf = vec![0.0f32; tile];
    let groups = tile / 32;
    for (ti, u_opt) in factors.iter().enumerate() {
        let c0 = ti * tile;
        buf.copy_from_slice(&w_src[c0..c0 + tile]);
        for g in 0..groups {
            let gs = g * 32;
            let amax = buf[gs..gs + 32].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let sb =
                select_mxfp8_scale_weighted(&buf[gs..gs + 32], &imp[c0 + gs..c0 + gs + 32], amax);
            let s = e8m0_to_f32(sb);
            let inv_s = 1.0 / s;
            s_dst[(c0 + gs) / 32] = sb;
            for j in 0..32 {
                let col = gs + j;
                let orig = buf[col];
                let q = f32_to_fp8_e4m3(orig * inv_s);
                w_dst[c0 + col] = q;
                propagate_error(
                    &mut buf,
                    u_opt.as_deref(),
                    tile,
                    col,
                    orig - fp8_e4m3_to_f32(q) * s,
                );
            }
        }
    }
}

fn quantize_nvfp4_row_awq(
    w_src: &[f32],
    w_dst: &mut [u8],
    s_dst: &mut [u8],
    imp: &[f32],
    scale_2: f32,
) {
    for (sc, s_slot) in s_dst.iter_mut().enumerate() {
        let start = sc * 16;
        let group = &w_src[start..start + 16];
        let amax = group.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let bs = select_nvfp4_scale_weighted(group, &imp[start..start + 16], amax, scale_2);
        let inv_s = nvfp4_inv_scale(scale_2 * fp8_e4m3_to_f32(bs));
        *s_slot = bs;
        let p_start = sc * 8;
        for k in 0..8 {
            let hi = f32_to_fp4_e2m1(group[2 * k] * inv_s) & 0x0F;
            let lo = f32_to_fp4_e2m1(group[2 * k + 1] * inv_s) & 0x0F;
            w_dst[p_start + k] = (hi << 4) | lo;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn quantize_nvfp4_row_gptq(
    w_src: &[f32],
    w_dst: &mut [u8],
    s_dst: &mut [u8],
    imp: &[f32],
    scale_2: f32,
    factors: &[Option<Vec<f64>>],
    tile: usize,
) {
    let mut buf = vec![0.0f32; tile];
    let mut codes = [0u8; 16];
    let groups = tile / 16;
    for (ti, u_opt) in factors.iter().enumerate() {
        let c0 = ti * tile;
        buf.copy_from_slice(&w_src[c0..c0 + tile]);
        for g in 0..groups {
            let gs = g * 16;
            let amax = buf[gs..gs + 16].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let bs = select_nvfp4_scale_weighted(
                &buf[gs..gs + 16],
                &imp[c0 + gs..c0 + gs + 16],
                amax,
                scale_2,
            );
            let eff = scale_2 * fp8_e4m3_to_f32(bs);
            let inv_s = nvfp4_inv_scale(eff);
            s_dst[(c0 + gs) / 16] = bs;
            for (j, code_slot) in codes.iter_mut().enumerate() {
                let col = gs + j;
                let orig = buf[col];
                let q = f32_to_fp4_e2m1(orig * inv_s) & 0x0F;
                *code_slot = q;
                propagate_error(
                    &mut buf,
                    u_opt.as_deref(),
                    tile,
                    col,
                    orig - FP4_E2M1_LUT[q as usize] * eff,
                );
            }
            let p_start = (c0 + gs) / 2;
            for k in 0..8 {
                w_dst[p_start + k] = (codes[2 * k] << 4) | codes[2 * k + 1];
            }
        }
    }
}

fn fallback_cal(cal: ScaleCalibration) -> ScaleCalibration {
    if cal == ScaleCalibration::Amax {
        ScaleCalibration::Amax
    } else {
        ScaleCalibration::MseSearch
    }
}

/// Quantize a row-major `[rows, cols]` `f32` weight matrix to MXFP8 with optional activation calibration.
pub fn quantize_mxfp8_f32_calibrated(
    weights: &[f32],
    rows: usize,
    cols: usize,
    cal: ScaleCalibration,
    calib: Option<&LayerCalibration>,
) -> Result<Mxfp8QuantizedWeight> {
    let (Some(c), true) = (
        calib.filter(|c| c.in_features == cols && c.n_samples > 0),
        matches!(cal, ScaleCalibration::AwqMse | ScaleCalibration::Gptq),
    ) else {
        return quantize_mxfp8_f32_with_calibration(weights, rows, cols, fallback_cal(cal));
    };
    validate_shape(weights, rows, cols, 32, "MXFP8")?;
    let imp = tempered_channel_importance(c);
    let factors = if cal == ScaleCalibration::Gptq
        && c.tile_size > 0
        && c.tile_size.is_multiple_of(32)
        && c.n_samples >= (4 * c.tile_size) as u64
    {
        precompute_tile_factors(c)
    } else {
        Vec::new()
    };
    let (tile, scale_cols) = (c.tile_size, cols / 32);
    let (mut weight, mut raw_scales) = (vec![0u8; rows * cols], vec![0u8; rows * scale_cols]);
    let bufs = RowBufs {
        w_out: &mut weight,
        w_stride: cols,
        s_out: &mut raw_scales,
        s_stride: scale_cols,
    };
    parallel_quant_rows(weights, rows, cols, bufs, |w_src, w_dst, s_dst| {
        if factors.is_empty() {
            quantize_mxfp8_row_awq(w_src, w_dst, s_dst, &imp);
        } else {
            quantize_mxfp8_row_gptq(w_src, w_dst, s_dst, &imp, &factors, tile);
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

/// Quantize a row-major `[rows, cols]` `f32` weight matrix to NVFP4 with optional activation calibration.
pub fn quantize_nvfp4_f32_calibrated(
    weights: &[f32],
    rows: usize,
    cols: usize,
    cal: ScaleCalibration,
    calib: Option<&LayerCalibration>,
) -> Result<Nvfp4QuantizedWeight> {
    let (Some(c), true) = (
        calib.filter(|c| c.in_features == cols && c.n_samples > 0),
        matches!(cal, ScaleCalibration::AwqMse | ScaleCalibration::Gptq),
    ) else {
        return quantize_nvfp4_f32_with_calibration(weights, rows, cols, fallback_cal(cal));
    };
    validate_shape(weights, rows, cols, 16, "NVFP4")?;
    let global_amax = weights
        .iter()
        .filter(|v| v.is_finite())
        .fold(0.0f32, |m, &v| m.max(v.abs()));
    let scale_2 = (global_amax / (FP8_E4M3_MAX * FP4_E2M1_MAX)).max(1e-12);
    let imp = tempered_channel_importance(c);
    let factors = if cal == ScaleCalibration::Gptq
        && c.tile_size > 0
        && c.tile_size.is_multiple_of(16)
        && c.n_samples >= (4 * c.tile_size) as u64
    {
        precompute_tile_factors(c)
    } else {
        Vec::new()
    };
    let (tile, packed_cols, scale_cols) = (c.tile_size, cols / 2, cols / 16);
    let (mut weight, mut raw_scales) =
        (vec![0u8; rows * packed_cols], vec![0u8; rows * scale_cols]);
    let bufs = RowBufs {
        w_out: &mut weight,
        w_stride: packed_cols,
        s_out: &mut raw_scales,
        s_stride: scale_cols,
    };
    parallel_quant_rows(weights, rows, cols, bufs, |w_src, w_dst, s_dst| {
        if factors.is_empty() {
            quantize_nvfp4_row_awq(w_src, w_dst, s_dst, &imp, scale_2);
        } else {
            quantize_nvfp4_row_gptq(w_src, w_dst, s_dst, &imp, scale_2, &factors, tile);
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
