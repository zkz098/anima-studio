use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use safetensors::Dtype as StDtype;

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
#[allow(clippy::too_many_arguments)]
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

pub(super) fn st_dtype_to_candle(dt: StDtype) -> Option<DType> {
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

pub(super) fn view_to_tensor(
    view: &safetensors::tensor::TensorView<'_>,
    device: &Device,
    target_dtype: DType,
) -> Result<Tensor> {
    let dt = st_dtype_to_candle(view.dtype())
        .with_context(|| format!("unsupported safetensors dtype {:?}", view.dtype()))?;
    let t = Tensor::from_raw_buffer(view.data(), dt, view.shape(), device)?;
    if dt.is_float() && dt != target_dtype {
        Ok(t.to_dtype(target_dtype)?)
    } else {
        Ok(t)
    }
}
