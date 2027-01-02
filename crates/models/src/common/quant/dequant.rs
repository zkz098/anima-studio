use anyhow::{Result, bail};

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

/// Exact OCP FP8 E4M3FN encoder using binary search over ascending finite codes.
pub fn f32_to_fp8_e4m3(v: f32) -> u8 {
    if v == 0.0 || v.is_nan() {
        return 0;
    }
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0x00u8 };
    let a = v.abs().min(448.0);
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

/// Encode a group `amax` into an OCP E8M0 exponent-only scale byte (matching `bw_common.cuh`).
pub fn f32_to_e8m0_scale(amax: f32) -> u8 {
    if amax <= 0.0 || !amax.is_finite() {
        return 127;
    }
    let ratio = amax * (1.0f32 / 448.0f32);
    let bits = ratio.to_bits();
    let mut exp_val = ((bits >> 23) & 0xFF) as i32;
    if (bits & 0x007F_FFFF) != 0 {
        exp_val += 1;
    }
    exp_val.clamp(1, 254) as u8
}

/// Encode a scalar into a 4-bit OCP FP4 E2M1 code (IEEE round-to-nearest-even).
pub fn f32_to_fp4_e2m1(v: f32) -> u8 {
    if v.is_nan() {
        return 0;
    }
    let a = v.abs();
    let mag = if a <= 0.25 {
        0u8
    } else if a < 0.75 {
        1u8
    } else if a <= 1.25 {
        2u8
    } else if a < 1.75 {
        3u8
    } else if a <= 2.5 {
        4u8
    } else if a < 3.5 {
        5u8
    } else if a <= 5.0 {
        6u8
    } else {
        7u8
    };
    if v.is_sign_negative() && mag != 0 {
        0x08 | mag
    } else {
        mag
    }
}

/// Forward ComfyUI `comfy/float.py::to_blocked` (cuBLAS 128×4 block-scaling swizzle).
pub fn to_blocked(input: &[u8], rows: usize, cols: usize) -> Vec<u8> {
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

/// Inverse of ComfyUI `comfy/float.py::to_blocked` (cuBLAS 128×4 block-scaling swizzle).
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

/// Dequantize a ComfyUI MXFP8 linear weight into row-major F32 `[rows * cols]`.
pub fn dequantize_mxfp8_f32(
    weight_bytes: &[u8],
    scale_bytes: &[u8],
    rows: usize,
    cols: usize,
    is_blocked: bool,
) -> Result<Vec<f32>> {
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
    Ok(out)
}

/// Dequantize a ComfyUI NVFP4 linear weight into row-major F32 `[rows * cols]`.
pub fn dequantize_nvfp4_f32(
    weight_bytes: &[u8],
    scale_bytes: &[u8],
    scale_2: f32,
    rows: usize,
    cols: usize,
    is_blocked: bool,
) -> Result<Vec<f32>> {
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
            let p_start = sc_idx * 8;
            for &pb in &w_row[p_start..p_start + 8] {
                let hi = ((pb >> 4) & 0x0F) as usize;
                let lo = (pb & 0x0F) as usize;
                out.push(FP4_E2M1_LUT[hi] * s);
                out.push(FP4_E2M1_LUT[lo] * s);
            }
        }
    }
    Ok(out)
}
