use anima_tensor::{DType, Device, Tensor};
use anyhow::{Result, bail};

/// Zero-Candle multi-axis `EmbedND` rotary table generator matching `crate::common::rope::embed_nd_rope`.
///
/// `ids_flat` has length `batch * seq_len * axes_dims.len()`.
/// Returns `(cos, sin)` each shaped `[batch, 1, seq_len, total_dim / 2]` in `F32`.
pub fn native_embed_nd_rope(
    ids_flat: &[f32],
    batch: usize,
    seq_len: usize,
    axes_dims: &[usize],
    theta: f64,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let n_axes = axes_dims.len();
    let expected = batch * seq_len * n_axes;
    if ids_flat.len() != expected {
        bail!(
            "native_embed_nd_rope len mismatch: got {}, expected {expected} (B={batch}, S={seq_len}, A={n_axes})",
            ids_flat.len()
        );
    }

    let omegas: Vec<Vec<f32>> = axes_dims
        .iter()
        .map(|&dim| {
            let half = dim / 2;
            (0..half)
                .map(|k| (1.0 / theta.powf((2 * k) as f64 / dim as f64)) as f32)
                .collect()
        })
        .collect();
    let total_half: usize = omegas.iter().map(Vec::len).sum();

    let mut cos_vals = Vec::with_capacity(batch * seq_len * total_half);
    let mut sin_vals = Vec::with_capacity(batch * seq_len * total_half);
    for b in 0..batch {
        for s in 0..seq_len {
            let base = (b * seq_len + s) * n_axes;
            for (a, omega) in omegas.iter().enumerate() {
                let pos = ids_flat[base + a];
                for &w in omega {
                    let ang = pos * w;
                    cos_vals.push(ang.cos());
                    sin_vals.push(ang.sin());
                }
            }
        }
    }

    let cos = Tensor::from_slice(&cos_vals, (batch, 1, seq_len, total_half), device)?;
    let sin = Tensor::from_slice(&sin_vals, (batch, 1, seq_len, total_half), device)?;
    Ok((cos, sin))
}

/// Zero-Candle sinusoidal timestep embedding matching `crate::flux3::flux_timestep_embedding`.
pub fn native_timestep_embedding(
    t_vals: &[f32],
    dim: usize,
    max_period: f64,
    time_factor: f64,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let half = dim / 2;
    let log_max = max_period.ln();
    let freqs: Vec<f32> = (0..half)
        .map(|i| (-(log_max * (i as f64) / (half as f64))).exp() as f32)
        .collect();
    let mut out = Vec::with_capacity(t_vals.len() * dim);
    for &tv in t_vals {
        let scaled = tv * (time_factor as f32);
        for &f in &freqs {
            out.push((scaled * f).cos());
        }
        for &f in &freqs {
            out.push((scaled * f).sin());
        }
        if !dim.is_multiple_of(2) {
            out.push(0.0);
        }
    }
    let t = Tensor::from_slice(&out, (t_vals.len(), dim), device)?;
    if dtype == DType::F32 {
        Ok(t)
    } else {
        Ok(t.to_dtype(dtype)?)
    }
}
