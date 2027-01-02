use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::RmsNorm;

pub(super) const EPS: f64 = 1e-6;
const ROPE_THETA: f64 = 10000.0;

/// Soft-capped gated activation from `comfy/ldm/moss_image/model.py`:
/// `(4.0 * tanh(gate / 4.0) * sigmoid(gate)) * (25.0 * tanh(hidden / 25.0))`.
pub(super) fn situ(hidden: &Tensor, gate: &Tensor) -> Result<Tensor> {
    let dt = hidden.dtype();
    let h = hidden.to_dtype(DType::F32)?;
    let g = gate.to_dtype(DType::F32)?;
    let g_sig = candle_nn::ops::sigmoid(&g)?;
    let g_cap = (((g * 0.25)?.tanh()? * 4.0)? * g_sig)?;
    let h_cap = ((h * 0.04)?.tanh()? * 25.0)?;
    Ok((g_cap * h_cap)?.to_dtype(dt)?)
}

pub(super) fn rms_norm_weight(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let dt = x.dtype();
    let x32 = x.to_dtype(DType::F32)?;
    let w32 = weight.to_dtype(DType::F32)?;
    let mean_sq = x32.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let inv_rms = (mean_sq + eps)?.sqrt()?.recip()?;
    let y = x32.broadcast_mul(&inv_rms)?.broadcast_mul(&w32)?;
    Ok(y.to_dtype(dt)?)
}

pub(super) fn modulated_rms_norm(
    x: &Tensor,
    norm: &RmsNorm,
    scale: &Tensor,
    shift: &Tensor,
) -> Result<Tensor> {
    let normed = rms_norm_weight(x, norm.weight(), EPS)?;
    let one_plus_scale = (scale + 1.0)?;
    Ok(normed
        .broadcast_mul(&one_plus_scale)?
        .broadcast_add(shift)?)
}

/// Flux-style sinusoidal timestep embedding (`time_factor = 1000.0`, `max_period = 10000.0`).
pub(super) fn timestep_embedding(t: &Tensor, dim: usize, out_dtype: DType) -> Result<Tensor> {
    let t_vec = t.to_dtype(DType::F32)?.flatten_all()?;
    let t_scaled = (t_vec * 1000.0)?;
    let half = dim / 2;
    let log_max = (10000.0f64).ln();
    let freqs: Vec<f32> = (0..half)
        .map(|i| (-log_max * (i as f64 / half as f64)).exp() as f32)
        .collect();
    let freqs_t = Tensor::from_vec(freqs, (1, half), t.device())?;
    let args = t_scaled.unsqueeze(1)?.broadcast_mul(&freqs_t)?;
    let emb = Tensor::cat(&[&args.cos()?, &args.sin()?], 1)?;
    Ok(emb.to_dtype(out_dtype)?)
}

/// Compute 4-axis `(r, f, h, w)` split-half RoPE tables `(cos, sin)` of shape `[1, N, 1, head_dim/2]`.
pub(super) fn compute_moss_rope(
    h: usize,
    w: usize,
    text_len: usize,
    head_dim: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let axis_dim = head_dim / 4;
    let half_axis = axis_dim / 2;
    let img_len = h * w;
    let total_len = img_len + text_len;

    // Build frequency inverse table in F64 (matching comfy/ldm/flux/math.py).
    let mut inv_freq = Vec::with_capacity(half_axis);
    for i in 0..half_axis {
        let scale = (2 * i) as f64 / axis_dim as f64;
        inv_freq.push(1.0 / ROPE_THETA.powf(scale));
    }

    let half_head = head_dim / 2;
    let mut cos_buf = vec![0.0f32; total_len * half_head];
    let mut sin_buf = vec![0.0f32; total_len * half_head];

    let h_center = (h.saturating_sub(1)) as f64 * 0.5;
    let w_center = (w.saturating_sub(1)) as f64 * 0.5;

    for tok in 0..total_len {
        let (r_pos, f_pos, h_pos, w_pos) = if tok < img_len {
            let iy = tok / w;
            let ix = tok % w;
            (
                0.0f64,
                text_len as f64,
                iy as f64 - h_center,
                ix as f64 - w_center,
            )
        } else {
            (0.0f64, (tok - img_len) as f64, 0.0f64, 0.0f64)
        };
        let coords = [r_pos, f_pos, h_pos, w_pos];
        let row_off = tok * half_head;
        for (ax, &pos) in coords.iter().enumerate() {
            let ax_off = row_off + ax * half_axis;
            for (k, &w_k) in inv_freq.iter().enumerate() {
                let angle = pos * w_k;
                cos_buf[ax_off + k] = angle.cos() as f32;
                sin_buf[ax_off + k] = angle.sin() as f32;
            }
        }
    }

    let cos = Tensor::from_vec(cos_buf, (1, total_len, 1, half_head), device)?;
    let sin = Tensor::from_vec(sin_buf, (1, total_len, 1, half_head), device)?;
    Ok((cos, sin))
}

/// Apply split-half RoPE matching `rope_split_half` in `comfy/ldm/moss_image/model.py`:
/// `x` is `[B, N, H, D]`, `cos`/`sin` are `[1, N, 1, D/2]`.
pub(super) fn apply_rope_split_half(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let dt = x.dtype();
    let (b, n, h, d) = x.dims4()?;
    let half = d / 2;
    let x32 = x.to_dtype(DType::F32)?;
    let x1 = x32.narrow(3, 0, half)?;
    let x2 = x32.narrow(3, half, half)?;
    let y1 = x1
        .broadcast_mul(cos)?
        .broadcast_sub(&x2.broadcast_mul(sin)?)?;
    let y2 = x1
        .broadcast_mul(sin)?
        .broadcast_add(&x2.broadcast_mul(cos)?)?;
    Ok(Tensor::cat(&[&y1, &y2], 3)?
        .reshape((b, n, h, d))?
        .to_dtype(dt)?)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_moss_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    q_norm: &RmsNorm,
    k_norm: &RmsNorm,
    cos: &Tensor,
    sin: &Tensor,
    num_heads: usize,
) -> Result<Tensor> {
    let (b, n, dim) = q.dims3()?;
    let head_dim = dim / num_heads;
    let q4 = q.reshape((b, n, num_heads, head_dim))?;
    let k4 = k.reshape((b, n, num_heads, head_dim))?;
    let v4 = v.reshape((b, n, num_heads, head_dim))?;

    let q_n = rms_norm_weight(&q4, q_norm.weight(), EPS)?;
    let k_n = rms_norm_weight(&k4, k_norm.weight(), EPS)?;
    let q_r = apply_rope_split_half(&q_n, cos, sin)?;
    let k_r = apply_rope_split_half(&k_n, cos, sin)?;

    let scale = 1.0f32 / (head_dim as f32).sqrt();

    #[cfg(feature = "cuda")]
    if q_r.device().is_cuda()
        && q_r.dtype() == DType::BF16
        && head_dim == 128
        && anima_cuda_ops::cuda_available()
    {
        let q_bh = q_r.permute([0, 2, 1, 3])?.contiguous()?;
        let k_bh = k_r.permute([0, 2, 1, 3])?.contiguous()?;
        let v_bh = v4.permute([0, 2, 1, 3])?.contiguous()?;
        let out_bh = anima_cuda_ops::flash_attn_bf16(&q_bh, &k_bh, &v_bh, scale, false)?;
        return Ok(out_bh
            .permute([0, 2, 1, 3])?
            .contiguous()?
            .reshape((b, n, dim))?);
    }

    let q_bh = q_r
        .permute([0, 2, 1, 3])?
        .to_dtype(DType::F32)?
        .contiguous()?;
    let k_bh = k_r
        .permute([0, 2, 1, 3])?
        .to_dtype(DType::F32)?
        .contiguous()?;
    let v_bh = v4
        .permute([0, 2, 1, 3])?
        .to_dtype(DType::F32)?
        .contiguous()?;
    let scores = (q_bh.matmul(&k_bh.t()?)? * (scale as f64))?;
    let probs = candle_nn::ops::softmax_last_dim(&scores)?;
    let out = probs
        .matmul(&v_bh)?
        .permute([0, 2, 1, 3])?
        .contiguous()?
        .reshape((b, n, dim))?
        .to_dtype(q.dtype())?;
    Ok(out)
}
