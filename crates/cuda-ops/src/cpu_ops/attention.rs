use anima_tensor::{DType, Result, Tensor};
use rayon::prelude::*;

use super::{bf16_bytes_from_f32, read_bf16_as_f32, tensor_from_cpu_bytes};

const TILE_Q: usize = 64;
const TILE_K: usize = 64;

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Scores one K/V tile and folds it into the running online-softmax accumulator.
#[allow(clippy::too_many_arguments)]
fn sdpa_k_tile(
    q_row: &[f32],
    k_vals: &[f32],
    v_vals: &[f32],
    scores: &mut [f32; TILE_K],
    acc: &mut [f32],
    m_i: &mut f32,
    l_i: &mut f32,
    k0: usize,
    klen: usize,
    k_stride: usize,
    k_base: usize,
    v_stride: usize,
    v_base: usize,
    scale: f32,
) {
    let d = q_row.len();
    let mut m_tile = f32::NEG_INFINITY;
    for (ki_local, sc_slot) in scores[..klen].iter_mut().enumerate() {
        let k_off = k_base + (k0 + ki_local) * k_stride;
        let s = dot_f32(q_row, &k_vals[k_off..k_off + d]) * scale;
        *sc_slot = s;
        m_tile = m_tile.max(s);
    }
    let m_new = m_i.max(m_tile);
    let alpha = if m_i.is_finite() {
        (*m_i - m_new).exp()
    } else {
        0.0
    };
    if alpha != 1.0 {
        for a in acc.iter_mut() {
            *a *= alpha;
        }
    }
    let mut l_tile = 0.0f32;
    for (ki_local, &s) in scores[..klen].iter().enumerate() {
        let p = (s - m_new).exp();
        l_tile += p;
        let v_off = v_base + (k0 + ki_local) * v_stride;
        for (a, &vv) in acc.iter_mut().zip(&v_vals[v_off..v_off + d]) {
            *a += p * vv;
        }
    }
    *l_i = *l_i * alpha + l_tile;
    *m_i = m_new;
}

/// Computes online-softmax SDPA output for a single query row `qi`.
#[allow(clippy::too_many_arguments)]
fn sdpa_query_row(
    q_row: &[f32],
    k_vals: &[f32],
    v_vals: &[f32],
    o_row: &mut [f32],
    scores: &mut [f32; TILE_K],
    acc: &mut [f32],
    max_k: usize,
    k_stride: usize,
    k_base: usize,
    v_stride: usize,
    v_base: usize,
    scale: f32,
) {
    acc.fill(0.0);
    let mut m_i = f32::NEG_INFINITY;
    let mut l_i = 0.0f32;
    for k0 in (0..max_k).step_by(TILE_K) {
        let klen = (k0 + TILE_K).min(max_k) - k0;
        sdpa_k_tile(
            q_row, k_vals, v_vals, scores, acc, &mut m_i, &mut l_i, k0, klen, k_stride, k_base,
            v_stride, v_base, scale,
        );
    }
    let inv_l = if l_i > 0.0 { 1.0 / l_i } else { 0.0 };
    for (dst, &a) in o_row.iter_mut().zip(acc.iter()) {
        *dst = a * inv_l;
    }
}

/// Tiled FlashAttention-style online-softmax SDPA for one `(b, h)` head.
/// Accessors return the starting offset in `q_vals`, `k_vals`, `v_vals`, `o_vals` for token `t`.
#[allow(clippy::too_many_arguments)]
fn sdpa_head_tiled(
    q_vals: &[f32],
    k_vals: &[f32],
    v_vals: &[f32],
    o_head: &mut [f32],
    sq: usize,
    sk: usize,
    d: usize,
    q_stride: usize,
    q_base: usize,
    k_stride: usize,
    k_base: usize,
    v_stride: usize,
    v_base: usize,
    o_stride: usize,
    scale: f32,
    is_causal: bool,
) {
    let mut scores = [0.0f32; TILE_K];
    let mut acc = vec![0.0f32; d];

    for q0 in (0..sq).step_by(TILE_Q) {
        let q1 = (q0 + TILE_Q).min(sq);
        for qi in q0..q1 {
            let q_off = q_base + qi * q_stride;
            let o_off = qi * o_stride;
            let max_k = if is_causal { (qi + 1).min(sk) } else { sk };
            sdpa_query_row(
                &q_vals[q_off..q_off + d],
                k_vals,
                v_vals,
                &mut o_head[o_off..o_off + d],
                &mut scores,
                &mut acc,
                max_k,
                k_stride,
                k_base,
                v_stride,
                v_base,
                scale,
            );
        }
    }
}

/// CPU BHSD FlashAttention: Q `[B, H, Sq, D]`, K/V `[B, H, Sk, D]`.
pub(crate) fn flash_attn_bf16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    let (b, h, sq, d) = q.dims4()?;
    let (_, _, sk, _) = k.dims4()?;
    let q_vals = read_bf16_as_f32(q)?;
    let k_vals = read_bf16_as_f32(k)?;
    let v_vals = read_bf16_as_f32(v)?;
    let mut out_vals = vec![0.0f32; b * h * sq * d];
    let q_head_elems = sq * d;
    let kv_head_elems = sk * d;

    out_vals
        .par_chunks_exact_mut(q_head_elems)
        .enumerate()
        .for_each(|(bh, o_head)| {
            sdpa_head_tiled(
                &q_vals,
                &k_vals,
                &v_vals,
                o_head,
                sq,
                sk,
                d,
                d,
                bh * q_head_elems,
                d,
                bh * kv_head_elems,
                d,
                bh * kv_head_elems,
                d,
                scale,
                is_causal,
            );
        });

    Ok(tensor_from_cpu_bytes(
        bf16_bytes_from_f32(&out_vals),
        (b, h, sq, d),
        DType::BF16,
    ))
}

/// CPU BSHD attention with GQA (`h % h_k == 0`) and optional strided V.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attn_bshd_bf16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    v_row_stride: usize,
    v_col_offset: usize,
    sm_scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    let (b, sq, h, d) = q.dims4()?;
    let (_, sk, h_k, _) = k.dims4()?;
    let q_vals = read_bf16_as_f32(q)?;
    let k_vals = read_bf16_as_f32(k)?;
    let v_vals = read_bf16_as_f32(v)?;
    let mut out_vals = vec![0.0f32; b * sq * h * d];
    let group_size = h / h_k;

    let q_row_stride = h * d;
    let k_row_stride = h_k * d;
    let o_row_stride = h * d;
    let total_bh = b * h;
    let mut head_outs: Vec<Vec<f32>> = (0..total_bh).map(|_| vec![0.0f32; sq * d]).collect();

    head_outs
        .par_iter_mut()
        .enumerate()
        .for_each(|(bh, o_buf)| {
            let bi = bh / h;
            let hi = bh % h;
            let hki = hi / group_size;
            let q_base = bi * sq * q_row_stride + hi * d;
            let k_base = bi * sk * k_row_stride + hki * d;
            let v_base = bi * sk * v_row_stride + v_col_offset + hki * d;
            sdpa_head_tiled(
                &q_vals,
                &k_vals,
                &v_vals,
                o_buf,
                sq,
                sk,
                d,
                q_row_stride,
                q_base,
                k_row_stride,
                k_base,
                v_row_stride,
                v_base,
                d,
                sm_scale,
                is_causal,
            );
        });

    for (bh, o_buf) in head_outs.into_iter().enumerate() {
        let bi = bh / h;
        let hi = bh % h;
        for si in 0..sq {
            let dst = (bi * sq + si) * o_row_stride + hi * d;
            let src = si * d;
            out_vals[dst..dst + d].copy_from_slice(&o_buf[src..src + d]);
        }
    }

    Ok(tensor_from_cpu_bytes(
        bf16_bytes_from_f32(&out_vals),
        (b, sq, h, d),
        DType::BF16,
    ))
}

/// CPU packed QKV RMSNorm + 3D split-half RoPE + BSHD attention.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sage2pp_qkv_rope_bshd_bf16(
    qkv: &Tensor,
    q_norm_w: &Tensor,
    k_norm_w: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    h: usize,
    d: usize,
    eps: f32,
    sm_scale: f32,
) -> Result<Tensor> {
    let (b, s, qkv_dim) = qkv.dims3()?;
    let qkv_vals = read_bf16_as_f32(qkv)?;
    let qnw = read_bf16_as_f32(q_norm_w)?;
    let knw = read_bf16_as_f32(k_norm_w)?;
    let cos_vals = read_bf16_as_f32(cos)?;
    let sin_vals = read_bf16_as_f32(sin)?;
    let inner = h * d;
    let half = d / 2;

    let mut q_buf = vec![0.0f32; b * s * h * d];
    let mut k_buf = vec![0.0f32; b * s * h * d];
    let mut v_buf = vec![0.0f32; b * s * h * d];

    for bi in 0..b {
        for si in 0..s {
            let row_off = (bi * s + si) * qkv_dim;
            let cs_off = si * d;
            for hi in 0..h {
                let q_src = &qkv_vals[row_off + hi * d..row_off + (hi + 1) * d];
                let k_src = &qkv_vals[row_off + inner + hi * d..row_off + inner + (hi + 1) * d];
                let v_src =
                    &qkv_vals[row_off + 2 * inner + hi * d..row_off + 2 * inner + (hi + 1) * d];
                let out_off = ((bi * s + si) * h + hi) * d;

                let q_inv = (q_src.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps)
                    .sqrt()
                    .recip();
                let k_inv = (k_src.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps)
                    .sqrt()
                    .recip();

                for j in 0..half {
                    let q0 = q_src[j] * q_inv * qnw[j];
                    let q1 = q_src[j + half] * q_inv * qnw[j + half];
                    let k0 = k_src[j] * k_inv * knw[j];
                    let k1 = k_src[j + half] * k_inv * knw[j + half];
                    let c0 = cos_vals[cs_off + j];
                    let s0 = sin_vals[cs_off + j];
                    q_buf[out_off + j] = q0 * c0 - q1 * s0;
                    q_buf[out_off + j + half] = q1 * c0 + q0 * s0;
                    k_buf[out_off + j] = k0 * c0 - k1 * s0;
                    k_buf[out_off + j + half] = k1 * c0 + k0 * s0;
                }
                v_buf[out_off..out_off + d].copy_from_slice(v_src);
            }
        }
    }

    let q_t = tensor_from_cpu_bytes(bf16_bytes_from_f32(&q_buf), (b, s, h, d), DType::BF16);
    let k_t = tensor_from_cpu_bytes(bf16_bytes_from_f32(&k_buf), (b, s, h, d), DType::BF16);
    let v_t = tensor_from_cpu_bytes(bf16_bytes_from_f32(&v_buf), (b, s, h, d), DType::BF16);
    attn_bshd_bf16(&q_t, &k_t, &v_t, inner, 0, sm_scale, false)
}
