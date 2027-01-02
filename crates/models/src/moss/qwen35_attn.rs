use anyhow::Result;
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, Linear, VarBuilder};

use super::text_encoder::Qwen35Config;
use crate::common::{LinearLayer, NativeQuantWeights};

const CHUNK_SIZE: usize = 64;

/// RMSNorm supporting ComfyUI's `add=True` (`(1.0 + weight) * rms_norm(x)`) and `add=False`.
#[derive(Debug, Clone)]
pub(crate) struct Qwen35RmsNorm {
    weight: Tensor,
    eps: f64,
    add_one: bool,
}

impl Qwen35RmsNorm {
    pub(crate) fn new(weight: Tensor, eps: f64, add_one: bool) -> Self {
        Self {
            weight,
            eps,
            add_one,
        }
    }

    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        let x32 = x.to_dtype(DType::F32)?;
        let mut w32 = self.weight.to_dtype(DType::F32)?;
        if self.add_one {
            w32 = (w32 + 1.0)?;
        }
        let mean_sq = x32.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
        let inv_rms = (mean_sq + self.eps)?.sqrt()?.recip()?;
        Ok(x32
            .broadcast_mul(&inv_rms)?
            .broadcast_mul(&w32)?
            .to_dtype(dt)?)
    }

    pub(super) fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.weight = self.weight.to_device(dev)?;
        Ok(())
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.weight.elem_count() * self.weight.dtype().size_in_bytes()
    }

    pub(super) fn is_on_gpu(&self) -> bool {
        self.weight.device().is_cuda()
    }
}

fn softplus_f32(x: &Tensor) -> Result<Tensor> {
    // Numerically stable softplus: max(x, 0) + log(1 + exp(-|x|))
    let zero = x.zeros_like()?;
    let pos = x.maximum(&zero)?;
    let neg_abs = x.abs()?.neg()?;
    let tail = (neg_abs.exp()? + 1.0)?.log()?;
    Ok((pos + tail)?)
}

fn l2_normalize_last_dim_f32(x: &Tensor, eps: f64) -> Result<Tensor> {
    let norm = (x.sqr()?.sum_keepdim(candle_core::D::Minus1)? + eps)?.sqrt()?;
    Ok(x.broadcast_div(&norm)?)
}

fn build_tril_mask(n: usize, diagonal_offset: isize, dev: &Device) -> Result<Tensor> {
    let mut data = vec![0.0f32; n * n];
    for r in 0..n {
        for c in 0..n {
            if (c as isize) <= (r as isize) + diagonal_offset {
                data[r * n + c] = 1.0;
            }
        }
    }
    Ok(Tensor::from_vec(data, (n, n), dev)?)
}

fn repeat_interleave_heads(x: &Tensor, rep: usize) -> Result<Tensor> {
    if rep == 1 {
        return Ok(x.clone());
    }
    let (b, s, h, d) = x.dims4()?;
    Ok(x.unsqueeze(3)?
        .expand((b, s, h, rep, d))?
        .reshape((b, s, h * rep, d))?
        .contiguous()?)
}

/// Exact port of `torch_chunk_gated_delta_rule` in `comfy/text_encoders/qwen35.py`.
/// Inputs:
/// - `query`, `key`: `[B, S, H, K]`
/// - `value`: `[B, S, H, V]`
/// - `g`, `beta`: `[B, S, H]`
///
/// Returns `[B, S, H, V]` in `query.dtype()`.
pub fn chunk_gated_delta_rule(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    chunk_size: usize,
) -> Result<Tensor> {
    let initial_dtype = query.dtype();
    let dev = query.device();
    let (b, seq_len, h, k_dim) = key.dims4()?;
    let v_dim = value.dims()[3];

    let q_n = l2_normalize_last_dim_f32(&query.to_dtype(DType::F32)?, 1e-12)?;
    let k_n = l2_normalize_last_dim_f32(&key.to_dtype(DType::F32)?, 1e-12)?;
    let mut q = q_n.permute([0, 2, 1, 3])?.contiguous()?; // [B, H, S, K]
    let mut k = k_n.permute([0, 2, 1, 3])?.contiguous()?; // [B, H, S, K]
    let mut v = value
        .to_dtype(DType::F32)?
        .permute([0, 2, 1, 3])?
        .contiguous()?; // [B, H, S, V]
    let mut beta_bh = beta
        .to_dtype(DType::F32)?
        .permute([0, 2, 1])?
        .contiguous()?; // [B, H, S]
    let mut g_bh = g.to_dtype(DType::F32)?.permute([0, 2, 1])?.contiguous()?; // [B, H, S]

    let pad_size = (chunk_size - (seq_len % chunk_size)) % chunk_size;
    if pad_size > 0 {
        q = q.pad_with_zeros(2, 0, pad_size)?;
        k = k.pad_with_zeros(2, 0, pad_size)?;
        v = v.pad_with_zeros(2, 0, pad_size)?;
        beta_bh = beta_bh.pad_with_zeros(2, 0, pad_size)?;
        g_bh = g_bh.pad_with_zeros(2, 0, pad_size)?;
    }
    let total_len = seq_len + pad_size;
    let num_chunks = total_len / chunk_size;

    let scale = 1.0f64 / (k_dim as f64).sqrt();
    q = (q * scale)?;

    let beta_u = beta_bh.unsqueeze(3)?; // [B, H, T, 1]
    let v_beta = v.broadcast_mul(&beta_u)?;
    let k_beta = k.broadcast_mul(&beta_u)?;

    // Reshape into 3D batched chunks [BHC, cs, D] (candle CUDA matmul does not support rank-5 tensors)
    let bhc = b * h * num_chunks;
    let q_c = q.reshape((b, h, num_chunks, chunk_size, k_dim))?;
    let k_c = k.reshape((b, h, num_chunks, chunk_size, k_dim))?;
    let v_beta_3 = v_beta.reshape((bhc, chunk_size, v_dim))?.contiguous()?;
    let k_beta_3 = k_beta.reshape((bhc, chunk_size, k_dim))?.contiguous()?;
    let k_3 = k.reshape((bhc, chunk_size, k_dim))?.contiguous()?;
    let g_c_raw = g_bh.reshape((b, h, num_chunks, chunk_size))?;

    // Cumulative sum inside each chunk along last dim (via lower-triangular matmul)
    let tril0 = build_tril_mask(chunk_size, 0, dev)?; // [cs, cs]
    let tril_m1 = build_tril_mask(chunk_size, -1, dev)?; // strict lower tri [cs, cs]
    let eye = Tensor::eye(chunk_size, DType::F32, dev)?;

    // g_cum[bhc, i] = sum_{j<=i} g_c_raw[bhc, j]
    let tril0_t = tril0.t()?.contiguous()?;
    let g_cum_3 = g_c_raw
        .reshape((bhc, chunk_size))?
        .contiguous()?
        .matmul(&tril0_t)?; // [BHC, cs]
    let g_cum = g_cum_3.reshape((b, h, num_chunks, chunk_size))?;

    // decay_mask = tril(exp(tril(g_i - g_j)))
    let g_diff_3 = g_cum_3
        .unsqueeze(2)?
        .broadcast_sub(&g_cum_3.unsqueeze(1)?)?; // [BHC, cs, cs]
    let decay_mask_3 = g_diff_3
        .broadcast_mul(&tril0)?
        .exp()?
        .broadcast_mul(&tril0)?;
    let decay_mask = decay_mask_3.reshape((b, h, num_chunks, chunk_size, chunk_size))?;

    // Strict lower triangular: attn = -((k_beta @ k^T) * decay_mask) * tril_m1
    let mut attn_3 = k_beta_3
        .matmul(&k_3.t()?.contiguous()?)?
        .mul(&decay_mask_3)?
        .broadcast_mul(&tril_m1)?
        .neg()?;

    // Forward substitution: solve (I - attn)^{-1} row by row (matches Python loop)
    let mut resolved_rows: Vec<Tensor> = Vec::with_capacity(chunk_size);
    resolved_rows.push(attn_3.i((.., 0..1, ..))?.contiguous()?);
    for i in 1..chunk_size {
        let row_i = attn_3.i((.., i..i + 1, 0..i))?.contiguous()?; // [BHC, 1, i]
        let prev_mat = Tensor::cat(&resolved_rows[..i], 1)?; // [BHC, i, cs]
        let prev_sub = prev_mat.narrow(2, 0, i)?.contiguous()?; // [BHC, i, i]
        let update = row_i.matmul(&prev_sub)?; // [BHC, 1, i]
        let new_prefix = (row_i + update)?;
        let tail = attn_3.i((.., i..i + 1, i..chunk_size))?.contiguous()?;
        resolved_rows.push(Tensor::cat(&[&new_prefix, &tail], 2)?.contiguous()?);
    }
    attn_3 = Tensor::cat(&resolved_rows, 1)?
        .broadcast_add(&eye)?
        .contiguous()?;

    let value_c = attn_3
        .matmul(&v_beta_3)?
        .reshape((b, h, num_chunks, chunk_size, v_dim))?;
    let k_cumdecay = attn_3
        .matmul(
            &k_beta_3
                .broadcast_mul(&g_cum_3.exp()?.unsqueeze(2)?)?
                .contiguous()?,
        )?
        .reshape((b, h, num_chunks, chunk_size, k_dim))?;

    let mut state = Tensor::zeros((b, h, k_dim, v_dim), DType::F32, dev)?;
    let mut out_chunks: Vec<Tensor> = Vec::with_capacity(num_chunks);

    for i in 0..num_chunks {
        let q_i = q_c.i((.., .., i, .., ..))?.contiguous()?; // [B, H, cs, K]
        let k_i = k_c.i((.., .., i, .., ..))?.contiguous()?; // [B, H, cs, K]
        let v_i = value_c.i((.., .., i, .., ..))?.contiguous()?; // [B, H, cs, V]
        let d_i = decay_mask.i((.., .., i, .., ..))?.contiguous()?; // [B, H, cs, cs]
        let kc_i = k_cumdecay.i((.., .., i, .., ..))?.contiguous()?; // [B, H, cs, K]
        let g_i = g_cum.i((.., .., i, ..))?.contiguous()?; // [B, H, cs]

        let attn_intra = q_i.matmul(&k_i.t()?.contiguous()?)?.mul(&d_i)?; // already lower-tri because d_i is tril0
        let v_prime = kc_i.matmul(&state)?; // [B, H, cs, V]
        let v_new = (&v_i - &v_prime)?.contiguous()?;
        let attn_inter = q_i
            .broadcast_mul(&g_i.exp()?.unsqueeze(3)?)?
            .contiguous()?
            .matmul(&state)?;
        let out_i = (attn_inter + attn_intra.matmul(&v_new)?)?;
        out_chunks.push(out_i);

        let g_last = g_i.narrow(2, chunk_size - 1, 1)?; // [B, H, 1]
        let state_decay = g_last.exp()?.unsqueeze(3)?; // [B, H, 1, 1]
        let k_decay = g_last.broadcast_sub(&g_i)?.exp()?.unsqueeze(3)?; // [B, H, cs, 1]
        let k_scaled = k_i.broadcast_mul(&k_decay)?.t()?.contiguous()?; // [B, H, K, cs]
        state = (state.broadcast_mul(&state_decay)? + k_scaled.matmul(&v_new)?)?.contiguous()?;
    }

    let out = Tensor::stack(&out_chunks, 2)? // [B, H, C, cs, V]
        .reshape((b, h, total_len, v_dim))?
        .narrow(2, 0, seq_len)?
        .permute([0, 2, 1, 3])?
        .contiguous()?
        .to_dtype(initial_dtype)?;
    Ok(out)
}

pub(super) fn load_linear_layer(
    vb: VarBuilder,
    in_dim: usize,
    out_dim: usize,
    quant: Option<&NativeQuantWeights>,
    full_key: &str,
) -> Result<LinearLayer> {
    if let Some(q) = quant
        && let Some(layer) = q.layers.get(full_key)
    {
        return Ok(layer.clone());
    }
    let w = vb.get((out_dim, in_dim), "weight")?;
    let b = vb.get(out_dim, "bias").ok();
    Ok(LinearLayer::Dense(Linear::new(w, b)))
}

#[derive(Debug, Clone)]
pub(crate) struct GatedDeltaNet {
    num_key_heads: usize,
    num_value_heads: usize,
    key_head_dim: usize,
    value_head_dim: usize,
    key_dim: usize,
    value_dim: usize,
    in_proj_qkv: LinearLayer,
    in_proj_z: LinearLayer,
    in_proj_b: LinearLayer,
    in_proj_a: LinearLayer,
    out_proj: LinearLayer,
    conv1d: Conv1d,
    dt_bias: Tensor,
    a_log: Tensor,
    norm: Qwen35RmsNorm,
}

impl GatedDeltaNet {
    pub(super) fn load(
        vb: VarBuilder,
        full_prefix: &str,
        cfg: &Qwen35Config,
        quant: Option<&NativeQuantWeights>,
    ) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        let value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_dim = key_dim * 2 + value_dim;

        let conv_w = vb
            .pp("conv1d")
            .get((conv_dim, 1, cfg.conv_kernel_size), "weight")?;
        let conv_b = vb.pp("conv1d").get(conv_dim, "bias").ok();
        let conv1d = Conv1d::new(
            conv_w,
            conv_b,
            Conv1dConfig {
                padding: cfg.conv_kernel_size - 1,
                stride: 1,
                dilation: 1,
                groups: conv_dim,
                cudnn_fwd_algo: None,
            },
        );
        let dt_bias = vb.get(cfg.linear_num_value_heads, "dt_bias")?;
        let a_log = vb.get(cfg.linear_num_value_heads, "A_log")?;
        // RMSNormGated in qwen35.py inherits RMSNorm with default add=False!
        let norm_w = vb.pp("norm").get(cfg.linear_value_head_dim, "weight")?;
        let norm = Qwen35RmsNorm::new(norm_w, cfg.rms_norm_eps, false);

        Ok(Self {
            num_key_heads: cfg.linear_num_key_heads,
            num_value_heads: cfg.linear_num_value_heads,
            key_head_dim: cfg.linear_key_head_dim,
            value_head_dim: cfg.linear_value_head_dim,
            key_dim,
            value_dim,
            in_proj_qkv: load_linear_layer(
                vb.pp("in_proj_qkv"),
                hidden,
                conv_dim,
                quant,
                &format!("{full_prefix}in_proj_qkv"),
            )?,
            in_proj_z: load_linear_layer(
                vb.pp("in_proj_z"),
                hidden,
                value_dim,
                quant,
                &format!("{full_prefix}in_proj_z"),
            )?,
            in_proj_b: load_linear_layer(
                vb.pp("in_proj_b"),
                hidden,
                cfg.linear_num_value_heads,
                quant,
                &format!("{full_prefix}in_proj_b"),
            )?,
            in_proj_a: load_linear_layer(
                vb.pp("in_proj_a"),
                hidden,
                cfg.linear_num_value_heads,
                quant,
                &format!("{full_prefix}in_proj_a"),
            )?,
            out_proj: load_linear_layer(
                vb.pp("out_proj"),
                value_dim,
                hidden,
                quant,
                &format!("{full_prefix}out_proj"),
            )?,
            conv1d,
            dt_bias,
            a_log,
            norm,
        })
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, seq_len, _h) = x.dims3()?;
        let proj = self.in_proj_qkv.forward(x)?;
        let z = self.in_proj_z.forward(x)?;
        let b_gate = self.in_proj_b.forward(x)?;
        let a_gate = self.in_proj_a.forward(x)?;

        let w = self.conv1d.weight();
        let (conv_dim, _groups, k_size) = w.dims3()?;
        let pad = Tensor::zeros((b, k_size - 1, conv_dim), proj.dtype(), proj.device())?;
        let padded = Tensor::cat(&[&pad, &proj], 1)?;
        let mut acc: Option<Tensor> = None;
        for j in 0..k_size {
            let slice = padded.narrow(1, j, seq_len)?;
            let tap_w = w.narrow(2, j, 1)?.reshape((1, 1, conv_dim))?;
            let term = slice.broadcast_mul(&tap_w)?;
            acc = Some(match acc {
                None => term,
                Some(prev) => (prev + term)?,
            });
        }
        let mut mixed = acc.expect("conv1d kernel size must be >= 1");
        if let Some(bias) = self.conv1d.bias() {
            mixed = mixed.broadcast_add(&bias.reshape((1, 1, conv_dim))?)?;
        }
        let mixed = mixed.silu()?; // [B, S, conv_dim]

        let q = mixed.narrow(2, 0, self.key_dim)?;
        let k = mixed.narrow(2, self.key_dim, self.key_dim)?;
        let v = mixed.narrow(2, self.key_dim * 2, self.value_dim)?;

        let g_decay = self.a_log.to_dtype(DType::F32)?.exp()?.neg()?; // [H_v]
        let dt_bias = self.dt_bias.to_dtype(DType::F32)?; // [H_v]
        let beta = candle_nn::ops::sigmoid(&b_gate.to_dtype(DType::F32)?)?;
        let sp = softplus_f32(&a_gate.to_dtype(DType::F32)?.broadcast_add(&dt_bias)?)?;
        let g = sp.broadcast_mul(&g_decay)?;

        let rep = self.num_value_heads / self.num_key_heads;
        let q4 = repeat_interleave_heads(
            &q.reshape((b, seq_len, self.num_key_heads, self.key_head_dim))?,
            rep,
        )?;
        let k4 = repeat_interleave_heads(
            &k.reshape((b, seq_len, self.num_key_heads, self.key_head_dim))?,
            rep,
        )?;
        let v4 = v.reshape((b, seq_len, self.num_value_heads, self.value_head_dim))?;

        let core = chunk_gated_delta_rule(&q4, &k4, &v4, &g, &beta, CHUNK_SIZE)?;
        let core_v = core.reshape((b * seq_len * self.num_value_heads, self.value_head_dim))?;
        let z_v = z.reshape((b * seq_len * self.num_value_heads, self.value_head_dim))?;
        let gated = (self.norm.forward(&core_v)? * z_v.silu()?)?;
        let out_in = gated.reshape((b, seq_len, self.value_dim))?;
        Ok(self.out_proj.forward(&out_in)?)
    }

    pub(super) fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.in_proj_qkv.move_to_device(dev)?;
        self.in_proj_z.move_to_device(dev)?;
        self.in_proj_b.move_to_device(dev)?;
        self.in_proj_a.move_to_device(dev)?;
        self.out_proj.move_to_device(dev)?;
        let cw = self.conv1d.weight().to_device(dev)?;
        let cb = match self.conv1d.bias() {
            Some(b) => Some(b.to_device(dev)?),
            None => None,
        };
        self.conv1d = Conv1d::new(cw, cb, *self.conv1d.config());
        self.dt_bias = self.dt_bias.to_device(dev)?;
        self.a_log = self.a_log.to_device(dev)?;
        self.norm.move_to_device(dev)
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.in_proj_qkv.estimated_bytes()
            + self.in_proj_z.estimated_bytes()
            + self.in_proj_b.estimated_bytes()
            + self.in_proj_a.estimated_bytes()
            + self.out_proj.estimated_bytes()
            + self.conv1d.weight().elem_count() * self.conv1d.weight().dtype().size_in_bytes()
            + self.dt_bias.elem_count() * self.dt_bias.dtype().size_in_bytes()
            + self.a_log.elem_count() * self.a_log.dtype().size_in_bytes()
            + self.norm.estimated_bytes()
    }
}

fn apply_partial_rope_1d(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    rotary_dim: usize,
) -> Result<Tensor> {
    let dt = x.dtype();
    let d = x.dims()[3];
    let half = rotary_dim / 2;
    let x_rot = x.narrow(3, 0, rotary_dim)?.to_dtype(DType::F32)?;
    let x_pass = x.narrow(3, rotary_dim, d - rotary_dim)?;
    let x1 = x_rot.narrow(3, 0, half)?;
    let x2 = x_rot.narrow(3, half, half)?;
    let y1 = x1
        .broadcast_mul(cos)?
        .broadcast_sub(&x2.broadcast_mul(sin)?)?;
    let y2 = x1
        .broadcast_mul(sin)?
        .broadcast_add(&x2.broadcast_mul(cos)?)?;
    let rot_out = Tensor::cat(&[&y1, &y2], 3)?.to_dtype(dt)?;
    Ok(Tensor::cat(&[&rot_out, &x_pass], 3)?)
}

pub(super) fn compute_rope_1d(
    seq_len: usize,
    rotary_dim: usize,
    theta: f64,
    dev: &Device,
) -> Result<(Tensor, Tensor)> {
    let half = rotary_dim / 2;
    let mut cos_v = vec![0.0f32; seq_len * half];
    let mut sin_v = vec![0.0f32; seq_len * half];
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / rotary_dim as f64))
        .collect();
    for pos in 0..seq_len {
        let off = pos * half;
        for (i, &w) in inv_freq.iter().enumerate() {
            let a = (pos as f64) * w;
            cos_v[off + i] = a.cos() as f32;
            sin_v[off + i] = a.sin() as f32;
        }
    }
    Ok((
        Tensor::from_vec(cos_v, (1, 1, seq_len, half), dev)?,
        Tensor::from_vec(sin_v, (1, 1, seq_len, half), dev)?,
    ))
}

#[derive(Debug, Clone)]
pub(crate) struct GatedAttention {
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    inner_size: usize,
    rotary_dim: usize,
    q_proj: LinearLayer,
    k_proj: LinearLayer,
    v_proj: LinearLayer,
    o_proj: LinearLayer,
    q_norm: Qwen35RmsNorm,
    k_norm: Qwen35RmsNorm,
}

impl GatedAttention {
    pub(super) fn load(
        vb: VarBuilder,
        full_prefix: &str,
        cfg: &Qwen35Config,
        quant: Option<&NativeQuantWeights>,
    ) -> Result<Self> {
        let inner_size = cfg.num_attention_heads * cfg.head_dim;
        let kv_size = cfg.num_key_value_heads * cfg.head_dim;
        let qn_w = vb.pp("q_norm").get(cfg.head_dim, "weight")?;
        let kn_w = vb.pp("k_norm").get(cfg.head_dim, "weight")?;
        Ok(Self {
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            inner_size,
            rotary_dim: cfg.rotary_dim(),
            q_proj: load_linear_layer(
                vb.pp("q_proj"),
                cfg.hidden_size,
                inner_size * 2,
                quant,
                &format!("{full_prefix}q_proj"),
            )?,
            k_proj: load_linear_layer(
                vb.pp("k_proj"),
                cfg.hidden_size,
                kv_size,
                quant,
                &format!("{full_prefix}k_proj"),
            )?,
            v_proj: load_linear_layer(
                vb.pp("v_proj"),
                cfg.hidden_size,
                kv_size,
                quant,
                &format!("{full_prefix}v_proj"),
            )?,
            o_proj: load_linear_layer(
                vb.pp("o_proj"),
                inner_size,
                cfg.hidden_size,
                quant,
                &format!("{full_prefix}o_proj"),
            )?,
            q_norm: Qwen35RmsNorm::new(qn_w, cfg.rms_norm_eps, true),
            k_norm: Qwen35RmsNorm::new(kn_w, cfg.rms_norm_eps, true),
        })
    }

    pub(super) fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let (b, s, _h) = x.dims3()?;
        let qg = self
            .q_proj
            .forward(x)?
            .reshape((b, s, self.num_heads, self.head_dim * 2))?;
        let q = qg.narrow(3, 0, self.head_dim)?;
        let gate = qg
            .narrow(3, self.head_dim, self.head_dim)?
            .reshape((b, s, self.inner_size))?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?;

        let q = self.q_norm.forward(&q)?.permute([0, 2, 1, 3])?; // [B, H, S, D]
        let k = self.k_norm.forward(&k)?.permute([0, 2, 1, 3])?; // [B, Hkv, S, D]
        let v = v.permute([0, 2, 1, 3])?; // [B, Hkv, S, D]

        let q = apply_partial_rope_1d(&q, cos, sin, self.rotary_dim)?;
        let k = apply_partial_rope_1d(&k, cos, sin, self.rotary_dim)?;

        let rep = self.num_heads / self.num_kv_heads;
        let k = if rep > 1 {
            k.unsqueeze(2)?
                .expand((b, self.num_kv_heads, rep, s, self.head_dim))?
                .reshape((b, self.num_heads, s, self.head_dim))?
                .contiguous()?
        } else {
            k
        };
        let v = if rep > 1 {
            v.unsqueeze(2)?
                .expand((b, self.num_kv_heads, rep, s, self.head_dim))?
                .reshape((b, self.num_heads, s, self.head_dim))?
                .contiguous()?
        } else {
            v
        };

        let scale = 1.0f64 / (self.head_dim as f64).sqrt();
        let q32 = q.to_dtype(DType::F32)?.contiguous()?;
        let k32 = k.to_dtype(DType::F32)?.contiguous()?;
        let v32 = v.to_dtype(DType::F32)?.contiguous()?;
        let mut scores = (q32.matmul(&k32.t()?)? * scale)?;
        if s > 1 {
            let mut mask_v = vec![0.0f32; s * s];
            for r in 0..s {
                for c in (r + 1)..s {
                    mask_v[r * s + c] = -1e9f32;
                }
            }
            let mask = Tensor::from_vec(mask_v, (1, 1, s, s), x.device())?;
            scores = scores.broadcast_add(&mask)?;
        }
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        let out = probs
            .matmul(&v32)?
            .permute([0, 2, 1, 3])?
            .contiguous()?
            .reshape((b, s, self.inner_size))?
            .to_dtype(x.dtype())?;
        let gated = (out * candle_nn::ops::sigmoid(&gate)?)?;
        Ok(self.o_proj.forward(&gated)?)
    }

    pub(super) fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.q_proj.move_to_device(dev)?;
        self.k_proj.move_to_device(dev)?;
        self.v_proj.move_to_device(dev)?;
        self.o_proj.move_to_device(dev)?;
        self.q_norm.move_to_device(dev)?;
        self.k_norm.move_to_device(dev)
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.q_proj.estimated_bytes()
            + self.k_proj.estimated_bytes()
            + self.v_proj.estimated_bytes()
            + self.o_proj.estimated_bytes()
            + self.q_norm.estimated_bytes()
            + self.k_norm.estimated_bytes()
    }
}
