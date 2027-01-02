use anima_tensor::{DType, Device, Tensor, VarPrefix};
use anyhow::Result;

use super::text_encoder::Qwen35Config;
use crate::common::native::NativeLinearLayer;

const CHUNK_SIZE: usize = 64;

/// Zero-Candle RMSNorm supporting ComfyUI's `add=True` (`(1.0 + weight) * rms_norm(x)`) and `add=False`.
#[derive(Clone)]
pub(super) struct NativeQwen35RmsNorm {
    weight: Tensor,
    eps: f32,
    add_one: bool,
}

impl NativeQwen35RmsNorm {
    pub(super) fn new(weight: Tensor, eps: f32, add_one: bool) -> Self {
        Self {
            weight,
            eps,
            add_one,
        }
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        let x32 = x.to_dtype(DType::F32)?;
        let mut w32 = self.weight.to_dtype(DType::F32)?;
        if self.add_one {
            w32 = w32.affine(1.0, 1.0)?;
        }
        let mean_sq = x32.mul(&x32)?.mean_last_dim()?.unsqueeze(x.rank() - 1)?;
        let rms = mean_sq.affine(1.0, self.eps)?.sqrt()?;
        Ok(x32.broadcast_div(&rms)?.broadcast_mul(&w32)?.to_dtype(dt)?)
    }

    pub(super) fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.weight = self.weight.to_device(dev)?;
        Ok(())
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.weight.nbytes()
    }
}

fn softplus_f32(x: &Tensor) -> Result<Tensor> {
    let vals = x.to_dtype(DType::F32)?.to_vec1::<f32>()?;
    let out: Vec<f32> = vals
        .into_iter()
        .map(|v| v.max(0.0) + (-v.abs()).exp().ln_1p())
        .collect();
    Ok(Tensor::from_slice(&out, x.shape().clone(), &x.device())?)
}

fn l2_normalize_last_dim_f32(x: &Tensor, eps: f32) -> Result<Tensor> {
    let norm = x
        .mul(x)?
        .sum_last_dim()?
        .unsqueeze(x.rank() - 1)?
        .affine(1.0, eps)?
        .sqrt()?;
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
    Ok(Tensor::from_slice(&data, (n, n), dev)?)
}

fn build_eye_f32(n: usize, dev: &Device) -> Result<Tensor> {
    let mut data = vec![0.0f32; n * n];
    for i in 0..n {
        data[i * n + i] = 1.0;
    }
    Ok(Tensor::from_slice(&data, (n, n), dev)?)
}

fn pad_seq_dim2(t: &Tensor, pad_size: usize) -> Result<Tensor> {
    if pad_size == 0 {
        return Ok(t.clone());
    }
    let mut dims = t.dims().to_vec();
    dims[2] = pad_size;
    let pad = Tensor::zeros(
        anima_tensor::Shape::from_dims(&dims),
        t.dtype(),
        &t.device(),
    )?;
    Ok(Tensor::cat(&[t, &pad], 2)?)
}

fn repeat_interleave_heads_4d(x: &Tensor, rep: usize) -> Result<Tensor> {
    if rep == 1 {
        return Ok(x.clone());
    }
    let (b, s, h, d) = x.dims4()?;
    let xu = x.unsqueeze(3)?;
    let refs: Vec<&Tensor> = std::iter::repeat_n(&xu, rep).collect();
    Ok(Tensor::cat(&refs, 3)?
        .contiguous()?
        .reshape((b, s, h * rep, d))?)
}

fn solve_delta_attn_lower_tri(
    k_beta_3: &Tensor,
    k_3: &Tensor,
    decay_mask_3: &Tensor,
    tril_m1: &Tensor,
    eye: &Tensor,
    chunk_size: usize,
) -> Result<Tensor> {
    let attn_3 = k_beta_3
        .matmul(&k_3.transpose(1, 2)?.contiguous()?)?
        .mul(decay_mask_3)?
        .broadcast_mul(tril_m1)?
        .neg()?;

    let mut resolved_rows: Vec<Tensor> = Vec::with_capacity(chunk_size);
    resolved_rows.push(attn_3.narrow(1, 0, 1)?.contiguous()?);
    for i in 1..chunk_size {
        let row_i = attn_3.narrow(1, i, 1)?.narrow(2, 0, i)?.contiguous()?;
        let prev_refs: Vec<&Tensor> = resolved_rows[..i].iter().collect();
        let prev_mat = Tensor::cat(&prev_refs, 1)?;
        let prev_sub = prev_mat.narrow(2, 0, i)?.contiguous()?;
        let update = row_i.matmul(&prev_sub)?;
        let new_prefix = row_i.add(&update)?;
        let tail = attn_3
            .narrow(1, i, 1)?
            .narrow(2, i, chunk_size - i)?
            .contiguous()?;
        resolved_rows.push(Tensor::cat(&[&new_prefix, &tail], 2)?.contiguous()?);
    }
    let refs: Vec<&Tensor> = resolved_rows.iter().collect();
    Ok(Tensor::cat(&refs, 1)?.broadcast_add(eye)?.contiguous()?)
}

struct DeltaRuleChunks<'a> {
    q_c: &'a Tensor,
    k_c: &'a Tensor,
    value_c: &'a Tensor,
    decay_mask: &'a Tensor,
    k_cumdecay: &'a Tensor,
    g_cum: &'a Tensor,
    b: usize,
    h: usize,
    num_chunks: usize,
    chunk_size: usize,
    k_dim: usize,
    v_dim: usize,
}

fn run_delta_chunk_recurrence(c: &DeltaRuleChunks<'_>, dev: &Device) -> Result<Tensor> {
    let mut state = Tensor::zeros([c.b, c.h, c.k_dim, c.v_dim], DType::F32, dev)?;
    let mut out_chunks: Vec<Tensor> = Vec::with_capacity(c.num_chunks);
    for i in 0..c.num_chunks {
        let q_i = c.q_c.narrow(2, i, 1)?.squeeze(2)?.contiguous()?;
        let k_i = c.k_c.narrow(2, i, 1)?.squeeze(2)?.contiguous()?;
        let v_i = c.value_c.narrow(2, i, 1)?.squeeze(2)?.contiguous()?;
        let d_i = c.decay_mask.narrow(2, i, 1)?.squeeze(2)?.contiguous()?;
        let kc_i = c.k_cumdecay.narrow(2, i, 1)?.squeeze(2)?.contiguous()?;
        let g_i = c.g_cum.narrow(2, i, 1)?.squeeze(2)?.contiguous()?;

        let attn_intra = q_i.matmul(&k_i.transpose(2, 3)?.contiguous()?)?.mul(&d_i)?;
        let v_prime = kc_i.matmul(&state)?;
        let v_new = v_i.sub(&v_prime)?.contiguous()?;
        let attn_inter = q_i
            .broadcast_mul(&g_i.exp()?.unsqueeze(3)?)?
            .contiguous()?
            .matmul(&state)?;
        let out_i = attn_inter.add(&attn_intra.matmul(&v_new)?)?;
        out_chunks.push(out_i.unsqueeze(2)?);

        let g_last = g_i.narrow(2, c.chunk_size - 1, 1)?;
        let state_decay = g_last.exp()?.unsqueeze(3)?;
        let k_decay = g_last.broadcast_sub(&g_i)?.exp()?.unsqueeze(3)?;
        let k_scaled = k_i.broadcast_mul(&k_decay)?.transpose(2, 3)?.contiguous()?;
        state = state
            .broadcast_mul(&state_decay)?
            .add(&k_scaled.matmul(&v_new)?)?
            .contiguous()?;
    }
    let refs: Vec<&Tensor> = out_chunks.iter().collect();
    Ok(Tensor::cat(&refs, 2)?)
}

/// Zero-Candle port of `chunk_gated_delta_rule` in `moss/qwen35_attn.rs`.
pub(super) fn native_chunk_gated_delta_rule(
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
    let pad_size = (chunk_size - (seq_len % chunk_size)) % chunk_size;

    let q = pad_seq_dim2(&q_n.permute(&[0, 2, 1, 3])?.contiguous()?, pad_size)?;
    let k = pad_seq_dim2(&k_n.permute(&[0, 2, 1, 3])?.contiguous()?, pad_size)?;
    let v = pad_seq_dim2(
        &value
            .to_dtype(DType::F32)?
            .permute(&[0, 2, 1, 3])?
            .contiguous()?,
        pad_size,
    )?;
    let beta_bh = pad_seq_dim2(
        &beta
            .to_dtype(DType::F32)?
            .permute(&[0, 2, 1])?
            .contiguous()?,
        pad_size,
    )?;
    let g_bh = pad_seq_dim2(
        &g.to_dtype(DType::F32)?.permute(&[0, 2, 1])?.contiguous()?,
        pad_size,
    )?;

    let total_len = seq_len + pad_size;
    let num_chunks = total_len / chunk_size;
    let scale = 1.0f32 / (k_dim as f32).sqrt();
    let q = q.affine(scale, 0.0)?;

    let beta_u = beta_bh.unsqueeze(3)?;
    let v_beta = v.broadcast_mul(&beta_u)?;
    let k_beta = k.broadcast_mul(&beta_u)?;

    let bhc = b * h * num_chunks;
    let q_c = q.reshape([b, h, num_chunks, chunk_size, k_dim])?;
    let k_c = k.reshape([b, h, num_chunks, chunk_size, k_dim])?;
    let v_beta_3 = v_beta.reshape((bhc, chunk_size, v_dim))?.contiguous()?;
    let k_beta_3 = k_beta.reshape((bhc, chunk_size, k_dim))?.contiguous()?;
    let k_3 = k.reshape((bhc, chunk_size, k_dim))?.contiguous()?;
    let g_c_raw = g_bh.reshape([b, h, num_chunks, chunk_size])?;

    let tril0 = build_tril_mask(chunk_size, 0, &dev)?;
    let tril_m1 = build_tril_mask(chunk_size, -1, &dev)?;
    let eye = build_eye_f32(chunk_size, &dev)?;
    let g_cum_3 = g_c_raw
        .reshape((bhc, chunk_size))?
        .contiguous()?
        .matmul(&tril0.transpose(0, 1)?.contiguous()?)?;
    let g_cum = g_cum_3.reshape([b, h, num_chunks, chunk_size])?;

    let g_diff_3 = g_cum_3
        .unsqueeze(2)?
        .broadcast_sub(&g_cum_3.unsqueeze(1)?)?;
    let decay_mask_3 = g_diff_3
        .broadcast_mul(&tril0)?
        .exp()?
        .broadcast_mul(&tril0)?;
    let decay_mask = decay_mask_3.reshape([b, h, num_chunks, chunk_size, chunk_size])?;

    let attn_3 =
        solve_delta_attn_lower_tri(&k_beta_3, &k_3, &decay_mask_3, &tril_m1, &eye, chunk_size)?;
    let value_c = attn_3
        .matmul(&v_beta_3)?
        .reshape([b, h, num_chunks, chunk_size, v_dim])?;
    let k_cumdecay = attn_3
        .matmul(
            &k_beta_3
                .broadcast_mul(&g_cum_3.exp()?.unsqueeze(2)?)?
                .contiguous()?,
        )?
        .reshape([b, h, num_chunks, chunk_size, k_dim])?;

    let stacked = run_delta_chunk_recurrence(
        &DeltaRuleChunks {
            q_c: &q_c,
            k_c: &k_c,
            value_c: &value_c,
            decay_mask: &decay_mask,
            k_cumdecay: &k_cumdecay,
            g_cum: &g_cum,
            b,
            h,
            num_chunks,
            chunk_size,
            k_dim,
            v_dim,
        },
        &dev,
    )?;
    Ok(stacked
        .reshape((b, h, total_len, v_dim))?
        .narrow(2, 0, seq_len)?
        .permute(&[0, 2, 1, 3])?
        .contiguous()?
        .to_dtype(initial_dtype)?)
}

fn load_lin(
    vb: &VarPrefix,
    in_dim: usize,
    out_dim: usize,
    quant: Option<&std::collections::HashMap<String, NativeLinearLayer>>,
    full_key: &str,
) -> Result<NativeLinearLayer> {
    NativeLinearLayer::load_with_quant(vb, in_dim, out_dim, true, quant, full_key)
}

#[derive(Clone)]
pub(super) struct NativeGatedDeltaNet {
    num_key_heads: usize,
    num_value_heads: usize,
    key_head_dim: usize,
    value_head_dim: usize,
    key_dim: usize,
    value_dim: usize,
    in_proj_qkv: NativeLinearLayer,
    in_proj_z: NativeLinearLayer,
    in_proj_b: NativeLinearLayer,
    in_proj_a: NativeLinearLayer,
    out_proj: NativeLinearLayer,
    conv_w: Tensor,
    conv_b: Option<Tensor>,
    dt_bias: Tensor,
    a_log: Tensor,
    norm: NativeQwen35RmsNorm,
}

impl NativeGatedDeltaNet {
    pub(super) fn load(
        vb: &VarPrefix,
        full_prefix: &str,
        cfg: &Qwen35Config,
        quant: Option<&std::collections::HashMap<String, NativeLinearLayer>>,
    ) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        let value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_dim = key_dim * 2 + value_dim;

        let conv_w = vb
            .pp("conv1d")
            .get((conv_dim, 1, cfg.conv_kernel_size), "weight")?;
        let conv_b = vb.pp("conv1d").get_opt((conv_dim,), "bias")?;
        let dt_bias = vb.get((cfg.linear_num_value_heads,), "dt_bias")?;
        let a_log = vb.get((cfg.linear_num_value_heads,), "A_log")?;
        let norm_w = vb.pp("norm").get((cfg.linear_value_head_dim,), "weight")?;
        Ok(Self {
            num_key_heads: cfg.linear_num_key_heads,
            num_value_heads: cfg.linear_num_value_heads,
            key_head_dim: cfg.linear_key_head_dim,
            value_head_dim: cfg.linear_value_head_dim,
            key_dim,
            value_dim,
            in_proj_qkv: load_lin(
                &vb.pp("in_proj_qkv"),
                hidden,
                conv_dim,
                quant,
                &format!("{full_prefix}in_proj_qkv"),
            )?,
            in_proj_z: load_lin(
                &vb.pp("in_proj_z"),
                hidden,
                value_dim,
                quant,
                &format!("{full_prefix}in_proj_z"),
            )?,
            in_proj_b: load_lin(
                &vb.pp("in_proj_b"),
                hidden,
                cfg.linear_num_value_heads,
                quant,
                &format!("{full_prefix}in_proj_b"),
            )?,
            in_proj_a: load_lin(
                &vb.pp("in_proj_a"),
                hidden,
                cfg.linear_num_value_heads,
                quant,
                &format!("{full_prefix}in_proj_a"),
            )?,
            out_proj: load_lin(
                &vb.pp("out_proj"),
                value_dim,
                hidden,
                quant,
                &format!("{full_prefix}out_proj"),
            )?,
            conv_w,
            conv_b,
            dt_bias,
            a_log,
            norm: NativeQwen35RmsNorm::new(norm_w, cfg.rms_norm_eps as f32, false),
        })
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, seq_len, _h) = x.dims3()?;
        let proj = self.in_proj_qkv.forward(x)?;
        let z = self.in_proj_z.forward(x)?;
        let b_gate = self.in_proj_b.forward(x)?;
        let a_gate = self.in_proj_a.forward(x)?;

        let (conv_dim, _g, k_size) = self.conv_w.dims3()?;
        let pad = Tensor::zeros((b, k_size - 1, conv_dim), proj.dtype(), &proj.device())?;
        let padded = Tensor::cat(&[&pad, &proj], 1)?;
        let mut mixed = {
            let s0 = padded.narrow(1, 0, seq_len)?;
            let w0 = self
                .conv_w
                .narrow(2, 0, 1)?
                .contiguous()?
                .reshape((1, 1, conv_dim))?;
            s0.broadcast_mul(&w0)?
        };
        for j in 1..k_size {
            let sj = padded.narrow(1, j, seq_len)?;
            let wj = self
                .conv_w
                .narrow(2, j, 1)?
                .contiguous()?
                .reshape((1, 1, conv_dim))?;
            mixed = mixed.add(&sj.broadcast_mul(&wj)?)?;
        }
        if let Some(bias) = &self.conv_b {
            mixed = mixed.broadcast_add(&bias.reshape((1, 1, conv_dim))?)?;
        }
        let mixed = mixed.silu()?;

        let q = mixed.narrow(2, 0, self.key_dim)?;
        let k = mixed.narrow(2, self.key_dim, self.key_dim)?;
        let v = mixed.narrow(2, self.key_dim * 2, self.value_dim)?;

        let g_decay = self.a_log.to_dtype(DType::F32)?.exp()?.neg()?;
        let dt_bias = self.dt_bias.to_dtype(DType::F32)?;
        let beta = b_gate.to_dtype(DType::F32)?.sigmoid()?;
        let sp = softplus_f32(&a_gate.to_dtype(DType::F32)?.broadcast_add(&dt_bias)?)?;
        let g = sp.broadcast_mul(&g_decay)?;

        let rep = self.num_value_heads / self.num_key_heads;
        let q4 = repeat_interleave_heads_4d(
            &q.contiguous()?
                .reshape((b, seq_len, self.num_key_heads, self.key_head_dim))?,
            rep,
        )?;
        let k4 = repeat_interleave_heads_4d(
            &k.contiguous()?
                .reshape((b, seq_len, self.num_key_heads, self.key_head_dim))?,
            rep,
        )?;
        let v4 =
            v.contiguous()?
                .reshape((b, seq_len, self.num_value_heads, self.value_head_dim))?;

        let core = native_chunk_gated_delta_rule(&q4, &k4, &v4, &g, &beta, CHUNK_SIZE)?;
        let core_v = core.reshape((b * seq_len * self.num_value_heads, self.value_head_dim))?;
        let z_v = z.reshape((b * seq_len * self.num_value_heads, self.value_head_dim))?;
        let gated = self.norm.forward(&core_v)?.mul(&z_v.silu()?)?;
        self.out_proj
            .forward(&gated.reshape((b, seq_len, self.value_dim))?)
    }

    pub(super) fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.in_proj_qkv.move_to_device(dev)?;
        self.in_proj_z.move_to_device(dev)?;
        self.in_proj_b.move_to_device(dev)?;
        self.in_proj_a.move_to_device(dev)?;
        self.out_proj.move_to_device(dev)?;
        self.conv_w = self.conv_w.to_device(dev)?;
        if let Some(b) = &mut self.conv_b {
            *b = b.to_device(dev)?;
        }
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
            + self.conv_w.nbytes()
            + self.conv_b.as_ref().map(Tensor::nbytes).unwrap_or(0)
            + self.dt_bias.nbytes()
            + self.a_log.nbytes()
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
        Tensor::from_slice(&cos_v, (1, 1, seq_len, half), dev)?,
        Tensor::from_slice(&sin_v, (1, 1, seq_len, half), dev)?,
    ))
}

fn repeat_kv_bhsd(
    t: &Tensor,
    rep: usize,
    b: usize,
    h_kv: usize,
    s: usize,
    d: usize,
) -> Result<Tensor> {
    if rep == 1 {
        return Ok(t.clone());
    }
    let tu = t.unsqueeze(2)?;
    let refs: Vec<&Tensor> = std::iter::repeat_n(&tu, rep).collect();
    Ok(Tensor::cat(&refs, 2)?
        .contiguous()?
        .reshape((b, h_kv * rep, s, d))?)
}

#[derive(Clone)]
pub(super) struct NativeGatedAttention {
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    inner_size: usize,
    rotary_dim: usize,
    q_proj: NativeLinearLayer,
    k_proj: NativeLinearLayer,
    v_proj: NativeLinearLayer,
    o_proj: NativeLinearLayer,
    q_norm: NativeQwen35RmsNorm,
    k_norm: NativeQwen35RmsNorm,
}

impl NativeGatedAttention {
    pub(super) fn load(
        vb: &VarPrefix,
        full_prefix: &str,
        cfg: &Qwen35Config,
        quant: Option<&std::collections::HashMap<String, NativeLinearLayer>>,
    ) -> Result<Self> {
        let inner_size = cfg.num_attention_heads * cfg.head_dim;
        let kv_size = cfg.num_key_value_heads * cfg.head_dim;
        let qn_w = vb.pp("q_norm").get((cfg.head_dim,), "weight")?;
        let kn_w = vb.pp("k_norm").get((cfg.head_dim,), "weight")?;
        Ok(Self {
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            inner_size,
            rotary_dim: cfg.rotary_dim(),
            q_proj: load_lin(
                &vb.pp("q_proj"),
                cfg.hidden_size,
                inner_size * 2,
                quant,
                &format!("{full_prefix}q_proj"),
            )?,
            k_proj: load_lin(
                &vb.pp("k_proj"),
                cfg.hidden_size,
                kv_size,
                quant,
                &format!("{full_prefix}k_proj"),
            )?,
            v_proj: load_lin(
                &vb.pp("v_proj"),
                cfg.hidden_size,
                kv_size,
                quant,
                &format!("{full_prefix}v_proj"),
            )?,
            o_proj: load_lin(
                &vb.pp("o_proj"),
                inner_size,
                cfg.hidden_size,
                quant,
                &format!("{full_prefix}o_proj"),
            )?,
            q_norm: NativeQwen35RmsNorm::new(qn_w, cfg.rms_norm_eps as f32, true),
            k_norm: NativeQwen35RmsNorm::new(kn_w, cfg.rms_norm_eps as f32, true),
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
            .contiguous()?
            .reshape((b, s, self.inner_size))?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?;

        let q = self.q_norm.forward(&q)?.permute(&[0, 2, 1, 3])?;
        let k = self.k_norm.forward(&k)?.permute(&[0, 2, 1, 3])?;
        let v = v.permute(&[0, 2, 1, 3])?;

        let q = apply_partial_rope_1d(&q, cos, sin, self.rotary_dim)?;
        let k = apply_partial_rope_1d(&k, cos, sin, self.rotary_dim)?;

        let rep = self.num_heads / self.num_kv_heads;
        let k = repeat_kv_bhsd(&k, rep, b, self.num_kv_heads, s, self.head_dim)?;
        let v = repeat_kv_bhsd(&v, rep, b, self.num_kv_heads, s, self.head_dim)?;

        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let q32 = q.to_dtype(DType::F32)?.contiguous()?;
        let k32 = k.to_dtype(DType::F32)?.contiguous()?;
        let v32 = v.to_dtype(DType::F32)?.contiguous()?;
        let mut scores = q32
            .matmul(&k32.transpose(2, 3)?.contiguous()?)?
            .affine(scale, 0.0)?;
        if s > 1 {
            let mut mask_v = vec![0.0f32; s * s];
            for r in 0..s {
                for c in (r + 1)..s {
                    mask_v[r * s + c] = -1e9f32;
                }
            }
            let mask = Tensor::from_slice(&mask_v, (1, 1, s, s), &x.device())?;
            scores = scores.broadcast_add(&mask)?;
        }
        let probs = scores.softmax_last_dim()?;
        let out = probs
            .matmul(&v32)?
            .permute(&[0, 2, 1, 3])?
            .contiguous()?
            .reshape((b, s, self.inner_size))?
            .to_dtype(x.dtype())?;
        let gated = out.mul(&gate.sigmoid()?)?;
        self.o_proj.forward(&gated)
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
