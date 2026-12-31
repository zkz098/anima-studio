use candle_core::{DType, Device, Result, Tensor};

/// Rotate the last dimension in halves: `[-x2, x1]`.
pub fn rotate_half(x: &Tensor) -> Result<Tensor> {
    let last_dim = x.dims()[x.rank() - 1];
    let half = last_dim / 2;
    let x1 = x.narrow(x.rank() - 1, 0, half)?;
    let x2 = x.narrow(x.rank() - 1, half, half)?;
    Tensor::cat(&[&x2.neg()?, &x1], x.rank() - 1)
}

/// Standard 1D rotary embedding application matching `comfy/ldm/anima/model.py`.
///
/// Expects `x` shape `[B, H, S, D]` and `cos`/`sin` shape `[B, S, D]`.
pub fn apply_rotary_pos_emb(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let cos = cos.unsqueeze(1)?;
    let sin = sin.unsqueeze(1)?;
    x.broadcast_mul(&cos)?
        .broadcast_add(&rotate_half(x)?.broadcast_mul(&sin)?)
}

/// 1D RoPE table generator matching `RotaryEmbedding` in `comfy/ldm/anima/model.py`.
#[derive(Debug, Clone)]
pub struct RotaryEmbedding1D {
    head_dim: usize,
    rope_theta: f32,
}

impl RotaryEmbedding1D {
    pub fn new(head_dim: usize, rope_theta: f32) -> Self {
        Self {
            head_dim,
            rope_theta,
        }
    }

    /// Returns `(cos, sin)` each of shape `[batch, seq_len, head_dim]` in `dtype`.
    pub fn forward(
        &self,
        batch: usize,
        seq_len: usize,
        device: &Device,
        dtype: DType,
    ) -> Result<(Tensor, Tensor)> {
        let half = self.head_dim / 2;
        let mut inv_freq = Vec::with_capacity(half);
        for i in 0..half {
            let exp = (2 * i) as f32 / self.head_dim as f32;
            inv_freq.push(1.0f32 / self.rope_theta.powf(exp));
        }
        let inv_freq = Tensor::from_vec(inv_freq, (1, half, 1), device)?;
        let pos: Vec<f32> = (0..seq_len).map(|i| i as f32).collect();
        let pos = Tensor::from_vec(pos, (1, 1, seq_len), device)?;
        let freqs = inv_freq.broadcast_mul(&pos)?.transpose(1, 2)?; // [1, seq_len, half]
        let emb = Tensor::cat(&[&freqs, &freqs], 2)?; // [1, seq_len, head_dim]
        let cos = emb
            .cos()?
            .expand((batch, seq_len, self.head_dim))?
            .to_dtype(dtype)?;
        let sin = emb
            .sin()?
            .expand((batch, seq_len, self.head_dim))?
            .to_dtype(dtype)?;
        Ok((cos, sin))
    }
}

/// 3D video/image RoPE matching `VideoRopePosition3DEmb` in
/// `/home/zkz098/ComfyUI/comfy/ldm/cosmos/position_embedding.py`.
#[derive(Debug, Clone)]
pub struct VideoRopePosition3DEmb {
    pub head_dim: usize,
    pub dim_h: usize,
    pub dim_w: usize,
    pub dim_t: usize,
    pub h_ntk_factor: f64,
    pub w_ntk_factor: f64,
    pub t_ntk_factor: f64,
    pub base_fps: f64,
    pub enable_fps_modulation: bool,
}

impl VideoRopePosition3DEmb {
    pub fn new(
        head_dim: usize,
        h_extrapolation_ratio: f64,
        w_extrapolation_ratio: f64,
        t_extrapolation_ratio: f64,
        enable_fps_modulation: bool,
    ) -> Self {
        let dim_h = head_dim / 6 * 2;
        let dim_w = dim_h;
        let dim_t = head_dim - 2 * dim_h;
        let h_ntk_factor = h_extrapolation_ratio.powf(dim_h as f64 / (dim_h - 2) as f64);
        let w_ntk_factor = w_extrapolation_ratio.powf(dim_w as f64 / (dim_w - 2) as f64);
        let t_ntk_factor = t_extrapolation_ratio.powf(dim_t as f64 / (dim_t - 2) as f64);
        Self {
            head_dim,
            dim_h,
            dim_w,
            dim_t,
            h_ntk_factor,
            w_ntk_factor,
            t_ntk_factor,
            base_fps: 24.0,
            enable_fps_modulation,
        }
    }

    /// Generate `(cos, sin)` tables shaped `[1, 1, T*H*W, head_dim]` for split-half 3D RoPE.
    ///
    /// Notice that `VideoRopePosition3DEmb` allocates `[t_half, h_half, w_half]`
    /// frequency pairs across `head_dim/2`, and rotates each `(x_i, x_{i + head_dim/2})` pair
    /// (split-half convention matching `comfy.quant_ops.ck.rms_rope_split_half`).
    pub fn generate_cos_sin(
        &self,
        t: usize,
        h: usize,
        w: usize,
        fps: Option<f64>,
        device: &Device,
        dtype: DType,
    ) -> Result<(Tensor, Tensor)> {
        let t_half = self.dim_t / 2;
        let h_half = self.dim_h / 2;
        let w_half = self.dim_w / 2;

        let t_theta = 10000.0 * self.t_ntk_factor;
        let h_theta = 10000.0 * self.h_ntk_factor;
        let w_theta = 10000.0 * self.w_ntk_factor;

        let t_freqs: Vec<f32> = (0..t_half)
            .map(|i| (1.0 / t_theta.powf((2 * i) as f64 / self.dim_t as f64)) as f32)
            .collect();
        let h_freqs: Vec<f32> = (0..h_half)
            .map(|i| (1.0 / h_theta.powf((2 * i) as f64 / self.dim_h as f64)) as f32)
            .collect();
        let w_freqs: Vec<f32> = (0..w_half)
            .map(|i| (1.0 / w_theta.powf((2 * i) as f64 / self.dim_w as f64)) as f32)
            .collect();

        let seq_len = t * h * w;
        let half_dim = self.head_dim / 2;
        let mut cos_vals = Vec::with_capacity(seq_len * self.head_dim);
        let mut sin_vals = Vec::with_capacity(seq_len * self.head_dim);

        let t_scale = match (fps, self.enable_fps_modulation) {
            (Some(f), true) if f > 0.0 => self.base_fps / f,
            _ => 1.0,
        };

        for ti in 0..t {
            let t_pos = (ti as f64 * t_scale) as f32;
            for hi in 0..h {
                let h_pos = hi as f32;
                for wi in 0..w {
                    let w_pos = wi as f32;
                    let mut c_half = Vec::with_capacity(half_dim);
                    let mut s_half = Vec::with_capacity(half_dim);
                    for &f in &t_freqs {
                        let ang = t_pos * f;
                        c_half.push(ang.cos());
                        s_half.push(ang.sin());
                    }
                    for &f in &h_freqs {
                        let ang = h_pos * f;
                        c_half.push(ang.cos());
                        s_half.push(ang.sin());
                    }
                    for &f in &w_freqs {
                        let ang = w_pos * f;
                        c_half.push(ang.cos());
                        s_half.push(ang.sin());
                    }
                    cos_vals.extend_from_slice(&c_half);
                    cos_vals.extend_from_slice(&c_half);
                    sin_vals.extend_from_slice(&s_half);
                    sin_vals.extend_from_slice(&s_half);
                }
            }
        }

        let cos =
            Tensor::from_vec(cos_vals, (1, 1, seq_len, self.head_dim), device)?.to_dtype(dtype)?;
        let sin =
            Tensor::from_vec(sin_vals, (1, 1, seq_len, self.head_dim), device)?.to_dtype(dtype)?;
        Ok((cos, sin))
    }
}

/// Apply split-half 3D RoPE to `q`/`k` shaped `[B, H, S, D]` with `cos`/`sin` shaped `[1, 1, S, D]`.
pub fn apply_split_half_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    x.broadcast_mul(cos)?
        .broadcast_add(&rotate_half(x)?.broadcast_mul(sin)?)
}
