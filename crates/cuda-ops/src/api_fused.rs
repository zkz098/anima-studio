use candle_core::{DType, Result, Tensor};

use crate::Nvfp4Quantized;
#[cfg(feature = "cuda")]
use crate::cuda_impl;

pub fn fused_rmsnorm_bf16(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::fused_rmsnorm_bf16(x, weight, eps)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, weight, eps);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fused_channel_rmsnorm_bf16(x: &Tensor, gamma: &Tensor, apply_silu: bool) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::fused_channel_rmsnorm_bf16(x, gamma, apply_silu)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, gamma, apply_silu);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn residual_gate_adaln_layernorm_packed_bf16(
    x: &Tensor,
    y: &Tensor,
    mod_prev: &Tensor,
    mod_next: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::residual_gate_adaln_layernorm_packed_bf16(x, y, mod_prev, mod_next, eps)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, y, mod_prev, mod_next, eps);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn residual_gate_adaln_nvfp4_linear_packed(
    x: &Tensor,
    y: &Tensor,
    mod_prev: &Tensor,
    mod_next: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
    eps: f32,
    leading_dims: &[usize],
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::residual_gate_adaln_nvfp4_linear_packed(
            x,
            y,
            mod_prev,
            mod_next,
            w_fp4,
            w_scale_blocked,
            w_scale_2,
            eps,
            leading_dims,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x,
            y,
            mod_prev,
            mod_next,
            w_fp4,
            w_scale_blocked,
            w_scale_2,
            eps,
            leading_dims,
        );
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn vae_nchw_to_rgb_u8(x_nchw_bf16: &Tensor) -> Result<(usize, usize, Vec<u8>)> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::vae_nchw_to_rgb_u8(x_nchw_bf16)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = x_nchw_bf16;
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn rescale_fp8_e4m3_u8(x: &Tensor, ratio: f32) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::rescale_fp8_e4m3_u8(x, ratio)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, ratio);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn rel_l1_diff_bf16(a: &Tensor, b: &Tensor) -> Result<f32> {
    #[cfg(feature = "cuda")]
    if a.device().is_cuda() && b.device().is_cuda() {
        return cuda_impl::rel_l1_diff_bf16(a, b);
    }
    let af = a.to_dtype(DType::F32)?;
    let bf = b.to_dtype(DType::F32)?;
    let diff = (&af - &bf)?.abs()?.sum_all()?.to_scalar::<f32>()?;
    let denom = bf.abs()?.sum_all()?.to_scalar::<f32>()?;
    Ok(diff / denom.max(1e-6))
}

pub fn sub_into_bf16(a: &Tensor, b: &Tensor, out: &Tensor) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::sub_into_bf16(a, b, out)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (a, b, out);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn add_into_bf16(a: &Tensor, b: &Tensor, out: &Tensor) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::add_into_bf16(a, b, out)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (a, b, out);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn cudnn_available() -> bool {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::cudnn_available()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

pub fn cudnn_conv2d_nhwc_bf16(
    x: &Tensor,
    w_nhwc: &Tensor,
    bias: &Tensor,
    skip: Option<&Tensor>,
    pad: usize,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::cudnn_conv2d_nhwc_bf16(x, w_nhwc, bias, skip, pad)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, w_nhwc, bias, skip, pad);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fused_nhwc_rmsnorm_bf16(x: &Tensor, gamma: &Tensor, apply_silu: bool) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::fused_nhwc_rmsnorm_bf16(x, gamma, apply_silu)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, gamma, apply_silu);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn upsample_nearest2d_nhwc_bf16(x: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::upsample_nearest2d_nhwc_bf16(x)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = x;
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn vae_nhwc_to_rgb_u8(x_nhwc_bf16: &Tensor) -> Result<(usize, usize, Vec<u8>)> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::vae_nhwc_to_rgb_u8(x_nhwc_bf16)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = x_nhwc_bf16;
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn vae_tile_scatter_add_nhwc_bf16(
    tile_nhwc: &Tensor,
    accum_nhwc: &Tensor,
    weight_sum: &Tensor,
    gy: usize,
    gx: usize,
    feather: usize,
    has_top: bool,
    has_bottom: bool,
    has_left: bool,
    has_right: bool,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::vae_tile_scatter_add_nhwc_bf16(
            tile_nhwc, accum_nhwc, weight_sum, gy, gx, feather, has_top, has_bottom, has_left,
            has_right,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            tile_nhwc, accum_nhwc, weight_sum, gy, gx, feather, has_top, has_bottom, has_left,
            has_right,
        );
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn vae_accum_nhwc_f32_to_rgb_u8(
    accum_nhwc: &Tensor,
    weight_sum: &Tensor,
) -> Result<(usize, usize, Vec<u8>)> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::vae_accum_nhwc_f32_to_rgb_u8(accum_nhwc, weight_sum)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (accum_nhwc, weight_sum);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn vae_accum_nhwc_f32_to_image_f32_inplace(
    accum_nhwc: &Tensor,
    weight_sum: &Tensor,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::vae_accum_nhwc_f32_to_image_f32_inplace(accum_nhwc, weight_sum)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (accum_nhwc, weight_sum);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn vae_tile_scatter_add_nchw_bf16(
    tile_nchw: &Tensor,
    accum_nchw: &Tensor,
    weight_sum: &Tensor,
    gy: usize,
    gx: usize,
    feather: usize,
    has_top: bool,
    has_bottom: bool,
    has_left: bool,
    has_right: bool,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::vae_tile_scatter_add_nchw_bf16(
            tile_nchw, accum_nchw, weight_sum, gy, gx, feather, has_top, has_bottom, has_left,
            has_right,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            tile_nchw, accum_nchw, weight_sum, gy, gx, feather, has_top, has_bottom, has_left,
            has_right,
        );
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn vae_accum_nchw_f32_normalize_inplace(
    accum_nchw: &Tensor,
    weight_sum: &Tensor,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::vae_accum_nchw_f32_normalize_inplace(accum_nchw, weight_sum)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (accum_nchw, weight_sum);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn vae_attn_d384_qkv_bf16(qkv: &Tensor, scale: f32) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::vae_attn_d384_qkv_bf16(qkv, scale)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (qkv, scale);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn gelu_mxfp8_linear(x: &Tensor, w_fp8: &Tensor, w_scale_blocked: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::gelu_mxfp8_linear(x, w_fp8, w_scale_blocked)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, w_fp8, w_scale_blocked);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn adaln_mxfp8_linear_packed(
    x: &Tensor,
    mod_sum: &Tensor,
    w_fp8: &Tensor,
    w_scale_blocked: &Tensor,
    eps: f32,
    leading_dims: &[usize],
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::adaln_mxfp8_linear_packed(x, mod_sum, w_fp8, w_scale_blocked, eps, leading_dims)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, mod_sum, w_fp8, w_scale_blocked, eps, leading_dims);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn residual_gate_adaln_mxfp8_linear_packed(
    x: &Tensor,
    y: &Tensor,
    mod_prev: &Tensor,
    mod_next: &Tensor,
    w_fp8: &Tensor,
    w_scale_blocked: &Tensor,
    eps: f32,
    leading_dims: &[usize],
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::residual_gate_adaln_mxfp8_linear_packed(
            x,
            y,
            mod_prev,
            mod_next,
            w_fp8,
            w_scale_blocked,
            eps,
            leading_dims,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x,
            y,
            mod_prev,
            mod_next,
            w_fp8,
            w_scale_blocked,
            eps,
            leading_dims,
        );
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fused_adaln_layernorm_bf16(
    x: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::fused_adaln_layernorm_bf16(x, scale, shift, eps)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, scale, shift, eps);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fused_adaln_layernorm_packed_bf16(x: &Tensor, mod_sum: &Tensor, eps: f32) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::fused_adaln_layernorm_packed_bf16(x, mod_sum, eps)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, mod_sum, eps);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fused_rope_3d_bshd_bf16(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::fused_rope_3d_bshd_bf16(x, cos, sin)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, cos, sin);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fused_residual_gate_bf16(x: &Tensor, y: &Tensor, gate: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::fused_residual_gate_bf16(x, y, gate)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, y, gate);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn fused_residual_gate_packed_bf16(x: &Tensor, y: &Tensor, mod_sum: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::fused_residual_gate_packed_bf16(x, y, mod_sum)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, y, mod_sum);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn adaln_quantize_nvfp4_bf16(
    x: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    eps: f32,
) -> Result<Nvfp4Quantized> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::adaln_quantize_nvfp4_bf16(x, scale, shift, eps)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, scale, shift, eps);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn nvfp4_linear_prequant(
    xq: &Nvfp4Quantized,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
    leading_dims: &[usize],
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::nvfp4_linear_prequant(xq, w_fp4, w_scale_blocked, w_scale_2, leading_dims)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (xq, w_fp4, w_scale_blocked, w_scale_2, leading_dims);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn flash_attn_fa2_bshd_strided_v(
    q: &Tensor,
    k: &Tensor,
    v_packed: &Tensor,
    v_row_stride: usize,
    v_col_offset: usize,
    scale: f32,
    is_causal: bool,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::flash_attn_fa2_bshd_strided_v(
            q,
            k,
            v_packed,
            v_row_stride,
            v_col_offset,
            scale,
            is_causal,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v_packed, v_row_stride, v_col_offset, scale, is_causal);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn fused_rmsnorm_rope_3d_bshd_bf16(
    x: &Tensor,
    weight: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    h: usize,
    d: usize,
    x_row_stride: usize,
    x_col_offset: usize,
    eps: f32,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::fused_rmsnorm_rope_3d_bshd_bf16(
            x,
            weight,
            cos,
            sin,
            h,
            d,
            x_row_stride,
            x_col_offset,
            eps,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, weight, cos, sin, h, d, x_row_stride, x_col_offset, eps);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

pub fn gelu_nvfp4_linear(
    x: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::gelu_nvfp4_linear(x, w_fp4, w_scale_blocked, w_scale_2)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, w_fp4, w_scale_blocked, w_scale_2);
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn adaln_nvfp4_linear(
    x: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
    eps: f32,
    leading_dims: &[usize],
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::adaln_nvfp4_linear(
            x,
            scale,
            shift,
            w_fp4,
            w_scale_blocked,
            w_scale_2,
            eps,
            leading_dims,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x,
            scale,
            shift,
            w_fp4,
            w_scale_blocked,
            w_scale_2,
            eps,
            leading_dims,
        );
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn adaln_nvfp4_linear_packed(
    x: &Tensor,
    mod_sum: &Tensor,
    w_fp4: &Tensor,
    w_scale_blocked: &Tensor,
    w_scale_2: f32,
    eps: f32,
    leading_dims: &[usize],
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::adaln_nvfp4_linear_packed(
            x,
            mod_sum,
            w_fp4,
            w_scale_blocked,
            w_scale_2,
            eps,
            leading_dims,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x,
            mod_sum,
            w_fp4,
            w_scale_blocked,
            w_scale_2,
            eps,
            leading_dims,
        );
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn adaln_nvfp4_qkv(
    x: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    wq: &Tensor,
    wqs: &Tensor,
    s2q: f32,
    wk: &Tensor,
    wks: &Tensor,
    s2k: f32,
    wv: &Tensor,
    wvs: &Tensor,
    s2v: f32,
    eps: f32,
    b: usize,
    sq: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::adaln_nvfp4_qkv(
            x, scale, shift, wq, wqs, s2q, wk, wks, s2k, wv, wvs, s2v, eps, b, sq,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x, scale, shift, wq, wqs, s2q, wk, wks, s2k, wv, wvs, s2v, eps, b, sq,
        );
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn adaln_nvfp4_qkv_packed(
    x: &Tensor,
    mod_sum: &Tensor,
    wq: &Tensor,
    wqs: &Tensor,
    s2q: f32,
    wk: &Tensor,
    wks: &Tensor,
    s2k: f32,
    wv: &Tensor,
    wvs: &Tensor,
    s2v: f32,
    eps: f32,
    b: usize,
    sq: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    {
        cuda_impl::adaln_nvfp4_qkv_packed(
            x, mod_sum, wq, wqs, s2q, wk, wks, s2k, wv, wvs, s2v, eps, b, sq,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            x, mod_sum, wq, wqs, s2q, wk, wks, s2k, wv, wvs, s2v, eps, b, sq,
        );
        candle_core::bail!("anima-cuda-ops compiled without `cuda` feature")
    }
}
