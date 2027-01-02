use anima_tensor::{Device, Error, Result, Tensor};

fn no_cuda() -> Error {
    Error::Unsupported("anima-cuda-ops compiled without `cuda` feature".to_string())
}

#[derive(Clone)]
pub struct NativeGpuMxfp8QuantResult {
    pub weight: Tensor,
    pub scale_blocked: Tensor,
    pub scale_shape: [usize; 2],
    pub metrics: Option<(f32, f32, f32)>,
}

#[derive(Clone)]
pub struct NativeGpuNvfp4QuantResult {
    pub weight: Tensor,
    pub scale_blocked: Tensor,
    pub scale_2: f32,
    pub scale_shape: [usize; 2],
    pub deq: Option<Tensor>,
    pub metrics: Option<(f32, f32, f32)>,
}

pub struct NativeCudaGraphExec;

pub fn flash_attn_bf16(
    _q: &Tensor,
    _k: &Tensor,
    _v: &Tensor,
    _scale: f32,
    _is_causal: bool,
) -> Result<Tensor> {
    Err(no_cuda())
}
#[allow(clippy::too_many_arguments)]
pub fn sage2pp_bshd_bf16(
    _q: &Tensor,
    _k: &Tensor,
    _v: &Tensor,
    _v_row_stride: usize,
    _v_col_offset: usize,
    _sm_scale: f32,
    _is_causal: bool,
) -> Result<Tensor> {
    Err(no_cuda())
}
#[allow(clippy::too_many_arguments)]
pub fn sage2pp_qkv_rope_bshd_bf16(
    _qkv: &Tensor,
    _q_norm_w: &Tensor,
    _k_norm_w: &Tensor,
    _cos: &Tensor,
    _sin: &Tensor,
    _h: usize,
    _d: usize,
    _eps: f32,
    _sm_scale: f32,
) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn attn_bshd_auto(
    _q: &Tensor,
    _k: &Tensor,
    _v: &Tensor,
    _sm_scale: f32,
    _is_causal: bool,
) -> Result<Tensor> {
    Err(no_cuda())
}
#[allow(clippy::too_many_arguments)]
pub fn attn_bshd_strided_v_auto(
    _q: &Tensor,
    _k: &Tensor,
    _v_packed: &Tensor,
    _v_row_stride: usize,
    _v_col_offset: usize,
    _sm_scale: f32,
    _is_causal: bool,
) -> Result<Tensor> {
    Err(no_cuda())
}
#[allow(clippy::too_many_arguments)]
pub fn fused_rmsnorm_rope_interleaved_bshd_bf16(
    _x: &Tensor,
    _weight: &Tensor,
    _cos: &Tensor,
    _sin: &Tensor,
    _h: usize,
    _d: usize,
    _x_row_stride: usize,
    _x_col_offset: usize,
    _eps: f32,
) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn fused_rmsnorm_tanh_gate_res_bf16(
    _x: &Tensor,
    _y: &Tensor,
    _norm_w: &Tensor,
    _gate: &Tensor,
    _eps: f32,
) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn fused_swiglu_bf16(_up_gate: &Tensor) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn fused_swiglu_split_bf16(_x1: &Tensor, _x3: &Tensor) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn swiglu_nvfp4_linear(
    _up_gate: &Tensor,
    _w_fp4: &Tensor,
    _w_scale: &Tensor,
    _scale_2: f32,
) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn swiglu_split_nvfp4_linear(
    _x1: &Tensor,
    _x3: &Tensor,
    _w_fp4: &Tensor,
    _w_scale: &Tensor,
    _scale_2: f32,
) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn nvfp4_linear(
    _x: &Tensor,
    _w_fp4: &Tensor,
    _w_scale: &Tensor,
    _scale_2: f32,
) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn mxfp8_linear(_x: &Tensor, _w_fp8: &Tensor, _w_scale: &Tensor) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn dequant_int8_rowwise_bf16(_w_i8: &Tensor, _w_scale_f32: &Tensor) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn int8_convrot_linear_bf16(
    _x: &Tensor,
    _w_i8: &Tensor,
    _w_scale_f32: &Tensor,
    _convrot_groupsize: usize,
) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn situ_int8_convrot_linear_bf16(
    _up_gate: &Tensor,
    _w_i8: &Tensor,
    _w_scale_f32: &Tensor,
    _convrot_groupsize: usize,
) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn fused_rmsnorm_bf16(_x: &Tensor, _weight: &Tensor, _eps: f32) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn fused_adaln_layernorm_bf16(
    _x: &Tensor,
    _scale: &Tensor,
    _shift: &Tensor,
    _eps: f32,
) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn fused_residual_gate_bf16(_x: &Tensor, _y: &Tensor, _gate: &Tensor) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn fused_rope_3d_bshd_bf16(_x: &Tensor, _cos: &Tensor, _sin: &Tensor) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn fused_modulated_rmsnorm_bf16(
    _x: &Tensor,
    _weight: &Tensor,
    _scale: Option<&Tensor>,
    _shift: Option<&Tensor>,
    _eps: f32,
) -> Result<Tensor> {
    Err(no_cuda())
}
#[allow(clippy::too_many_arguments)]
pub fn fused_rmsnorm_rope_split_half_bshd_bf16(
    _x: &Tensor,
    _weight: &Tensor,
    _cos: &Tensor,
    _sin: &Tensor,
    _h: usize,
    _d: usize,
    _x_row_stride: usize,
    _x_col_offset: usize,
    _eps: f32,
) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn fused_situ_bf16(_up_gate: &Tensor) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn moss_residual_gate_bf16(_x: &Tensor, _y: &Tensor, _gate: &Tensor) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn fused_adaln_layernorm_packed_bf16(
    _x: &Tensor,
    _mod_sum: &Tensor,
    _eps: f32,
) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn fused_residual_gate_packed_bf16(
    _x: &Tensor,
    _y: &Tensor,
    _mod_sum: &Tensor,
) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn residual_gate_adaln_layernorm_packed_bf16(
    _x: &Tensor,
    _y: &Tensor,
    _mod_prev: &Tensor,
    _mod_next: &Tensor,
    _eps: f32,
) -> Result<(Tensor, Tensor)> {
    Err(no_cuda())
}
#[allow(clippy::too_many_arguments)]
pub fn fused_rmsnorm_rope_3d_bshd_bf16(
    _x: &Tensor,
    _weight: &Tensor,
    _cos: &Tensor,
    _sin: &Tensor,
    _h: usize,
    _d: usize,
    _x_row_stride: usize,
    _x_col_offset: usize,
    _eps: f32,
) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn quantize_weight_mxfp8_f32_gpu(
    _w_f32: &Tensor,
    _imp: Option<&Tensor>,
    _mode: i32,
    _compute_metrics: bool,
) -> Result<NativeGpuMxfp8QuantResult> {
    Err(no_cuda())
}
pub fn quantize_weight_nvfp4_f32_gpu(
    _w_f32: &Tensor,
    _imp: Option<&Tensor>,
    _mode: i32,
    _scale_2: f32,
    _return_deq: bool,
    _compute_metrics: bool,
) -> Result<NativeGpuNvfp4QuantResult> {
    Err(no_cuda())
}
pub fn eval_quant_metrics_f32_gpu(
    _orig: &Tensor,
    _recon_a: &Tensor,
    _recon_b: Option<&Tensor>,
) -> Result<(f32, f32, f32)> {
    Err(no_cuda())
}
pub fn quantize_weight_mxfp8_gptq_f32_gpu(
    _w_f32: &Tensor,
    _imp: &Tensor,
    _u_tiles: &Tensor,
    _u_valid: &Tensor,
    _tile_size: usize,
    _compute_metrics: bool,
) -> Result<NativeGpuMxfp8QuantResult> {
    Err(no_cuda())
}
#[allow(clippy::too_many_arguments)]
pub fn quantize_weight_nvfp4_gptq_f32_gpu(
    _w_f32: &Tensor,
    _imp: &Tensor,
    _u_tiles: &Tensor,
    _u_valid: &Tensor,
    _tile_size: usize,
    _scale_2: f32,
    _return_deq: bool,
    _compute_metrics: bool,
) -> Result<NativeGpuNvfp4QuantResult> {
    Err(no_cuda())
}
pub fn copy_tensor_inplace(_dst: &Tensor, _src: &Tensor) -> Result<()> {
    Err(no_cuda())
}
pub fn copy_f32_to_bf16(_dst_bf16: &Tensor, _src_f32: &Tensor) -> Result<()> {
    Err(no_cuda())
}
pub fn fill_scalar_bf16(_dst: &Tensor, _val: f32) -> Result<()> {
    Err(no_cuda())
}
pub fn fill_scalar_f32(_dst: &Tensor, _val: f32) -> Result<()> {
    Err(no_cuda())
}
pub fn philox_randn_f32(
    _shape: &[usize],
    _seed: u64,
    _offset: u64,
    _dev: &Device,
) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn euler_step_f32_v(_x_f32_inout: &Tensor, _v_f32: &Tensor, _dt: f32) -> Result<()> {
    Err(no_cuda())
}
#[allow(clippy::too_many_arguments)]
pub fn dpmpp2m_step_f32_v(
    _x_f32_inout: &Tensor,
    _v_f32: &Tensor,
    _prev_x0_f32_inout: &Tensor,
    _has_prev: bool,
    _sigma: f32,
    _ratio: f32,
    _corr_coeff: f32,
) -> Result<()> {
    Err(no_cuda())
}
pub fn cfg_euler_step_f32(
    _x_f32_inout: &Tensor,
    _v_b_bf16: &Tensor,
    _batch: usize,
    _cfg: f32,
    _dt: f32,
) -> Result<()> {
    Err(no_cuda())
}
#[allow(clippy::too_many_arguments)]
pub fn cfg_dpmpp2m_step_f32(
    _x_f32_inout: &Tensor,
    _v_b_bf16: &Tensor,
    _prev_x0_f32_inout: &Tensor,
    _has_prev: bool,
    _batch: usize,
    _cfg: f32,
    _sigma: f32,
    _ratio: f32,
    _corr_coeff: f32,
) -> Result<()> {
    Err(no_cuda())
}
pub fn conv2d_nhwc_bf16(
    _x: &Tensor,
    _w_nhwc: &Tensor,
    _bias: Option<&Tensor>,
    _skip: Option<&Tensor>,
    _kh: usize,
    _pad: usize,
) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn fused_nhwc_groupnorm_bf16(
    _x: &Tensor,
    _weight: &Tensor,
    _bias: &Tensor,
    _groups: usize,
    _eps: f32,
    _apply_silu: bool,
) -> Result<Tensor> {
    Err(no_cuda())
}
pub fn fused_nhwc_rmsnorm_bf16(_x: &Tensor, _gamma: &Tensor, _apply_silu: bool) -> Result<Tensor> {
    Err(no_cuda())
}
