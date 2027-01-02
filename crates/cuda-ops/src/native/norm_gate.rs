#[cfg(feature = "cuda")]
use anima_tensor::Shape;
use anima_tensor::{DType, Device, Error, Result, Tensor};

#[cfg(feature = "cuda")]
use super::{alloc_uninit, check_rc};
use super::{require_contig, require_dtype, require_same_device};
#[cfg(feature = "cuda")]
use crate::cuda_impl::ffi::{
    anima_fused_adaln_layernorm_bf16, anima_fused_adaln_layernorm_packed_bf16,
    anima_fused_modulated_rmsnorm_bf16, anima_fused_residual_gate_bf16,
    anima_fused_residual_gate_packed_bf16, anima_fused_rmsnorm_bf16,
    anima_fused_rmsnorm_rope_3d_bshd_bf16, anima_fused_rmsnorm_rope_split_half_bshd_bf16,
    anima_fused_rope_3d_bshd_bf16, anima_fused_situ_bf16, anima_moss_residual_gate_bf16,
    anima_residual_gate_adaln_layernorm_packed_bf16,
};

/// Fused RMSNorm on BF16 `[..., D]` with BF16 weight `[D]`.
pub fn fused_rmsnorm_bf16(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    let dims = x.dims();
    if dims.is_empty() {
        return Err(Error::ShapeMismatch(
            "fused_rmsnorm_bf16 expects rank >= 1".to_string(),
        ));
    }
    let d = dims[dims.len() - 1];
    if weight.elem_count() != d {
        return Err(Error::ShapeMismatch(format!(
            "fused_rmsnorm_bf16 weight len {} != D {d}",
            weight.elem_count()
        )));
    }
    let dev = x.device();
    require_dtype(x, DType::BF16, "x")?;
    require_dtype(weight, DType::BF16, "weight")?;
    require_contig(x, "x")?;
    require_contig(weight, "weight")?;
    require_same_device(&dev, weight, "weight")?;

    match dev {
        Device::Cpu => crate::cpu_ops::norm_gate::fused_rmsnorm_bf16(x, weight, eps),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let rows = x.elem_count() / d;
            let out = alloc_uninit(&ctx, x.shape().clone(), DType::BF16)?;
            // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_fused_rmsnorm_bf16(
                    x.cuda_ptr()?,
                    weight.cuda_ptr()?,
                    out.cuda_mut_ptr()?,
                    rows as i32,
                    d as i32,
                    eps,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_fused_rmsnorm_bf16", rc)?;
            Ok(out)
        }
    }
}

/// Fused AdaLN LayerNorm on BF16 `x` with `scale`/`shift` `[G, D]`.
pub fn fused_adaln_layernorm_bf16(
    x: &Tensor,
    scale: &Tensor,
    shift: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let (g, d) = scale.dims2()?;
    if shift.dims() != scale.dims() {
        return Err(Error::ShapeMismatch(format!(
            "shift shape {:?} != scale shape {:?}",
            shift.dims(),
            scale.dims()
        )));
    }
    let total = x.elem_count();
    if g == 0 || d == 0 || !total.is_multiple_of(g * d) {
        return Err(Error::ShapeMismatch(format!(
            "fused_adaln_layernorm_bf16 mismatch: x={:?}, scale={:?}",
            x.dims(),
            scale.dims()
        )));
    }
    let dev = x.device();
    require_dtype(x, DType::BF16, "x")?;
    require_dtype(scale, DType::BF16, "scale")?;
    require_dtype(shift, DType::BF16, "shift")?;
    require_contig(x, "x")?;
    require_contig(scale, "scale")?;
    require_contig(shift, "shift")?;
    require_same_device(&dev, scale, "scale")?;
    require_same_device(&dev, shift, "shift")?;

    match dev {
        Device::Cpu => crate::cpu_ops::norm_gate::fused_adaln_layernorm_bf16(x, scale, shift, eps),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let s = total / (g * d);
            let out = alloc_uninit(&ctx, x.shape().clone(), DType::BF16)?;
            // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_fused_adaln_layernorm_bf16(
                    x.cuda_ptr()?,
                    scale.cuda_ptr()?,
                    shift.cuda_ptr()?,
                    out.cuda_mut_ptr()?,
                    g as i32,
                    s as i32,
                    d as i32,
                    eps,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_fused_adaln_layernorm_bf16", rc)?;
            Ok(out)
        }
    }
}

/// Fused `out = x + gate * y` on BF16 tensors with `gate` `[G, D]`.
pub fn fused_residual_gate_bf16(x: &Tensor, y: &Tensor, gate: &Tensor) -> Result<Tensor> {
    let (g, d) = gate.dims2()?;
    let total = x.elem_count();
    if g == 0 || d == 0 || !total.is_multiple_of(g * d) || y.dims() != x.dims() {
        return Err(Error::ShapeMismatch(format!(
            "fused_residual_gate_bf16 mismatch: x={:?}, y={:?}, gate={:?}",
            x.dims(),
            y.dims(),
            gate.dims()
        )));
    }
    let dev = x.device();
    require_dtype(x, DType::BF16, "x")?;
    require_dtype(y, DType::BF16, "y")?;
    require_dtype(gate, DType::BF16, "gate")?;
    require_contig(x, "x")?;
    require_contig(y, "y")?;
    require_contig(gate, "gate")?;
    require_same_device(&dev, y, "y")?;
    require_same_device(&dev, gate, "gate")?;

    match dev {
        Device::Cpu => crate::cpu_ops::norm_gate::fused_residual_gate_bf16(x, y, gate),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let s = total / (g * d);
            let out = alloc_uninit(&ctx, x.shape().clone(), DType::BF16)?;
            // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_fused_residual_gate_bf16(
                    x.cuda_ptr()?,
                    y.cuda_ptr()?,
                    gate.cuda_ptr()?,
                    out.cuda_mut_ptr()?,
                    g as i32,
                    s as i32,
                    d as i32,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_fused_residual_gate_bf16", rc)?;
            Ok(out)
        }
    }
}

/// Fused 3D RoPE on BF16 BSHD `[B, S, H, D]` with BF16 `cos`/`sin`.
pub fn fused_rope_3d_bshd_bf16(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (_b, _s, _h, _d) = x.dims4()?;
    let dev = x.device();
    require_dtype(x, DType::BF16, "x")?;
    require_dtype(cos, DType::BF16, "cos")?;
    require_dtype(sin, DType::BF16, "sin")?;
    require_contig(x, "x")?;
    require_contig(cos, "cos")?;
    require_contig(sin, "sin")?;
    require_same_device(&dev, cos, "cos")?;
    require_same_device(&dev, sin, "sin")?;

    match dev {
        Device::Cpu => crate::cpu_ops::norm_gate::fused_rope_3d_bshd_bf16(x, cos, sin),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let (b, s, h, d) = x.dims4()?;
            let out = alloc_uninit(&ctx, (b, s, h, d), DType::BF16)?;
            // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_fused_rope_3d_bshd_bf16(
                    x.cuda_ptr()?,
                    cos.cuda_ptr()?,
                    sin.cuda_ptr()?,
                    out.cuda_mut_ptr()?,
                    b as i32,
                    s as i32,
                    h as i32,
                    d as i32,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_fused_rope_3d_bshd_bf16", rc)?;
            Ok(out)
        }
    }
}

/// Fused MOSS modulated RMSNorm: `rms_norm(x, weight, eps) * (1 + scale) + shift`.
pub fn fused_modulated_rmsnorm_bf16(
    x: &Tensor,
    weight: &Tensor,
    scale: Option<&Tensor>,
    shift: Option<&Tensor>,
    eps: f32,
) -> Result<Tensor> {
    let (_b, _s, d) = x.dims3()?;
    if weight.elem_count() != d {
        return Err(Error::ShapeMismatch(format!(
            "fused_modulated_rmsnorm_bf16 weight len {} != D {d}",
            weight.elem_count()
        )));
    }
    if shift.is_some() && scale.is_none() {
        return Err(Error::InvalidArg(
            "fused_modulated_rmsnorm_bf16 requires scale when shift is provided".to_string(),
        ));
    }
    let dev = x.device();
    require_dtype(x, DType::BF16, "x")?;
    require_dtype(weight, DType::BF16, "weight")?;
    require_contig(x, "x")?;
    require_contig(weight, "weight")?;
    require_same_device(&dev, weight, "weight")?;
    if let Some(sc) = scale {
        require_dtype(sc, DType::BF16, "scale")?;
        require_contig(sc, "scale")?;
        require_same_device(&dev, sc, "scale")?;
    }
    if let Some(sh) = shift {
        require_dtype(sh, DType::BF16, "shift")?;
        require_contig(sh, "shift")?;
        require_same_device(&dev, sh, "shift")?;
    }

    match dev {
        Device::Cpu => {
            crate::cpu_ops::norm_gate::fused_modulated_rmsnorm_bf16(x, weight, scale, shift, eps)
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let (b, s, d) = x.dims3()?;
            let sc_ptr = match scale {
                Some(sc) => sc.cuda_ptr()?,
                None => std::ptr::null(),
            };
            let sh_ptr = match shift {
                Some(sh) => sh.cuda_ptr()?,
                None => std::ptr::null(),
            };
            let out = alloc_uninit(&ctx, (b, s, d), DType::BF16)?;
            // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_fused_modulated_rmsnorm_bf16(
                    x.cuda_ptr()?,
                    weight.cuda_ptr()?,
                    sc_ptr,
                    sh_ptr,
                    out.cuda_mut_ptr()?,
                    b as i32,
                    s as i32,
                    d as i32,
                    eps,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_fused_modulated_rmsnorm_bf16", rc)?;
            Ok(out)
        }
    }
}

/// Fused RMSNorm + split-half RoPE on BF16 `[B, S, x_row_stride]` with F32 `cos`/`sin` `[S, D/2]`.
#[allow(clippy::too_many_arguments)]
pub fn fused_rmsnorm_rope_split_half_bshd_bf16(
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
    let (_b, s, _) = x.dims3()?;
    if weight.elem_count() != d {
        return Err(Error::ShapeMismatch(format!(
            "fused_rmsnorm_rope_split_half_bshd_bf16 weight len {} != D {d}",
            weight.elem_count()
        )));
    }
    if cos.elem_count() != s * (d / 2) || sin.elem_count() != s * (d / 2) {
        return Err(Error::ShapeMismatch(format!(
            "cos/sin must have {} elems for S={s}, D={d}",
            s * (d / 2)
        )));
    }
    let dev = x.device();
    require_dtype(x, DType::BF16, "x")?;
    require_dtype(weight, DType::BF16, "weight")?;
    require_dtype(cos, DType::F32, "cos")?;
    require_dtype(sin, DType::F32, "sin")?;
    require_contig(x, "x")?;
    require_contig(weight, "weight")?;
    require_contig(cos, "cos")?;
    require_contig(sin, "sin")?;
    require_same_device(&dev, weight, "weight")?;
    require_same_device(&dev, cos, "cos")?;
    require_same_device(&dev, sin, "sin")?;

    match dev {
        Device::Cpu => crate::cpu_ops::norm_gate::fused_rmsnorm_rope_split_half_bshd_bf16(
            x,
            weight,
            cos,
            sin,
            h,
            d,
            x_row_stride,
            x_col_offset,
            eps,
        ),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let (b, s, _) = x.dims3()?;
            let out = alloc_uninit(&ctx, (b, s, h, d), DType::BF16)?;
            // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_fused_rmsnorm_rope_split_half_bshd_bf16(
                    x.cuda_ptr()?,
                    weight.cuda_ptr()?,
                    cos.cuda_ptr()?,
                    sin.cuda_ptr()?,
                    out.cuda_mut_ptr()?,
                    b as i32,
                    s as i32,
                    h as i32,
                    d as i32,
                    x_row_stride as i32,
                    x_col_offset as i32,
                    eps,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_fused_rmsnorm_rope_split_half_bshd_bf16", rc)?;
            Ok(out)
        }
    }
}

/// Fused MOSS SiTU activation on packed BF16 `[..., 2 * ffn_dim]` -> `[..., ffn_dim]`.
pub fn fused_situ_bf16(up_gate: &Tensor) -> Result<Tensor> {
    let dims = up_gate.dims();
    if dims.is_empty() || !dims[dims.len() - 1].is_multiple_of(2) {
        return Err(Error::ShapeMismatch(format!(
            "fused_situ_bf16 expects even last dim, got {dims:?}"
        )));
    }
    require_dtype(up_gate, DType::BF16, "up_gate")?;
    require_contig(up_gate, "up_gate")?;
    match up_gate.device() {
        Device::Cpu => crate::cpu_ops::norm_gate::fused_situ_bf16(up_gate),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let ffn_dim = dims[dims.len() - 1] / 2;
            let rows: usize = dims[..dims.len() - 1].iter().product();
            let mut out_dims = dims.to_vec();
            let last = out_dims.len() - 1;
            out_dims[last] = ffn_dim;
            let out = alloc_uninit(&ctx, Shape::from_dims(&out_dims), DType::BF16)?;
            // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_fused_situ_bf16(
                    up_gate.cuda_ptr()?,
                    out.cuda_mut_ptr()?,
                    rows as i32,
                    ffn_dim as i32,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_fused_situ_bf16", rc)?;
            Ok(out)
        }
    }
}

/// Fused MOSS residual gate: `out = x + gate * y` on BF16 `[B, S, D]`.
pub fn moss_residual_gate_bf16(x: &Tensor, y: &Tensor, gate: &Tensor) -> Result<Tensor> {
    let (b, s, d) = x.dims3()?;
    if y.dims() != [b, s, d] {
        return Err(Error::ShapeMismatch(format!(
            "moss_residual_gate_bf16 mismatch: x={:?}, y={:?}",
            x.dims(),
            y.dims()
        )));
    }
    let dev = x.device();
    require_dtype(x, DType::BF16, "x")?;
    require_dtype(y, DType::BF16, "y")?;
    require_dtype(gate, DType::BF16, "gate")?;
    require_contig(x, "x")?;
    require_contig(y, "y")?;
    require_contig(gate, "gate")?;
    require_same_device(&dev, y, "y")?;
    require_same_device(&dev, gate, "gate")?;

    match dev {
        Device::Cpu => crate::cpu_ops::norm_gate::moss_residual_gate_bf16(x, y, gate),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let (b, s, d) = x.dims3()?;
            let out = alloc_uninit(&ctx, (b, s, d), DType::BF16)?;
            // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_moss_residual_gate_bf16(
                    x.cuda_ptr()?,
                    y.cuda_ptr()?,
                    gate.cuda_ptr()?,
                    out.cuda_mut_ptr()?,
                    b as i32,
                    s as i32,
                    d as i32,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_moss_residual_gate_bf16", rc)?;
            Ok(out)
        }
    }
}

/// Fused packed AdaLN LayerNorm on BF16 `x` `[..., D]` with `mod_sum` `[G, mod_stride >= 2*D]`.
pub fn fused_adaln_layernorm_packed_bf16(x: &Tensor, mod_sum: &Tensor, eps: f32) -> Result<Tensor> {
    let x_dims = x.dims();
    if x_dims.is_empty() {
        return Err(Error::ShapeMismatch(
            "fused_adaln_layernorm_packed_bf16 expects rank >= 1".to_string(),
        ));
    }
    let d = x_dims[x_dims.len() - 1];
    let (g, mod_stride) = mod_sum.dims2()?;
    let total = x.elem_count();
    if g == 0 || d == 0 || mod_stride < 2 * d || !total.is_multiple_of(g * d) {
        return Err(Error::ShapeMismatch(format!(
            "fused_adaln_layernorm_packed_bf16 mismatch: x={:?}, mod_sum={:?}",
            x.dims(),
            mod_sum.dims()
        )));
    }
    let dev = x.device();
    require_dtype(x, DType::BF16, "x")?;
    require_dtype(mod_sum, DType::BF16, "mod_sum")?;
    require_contig(x, "x")?;
    require_contig(mod_sum, "mod_sum")?;
    require_same_device(&dev, mod_sum, "mod_sum")?;

    match dev {
        Device::Cpu => {
            crate::cpu_ops::norm_gate::fused_adaln_layernorm_packed_bf16(x, mod_sum, eps)
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let s = total / (g * d);
            let out = alloc_uninit(&ctx, x.shape().clone(), DType::BF16)?;
            // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_fused_adaln_layernorm_packed_bf16(
                    x.cuda_ptr()?,
                    mod_sum.cuda_ptr()?,
                    out.cuda_mut_ptr()?,
                    g as i32,
                    s as i32,
                    d as i32,
                    mod_stride as i32,
                    eps,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_fused_adaln_layernorm_packed_bf16", rc)?;
            Ok(out)
        }
    }
}

/// Fused packed residual gate `out = x + gate * y` on BF16 tensors with `mod_sum` `[G, mod_stride >= 3*D]`.
pub fn fused_residual_gate_packed_bf16(x: &Tensor, y: &Tensor, mod_sum: &Tensor) -> Result<Tensor> {
    let x_dims = x.dims();
    if x_dims.is_empty() {
        return Err(Error::ShapeMismatch(
            "fused_residual_gate_packed_bf16 expects rank >= 1".to_string(),
        ));
    }
    let d = x_dims[x_dims.len() - 1];
    let (g, mod_stride) = mod_sum.dims2()?;
    let total = x.elem_count();
    if g == 0
        || d == 0
        || mod_stride < 3 * d
        || !total.is_multiple_of(g * d)
        || y.dims() != x.dims()
    {
        return Err(Error::ShapeMismatch(format!(
            "fused_residual_gate_packed_bf16 mismatch: x={:?}, y={:?}, mod_sum={:?}",
            x.dims(),
            y.dims(),
            mod_sum.dims()
        )));
    }
    let dev = x.device();
    require_dtype(x, DType::BF16, "x")?;
    require_dtype(y, DType::BF16, "y")?;
    require_dtype(mod_sum, DType::BF16, "mod_sum")?;
    require_contig(x, "x")?;
    require_contig(y, "y")?;
    require_contig(mod_sum, "mod_sum")?;
    require_same_device(&dev, y, "y")?;
    require_same_device(&dev, mod_sum, "mod_sum")?;

    match dev {
        Device::Cpu => crate::cpu_ops::norm_gate::fused_residual_gate_packed_bf16(x, y, mod_sum),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let s = total / (g * d);
            let out = alloc_uninit(&ctx, x.shape().clone(), DType::BF16)?;
            // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_fused_residual_gate_packed_bf16(
                    x.cuda_ptr()?,
                    y.cuda_ptr()?,
                    mod_sum.cuda_ptr()?,
                    out.cuda_mut_ptr()?,
                    g as i32,
                    s as i32,
                    d as i32,
                    mod_stride as i32,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_fused_residual_gate_packed_bf16", rc)?;
            Ok(out)
        }
    }
}

/// Fused packed residual gate + next AdaLN LayerNorm on BF16 tensors.
pub fn residual_gate_adaln_layernorm_packed_bf16(
    x: &Tensor,
    y: &Tensor,
    mod_prev: &Tensor,
    mod_next: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    let x_dims = x.dims();
    if x_dims.is_empty() {
        return Err(Error::ShapeMismatch(
            "residual_gate_adaln_layernorm_packed_bf16 expects rank >= 1".to_string(),
        ));
    }
    let d = x_dims[x_dims.len() - 1];
    let (g, mod_prev_stride) = mod_prev.dims2()?;
    let (g2, mod_next_stride) = mod_next.dims2()?;
    let total = x.elem_count();
    if g == 0
        || g != g2
        || d == 0
        || mod_prev_stride < 3 * d
        || mod_next_stride < 2 * d
        || !total.is_multiple_of(g * d)
        || y.dims() != x.dims()
    {
        return Err(Error::ShapeMismatch(format!(
            "residual_gate_adaln_layernorm_packed_bf16 mismatch: x={:?}, y={:?}, mp={:?}, mn={:?}",
            x.dims(),
            y.dims(),
            mod_prev.dims(),
            mod_next.dims()
        )));
    }
    let dev = x.device();
    require_dtype(x, DType::BF16, "x")?;
    require_dtype(y, DType::BF16, "y")?;
    require_dtype(mod_prev, DType::BF16, "mod_prev")?;
    require_dtype(mod_next, DType::BF16, "mod_next")?;
    require_contig(x, "x")?;
    require_contig(y, "y")?;
    require_contig(mod_prev, "mod_prev")?;
    require_contig(mod_next, "mod_next")?;
    require_same_device(&dev, y, "y")?;
    require_same_device(&dev, mod_prev, "mod_prev")?;
    require_same_device(&dev, mod_next, "mod_next")?;

    match dev {
        Device::Cpu => crate::cpu_ops::norm_gate::residual_gate_adaln_layernorm_packed_bf16(
            x, y, mod_prev, mod_next, eps,
        ),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let s = total / (g * d);
            let out_x = alloc_uninit(&ctx, x.shape().clone(), DType::BF16)?;
            let out_norm = alloc_uninit(&ctx, x.shape().clone(), DType::BF16)?;
            // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_residual_gate_adaln_layernorm_packed_bf16(
                    x.cuda_ptr()?,
                    y.cuda_ptr()?,
                    mod_prev.cuda_ptr()?,
                    mod_next.cuda_ptr()?,
                    out_x.cuda_mut_ptr()?,
                    out_norm.cuda_mut_ptr()?,
                    g as i32,
                    s as i32,
                    d as i32,
                    mod_prev_stride as i32,
                    mod_next_stride as i32,
                    eps,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_residual_gate_adaln_layernorm_packed_bf16", rc)?;
            Ok((out_x, out_norm))
        }
    }
}

/// Fused RMSNorm + 3D RoPE on BF16 `[B, S, x_row_stride]` with BF16 `cos`/`sin` (`S * D` elements).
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
    let x_dims = x.dims();
    if x_dims.len() < 2 {
        return Err(Error::ShapeMismatch(format!(
            "fused_rmsnorm_rope_3d_bshd_bf16 expects rank >= 2, got {x_dims:?}"
        )));
    }
    let (_b, s) = (x_dims[0], x_dims[1]);
    if weight.elem_count() != d {
        return Err(Error::ShapeMismatch(format!(
            "fused_rmsnorm_rope_3d_bshd_bf16 weight len {} != D {d}",
            weight.elem_count()
        )));
    }
    if cos.elem_count() != s * d || sin.elem_count() != s * d {
        return Err(Error::ShapeMismatch(format!(
            "fused_rmsnorm_rope_3d_bshd_bf16 cos/sin must have {} elems for S={s}, D={d}",
            s * d
        )));
    }
    let dev = x.device();
    require_dtype(x, DType::BF16, "x")?;
    require_dtype(weight, DType::BF16, "weight")?;
    require_dtype(cos, DType::BF16, "cos")?;
    require_dtype(sin, DType::BF16, "sin")?;
    require_contig(x, "x")?;
    require_contig(weight, "weight")?;
    require_contig(cos, "cos")?;
    require_contig(sin, "sin")?;
    require_same_device(&dev, weight, "weight")?;
    require_same_device(&dev, cos, "cos")?;
    require_same_device(&dev, sin, "sin")?;

    match dev {
        Device::Cpu => crate::cpu_ops::norm_gate::fused_rmsnorm_rope_3d_bshd_bf16(
            x,
            weight,
            cos,
            sin,
            h,
            d,
            x_row_stride,
            x_col_offset,
            eps,
        ),
        #[cfg(feature = "cuda")]
        Device::Cuda(ctx) => {
            let (b, s) = (x_dims[0], x_dims[1]);
            let out = alloc_uninit(&ctx, (b, s, h, d), DType::BF16)?;
            // SAFETY: All device pointers come from validated contiguous CUDA tensors on `ctx.compute_stream()`.
            let rc = unsafe {
                anima_fused_rmsnorm_rope_3d_bshd_bf16(
                    x.cuda_ptr()?,
                    weight.cuda_ptr()?,
                    cos.cuda_ptr()?,
                    sin.cuda_ptr()?,
                    out.cuda_mut_ptr()?,
                    b as i32,
                    s as i32,
                    h as i32,
                    d as i32,
                    x_row_stride as i32,
                    x_col_offset as i32,
                    eps,
                    ctx.compute_stream(),
                )
            };
            check_rc("anima_fused_rmsnorm_rope_3d_bshd_bf16", rc)?;
            Ok(out)
        }
    }
}
