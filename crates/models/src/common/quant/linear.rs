use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use candle_core::{DType, Device, DeviceLocation, Tensor};
use candle_nn::{Linear, Module};

use super::dequant::{f32_to_fp8_e4m3, fp8_e4m3_to_f32};
pub use super::lora_bypass::LoraBypass;
use super::{BlockSlabBuilder, LinearLayerLayout, slab_view};

fn is_power_of_four(size: usize) -> bool {
    size >= 4 && size.is_power_of_two() && size.trailing_zeros().is_multiple_of(2)
}

fn build_regular_hadamard_f32(size: usize) -> candle_core::Result<Vec<f32>> {
    if !is_power_of_four(size) {
        candle_core::bail!("ConvRot Hadamard size must be a power of four, got {size}");
    }
    let h4: [f32; 16] = [
        1.0, 1.0, 1.0, -1.0, //
        1.0, 1.0, -1.0, 1.0, //
        1.0, -1.0, 1.0, 1.0, //
        -1.0, 1.0, 1.0, 1.0, //
    ];
    let mut cur = h4.to_vec();
    let mut cur_n = 4usize;
    while cur_n < size {
        let next_n = cur_n * 4;
        let mut next = vec![0.0f32; next_n * next_n];
        for r in 0..cur_n {
            for c in 0..cur_n {
                let v = cur[r * cur_n + c];
                for hr in 0..4 {
                    for hc in 0..4 {
                        next[(r * 4 + hr) * next_n + (c * 4 + hc)] = v * h4[hr * 4 + hc];
                    }
                }
            }
        }
        cur = next;
        cur_n = next_n;
    }
    let inv_sqrt = 1.0f32 / (size as f32).sqrt();
    for v in &mut cur {
        *v *= inv_sqrt;
    }
    Ok(cur)
}

type HadamardCacheKey = (usize, DeviceLocation, DType);

pub fn get_regular_hadamard(
    size: usize,
    device: &Device,
    dtype: DType,
) -> candle_core::Result<Tensor> {
    static CACHE: OnceLock<Mutex<HashMap<HadamardCacheKey, Tensor>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (size, device.location(), dtype);
    if let Some(t) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Ok(t.clone());
    }
    let data = build_regular_hadamard_f32(size)?;
    let t = Tensor::from_vec(data, (size, size), device)?.to_dtype(dtype)?;
    cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, t.clone());
    Ok(t)
}

/// Apply online ConvRot activation rotation: `x_rot = (x grouped) @ H_g`.
pub fn apply_convrot_activation(x: &Tensor, group_size: usize) -> candle_core::Result<Tensor> {
    if group_size == 0 {
        return Ok(x.clone());
    }
    let dims = x.dims();
    let k = dims[dims.len() - 1];
    if !k.is_multiple_of(group_size) {
        candle_core::bail!(
            "input feature dim {k} not divisible by ConvRot group_size {group_size}"
        );
    }
    let leading: usize = dims[..dims.len() - 1].iter().product();
    let n_groups = k / group_size;
    let h = get_regular_hadamard(group_size, x.device(), x.dtype())?;
    let x_g = x.reshape((leading * n_groups, group_size))?;
    let rot = x_g.matmul(&h)?;
    rot.reshape((leading, k))
}

/// Dequantize a raw `i8` matrix stored in `U8` (`[N, K]`) with per-row `F32` scale (`[N, 1]`).
pub fn dequant_int8_rowwise(
    weight_u8: &Tensor,
    scale_f32: &Tensor,
    out_dtype: DType,
) -> candle_core::Result<Tensor> {
    if weight_u8.device().is_cuda() && anima_cuda_ops::cuda_available() {
        let w = anima_cuda_ops::dequant_int8_rowwise_bf16(weight_u8, scale_f32)?;
        return if w.dtype() == out_dtype {
            Ok(w)
        } else {
            w.to_dtype(out_dtype)
        };
    }
    let (n, k) = weight_u8.dims2()?;
    let raw = weight_u8
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<u8>()?;
    let scale_vec = scale_f32
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    if scale_vec.len() != n {
        candle_core::bail!(
            "int8 rowwise scale length mismatch: expected {n}, got {}",
            scale_vec.len()
        );
    }
    let mut out = vec![0.0f32; n * k];
    for (r, &s) in scale_vec.iter().enumerate().take(n) {
        let row_off = r * k;
        for c in 0..k {
            out[row_off + c] = (raw[row_off + c] as i8) as f32 * s;
        }
    }
    Tensor::from_vec(out, (n, k), weight_u8.device())?.to_dtype(out_dtype)
}

/// Unified linear layer supporting dense BF16/F16/F32 weights,
/// GPU-resident Blackwell native `MXFP8` / `NVFP4` Tensor Core weights,
/// `INT8` rowwise (+ optional ConvRot Hadamard rotation) weights,
/// and lossless GPU runtime low-rank `Bypass` LoRA adapters.
#[derive(Debug, Clone)]
pub enum LinearLayer {
    Dense(Linear),
    Mxfp8 {
        weight: Tensor,
        scale: Tensor,
    },
    Nvfp4 {
        weight: Tensor,
        scale: Tensor,
        scale_2: f32,
    },
    Int8Rowwise {
        /// Raw `int8` weight bytes packed as `DType::U8` with shape `[N, K]`.
        weight: Tensor,
        /// Per-row `F32` scale tensor with shape `[N, 1]`.
        scale: Tensor,
        /// Regular Hadamard group size (`0` = disabled, `256` = standard ConvRot).
        convrot_groupsize: usize,
    },
    Bypass {
        base: Box<LinearLayer>,
        lora: LoraBypass,
    },
}

impl LinearLayer {
    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            LinearLayer::Dense(l) => {
                let dims = x.dims();
                if dims.len() <= 3 {
                    return l.forward(x);
                }
                let last = dims[dims.len() - 1];
                let leading: usize = dims[..dims.len() - 1].iter().product();
                let flat = x.reshape((leading, last))?;
                let out = l.forward(&flat)?;
                let out_dim = out.dims()[1];
                let mut new_dims = dims[..dims.len() - 1].to_vec();
                new_dims.push(out_dim);
                out.reshape(new_dims)
            }
            LinearLayer::Mxfp8 { weight, scale } => anima_cuda_ops::mxfp8_linear(x, weight, scale),
            LinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => anima_cuda_ops::nvfp4_linear(x, weight, scale, *scale_2),
            LinearLayer::Int8Rowwise {
                weight,
                scale,
                convrot_groupsize,
            } => {
                let dims = x.dims();
                let k = dims[dims.len() - 1];
                let leading: usize = dims[..dims.len() - 1].iter().product();
                let x2 = if *convrot_groupsize > 0 {
                    apply_convrot_activation(x, *convrot_groupsize)?
                } else {
                    x.reshape((leading, k))?
                };
                let w_deq = dequant_int8_rowwise(weight, scale, x2.dtype())?;
                let out = x2.matmul(&w_deq.t()?)?;
                let n = out.dims()[1];
                let mut new_dims = dims[..dims.len() - 1].to_vec();
                new_dims.push(n);
                out.reshape(new_dims)
            }
            LinearLayer::Bypass { base, lora } => {
                if anima_cuda_ops::cuda_available()
                    && x.device().is_cuda()
                    && x.dtype() == DType::BF16
                {
                    let lora_out = lora.forward(x)?;
                    if lora_out.is_contiguous() && lora_out.dtype() == DType::BF16 {
                        match base.as_ref() {
                            LinearLayer::Mxfp8 { weight, scale } => {
                                anima_cuda_ops::mxfp8_linear_add_inplace(
                                    x, weight, scale, &lora_out,
                                )?;
                                return Ok(lora_out);
                            }
                            LinearLayer::Nvfp4 {
                                weight,
                                scale,
                                scale_2,
                            } => {
                                anima_cuda_ops::nvfp4_linear_add_inplace(
                                    x, weight, scale, *scale_2, &lora_out,
                                )?;
                                return Ok(lora_out);
                            }
                            _ => return base.forward(x)? + lora_out,
                        }
                    }
                    return base.forward(x)? + lora_out;
                }
                base.forward(x)? + lora.forward(x)?
            }
        }
    }

    pub fn estimated_bytes(&self) -> usize {
        match self {
            LinearLayer::Dense(l) => {
                let w = l.weight();
                let wb = w.elem_count() * w.dtype().size_in_bytes();
                let bb = l
                    .bias()
                    .map(|b| b.elem_count() * b.dtype().size_in_bytes())
                    .unwrap_or(0);
                wb + bb
            }
            LinearLayer::Mxfp8 { weight, scale }
            | LinearLayer::Nvfp4 { weight, scale, .. }
            | LinearLayer::Int8Rowwise { weight, scale, .. } => {
                weight.elem_count() * weight.dtype().size_in_bytes()
                    + scale.elem_count() * scale.dtype().size_in_bytes()
            }
            LinearLayer::Bypass { base, lora } => base.estimated_bytes() + lora.estimated_bytes(),
        }
    }

    pub fn is_on_gpu(&self) -> bool {
        match self {
            LinearLayer::Dense(l) => l.weight().device().is_cuda(),
            LinearLayer::Mxfp8 { weight, .. }
            | LinearLayer::Nvfp4 { weight, .. }
            | LinearLayer::Int8Rowwise { weight, .. } => weight.device().is_cuda(),
            LinearLayer::Bypass { base, .. } => base.is_on_gpu(),
        }
    }

    pub fn move_to_device(&mut self, device: &Device) -> candle_core::Result<()> {
        match self {
            LinearLayer::Dense(l) => {
                let w = l.weight().to_device(device)?;
                let b = match l.bias() {
                    Some(b) => Some(b.to_device(device)?),
                    None => None,
                };
                *l = Linear::new(w, b);
                Ok(())
            }
            LinearLayer::Mxfp8 { weight, scale }
            | LinearLayer::Nvfp4 { weight, scale, .. }
            | LinearLayer::Int8Rowwise { weight, scale, .. } => {
                *weight = weight.to_device(device)?;
                *scale = scale.to_device(device)?;
                Ok(())
            }
            LinearLayer::Bypass { base, lora } => {
                base.move_to_device(device)?;
                lora.move_to_device(device)
            }
        }
    }

    pub fn clone_to_device(&self, device: &Device) -> candle_core::Result<Self> {
        match self {
            LinearLayer::Dense(l) => {
                let w = l.weight().to_device(device)?;
                let b = match l.bias() {
                    Some(b) => Some(b.to_device(device)?),
                    None => None,
                };
                Ok(LinearLayer::Dense(Linear::new(w, b)))
            }
            LinearLayer::Mxfp8 { weight, scale } => Ok(LinearLayer::Mxfp8 {
                weight: weight.to_device(device)?,
                scale: scale.to_device(device)?,
            }),
            LinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => Ok(LinearLayer::Nvfp4 {
                weight: weight.to_device(device)?,
                scale: scale.to_device(device)?,
                scale_2: *scale_2,
            }),
            LinearLayer::Int8Rowwise {
                weight,
                scale,
                convrot_groupsize,
            } => Ok(LinearLayer::Int8Rowwise {
                weight: weight.to_device(device)?,
                scale: scale.to_device(device)?,
                convrot_groupsize: *convrot_groupsize,
            }),
            LinearLayer::Bypass { base, lora } => Ok(LinearLayer::Bypass {
                base: Box::new(base.clone_to_device(device)?),
                lora: lora.clone_to_device(device)?,
            }),
        }
    }

    pub fn pin_cpu_tensors(&self, out: &mut Vec<std::sync::Arc<anima_cuda_ops::PinnedHostGuard>>) {
        match self {
            LinearLayer::Dense(l) => {
                if let Some(g) = anima_cuda_ops::pin_cpu_tensor(l.weight()) {
                    out.push(std::sync::Arc::new(g));
                }
                if let Some(b) = l.bias()
                    && let Some(g) = anima_cuda_ops::pin_cpu_tensor(b)
                {
                    out.push(std::sync::Arc::new(g));
                }
            }
            LinearLayer::Mxfp8 { weight, scale }
            | LinearLayer::Nvfp4 { weight, scale, .. }
            | LinearLayer::Int8Rowwise { weight, scale, .. } => {
                if let Some(g) = anima_cuda_ops::pin_cpu_tensor(weight) {
                    out.push(std::sync::Arc::new(g));
                }
                if let Some(g) = anima_cuda_ops::pin_cpu_tensor(scale) {
                    out.push(std::sync::Arc::new(g));
                }
            }
            LinearLayer::Bypass { base, lora } => {
                base.pin_cpu_tensors(out);
                lora.pin_cpu_tensors(out);
            }
        }
    }

    pub fn clone_to_gpu_async(&self, gpu: &Device) -> candle_core::Result<Self> {
        match self {
            LinearLayer::Dense(l) => {
                let w = anima_cuda_ops::copy_h2d_async_tensor(l.weight(), gpu)?;
                let b = match l.bias() {
                    Some(b) => Some(anima_cuda_ops::copy_h2d_async_tensor(b, gpu)?),
                    None => None,
                };
                Ok(LinearLayer::Dense(Linear::new(w, b)))
            }
            LinearLayer::Mxfp8 { weight, scale } => Ok(LinearLayer::Mxfp8 {
                weight: anima_cuda_ops::copy_h2d_async_tensor(weight, gpu)?,
                scale: anima_cuda_ops::copy_h2d_async_tensor(scale, gpu)?,
            }),
            LinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => Ok(LinearLayer::Nvfp4 {
                weight: anima_cuda_ops::copy_h2d_async_tensor(weight, gpu)?,
                scale: anima_cuda_ops::copy_h2d_async_tensor(scale, gpu)?,
                scale_2: *scale_2,
            }),
            LinearLayer::Int8Rowwise {
                weight,
                scale,
                convrot_groupsize,
            } => Ok(LinearLayer::Int8Rowwise {
                weight: anima_cuda_ops::copy_h2d_async_tensor(weight, gpu)?,
                scale: anima_cuda_ops::copy_h2d_async_tensor(scale, gpu)?,
                convrot_groupsize: *convrot_groupsize,
            }),
            LinearLayer::Bypass { base, lora } => Ok(LinearLayer::Bypass {
                base: Box::new(base.clone_to_gpu_async(gpu)?),
                lora: lora.clone_to_gpu_async(gpu)?,
            }),
        }
    }

    pub fn is_nvfp4(&self) -> bool {
        matches!(self, LinearLayer::Nvfp4 { .. })
    }

    pub fn is_mxfp8(&self) -> bool {
        matches!(self, LinearLayer::Mxfp8 { .. })
    }

    pub fn has_timestep_gated_lora(&self) -> bool {
        match self {
            LinearLayer::Bypass { lora, .. } => lora.has_timestep_range(),
            _ => false,
        }
    }

    pub fn update_lora_strengths(&mut self, strengths: &[f32]) -> candle_core::Result<bool> {
        match self {
            LinearLayer::Bypass { lora, .. } => lora.set_strengths(strengths),
            _ => Ok(true),
        }
    }

    pub fn nvfp4_parts(&self) -> Option<(&Tensor, &Tensor, f32)> {
        match self {
            LinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => Some((weight, scale, *scale_2)),
            _ => None,
        }
    }

    pub fn mxfp8_parts(&self) -> Option<(&Tensor, &Tensor)> {
        match self {
            LinearLayer::Mxfp8 { weight, scale } => Some((weight, scale)),
            _ => None,
        }
    }

    pub fn base_nvfp4_parts(&self) -> Option<(&Tensor, &Tensor, f32, Option<&LoraBypass>)> {
        match self {
            LinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => Some((weight, scale, *scale_2, None)),
            LinearLayer::Bypass { base, lora } => match base.as_ref() {
                LinearLayer::Nvfp4 {
                    weight,
                    scale,
                    scale_2,
                } => Some((weight, scale, *scale_2, Some(lora))),
                _ => None,
            },
            LinearLayer::Dense(_) | LinearLayer::Mxfp8 { .. } | LinearLayer::Int8Rowwise { .. } => {
                None
            }
        }
    }

    pub fn base_mxfp8_parts(&self) -> Option<(&Tensor, &Tensor, Option<&LoraBypass>)> {
        match self {
            LinearLayer::Mxfp8 { weight, scale } => Some((weight, scale, None)),
            LinearLayer::Bypass { base, lora } => match base.as_ref() {
                LinearLayer::Mxfp8 { weight, scale } => Some((weight, scale, Some(lora))),
                _ => None,
            },
            LinearLayer::Dense(_) | LinearLayer::Nvfp4 { .. } | LinearLayer::Int8Rowwise { .. } => {
                None
            }
        }
    }

    pub fn pack_to_slabs(
        &self,
        builder: &mut BlockSlabBuilder,
    ) -> candle_core::Result<Option<LinearLayerLayout>> {
        match self {
            LinearLayer::Dense(l) => {
                let Some(w) = builder.push_bf16(l.weight())? else {
                    return Ok(None);
                };
                let b = match l.bias() {
                    Some(bias) => match builder.push_bf16(bias)? {
                        Some(d) => Some(d),
                        None => return Ok(None),
                    },
                    None => None,
                };
                Ok(Some(LinearLayerLayout::Dense { weight: w, bias: b }))
            }
            LinearLayer::Mxfp8 { weight, scale } => {
                let (Some(w), Some(s)) = (builder.push_u8(weight)?, builder.push_u8(scale)?) else {
                    return Ok(None);
                };
                Ok(Some(LinearLayerLayout::Mxfp8 {
                    weight: w,
                    scale: s,
                }))
            }
            LinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => {
                let (Some(w), Some(s)) = (builder.push_u8(weight)?, builder.push_u8(scale)?) else {
                    return Ok(None);
                };
                Ok(Some(LinearLayerLayout::Nvfp4 {
                    weight: w,
                    scale: s,
                    scale_2: *scale_2,
                }))
            }
            LinearLayer::Int8Rowwise { .. } => Ok(None),
            LinearLayer::Bypass { base, lora } => {
                let (Some(bl), Some(ll)) =
                    (base.pack_to_slabs(builder)?, lora.pack_to_slabs(builder)?)
                else {
                    return Ok(None);
                };
                Ok(Some(LinearLayerLayout::Bypass {
                    base: Box::new(bl),
                    lora: ll,
                }))
            }
        }
    }

    pub fn from_slab_views(
        layout: &LinearLayerLayout,
        u8_slab: &Tensor,
        bf16_slab: &Tensor,
    ) -> candle_core::Result<Self> {
        match layout {
            LinearLayerLayout::Dense { weight, bias } => {
                let w = slab_view(bf16_slab, weight)?;
                let b = match bias {
                    Some(bd) => Some(slab_view(bf16_slab, bd)?),
                    None => None,
                };
                Ok(LinearLayer::Dense(Linear::new(w, b)))
            }
            LinearLayerLayout::Mxfp8 { weight, scale } => Ok(LinearLayer::Mxfp8 {
                weight: slab_view(u8_slab, weight)?,
                scale: slab_view(u8_slab, scale)?,
            }),
            LinearLayerLayout::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => Ok(LinearLayer::Nvfp4 {
                weight: slab_view(u8_slab, weight)?,
                scale: slab_view(u8_slab, scale)?,
                scale_2: *scale_2,
            }),
            LinearLayerLayout::Bypass { base, lora } => Ok(LinearLayer::Bypass {
                base: Box::new(Self::from_slab_views(base, u8_slab, bf16_slab)?),
                lora: LoraBypass::from_slab_views(lora, bf16_slab)?,
            }),
        }
    }

    pub fn forward_after_gelu(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        if let LinearLayer::Bypass { base, lora } = self {
            let gx = x.gelu_erf()?;
            if anima_cuda_ops::cuda_available()
                && gx.device().is_cuda()
                && gx.dtype() == DType::BF16
            {
                let lora_out = lora.forward(&gx)?;
                if lora_out.is_contiguous() && lora_out.dtype() == DType::BF16 {
                    match base.as_ref() {
                        LinearLayer::Mxfp8 { weight, scale } => {
                            anima_cuda_ops::mxfp8_linear_add_inplace(
                                &gx, weight, scale, &lora_out,
                            )?;
                            return Ok(lora_out);
                        }
                        LinearLayer::Nvfp4 {
                            weight,
                            scale,
                            scale_2,
                        } => {
                            anima_cuda_ops::nvfp4_linear_add_inplace(
                                &gx, weight, scale, *scale_2, &lora_out,
                            )?;
                            return Ok(lora_out);
                        }
                        _ => return base.forward(&gx)? + lora_out,
                    }
                }
                return base.forward(&gx)? + lora_out;
            }
            return base.forward(&gx)? + lora.forward(&gx)?;
        }
        if anima_cuda_ops::cuda_available() && x.device().is_cuda() && x.dtype() == DType::BF16 {
            match self {
                LinearLayer::Nvfp4 {
                    weight,
                    scale,
                    scale_2,
                } => return anima_cuda_ops::gelu_nvfp4_linear(x, weight, scale, *scale_2),
                LinearLayer::Mxfp8 { weight, scale } => {
                    return anima_cuda_ops::gelu_mxfp8_linear(x, weight, scale);
                }
                LinearLayer::Dense(_)
                | LinearLayer::Int8Rowwise { .. }
                | LinearLayer::Bypass { .. } => {}
            }
        }
        self.forward(&x.gelu_erf()?)
    }

    /// Fuse 3 parallel projections (e.g. Q/K/V sharing the same input) into one GEMM
    /// for Dense (bias-free), MXFP8, NVFP4, and LoRA-`Bypass` variants.
    pub fn fuse_three(a: &Self, b: &Self, c: &Self) -> candle_core::Result<Option<Self>> {
        let (ba, la) = unwrap_bypass(a);
        let (bb, lb) = unwrap_bypass(b);
        let (bc, lc) = unwrap_bypass(c);

        if let Some(first_lora) = la.or(lb).or(lc) {
            let Some(base_fused) = Self::fuse_three(ba, bb, bc)? else {
                return Ok(None);
            };
            let Some(lora_fused) = LoraBypass::fuse_three(la, lb, lc, first_lora.out_dim())? else {
                return Ok(Some(base_fused));
            };
            return Ok(Some(LinearLayer::Bypass {
                base: Box::new(base_fused),
                lora: lora_fused,
            }));
        }

        match (a, b, c) {
            (LinearLayer::Dense(la), LinearLayer::Dense(lb), LinearLayer::Dense(lc)) => {
                fuse_three_dense(la, lb, lc)
            }
            (
                LinearLayer::Mxfp8 {
                    weight: wa,
                    scale: sa,
                },
                LinearLayer::Mxfp8 {
                    weight: wb,
                    scale: sb,
                },
                LinearLayer::Mxfp8 {
                    weight: wc,
                    scale: sc,
                },
            ) => fuse_three_mxfp8(wa, sa, wb, sb, wc, sc),
            (
                LinearLayer::Nvfp4 {
                    weight: wa,
                    scale: sa,
                    scale_2: s2a,
                },
                LinearLayer::Nvfp4 {
                    weight: wb,
                    scale: sb,
                    scale_2: s2b,
                },
                LinearLayer::Nvfp4 {
                    weight: wc,
                    scale: sc,
                    scale_2: s2c,
                },
            ) => fuse_three_nvfp4(wa, sa, *s2a, wb, sb, *s2b, wc, sc, *s2c),
            _ => Ok(None),
        }
    }

    pub fn forward_nvfp4_prequant(
        &self,
        xq: &anima_cuda_ops::Nvfp4Quantized,
        leading_dims: &[usize],
    ) -> candle_core::Result<Tensor> {
        match self {
            LinearLayer::Nvfp4 {
                weight,
                scale,
                scale_2,
            } => anima_cuda_ops::nvfp4_linear_prequant(xq, weight, scale, *scale_2, leading_dims),
            _ => candle_core::bail!("forward_nvfp4_prequant called on non-NVFP4 LinearLayer"),
        }
    }
}

/// Native GPU quantized weight store that keeps `.comfy_quant` MXFP8/NVFP4 linear
/// weights directly in raw packed format on CUDA (zero CPU dequantization!).
#[derive(Default)]
pub struct NativeQuantWeights {
    pub layers: HashMap<String, LinearLayer>,
}

fn unwrap_bypass(l: &LinearLayer) -> (&LinearLayer, Option<&LoraBypass>) {
    match l {
        LinearLayer::Bypass { base, lora } => (base.as_ref(), Some(lora)),
        other => (other, None),
    }
}

fn fuse_three_dense(
    la: &Linear,
    lb: &Linear,
    lc: &Linear,
) -> candle_core::Result<Option<LinearLayer>> {
    if la.bias().is_some() || lb.bias().is_some() || lc.bias().is_some() {
        return Ok(None);
    }
    let w = Tensor::cat(&[la.weight(), lb.weight(), lc.weight()], 0)?.contiguous()?;
    Ok(Some(LinearLayer::Dense(Linear::new(w, None))))
}

fn fuse_three_mxfp8(
    wa: &Tensor,
    sa: &Tensor,
    wb: &Tensor,
    sb: &Tensor,
    wc: &Tensor,
    sc: &Tensor,
) -> candle_core::Result<Option<LinearLayer>> {
    if !wa.dims()[0].is_multiple_of(128)
        || !wb.dims()[0].is_multiple_of(128)
        || !wc.dims()[0].is_multiple_of(128)
    {
        return Ok(None);
    }
    let w = Tensor::cat(&[wa, wb, wc], 0)?.contiguous()?;
    let s = Tensor::cat(&[sa, sb, sc], 0)?.contiguous()?;
    Ok(Some(LinearLayer::Mxfp8 {
        weight: w,
        scale: s,
    }))
}

fn rescale_fp8_e4m3_tensor(t: &Tensor, s2: f32, s2_fused: f32) -> candle_core::Result<Tensor> {
    let ratio = s2 / s2_fused;
    if (ratio - 1.0).abs() < 1e-7 {
        return Ok(t.clone());
    }
    if anima_cuda_ops::cuda_available() && t.device().is_cuda() {
        return anima_cuda_ops::rescale_fp8_e4m3_u8(t, ratio);
    }
    let mut lut = [0u8; 256];
    for byte in 0u16..256u16 {
        let b = byte as u8;
        lut[byte as usize] = if b == 0 || b == 0x80 || (b & 0x7F) == 0x7F {
            b
        } else {
            f32_to_fp8_e4m3(fp8_e4m3_to_f32(b) * ratio)
        };
    }
    let shape = t.shape().clone();
    let dev = t.device();
    let raw = t.flatten_all()?.to_vec1::<u8>()?;
    let scaled: Vec<u8> = raw.into_iter().map(|b| lut[b as usize]).collect();
    Tensor::from_vec(scaled, shape, dev)
}

#[allow(clippy::too_many_arguments)]
fn fuse_three_nvfp4(
    wa: &Tensor,
    sa: &Tensor,
    s2a: f32,
    wb: &Tensor,
    sb: &Tensor,
    s2b: f32,
    wc: &Tensor,
    sc: &Tensor,
    s2c: f32,
) -> candle_core::Result<Option<LinearLayer>> {
    if !wa.dims()[0].is_multiple_of(128)
        || !wb.dims()[0].is_multiple_of(128)
        || !wc.dims()[0].is_multiple_of(128)
    {
        return Ok(None);
    }
    let s2_fused = s2a.max(s2b).max(s2c);
    if s2_fused <= 0.0 || !s2_fused.is_finite() {
        return Ok(None);
    }
    let min_s2 = s2a.min(s2b).min(s2c);
    if min_s2 <= 0.0 || (s2_fused / min_s2) > 4.0 {
        return Ok(None);
    }
    let sa_r = rescale_fp8_e4m3_tensor(sa, s2a, s2_fused)?;
    let sb_r = rescale_fp8_e4m3_tensor(sb, s2b, s2_fused)?;
    let sc_r = rescale_fp8_e4m3_tensor(sc, s2c, s2_fused)?;
    let w = Tensor::cat(&[wa, wb, wc], 0)?.contiguous()?;
    let s = Tensor::cat(&[&sa_r, &sb_r, &sc_r], 0)?.contiguous()?;
    Ok(Some(LinearLayer::Nvfp4 {
        weight: w,
        scale: s,
        scale_2: s2_fused,
    }))
}

#[cfg(test)]
mod int8_convrot_tests {
    use super::*;

    #[test]
    fn regular_hadamard_256_is_symmetric_orthogonal_and_convrot_matches_orig()
    -> candle_core::Result<()> {
        let dev = Device::Cpu;
        let h = get_regular_hadamard(256, &dev, DType::F32)?;
        let prod = h.matmul(&h.t()?)?;
        let eye = Tensor::eye(256, DType::F32, &dev)?;
        let ortho_err = (prod - eye)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(ortho_err < 1e-4, "H_256 orthogonality error: {ortho_err}");

        // Build random W [16, 256] and X [3, 256], rotate W offline, quantize per row to i8.
        let n = 16usize;
        let k = 256usize;
        let m = 3usize;
        let w_orig = Tensor::randn(0.0f32, 1.0, (n, k), &dev)?;
        let x = Tensor::randn(0.0f32, 1.0, (m, k), &dev)?;
        let ref_out = x.matmul(&w_orig.t()?)?;

        let w_rot = w_orig.matmul(&h.t()?)?;
        let w_rot_vec = w_rot.flatten_all()?.to_vec1::<f32>()?;
        let mut q_bytes = vec![0u8; n * k];
        let mut scales = vec![0.0f32; n];
        for r in 0..n {
            let row = &w_rot_vec[r * k..(r + 1) * k];
            let amax = row.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
            let s = (amax / 127.0).max(1e-8);
            scales[r] = s;
            for c in 0..k {
                let q = (row[c] / s).round().clamp(-127.0, 127.0) as i8;
                q_bytes[r * k + c] = q as u8;
            }
        }
        let weight = Tensor::from_vec(q_bytes, (n, k), &dev)?;
        let scale = Tensor::from_vec(scales, (n, 1), &dev)?;
        let layer = LinearLayer::Int8Rowwise {
            weight,
            scale,
            convrot_groupsize: 256,
        };
        let got = layer.forward(&x)?;
        let diff = (&got - &ref_out)?.abs()?.mean_all()?.to_scalar::<f32>()?;
        let ref_rms = ref_out.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;
        assert!(
            diff / ref_rms < 0.02,
            "convrot int8 relative error too large: diff={diff}, ref_rms={ref_rms}"
        );
        Ok(())
    }
}
