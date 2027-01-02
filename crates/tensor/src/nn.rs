use crate::device::Device;
#[cfg(feature = "cuda")]
use crate::dtype::DType;
use crate::error::{Error, Result};
#[cfg(feature = "cuda")]
use crate::ops::{alloc_cuda_uninit, check_op};
use crate::ops_cpu_nn;
#[cfg(feature = "cuda")]
use crate::ops_linalg::{
    anima_op_groupnorm_nchw_bf16, anima_op_groupnorm_nchw_f32, anima_op_layernorm_bf16,
    anima_op_layernorm_f32, anima_op_rmsnorm_bf16, anima_op_rmsnorm_f32,
};
use crate::tensor::Tensor;
use crate::weights::VarPrefix;

#[derive(Clone)]
pub struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl Linear {
    pub fn new(weight: Tensor, bias: Option<Tensor>) -> Self {
        Self { weight, bias }
    }

    pub fn load(vb: &VarPrefix, in_dim: usize, out_dim: usize, with_bias: bool) -> Result<Self> {
        let weight = vb.get((out_dim, in_dim), "weight")?;
        let bias = if with_bias {
            vb.get_opt((out_dim,), "bias")?
        } else {
            None
        };
        Ok(Self { weight, bias })
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    pub fn to_device(&self, dev: &Device) -> Result<Self> {
        Ok(Self {
            weight: self.weight.to_device(dev)?,
            bias: self.bias.as_ref().map(|b| b.to_device(dev)).transpose()?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.linear(&self.weight, self.bias.as_ref())
    }
}

#[derive(Clone)]
pub struct RmsNorm {
    weight: Tensor,
    eps: f32,
}

impl RmsNorm {
    pub fn new(weight: Tensor, eps: f32) -> Self {
        Self { weight, eps }
    }

    pub fn load(vb: &VarPrefix, dim: usize, eps: f32) -> Result<Self> {
        let weight = vb.get((dim,), "weight")?;
        Ok(Self { weight, eps })
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn eps(&self) -> f32 {
        self.eps
    }

    pub fn to_device(&self, dev: &Device) -> Result<Self> {
        Ok(Self {
            weight: self.weight.to_device(dev)?,
            eps: self.eps,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if !x.device().same_device(&self.weight.device()) {
            return Err(Error::DeviceMismatch(format!(
                "RmsNorm device mismatch: {:?} vs {:?}",
                x.device(),
                self.weight.device()
            )));
        }
        let x_c = x.contiguous()?;
        let w_c = self.weight.contiguous()?;
        let dims = x_c.dims();
        if dims.is_empty() {
            return Err(Error::ShapeMismatch(
                "RmsNorm expects rank >= 1".to_string(),
            ));
        }
        let d = dims[dims.len() - 1];
        if w_c.elem_count() != d {
            return Err(Error::ShapeMismatch(format!(
                "RmsNorm weight len {} != D {d}",
                w_c.elem_count()
            )));
        }
        let rows = x_c.elem_count() / d;
        match x_c.device() {
            Device::Cpu => ops_cpu_nn::rmsnorm_cpu(&x_c, &w_c, rows, d, self.eps),
            #[cfg(feature = "cuda")]
            Device::Cuda(ctx) => {
                let out = alloc_cuda_uninit(&ctx, x_c.shape().clone(), x_c.dtype())?;
                // SAFETY: Contiguous CUDA tensors validated for matching shape and dtype.
                let rc = unsafe {
                    match x_c.dtype() {
                        DType::BF16 => anima_op_rmsnorm_bf16(
                            x_c.cuda_ptr()?,
                            w_c.cuda_ptr()?,
                            out.cuda_mut_ptr()?,
                            rows as i32,
                            d as i32,
                            self.eps,
                            ctx.compute_stream(),
                        ),
                        DType::F32 => anima_op_rmsnorm_f32(
                            x_c.cuda_ptr()?,
                            w_c.cuda_ptr()?,
                            out.cuda_mut_ptr()?,
                            rows as i32,
                            d as i32,
                            self.eps,
                            ctx.compute_stream(),
                        ),
                        other => {
                            return Err(Error::Unsupported(format!(
                                "RmsNorm unsupported for dtype {}",
                                other.name()
                            )));
                        }
                    }
                };
                check_op("anima_op_rmsnorm", rc)?;
                Ok(out)
            }
        }
    }
}

#[derive(Clone)]
pub struct LayerNorm {
    weight: Option<Tensor>,
    bias: Option<Tensor>,
    eps: f32,
}

impl LayerNorm {
    pub fn new(weight: Option<Tensor>, bias: Option<Tensor>, eps: f32) -> Self {
        Self { weight, bias, eps }
    }

    pub fn load(vb: &VarPrefix, dim: usize, eps: f32) -> Result<Self> {
        let weight = vb.get_opt((dim,), "weight")?;
        let bias = vb.get_opt((dim,), "bias")?;
        Ok(Self { weight, bias, eps })
    }

    pub fn to_device(&self, dev: &Device) -> Result<Self> {
        Ok(Self {
            weight: self.weight.as_ref().map(|t| t.to_device(dev)).transpose()?,
            bias: self.bias.as_ref().map(|t| t.to_device(dev)).transpose()?,
            eps: self.eps,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x_c = x.contiguous()?;
        let dims = x_c.dims();
        if dims.is_empty() {
            return Err(Error::ShapeMismatch(
                "LayerNorm expects rank >= 1".to_string(),
            ));
        }
        let d = dims[dims.len() - 1];
        let rows = x_c.elem_count() / d;
        let w_c = self.weight.as_ref().map(Tensor::contiguous).transpose()?;
        let b_c = self.bias.as_ref().map(Tensor::contiguous).transpose()?;
        if let Some(w) = &w_c
            && !x_c.device().same_device(&w.device())
        {
            return Err(Error::DeviceMismatch(format!(
                "LayerNorm weight device mismatch: {:?} vs {:?}",
                x_c.device(),
                w.device()
            )));
        }
        if let Some(b) = &b_c
            && !x_c.device().same_device(&b.device())
        {
            return Err(Error::DeviceMismatch(format!(
                "LayerNorm bias device mismatch: {:?} vs {:?}",
                x_c.device(),
                b.device()
            )));
        }
        match x_c.device() {
            Device::Cpu => {
                ops_cpu_nn::layernorm_cpu(&x_c, w_c.as_ref(), b_c.as_ref(), rows, d, self.eps)
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(ctx) => {
                let wp = match &w_c {
                    Some(t) => t.cuda_ptr()?,
                    None => std::ptr::null(),
                };
                let bp = match &b_c {
                    Some(t) => t.cuda_ptr()?,
                    None => std::ptr::null(),
                };
                let out = alloc_cuda_uninit(&ctx, x_c.shape().clone(), x_c.dtype())?;
                // SAFETY: Contiguous CUDA tensors validated for matching shape and dtype.
                let rc = unsafe {
                    match x_c.dtype() {
                        DType::BF16 => anima_op_layernorm_bf16(
                            x_c.cuda_ptr()?,
                            wp,
                            bp,
                            out.cuda_mut_ptr()?,
                            rows as i32,
                            d as i32,
                            self.eps,
                            ctx.compute_stream(),
                        ),
                        DType::F32 => anima_op_layernorm_f32(
                            x_c.cuda_ptr()?,
                            wp,
                            bp,
                            out.cuda_mut_ptr()?,
                            rows as i32,
                            d as i32,
                            self.eps,
                            ctx.compute_stream(),
                        ),
                        other => {
                            return Err(Error::Unsupported(format!(
                                "LayerNorm unsupported for dtype {}",
                                other.name()
                            )));
                        }
                    }
                };
                check_op("anima_op_layernorm", rc)?;
                Ok(out)
            }
        }
    }
}

#[derive(Clone)]
pub struct GroupNorm {
    weight: Option<Tensor>,
    bias: Option<Tensor>,
    groups: usize,
    channels: usize,
    eps: f32,
}

impl GroupNorm {
    pub fn new(
        weight: Option<Tensor>,
        bias: Option<Tensor>,
        groups: usize,
        channels: usize,
        eps: f32,
    ) -> Result<Self> {
        if groups == 0 || !channels.is_multiple_of(groups) {
            return Err(Error::InvalidArg(format!(
                "GroupNorm channels ({channels}) must be divisible by groups ({groups})"
            )));
        }
        Ok(Self {
            weight,
            bias,
            groups,
            channels,
            eps,
        })
    }

    pub fn load(vb: &VarPrefix, groups: usize, channels: usize, eps: f32) -> Result<Self> {
        let weight = vb.get_opt((channels,), "weight")?;
        let bias = vb.get_opt((channels,), "bias")?;
        Self::new(weight, bias, groups, channels, eps)
    }

    pub fn to_device(&self, dev: &Device) -> Result<Self> {
        Ok(Self {
            weight: self.weight.as_ref().map(|t| t.to_device(dev)).transpose()?,
            bias: self.bias.as_ref().map(|t| t.to_device(dev)).transpose()?,
            groups: self.groups,
            channels: self.channels,
            eps: self.eps,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x_c = x.contiguous()?;
        let (b, c, h, w) = x_c.dims4()?;
        if c != self.channels {
            return Err(Error::ShapeMismatch(format!(
                "GroupNorm expected C={}, got {c}",
                self.channels
            )));
        }
        let w_c = self.weight.as_ref().map(Tensor::contiguous).transpose()?;
        let b_c = self.bias.as_ref().map(Tensor::contiguous).transpose()?;
        if let Some(wt) = &w_c
            && !x_c.device().same_device(&wt.device())
        {
            return Err(Error::DeviceMismatch(format!(
                "GroupNorm weight device mismatch: {:?} vs {:?}",
                x_c.device(),
                wt.device()
            )));
        }
        if let Some(bt) = &b_c
            && !x_c.device().same_device(&bt.device())
        {
            return Err(Error::DeviceMismatch(format!(
                "GroupNorm bias device mismatch: {:?} vs {:?}",
                x_c.device(),
                bt.device()
            )));
        }
        match x_c.device() {
            Device::Cpu => ops_cpu_nn::groupnorm_nchw_cpu(
                &x_c,
                w_c.as_ref(),
                b_c.as_ref(),
                b,
                c,
                h * w,
                self.groups,
                self.eps,
            ),
            #[cfg(feature = "cuda")]
            Device::Cuda(ctx) => {
                let wp = match &w_c {
                    Some(t) => t.cuda_ptr()?,
                    None => std::ptr::null(),
                };
                let bp = match &b_c {
                    Some(t) => t.cuda_ptr()?,
                    None => std::ptr::null(),
                };
                let out = alloc_cuda_uninit(&ctx, x_c.shape().clone(), x_c.dtype())?;
                // SAFETY: Contiguous NCHW CUDA tensors validated for matching shape and dtype.
                let rc = unsafe {
                    match x_c.dtype() {
                        DType::BF16 => anima_op_groupnorm_nchw_bf16(
                            x_c.cuda_ptr()?,
                            wp,
                            bp,
                            out.cuda_mut_ptr()?,
                            b as i32,
                            c as i32,
                            (h * w) as i32,
                            self.groups as i32,
                            self.eps,
                            ctx.compute_stream(),
                        ),
                        DType::F32 => anima_op_groupnorm_nchw_f32(
                            x_c.cuda_ptr()?,
                            wp,
                            bp,
                            out.cuda_mut_ptr()?,
                            b as i32,
                            c as i32,
                            (h * w) as i32,
                            self.groups as i32,
                            self.eps,
                            ctx.compute_stream(),
                        ),
                        other => {
                            return Err(Error::Unsupported(format!(
                                "GroupNorm unsupported for dtype {}",
                                other.name()
                            )));
                        }
                    }
                };
                check_op("anima_op_groupnorm_nchw", rc)?;
                Ok(out)
            }
        }
    }
}

#[derive(Clone)]
pub struct Embedding {
    weight: Tensor,
}

impl Embedding {
    pub fn new(weight: Tensor) -> Self {
        Self { weight }
    }

    pub fn load(vb: &VarPrefix, vocab_size: usize, dim: usize) -> Result<Self> {
        let weight = vb.get((vocab_size, dim), "weight")?;
        Ok(Self { weight })
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn to_device(&self, dev: &Device) -> Result<Self> {
        Ok(Self {
            weight: self.weight.to_device(dev)?,
        })
    }

    pub fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        self.weight.index_select(ids, 0)
    }
}
