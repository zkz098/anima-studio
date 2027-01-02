use anima_tensor::{Device, Tensor, VarPrefix};
use anyhow::Result;

/// Zero-Candle NHWC BF16 2D convolution (`kh=1, pad=0` or `kh=3, pad=1`).
#[derive(Clone)]
pub struct NativeVaeConv2d {
    weight_nhwc: Tensor,
    bias: Option<Tensor>,
    kh: usize,
    padding: usize,
}

impl NativeVaeConv2d {
    pub fn new(
        weight_nhwc: Tensor,
        bias: Option<Tensor>,
        kh: usize,
        padding: usize,
    ) -> Result<Self> {
        Ok(Self {
            weight_nhwc: weight_nhwc.contiguous()?,
            bias: bias.map(|b| b.contiguous()).transpose()?,
            kh,
            padding,
        })
    }

    pub fn load(
        vb: &VarPrefix,
        out_c: usize,
        in_c: usize,
        k: usize,
        padding: usize,
    ) -> Result<Self> {
        let w = vb.get((out_c, in_c, k, k), "weight")?;
        let weight_nhwc = w.permute(&[0, 2, 3, 1])?.contiguous()?;
        let bias = vb.get_opt((out_c,), "bias")?;
        Self::new(weight_nhwc, bias, k, padding)
    }

    pub fn forward(&self, x: &Tensor, skip: Option<&Tensor>) -> Result<Tensor> {
        Ok(anima_cuda_ops::native::conv2d_nhwc_bf16(
            x,
            &self.weight_nhwc,
            self.bias.as_ref(),
            skip,
            self.kh,
            self.padding,
        )?)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.weight_nhwc = self.weight_nhwc.to_device(dev)?;
        if let Some(b) = &mut self.bias {
            *b = b.to_device(dev)?;
        }
        Ok(())
    }

    pub fn estimated_bytes(&self) -> usize {
        self.weight_nhwc.nbytes() + self.bias.as_ref().map(Tensor::nbytes).unwrap_or(0)
    }
}

/// Zero-Candle fused NHWC BF16 GroupNorm (+ optional SiLU).
#[derive(Clone)]
pub struct NativeVaeGroupNorm {
    weight: Tensor,
    bias: Tensor,
    groups: usize,
    eps: f32,
}

impl NativeVaeGroupNorm {
    pub fn new(weight: Tensor, bias: Tensor, groups: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: weight.contiguous()?,
            bias: bias.contiguous()?,
            groups,
            eps,
        })
    }

    pub fn load(vb: &VarPrefix, groups: usize, channels: usize, eps: f32) -> Result<Self> {
        let weight = vb.get((channels,), "weight")?;
        let bias = vb.get((channels,), "bias")?;
        Self::new(weight, bias, groups, eps)
    }

    pub fn forward(&self, x: &Tensor, apply_silu: bool) -> Result<Tensor> {
        Ok(anima_cuda_ops::native::fused_nhwc_groupnorm_bf16(
            x,
            &self.weight,
            &self.bias,
            self.groups,
            self.eps,
            apply_silu,
        )?)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.weight = self.weight.to_device(dev)?;
        self.bias = self.bias.to_device(dev)?;
        Ok(())
    }

    pub fn estimated_bytes(&self) -> usize {
        self.weight.nbytes() + self.bias.nbytes()
    }
}
