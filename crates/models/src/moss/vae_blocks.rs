use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, GroupNorm, Linear, Module, VarBuilder};

use crate::common::{VaeConv2d, VaeGroupNorm, vae_upsample_2x};

pub(super) const GN_GROUPS: usize = 32;
pub(super) const GN_EPS: f64 = 1e-6;

pub(super) fn load_conv2d(
    vb: VarBuilder,
    out_c: usize,
    in_c: usize,
    k: usize,
    padding: usize,
    stride: usize,
) -> Result<Conv2d> {
    let w = vb.get((out_c, in_c, k, k), "weight")?;
    let b = vb.get(out_c, "bias").ok();
    Ok(Conv2d::new(
        w,
        b,
        Conv2dConfig {
            padding,
            stride,
            dilation: 1,
            groups: 1,
            cudnn_fwd_algo: None,
        },
    ))
}

#[derive(Debug, Clone)]
pub(super) struct GroupNorm2D {
    inner: GroupNorm,
    weight: Tensor,
    bias: Tensor,
    channels: usize,
}

impl GroupNorm2D {
    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.inner.forward(x)?)
    }
}

pub(super) fn load_group_norm(vb: VarBuilder, channels: usize) -> Result<GroupNorm2D> {
    let weight = vb.get(channels, "weight")?;
    let bias = vb.get(channels, "bias")?;
    let inner = GroupNorm::new(weight.clone(), bias.clone(), channels, GN_GROUPS, GN_EPS)?;
    Ok(GroupNorm2D {
        inner,
        weight,
        bias,
        channels,
    })
}

fn load_linear_bias(vb: VarBuilder, out_dim: usize, in_dim: usize) -> Result<Linear> {
    let w = vb.get((out_dim, in_dim), "weight")?;
    let b = vb.get(out_dim, "bias").ok();
    Ok(Linear::new(w, b))
}

pub(super) fn conv2d_to_device(c: &mut Conv2d, dev: &Device) -> Result<()> {
    let w = c.weight().to_device(dev)?;
    let b = c.bias().map(|b| b.to_device(dev)).transpose()?;
    *c = Conv2d::new(w, b, *c.config());
    Ok(())
}

fn linear_to_device(l: &mut Linear, dev: &Device) -> Result<()> {
    let w = l.weight().to_device(dev)?;
    let b = l.bias().map(|b| b.to_device(dev)).transpose()?;
    *l = Linear::new(w, b);
    Ok(())
}

pub(super) fn gn_to_device(gn: &mut GroupNorm2D, dev: &Device) -> Result<()> {
    gn.weight = gn.weight.to_device(dev)?;
    gn.bias = gn.bias.to_device(dev)?;
    gn.inner = GroupNorm::new(
        gn.weight.clone(),
        gn.bias.clone(),
        gn.channels,
        GN_GROUPS,
        GN_EPS,
    )?;
    Ok(())
}

pub(super) fn conv_bytes(c: &Conv2d) -> usize {
    let wb = c.weight().elem_count() * c.weight().dtype().size_in_bytes();
    let bb = c
        .bias()
        .map(|b| b.elem_count() * b.dtype().size_in_bytes())
        .unwrap_or(0);
    wb + bb
}

fn lin_bytes(l: &Linear) -> usize {
    let wb = l.weight().elem_count() * l.weight().dtype().size_in_bytes();
    let bb = l
        .bias()
        .map(|b| b.elem_count() * b.dtype().size_in_bytes())
        .unwrap_or(0);
    wb + bb
}

pub(super) fn gn_bytes(gn: &GroupNorm2D) -> usize {
    gn.weight.elem_count() * gn.weight.dtype().size_in_bytes()
        + gn.bias.elem_count() * gn.bias.dtype().size_in_bytes()
}

#[derive(Debug, Clone)]
pub(super) struct ResnetBlock2D {
    norm1: VaeGroupNorm,
    conv1: VaeConv2d,
    norm2: VaeGroupNorm,
    conv2: VaeConv2d,
    conv_shortcut: Option<VaeConv2d>,
}

impl ResnetBlock2D {
    pub(super) fn load(vb: VarBuilder, in_c: usize, out_c: usize, use_nhwc: bool) -> Result<Self> {
        let norm1 = VaeGroupNorm::load(vb.pp("norm1"), in_c, GN_GROUPS, GN_EPS, use_nhwc)?;
        let conv1 = VaeConv2d::load(vb.pp("conv1"), out_c, in_c, 3, 1, 1, use_nhwc)?;
        let norm2 = VaeGroupNorm::load(vb.pp("norm2"), out_c, GN_GROUPS, GN_EPS, use_nhwc)?;
        let conv2 = VaeConv2d::load(vb.pp("conv2"), out_c, out_c, 3, 1, 1, use_nhwc)?;
        let conv_shortcut = if in_c != out_c {
            Some(VaeConv2d::load(
                vb.pp("conv_shortcut"),
                out_c,
                in_c,
                1,
                0,
                1,
                use_nhwc,
            )?)
        } else {
            None
        };
        Ok(Self {
            norm1,
            conv1,
            norm2,
            conv2,
            conv_shortcut,
        })
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.conv1.forward(&self.norm1.forward(x, true)?, None)?;
        let h = self.norm2.forward(&h, true)?;
        let skip = match &self.conv_shortcut {
            Some(sc) => sc.forward(x, None)?,
            None => x.clone(),
        };
        self.conv2.forward(&h, Some(&skip))
    }

    pub(super) fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.norm1.move_to_device(dev)?;
        self.conv1.move_to_device(dev)?;
        self.norm2.move_to_device(dev)?;
        self.conv2.move_to_device(dev)?;
        if let Some(sc) = &mut self.conv_shortcut {
            sc.move_to_device(dev)?;
        }
        Ok(())
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.norm1.estimated_bytes()
            + self.conv1.estimated_bytes()
            + self.norm2.estimated_bytes()
            + self.conv2.estimated_bytes()
            + self
                .conv_shortcut
                .as_ref()
                .map(VaeConv2d::estimated_bytes)
                .unwrap_or(0)
    }
}

#[derive(Debug, Clone)]
pub(super) struct AttnBlock2D {
    group_norm: VaeGroupNorm,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
    channels: usize,
    use_nhwc: bool,
}

impl AttnBlock2D {
    fn load(vb: VarBuilder, channels: usize, use_nhwc: bool) -> Result<Self> {
        Ok(Self {
            group_norm: VaeGroupNorm::load(
                vb.pp("group_norm"),
                channels,
                GN_GROUPS,
                GN_EPS,
                use_nhwc,
            )?,
            to_q: load_linear_bias(vb.pp("to_q"), channels, channels)?,
            to_k: load_linear_bias(vb.pp("to_k"), channels, channels)?,
            to_v: load_linear_bias(vb.pp("to_v"), channels, channels)?,
            to_out: load_linear_bias(vb.pp("to_out.0"), channels, channels)?,
            channels,
            use_nhwc,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let residual = x.clone();
        let normed = self.group_norm.forward(x, false)?;
        let (b, h, w, c, seq) = if self.use_nhwc {
            let (b, h, w, c) = x.dims4()?;
            (b, h, w, c, normed.reshape((b, h * w, c))?)
        } else {
            let (b, c, h, w) = x.dims4()?;
            let s = normed
                .reshape((b, c, h * w))?
                .permute([0, 2, 1])?
                .contiguous()?;
            (b, h, w, c, s)
        };
        let hw = h * w;
        let q = self
            .to_q
            .forward(&seq)?
            .reshape((b, hw, c))?
            .to_dtype(DType::F32)?;
        let k = self
            .to_k
            .forward(&seq)?
            .reshape((b, hw, c))?
            .to_dtype(DType::F32)?;
        let v = self
            .to_v
            .forward(&seq)?
            .reshape((b, hw, c))?
            .to_dtype(DType::F32)?;
        let scale = 1.0f64 / (self.channels as f64).sqrt();
        let attn = (q.matmul(&k.t()?)? * scale)?;
        let probs = candle_nn::ops::softmax_last_dim(&attn)?;
        let out = probs.matmul(&v)?.to_dtype(x.dtype())?;
        let out = self.to_out.forward(&out)?;
        let out = if self.use_nhwc {
            out.reshape((b, h, w, c))?
        } else {
            out.permute([0, 2, 1])?
                .contiguous()?
                .reshape((b, c, h, w))?
        };
        Ok((residual + out)?)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.group_norm.move_to_device(dev)?;
        linear_to_device(&mut self.to_q, dev)?;
        linear_to_device(&mut self.to_k, dev)?;
        linear_to_device(&mut self.to_v, dev)?;
        linear_to_device(&mut self.to_out, dev)?;
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        self.group_norm.estimated_bytes()
            + lin_bytes(&self.to_q)
            + lin_bytes(&self.to_k)
            + lin_bytes(&self.to_v)
            + lin_bytes(&self.to_out)
    }
}

#[derive(Debug, Clone)]
pub(super) struct MidBlock2D {
    res0: ResnetBlock2D,
    attn: AttnBlock2D,
    res1: ResnetBlock2D,
}

impl MidBlock2D {
    pub(super) fn load(vb: VarBuilder, channels: usize, use_nhwc: bool) -> Result<Self> {
        Ok(Self {
            res0: ResnetBlock2D::load(vb.pp("resnets.0"), channels, channels, use_nhwc)?,
            attn: AttnBlock2D::load(vb.pp("attentions.0"), channels, use_nhwc)?,
            res1: ResnetBlock2D::load(vb.pp("resnets.1"), channels, channels, use_nhwc)?,
        })
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.res0.forward(x)?;
        let h = self.attn.forward(&h)?;
        self.res1.forward(&h)
    }

    pub(super) fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.res0.move_to_device(dev)?;
        self.attn.move_to_device(dev)?;
        self.res1.move_to_device(dev)
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.res0.estimated_bytes() + self.attn.estimated_bytes() + self.res1.estimated_bytes()
    }
}

#[derive(Debug, Clone)]
pub(super) struct DownBlock2D {
    pub(super) resnets: Vec<ResnetBlock2D>,
    pub(super) downsample: Option<Conv2d>,
}

impl DownBlock2D {
    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        for res in &self.resnets {
            h = res.forward(&h)?;
        }
        if let Some(ds) = &self.downsample {
            let h_pad = h.pad_with_zeros(2, 0, 1)?.pad_with_zeros(3, 0, 1)?;
            h = ds.forward(&h_pad)?;
        }
        Ok(h)
    }

    pub(super) fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        for res in &mut self.resnets {
            res.move_to_device(dev)?;
        }
        if let Some(ds) = &mut self.downsample {
            conv2d_to_device(ds, dev)?;
        }
        Ok(())
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        let rb: usize = self
            .resnets
            .iter()
            .map(ResnetBlock2D::estimated_bytes)
            .sum();
        rb + self.downsample.as_ref().map(conv_bytes).unwrap_or(0)
    }
}

#[derive(Debug, Clone)]
pub(super) struct UpBlock2D {
    pub(super) resnets: Vec<ResnetBlock2D>,
    pub(super) upsample: Option<VaeConv2d>,
    pub(super) use_nhwc: bool,
}

impl UpBlock2D {
    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        for res in &self.resnets {
            h = res.forward(&h)?;
        }
        if let Some(us) = &self.upsample {
            let up = vae_upsample_2x(&h, self.use_nhwc)?;
            h = us.forward(&up, None)?;
        }
        Ok(h)
    }

    pub(super) fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        for res in &mut self.resnets {
            res.move_to_device(dev)?;
        }
        if let Some(us) = &mut self.upsample {
            us.move_to_device(dev)?;
        }
        Ok(())
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        let rb: usize = self
            .resnets
            .iter()
            .map(ResnetBlock2D::estimated_bytes)
            .sum();
        rb + self
            .upsample
            .as_ref()
            .map(VaeConv2d::estimated_bytes)
            .unwrap_or(0)
    }
}
