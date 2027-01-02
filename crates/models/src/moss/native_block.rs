use anima_tensor::nn::RmsNorm;
use anima_tensor::{Device, Tensor, VarPrefix};
use anyhow::Result;

use super::dit::MossImageConfig;
use crate::common::native::NativeLinearLayer;

const EPS: f32 = 1e-6;

#[derive(Clone)]
pub enum NativeMossQkv {
    Fused(NativeLinearLayer),
    Separate(Box<[NativeLinearLayer; 3]>),
}

impl NativeMossQkv {
    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        match self {
            Self::Fused(l) => l.move_to_device(dev),
            Self::Separate(qkv) => {
                for l in qkv.iter_mut() {
                    l.move_to_device(dev)?;
                }
                Ok(())
            }
        }
    }

    pub fn to_pinned(&mut self) -> Result<()> {
        match self {
            Self::Fused(l) => l.to_pinned(),
            Self::Separate(qkv) => {
                for l in qkv.iter_mut() {
                    l.to_pinned()?;
                }
                Ok(())
            }
        }
    }

    pub fn clone_to_gpu_async(&self, dev: &Device) -> Result<Self> {
        Ok(match self {
            Self::Fused(l) => Self::Fused(l.clone_to_gpu_async(dev)?),
            Self::Separate(qkv) => Self::Separate(Box::new([
                qkv[0].clone_to_gpu_async(dev)?,
                qkv[1].clone_to_gpu_async(dev)?,
                qkv[2].clone_to_gpu_async(dev)?,
            ])),
        })
    }

    pub fn estimated_bytes(&self) -> usize {
        match self {
            Self::Fused(l) => l.estimated_bytes(),
            Self::Separate(qkv) => qkv.iter().map(NativeLinearLayer::estimated_bytes).sum(),
        }
    }
}

fn pin_rmsnorm(norm: &RmsNorm, eps: f32) -> Result<RmsNorm> {
    Ok(RmsNorm::new(norm.weight().to_pinned()?, eps))
}

fn clone_rmsnorm_async(norm: &RmsNorm, dev: &Device, eps: f32) -> Result<RmsNorm> {
    Ok(RmsNorm::new(norm.weight().to_device_async(dev)?, eps))
}

/// Zero-Candle MOSS-Image transformer block running 100% on `anima-tensor` + `anima_cuda_ops::native`,
/// with built-in native pinned host memory and async H2D streaming prefetch.
#[derive(Clone)]
pub struct NativeMossBlock {
    num_heads: usize,
    head_dim: usize,
    norm1: RmsNorm,
    norm2: RmsNorm,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    qkv: NativeMossQkv,
    o: NativeLinearLayer,
    ffn_up_gate: NativeLinearLayer,
    ffn_down: NativeLinearLayer,
}

impl NativeMossBlock {
    pub fn load(vb: &VarPrefix, cfg: &MossImageConfig) -> Result<Self> {
        Self::load_with_quant(vb, cfg, None, "")
    }

    pub fn load_with_quant(
        vb: &VarPrefix,
        cfg: &MossImageConfig,
        quant: Option<&std::collections::HashMap<String, NativeLinearLayer>>,
        prefix: &str,
    ) -> Result<Self> {
        let dim = cfg.dim;
        let ffn_dim = cfg.ffn_dim;
        let head_dim = cfg.head_dim();
        let proj = vb.pp("proj");
        let qkv = if cfg.fused_qkv {
            NativeMossQkv::Fused(NativeLinearLayer::load_with_quant(
                &proj.pp("qkv"),
                dim,
                3 * dim,
                false,
                quant,
                &format!("{prefix}proj.qkv"),
            )?)
        } else {
            NativeMossQkv::Separate(Box::new([
                NativeLinearLayer::load_with_quant(
                    &proj.pp("q"),
                    dim,
                    dim,
                    false,
                    quant,
                    &format!("{prefix}proj.q"),
                )?,
                NativeLinearLayer::load_with_quant(
                    &proj.pp("k"),
                    dim,
                    dim,
                    false,
                    quant,
                    &format!("{prefix}proj.k"),
                )?,
                NativeLinearLayer::load_with_quant(
                    &proj.pp("v"),
                    dim,
                    dim,
                    false,
                    quant,
                    &format!("{prefix}proj.v"),
                )?,
            ]))
        };
        Ok(Self {
            num_heads: cfg.num_heads,
            head_dim,
            norm1: RmsNorm::load(&vb.pp("norm1"), dim, EPS)?,
            norm2: RmsNorm::load(&vb.pp("norm2"), dim, EPS)?,
            q_norm: RmsNorm::load(&vb.pp("q_norm"), head_dim, EPS)?,
            k_norm: RmsNorm::load(&vb.pp("k_norm"), head_dim, EPS)?,
            qkv,
            o: NativeLinearLayer::load_with_quant(
                &proj.pp("o"),
                dim,
                dim,
                false,
                quant,
                &format!("{prefix}proj.o"),
            )?,
            ffn_up_gate: NativeLinearLayer::load_with_quant(
                &proj.pp("ffn_up_gate"),
                dim,
                2 * ffn_dim,
                false,
                quant,
                &format!("{prefix}proj.ffn_up_gate"),
            )?,
            ffn_down: NativeLinearLayer::load_with_quant(
                &proj.pp("ffn_down"),
                ffn_dim,
                dim,
                false,
                quant,
                &format!("{prefix}proj.ffn_down"),
            )?,
        })
    }

    fn run_attention(&self, y: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let (b, s, dim) = y.dims3()?;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let (q_b, k_b, v_b) = match &self.qkv {
            NativeMossQkv::Fused(l) => {
                let qkv = l.forward(y)?;
                let stride = 3 * dim;
                let q_b = anima_cuda_ops::native::fused_rmsnorm_rope_split_half_bshd_bf16(
                    &qkv,
                    self.q_norm.weight(),
                    cos,
                    sin,
                    self.num_heads,
                    self.head_dim,
                    stride,
                    0,
                    EPS,
                )?;
                let k_b = anima_cuda_ops::native::fused_rmsnorm_rope_split_half_bshd_bf16(
                    &qkv,
                    self.k_norm.weight(),
                    cos,
                    sin,
                    self.num_heads,
                    self.head_dim,
                    stride,
                    dim,
                    EPS,
                )?;
                let v_b = qkv.narrow(2, 2 * dim, dim)?.contiguous()?.reshape((
                    b,
                    s,
                    self.num_heads,
                    self.head_dim,
                ))?;
                (q_b, k_b, v_b)
            }
            NativeMossQkv::Separate(qkv) => {
                let qt = qkv[0].forward(y)?;
                let kt = qkv[1].forward(y)?;
                let vt = qkv[2].forward(y)?;
                let q_b = anima_cuda_ops::native::fused_rmsnorm_rope_split_half_bshd_bf16(
                    &qt,
                    self.q_norm.weight(),
                    cos,
                    sin,
                    self.num_heads,
                    self.head_dim,
                    dim,
                    0,
                    EPS,
                )?;
                let k_b = anima_cuda_ops::native::fused_rmsnorm_rope_split_half_bshd_bf16(
                    &kt,
                    self.k_norm.weight(),
                    cos,
                    sin,
                    self.num_heads,
                    self.head_dim,
                    dim,
                    0,
                    EPS,
                )?;
                let v_b = vt
                    .contiguous()?
                    .reshape((b, s, self.num_heads, self.head_dim))?;
                (q_b, k_b, v_b)
            }
        };
        let q_h = q_b.transpose(1, 2)?.contiguous()?;
        let k_h = k_b.transpose(1, 2)?.contiguous()?;
        let v_h = v_b.transpose(1, 2)?.contiguous()?;
        let attn = anima_cuda_ops::native::flash_attn_bf16(&q_h, &k_h, &v_h, scale, false)?;
        Ok(attn.transpose(1, 2)?.contiguous()?.reshape((b, s, dim))?)
    }

    pub fn forward(
        &self,
        x: &Tensor,
        mods: &[Tensor; 6],
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let h1 = anima_cuda_ops::native::fused_modulated_rmsnorm_bf16(
            x,
            self.norm1.weight(),
            Some(&mods[1]),
            Some(&mods[0]),
            EPS,
        )?;
        let attn_ctx = self.run_attention(&h1, cos, sin)?;
        let o_out = self.o.forward(&attn_ctx)?;
        let x = anima_cuda_ops::native::moss_residual_gate_bf16(x, &o_out, &mods[2])?;

        let h2 = anima_cuda_ops::native::fused_modulated_rmsnorm_bf16(
            &x,
            self.norm2.weight(),
            Some(&mods[4]),
            Some(&mods[3]),
            EPS,
        )?;
        let ug = self.ffn_up_gate.forward(&h2)?;
        let act = anima_cuda_ops::native::fused_situ_bf16(&ug)?;
        let ffn_out = self.ffn_down.forward(&act)?;
        Ok(anima_cuda_ops::native::moss_residual_gate_bf16(
            &x, &ffn_out, &mods[5],
        )?)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.norm1 = self.norm1.to_device(dev)?;
        self.norm2 = self.norm2.to_device(dev)?;
        self.q_norm = self.q_norm.to_device(dev)?;
        self.k_norm = self.k_norm.to_device(dev)?;
        self.qkv.move_to_device(dev)?;
        self.o.move_to_device(dev)?;
        self.ffn_up_gate.move_to_device(dev)?;
        self.ffn_down.move_to_device(dev)
    }

    pub fn to_pinned(&mut self) -> Result<()> {
        self.norm1 = pin_rmsnorm(&self.norm1, EPS)?;
        self.norm2 = pin_rmsnorm(&self.norm2, EPS)?;
        self.q_norm = pin_rmsnorm(&self.q_norm, EPS)?;
        self.k_norm = pin_rmsnorm(&self.k_norm, EPS)?;
        self.qkv.to_pinned()?;
        self.o.to_pinned()?;
        self.ffn_up_gate.to_pinned()?;
        self.ffn_down.to_pinned()
    }

    pub fn clone_to_gpu_async(&self, dev: &Device) -> Result<Self> {
        Ok(Self {
            num_heads: self.num_heads,
            head_dim: self.head_dim,
            norm1: clone_rmsnorm_async(&self.norm1, dev, EPS)?,
            norm2: clone_rmsnorm_async(&self.norm2, dev, EPS)?,
            q_norm: clone_rmsnorm_async(&self.q_norm, dev, EPS)?,
            k_norm: clone_rmsnorm_async(&self.k_norm, dev, EPS)?,
            qkv: self.qkv.clone_to_gpu_async(dev)?,
            o: self.o.clone_to_gpu_async(dev)?,
            ffn_up_gate: self.ffn_up_gate.clone_to_gpu_async(dev)?,
            ffn_down: self.ffn_down.clone_to_gpu_async(dev)?,
        })
    }

    pub fn estimated_bytes(&self) -> usize {
        self.norm1.weight().nbytes()
            + self.norm2.weight().nbytes()
            + self.q_norm.weight().nbytes()
            + self.k_norm.weight().nbytes()
            + self.qkv.estimated_bytes()
            + self.o.estimated_bytes()
            + self.ffn_up_gate.estimated_bytes()
            + self.ffn_down.estimated_bytes()
    }
}
