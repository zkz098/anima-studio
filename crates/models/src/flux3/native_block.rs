use anima_tensor::nn::RmsNorm;
use anima_tensor::{Device, Tensor, VarPrefix};
use anyhow::Result;

use super::dit::Flux3Config;
use crate::common::native::NativeLinearLayer;

const EPS: f32 = 1e-6;

fn load_rms_norm_flex(vb: &VarPrefix, dim: usize, eps: f32) -> Result<RmsNorm> {
    let w = if vb.contains_tensor("scale") {
        vb.get((dim,), "scale")?
    } else {
        vb.get((dim,), "weight")?
    };
    Ok(RmsNorm::new(w, eps))
}

#[derive(Clone)]
pub struct NativeFlux3ModOut {
    pub shift: Tensor,
    pub scale: Tensor,
    pub gate: Tensor,
}

#[derive(Clone)]
pub struct NativeFlux3MlpEmbedder {
    in_layer: NativeLinearLayer,
    out_layer: NativeLinearLayer,
}

impl NativeFlux3MlpEmbedder {
    pub fn load(vb: &VarPrefix, in_dim: usize, hidden: usize) -> Result<Self> {
        Ok(Self {
            in_layer: NativeLinearLayer::load_dense(&vb.pp("in_layer"), in_dim, hidden, false)?,
            out_layer: NativeLinearLayer::load_dense(&vb.pp("out_layer"), hidden, hidden, false)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.in_layer.forward(x)?.silu()?;
        self.out_layer.forward(&h)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.in_layer.move_to_device(dev)?;
        self.out_layer.move_to_device(dev)
    }

    pub fn estimated_bytes(&self) -> usize {
        self.in_layer.estimated_bytes() + self.out_layer.estimated_bytes()
    }
}

#[derive(Clone)]
pub struct NativeFlux3Modulation {
    lin: NativeLinearLayer,
    hidden: usize,
}

impl NativeFlux3Modulation {
    pub fn load(vb: &VarPrefix, hidden: usize) -> Result<Self> {
        Ok(Self {
            lin: NativeLinearLayer::load_dense(&vb.pp("lin"), hidden, 3 * hidden, false)?,
            hidden,
        })
    }

    pub fn forward(&self, vec: &Tensor) -> Result<NativeFlux3ModOut> {
        let v = if vec.rank() == 2 {
            vec.unsqueeze(1)?
        } else {
            vec.clone()
        };
        let out = self.lin.forward(&v.silu()?)?;
        let shift = out.narrow(2, 0, self.hidden)?.contiguous()?;
        let scale = out.narrow(2, self.hidden, self.hidden)?.contiguous()?;
        let gate = out.narrow(2, 2 * self.hidden, self.hidden)?.contiguous()?;
        Ok(NativeFlux3ModOut { shift, scale, gate })
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.lin.move_to_device(dev)
    }

    pub fn estimated_bytes(&self) -> usize {
        self.lin.estimated_bytes()
    }
}

#[derive(Clone)]
enum NativeFlux3Qkv {
    Fused(NativeLinearLayer),
    Split(Box<[NativeLinearLayer; 3]>),
}

impl NativeFlux3Qkv {
    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        match self {
            Self::Fused(l) => l.move_to_device(dev),
            Self::Split(qkv) => {
                for l in qkv.iter_mut() {
                    l.move_to_device(dev)?;
                }
                Ok(())
            }
        }
    }

    fn estimated_bytes(&self) -> usize {
        match self {
            Self::Fused(l) => l.estimated_bytes(),
            Self::Split(qkv) => qkv.iter().map(NativeLinearLayer::estimated_bytes).sum(),
        }
    }
}

enum NativeQkvOut {
    Fused(Tensor),
    Split(Tensor, Tensor, Tensor),
}

/// Zero-Candle FLUX 3 single-stream transformer block running 100% on `anima-tensor` + `anima_cuda_ops::native`.
#[derive(Clone)]
pub struct NativeFlux3Block {
    qkv: NativeFlux3Qkv,
    mlp_in: NativeLinearLayer,
    attn_out: NativeLinearLayer,
    mlp_out: NativeLinearLayer,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
}

impl NativeFlux3Block {
    pub fn load(vb: &VarPrefix, cfg: &Flux3Config) -> Result<Self> {
        Self::load_with_quant(vb, cfg, None, "")
    }

    pub fn load_with_quant(
        vb: &VarPrefix,
        cfg: &Flux3Config,
        quant: Option<&std::collections::HashMap<String, NativeLinearLayer>>,
        prefix: &str,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let mlp_h = cfg.mlp_hidden_dim();
        let qkv = if cfg.fused_qkv {
            NativeFlux3Qkv::Fused(NativeLinearLayer::load_with_quant(
                &vb.pp("qkv"),
                h,
                3 * h,
                false,
                quant,
                &format!("{prefix}qkv"),
            )?)
        } else {
            NativeFlux3Qkv::Split(Box::new([
                NativeLinearLayer::load_with_quant(
                    &vb.pp("q_proj"),
                    h,
                    h,
                    false,
                    quant,
                    &format!("{prefix}q_proj"),
                )?,
                NativeLinearLayer::load_with_quant(
                    &vb.pp("k_proj"),
                    h,
                    h,
                    false,
                    quant,
                    &format!("{prefix}k_proj"),
                )?,
                NativeLinearLayer::load_with_quant(
                    &vb.pp("v_proj"),
                    h,
                    h,
                    false,
                    quant,
                    &format!("{prefix}v_proj"),
                )?,
            ]))
        };
        Ok(Self {
            qkv,
            mlp_in: NativeLinearLayer::load_with_quant(
                &vb.pp("mlp_in"),
                h,
                2 * mlp_h,
                false,
                quant,
                &format!("{prefix}mlp_in"),
            )?,
            attn_out: NativeLinearLayer::load_with_quant(
                &vb.pp("attn_out"),
                h,
                h,
                false,
                quant,
                &format!("{prefix}attn_out"),
            )?,
            mlp_out: NativeLinearLayer::load_with_quant(
                &vb.pp("mlp_out"),
                mlp_h,
                h,
                false,
                quant,
                &format!("{prefix}mlp_out"),
            )?,
            q_norm: load_rms_norm_flex(&vb.pp("norm.query_norm"), cfg.head_dim(), EPS)?,
            k_norm: load_rms_norm_flex(&vb.pp("norm.key_norm"), cfg.head_dim(), EPS)?,
            hidden_size: h,
            num_heads: cfg.num_heads,
            head_dim: cfg.head_dim(),
        })
    }

    fn modulate_span(&self, x: &Tensor, m: &NativeFlux3ModOut) -> Result<Tensor> {
        let b = m.scale.dims()[0];
        let scale_2d = m.scale.reshape((b, self.hidden_size))?.contiguous()?;
        let shift_2d = m.shift.reshape((b, self.hidden_size))?.contiguous()?;
        Ok(anima_cuda_ops::native::fused_adaln_layernorm_bf16(
            x, &scale_2d, &shift_2d, EPS,
        )?)
    }

    fn run_attention(
        &self,
        qkv: NativeQkvOut,
        cos: &Tensor,
        sin: &Tensor,
        b: usize,
        n: usize,
    ) -> Result<Tensor> {
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let (q_b, k_b, v_b) = match qkv {
            NativeQkvOut::Fused(qkv) => {
                let stride = 3 * self.hidden_size;
                let q_b = anima_cuda_ops::native::fused_rmsnorm_rope_interleaved_bshd_bf16(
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
                let k_b = anima_cuda_ops::native::fused_rmsnorm_rope_interleaved_bshd_bf16(
                    &qkv,
                    self.k_norm.weight(),
                    cos,
                    sin,
                    self.num_heads,
                    self.head_dim,
                    stride,
                    self.hidden_size,
                    EPS,
                )?;
                let v_b = qkv
                    .narrow(2, 2 * self.hidden_size, self.hidden_size)?
                    .contiguous()?
                    .reshape((b, n, self.num_heads, self.head_dim))?;
                (q_b, k_b, v_b)
            }
            NativeQkvOut::Split(q, k, v) => {
                let q_b = anima_cuda_ops::native::fused_rmsnorm_rope_interleaved_bshd_bf16(
                    &q,
                    self.q_norm.weight(),
                    cos,
                    sin,
                    self.num_heads,
                    self.head_dim,
                    self.hidden_size,
                    0,
                    EPS,
                )?;
                let k_b = anima_cuda_ops::native::fused_rmsnorm_rope_interleaved_bshd_bf16(
                    &k,
                    self.k_norm.weight(),
                    cos,
                    sin,
                    self.num_heads,
                    self.head_dim,
                    self.hidden_size,
                    0,
                    EPS,
                )?;
                let v_b = v
                    .contiguous()?
                    .reshape((b, n, self.num_heads, self.head_dim))?;
                (q_b, k_b, v_b)
            }
        };
        let q_h = q_b.transpose(1, 2)?.contiguous()?;
        let k_h = k_b.transpose(1, 2)?.contiguous()?;
        let v_h = v_b.transpose(1, 2)?.contiguous()?;
        let attn = anima_cuda_ops::native::flash_attn_bf16(&q_h, &k_h, &v_h, scale, false)?;
        let ctx = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, n, self.hidden_size))?;
        self.attn_out.forward(&ctx)
    }

    pub fn forward(
        &self,
        x: &Tensor,
        spans: &[(usize, usize, &NativeFlux3ModOut)],
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let (b, n, _) = x.dims3()?;
        let x_mod = if spans.len() == 1 {
            self.modulate_span(x, spans[0].2)?
        } else {
            let mut segs = Vec::with_capacity(spans.len());
            for &(start, end, m) in spans {
                let xs = x.narrow(1, start, end - start)?.contiguous()?;
                segs.push(self.modulate_span(&xs, m)?);
            }
            let refs: Vec<&Tensor> = segs.iter().collect();
            Tensor::cat(&refs, 1)?
        };
        let mlp = self.mlp_in.forward(&x_mod)?;
        let qkv = match &self.qkv {
            NativeFlux3Qkv::Fused(lin) => NativeQkvOut::Fused(lin.forward(&x_mod)?),
            NativeFlux3Qkv::Split(qkv) => NativeQkvOut::Split(
                qkv[0].forward(&x_mod)?,
                qkv[1].forward(&x_mod)?,
                qkv[2].forward(&x_mod)?,
            ),
        };
        let attn_o = self.run_attention(qkv, cos, sin, b, n)?;
        let mlp_o = if let Some((w, sc, s2)) = self.mlp_out.nvfp4_parts() {
            anima_cuda_ops::native::swiglu_nvfp4_linear(&mlp, w, sc, s2)?
        } else {
            let h = anima_cuda_ops::native::fused_swiglu_bf16(&mlp)?;
            self.mlp_out.forward(&h)?
        };
        let combined = attn_o.add(&mlp_o)?;

        if spans.len() == 1 {
            let gate_2d = spans[0]
                .2
                .gate
                .reshape((b, self.hidden_size))?
                .contiguous()?;
            return Ok(anima_cuda_ops::native::fused_residual_gate_bf16(
                x, &combined, &gate_2d,
            )?);
        }
        let mut out_segs = Vec::with_capacity(spans.len());
        for &(start, end, m) in spans {
            let len = end - start;
            let xs = x.narrow(1, start, len)?.contiguous()?;
            let cs = combined.narrow(1, start, len)?.contiguous()?;
            let gate_2d = m.gate.reshape((b, self.hidden_size))?.contiguous()?;
            out_segs.push(anima_cuda_ops::native::fused_residual_gate_bf16(
                &xs, &cs, &gate_2d,
            )?);
        }
        let refs: Vec<&Tensor> = out_segs.iter().collect();
        Ok(Tensor::cat(&refs, 1)?)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.qkv.move_to_device(dev)?;
        self.mlp_in.move_to_device(dev)?;
        self.attn_out.move_to_device(dev)?;
        self.mlp_out.move_to_device(dev)?;
        self.q_norm = self.q_norm.to_device(dev)?;
        self.k_norm = self.k_norm.to_device(dev)?;
        Ok(())
    }

    pub fn estimated_bytes(&self) -> usize {
        self.qkv.estimated_bytes()
            + self.mlp_in.estimated_bytes()
            + self.attn_out.estimated_bytes()
            + self.mlp_out.estimated_bytes()
            + self.q_norm.weight().nbytes()
            + self.k_norm.weight().nbytes()
    }
}

/// Zero-Candle FLUX 3 final AdaLN projection layer.
#[derive(Clone)]
pub struct NativeFlux3FinalLayer {
    ada_ln: NativeLinearLayer,
    linear: NativeLinearLayer,
    hidden: usize,
}

impl NativeFlux3FinalLayer {
    pub fn load(vb: &VarPrefix, hidden: usize, out_channels: usize) -> Result<Self> {
        Ok(Self {
            ada_ln: NativeLinearLayer::load_dense(
                &vb.pp("adaLN_modulation.1"),
                hidden,
                2 * hidden,
                false,
            )?,
            linear: NativeLinearLayer::load_dense(&vb.pp("linear"), hidden, out_channels, false)?,
            hidden,
        })
    }

    pub fn forward(&self, x: &Tensor, vec: &Tensor) -> Result<Tensor> {
        let v = if vec.rank() == 2 {
            vec.unsqueeze(1)?
        } else {
            vec.clone()
        };
        let mod_out = self.ada_ln.forward(&v.silu()?)?;
        let shift = mod_out.narrow(2, 0, self.hidden)?.contiguous()?;
        let scale = mod_out.narrow(2, self.hidden, self.hidden)?.contiguous()?;
        let b = scale.dims()[0];
        let s_2d = scale.reshape((b, self.hidden))?;
        let sh_2d = shift.reshape((b, self.hidden))?;
        let h = anima_cuda_ops::native::fused_adaln_layernorm_bf16(x, &s_2d, &sh_2d, EPS)?;
        self.linear.forward(&h)
    }

    pub fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        self.ada_ln.move_to_device(dev)?;
        self.linear.move_to_device(dev)
    }

    pub fn estimated_bytes(&self) -> usize {
        self.ada_ln.estimated_bytes() + self.linear.estimated_bytes()
    }
}
