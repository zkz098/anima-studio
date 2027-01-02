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
        let h = cfg.hidden_size;
        let mlp_h = cfg.mlp_hidden_dim();
        let qkv = if cfg.fused_qkv {
            NativeFlux3Qkv::Fused(NativeLinearLayer::load_dense(
                &vb.pp("qkv"),
                h,
                3 * h,
                false,
            )?)
        } else {
            NativeFlux3Qkv::Split(Box::new([
                NativeLinearLayer::load_dense(&vb.pp("q_proj"), h, h, false)?,
                NativeLinearLayer::load_dense(&vb.pp("k_proj"), h, h, false)?,
                NativeLinearLayer::load_dense(&vb.pp("v_proj"), h, h, false)?,
            ]))
        };
        Ok(Self {
            qkv,
            mlp_in: NativeLinearLayer::load_dense(&vb.pp("mlp_in"), h, 2 * mlp_h, false)?,
            attn_out: NativeLinearLayer::load_dense(&vb.pp("attn_out"), h, h, false)?,
            mlp_out: NativeLinearLayer::load_dense(&vb.pp("mlp_out"), mlp_h, h, false)?,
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

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use anima_tensor::{DType, WeightStore};
    use candle_core::{DType as CDType, Device as CDevice, Tensor as CTensor};
    use candle_nn::VarBuilder;
    use half::bf16;

    use super::*;
    use crate::common::native::default_cuda_device;
    use crate::flux3::dit_blocks::{FinalLayer, Flux3Block, Modulation};

    fn det(n: usize, seed: usize, scale: f32, bias: f32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 31 + seed * 19 + 7) % 97) as f32 / 97.0 - 0.5) * scale + bias)
            .collect()
    }

    fn push_f32(
        storage: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
        name: &str,
        shape: Vec<usize>,
        seed: usize,
        scale: f32,
        bias: f32,
    ) {
        let count: usize = shape.iter().product();
        let bytes: Vec<u8> = det(count, seed, scale, bias)
            .into_iter()
            .flat_map(f32::to_ne_bytes)
            .collect();
        storage.push((name.to_string(), shape, bytes));
    }

    fn max_diff_bf16(c: &CTensor, a: &Tensor) -> f32 {
        let cv = c.flatten_all().expect("cf").to_vec1::<bf16>().expect("cv");
        let av = a.to_vec1::<bf16>().expect("av");
        assert_eq!(cv.len(), av.len());
        cv.iter()
            .zip(av.iter())
            .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn parity_native_flux3_block_and_final_layer_vs_candle() {
        let cfg = Flux3Config {
            hidden_size: 128,
            num_heads: 2,
            depth: 1,
            depth_single_blocks: 1,
            mlp_ratio: 2.0,
            in_channels: 16,
            txt_in_dim: 128,
            timestep_channels: 128,
            fused_qkv: true,
            flow_map: false,
        };
        let h = cfg.hidden_size;
        let hd = cfg.head_dim();
        let mlp_h = cfg.mlp_hidden_dim();
        let out_c = 16usize;

        let mut raw = Vec::new();
        push_f32(&mut raw, "mod.lin.weight", vec![3 * h, h], 1, 0.2, 0.0);
        push_f32(&mut raw, "blk.qkv.weight", vec![3 * h, h], 2, 0.2, 0.0);
        push_f32(
            &mut raw,
            "blk.mlp_in.weight",
            vec![2 * mlp_h, h],
            3,
            0.2,
            0.0,
        );
        push_f32(&mut raw, "blk.attn_out.weight", vec![h, h], 4, 0.2, 0.0);
        push_f32(&mut raw, "blk.mlp_out.weight", vec![h, mlp_h], 5, 0.2, 0.0);
        push_f32(&mut raw, "blk.norm.query_norm.scale", vec![hd], 6, 0.3, 1.0);
        push_f32(&mut raw, "blk.norm.key_norm.scale", vec![hd], 7, 0.3, 1.0);
        push_f32(
            &mut raw,
            "fin.adaLN_modulation.1.weight",
            vec![2 * h, h],
            8,
            0.2,
            0.0,
        );
        push_f32(&mut raw, "fin.linear.weight", vec![out_c, h], 9, 0.2, 0.0);

        let mut views = HashMap::new();
        for (k, shape, bytes) in &raw {
            views.insert(
                k.clone(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), bytes)
                    .expect("view"),
            );
        }
        let encoded = safetensors::serialize(&views, None).expect("serialize");
        let tmp_path = std::env::temp_dir().join(format!(
            "anima_flux3_block_parity_{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&tmp_path, encoded).expect("write tmp");

        let c_dev = CDevice::new_cuda(0).expect("candle cuda 0");
        let a_dev = default_cuda_device().expect("anima cuda 0");
        let ctx = Arc::clone(a_dev.cuda_context().expect("ctx"));

        let c_vb = unsafe {
            // SAFETY: Temp file created right above is immutable for the duration of this test.
            VarBuilder::from_mmaped_safetensors(&[&tmp_path], CDType::BF16, &c_dev)
        }
        .expect("candle vb");
        let c_mod = Modulation::load(c_vb.pp("mod"), "", h, None).expect("c mod");
        let c_blk = Flux3Block::load(c_vb.pp("blk"), "", &cfg, None).expect("c blk");
        let c_fin = FinalLayer::load(c_vb.pp("fin"), "", h, out_c, None).expect("c fin");

        let store = Arc::new(
            WeightStore::from_safetensors_file(&tmp_path, DType::BF16, &a_dev).expect("store"),
        );
        let vp = store.var_prefix();
        let a_mod = NativeFlux3Modulation::load(&vp.pp("mod"), h).expect("a mod");
        let a_blk = NativeFlux3Block::load(&vp.pp("blk"), &cfg).expect("a blk");
        let a_fin = NativeFlux3FinalLayer::load(&vp.pp("fin"), h, out_c).expect("a fin");

        let (b, seq) = (1usize, 16usize);
        let x_bf: Vec<bf16> = det(b * seq * h, 21, 1.0, 0.0)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let v1_bf: Vec<bf16> = det(b * h, 22, 1.0, 0.0)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let v2_bf: Vec<bf16> = det(b * h, 23, 1.0, 0.1)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let cos_v = det(seq * (hd / 2), 24, 1.0, 0.0);
        let sin_v = det(seq * (hd / 2), 25, 1.0, 0.0);

        let cx = CTensor::from_vec(x_bf, (b, seq, h), &c_dev).expect("cx");
        let cv1 = CTensor::from_vec(v1_bf, (b, h), &c_dev).expect("cv1");
        let cv2 = CTensor::from_vec(v2_bf, (b, h), &c_dev).expect("cv2");
        let ccos = CTensor::from_vec(cos_v, (1, seq, hd / 2), &c_dev).expect("ccos");
        let csin = CTensor::from_vec(sin_v, (1, seq, hd / 2), &c_dev).expect("csin");

        let ax = Tensor::from_candle(&cx, Some(&ctx)).expect("ax");
        let av1 = Tensor::from_candle(&cv1, Some(&ctx)).expect("av1");
        let av2 = Tensor::from_candle(&cv2, Some(&ctx)).expect("av2");
        let acos = Tensor::from_candle(&ccos.reshape((seq, hd / 2)).expect("r"), Some(&ctx))
            .expect("acos");
        let asin = Tensor::from_candle(&csin.reshape((seq, hd / 2)).expect("r"), Some(&ctx))
            .expect("asin");

        let cm1 = c_mod.forward(&cv1).expect("cm1");
        let cm2 = c_mod.forward(&cv2).expect("cm2");
        let am1 = a_mod.forward(&av1).expect("am1");
        let am2 = a_mod.forward(&av2).expect("am2");

        // 2-span forward
        let cy = c_blk
            .forward(&cx, &[(0, 8, &cm1), (8, 16, &cm2)], &ccos, &csin)
            .expect("c blk fwd");
        let ay = a_blk
            .forward(&ax, &[(0, 8, &am1), (8, 16, &am2)], &acos, &asin)
            .expect("a blk fwd");
        let blk_diff = max_diff_bf16(&cy, &ay);
        assert!(
            blk_diff <= 2e-2,
            "NativeFlux3Block 2-span parity diff={blk_diff} exceeds 2e-2"
        );

        // FinalLayer forward
        let cfo = c_fin.forward(&cy, &cv1).expect("c fin fwd");
        let afo = a_fin.forward(&ay, &av1).expect("a fin fwd");
        let fin_diff = max_diff_bf16(&cfo, &afo);
        let _ = std::fs::remove_file(&tmp_path);
        assert!(
            fin_diff <= 2e-2,
            "NativeFlux3FinalLayer parity diff={fin_diff} exceeds 2e-2"
        );
    }
}
