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
        let dim = cfg.dim;
        let ffn_dim = cfg.ffn_dim;
        let head_dim = cfg.head_dim();
        let proj = vb.pp("proj");
        let qkv = if cfg.fused_qkv {
            NativeMossQkv::Fused(NativeLinearLayer::load_dense(
                &proj.pp("qkv"),
                dim,
                3 * dim,
                false,
            )?)
        } else {
            NativeMossQkv::Separate(Box::new([
                NativeLinearLayer::load_dense(&proj.pp("q"), dim, dim, false)?,
                NativeLinearLayer::load_dense(&proj.pp("k"), dim, dim, false)?,
                NativeLinearLayer::load_dense(&proj.pp("v"), dim, dim, false)?,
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
            o: NativeLinearLayer::load_dense(&proj.pp("o"), dim, dim, false)?,
            ffn_up_gate: NativeLinearLayer::load_dense(
                &proj.pp("ffn_up_gate"),
                dim,
                2 * ffn_dim,
                false,
            )?,
            ffn_down: NativeLinearLayer::load_dense(&proj.pp("ffn_down"), ffn_dim, dim, false)?,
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
    use crate::moss::dit::MossBlock;

    fn det(n: usize, seed: usize, scale: f32, bias: f32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 29 + seed * 23 + 5) % 97) as f32 / 97.0 - 0.5) * scale + bias)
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

    #[test]
    fn parity_native_moss_block_and_pinned_offload_vs_candle() {
        let cfg = MossImageConfig {
            dim: 128,
            ffn_dim: 256,
            num_heads: 2,
            num_layers: 1,
            text_dim: 128,
            latent_channels: 16,
            fused_qkv: true,
        };
        let d = cfg.dim;
        let ffn = cfg.ffn_dim;
        let hd = cfg.head_dim();

        let mut raw = Vec::new();
        push_f32(&mut raw, "norm1.weight", vec![d], 1, 0.3, 1.0);
        push_f32(&mut raw, "norm2.weight", vec![d], 2, 0.3, 1.0);
        push_f32(&mut raw, "q_norm.weight", vec![hd], 3, 0.3, 1.0);
        push_f32(&mut raw, "k_norm.weight", vec![hd], 4, 0.3, 1.0);
        push_f32(&mut raw, "proj.qkv.weight", vec![3 * d, d], 5, 0.2, 0.0);
        push_f32(&mut raw, "proj.o.weight", vec![d, d], 6, 0.2, 0.0);
        push_f32(
            &mut raw,
            "proj.ffn_up_gate.weight",
            vec![2 * ffn, d],
            7,
            0.2,
            0.0,
        );
        push_f32(&mut raw, "proj.ffn_down.weight", vec![d, ffn], 8, 0.2, 0.0);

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
            "anima_moss_block_parity_{}.safetensors",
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
        let c_blk = MossBlock::load(c_vb, "", &cfg, None).expect("c blk");

        let store = Arc::new(
            WeightStore::from_safetensors_file(&tmp_path, DType::BF16, &a_dev).expect("store"),
        );
        let a_blk = NativeMossBlock::load(&store.var_prefix(), &cfg).expect("a blk");

        let (b, s) = (1usize, 16usize);
        let x_bf: Vec<bf16> = det(b * s * d, 11, 1.0, 0.0)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let cx = CTensor::from_vec(x_bf, (b, s, d), &c_dev).expect("cx");
        let ax = Tensor::from_candle(&cx, Some(&ctx)).expect("ax");

        let c_mods: [CTensor; 6] = std::array::from_fn(|i| {
            let vals: Vec<bf16> = det(b * d, 30 + i, 0.5, 0.0)
                .into_iter()
                .map(bf16::from_f32)
                .collect();
            CTensor::from_vec(vals, (b, d), &c_dev).expect("c mod")
        });
        let a_mods: [Tensor; 6] =
            std::array::from_fn(|i| Tensor::from_candle(&c_mods[i], Some(&ctx)).expect("a mod"));

        let cos_v = det(s * (hd / 2), 41, 1.0, 0.0);
        let sin_v = det(s * (hd / 2), 42, 1.0, 0.0);
        let ccos = CTensor::from_vec(cos_v, (s, hd / 2), &c_dev).expect("ccos");
        let csin = CTensor::from_vec(sin_v, (s, hd / 2), &c_dev).expect("csin");
        let acos = Tensor::from_candle(&ccos, Some(&ctx)).expect("acos");
        let asin = Tensor::from_candle(&csin, Some(&ctx)).expect("asin");

        let cy = c_blk.forward(&cx, &c_mods, &ccos, &csin).expect("c fwd");
        let ay = a_blk.forward(&ax, &a_mods, &acos, &asin).expect("a fwd");

        let cv = cy.flatten_all().expect("cf").to_vec1::<bf16>().expect("cv");
        let av = ay.to_vec1::<bf16>().expect("av");
        let max_diff = cv
            .iter()
            .zip(av.iter())
            .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 2e-2,
            "NativeMossBlock parity max_diff={max_diff} exceeds 2e-2"
        );

        // Verify native pinned host offload + async H2D streaming prefetch is bit-exact.
        let mut cpu_blk = a_blk.clone();
        cpu_blk.move_to_device(&Device::Cpu).expect("to cpu");
        cpu_blk.to_pinned().expect("to pinned");
        let gpu_blk = cpu_blk.clone_to_gpu_async(&a_dev).expect("async h2d");
        ctx.copy_commit().expect("copy commit");
        ctx.compute_wait_copy().expect("wait copy");
        let ay_streamed = gpu_blk
            .forward(&ax, &a_mods, &acos, &asin)
            .expect("streamed fwd");
        assert_eq!(
            ay_streamed.to_vec1::<bf16>().expect("streamed vec"),
            av,
            "streamed pinned offload mismatch"
        );

        let _ = std::fs::remove_file(&tmp_path);
    }
}
