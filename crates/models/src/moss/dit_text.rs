use anyhow::Result;
use candle_core::{Device, Tensor};
use candle_nn::{Linear, RmsNorm, VarBuilder};

use super::dit::{
    apply_linear_3d, lin_bytes, linear_to_device, load_dense_linear, load_rms_norm, rms_bytes,
    rms_to_device,
};
use super::dit_ops::{EPS, rms_norm_weight, run_moss_attention, situ};

#[derive(Debug, Clone)]
struct MossTextBlock {
    num_heads: usize,
    norm1: RmsNorm,
    norm2: RmsNorm,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    qkv: Linear,
    proj: Linear,
    ffn_gate: Linear,
    ffn_up: Linear,
    ffn_down: Linear,
}

impl MossTextBlock {
    fn load(vb: VarBuilder, dim: usize, ffn_dim: usize, num_heads: usize) -> Result<Self> {
        let head_dim = dim / num_heads;
        Ok(Self {
            num_heads,
            norm1: load_rms_norm(vb.pp("norm1"), dim)?,
            norm2: load_rms_norm(vb.pp("norm2"), dim)?,
            q_norm: load_rms_norm(vb.pp("q_norm"), head_dim)?,
            k_norm: load_rms_norm(vb.pp("k_norm"), head_dim)?,
            qkv: load_dense_linear(vb.pp("qkv"), dim, 3 * dim, true)?,
            proj: load_dense_linear(vb.pp("proj"), dim, dim, true)?,
            ffn_gate: load_dense_linear(vb.pp("ffn_gate"), dim, ffn_dim, true)?,
            ffn_up: load_dense_linear(vb.pp("ffn_up"), dim, ffn_dim, true)?,
            ffn_down: load_dense_linear(vb.pp("ffn_down"), ffn_dim, dim, true)?,
        })
    }

    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let h = rms_norm_weight(x, self.norm1.weight(), EPS)?;
        let qkv = apply_linear_3d(&self.qkv, &h)?;
        let dim = h.dims()[2];
        let q = qkv.narrow(2, 0, dim)?;
        let k = qkv.narrow(2, dim, dim)?;
        let v = qkv.narrow(2, 2 * dim, dim)?;
        let attn = run_moss_attention(
            &q,
            &k,
            &v,
            &self.q_norm,
            &self.k_norm,
            cos,
            sin,
            self.num_heads,
        )?;
        let x = (x + apply_linear_3d(&self.proj, &attn)?)?;
        let y = rms_norm_weight(&x, self.norm2.weight(), EPS)?;
        let g = apply_linear_3d(&self.ffn_gate, &y)?;
        let u = apply_linear_3d(&self.ffn_up, &y)?;
        let act = situ(&u, &g)?;
        Ok((x + apply_linear_3d(&self.ffn_down, &act)?)?)
    }

    fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        rms_to_device(&mut self.norm1, dev)?;
        rms_to_device(&mut self.norm2, dev)?;
        rms_to_device(&mut self.q_norm, dev)?;
        rms_to_device(&mut self.k_norm, dev)?;
        linear_to_device(&mut self.qkv, dev)?;
        linear_to_device(&mut self.proj, dev)?;
        linear_to_device(&mut self.ffn_gate, dev)?;
        linear_to_device(&mut self.ffn_up, dev)?;
        linear_to_device(&mut self.ffn_down, dev)?;
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        rms_bytes(&self.norm1)
            + rms_bytes(&self.norm2)
            + rms_bytes(&self.q_norm)
            + rms_bytes(&self.k_norm)
            + lin_bytes(&self.qkv)
            + lin_bytes(&self.proj)
            + lin_bytes(&self.ffn_gate)
            + lin_bytes(&self.ffn_up)
            + lin_bytes(&self.ffn_down)
    }
}

#[derive(Debug, Clone)]
pub(super) struct MossTextEmbedder {
    proj: Linear,
    blocks: Vec<MossTextBlock>,
}

impl MossTextEmbedder {
    pub(super) fn load(
        vb: VarBuilder,
        text_dim: usize,
        dim: usize,
        ffn_dim: usize,
        num_heads: usize,
    ) -> Result<Self> {
        let proj = load_dense_linear(vb.pp("proj"), text_dim, dim, true)?;
        let b0 = MossTextBlock::load(vb.pp("blocks.0"), dim, ffn_dim, num_heads)?;
        let b1 = MossTextBlock::load(vb.pp("blocks.1"), dim, ffn_dim, num_heads)?;
        Ok(Self {
            proj,
            blocks: vec![b0, b1],
        })
    }

    pub(super) fn forward(
        &self,
        context: &Tensor,
        cos_txt: &Tensor,
        sin_txt: &Tensor,
    ) -> Result<Tensor> {
        let mut x = apply_linear_3d(&self.proj, context)?;
        for b in &self.blocks {
            x = b.forward(&x, cos_txt, sin_txt)?;
        }
        Ok(x)
    }

    pub(super) fn move_to_device(&mut self, dev: &Device) -> Result<()> {
        linear_to_device(&mut self.proj, dev)?;
        for b in &mut self.blocks {
            b.move_to_device(dev)?;
        }
        Ok(())
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        lin_bytes(&self.proj)
            + self
                .blocks
                .iter()
                .map(MossTextBlock::estimated_bytes)
                .sum::<usize>()
    }
}
