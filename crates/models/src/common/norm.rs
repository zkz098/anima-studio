use candle_core::{DType, Result, Tensor};

/// Affine-free LayerNorm matching `torch.nn.LayerNorm(dim, elementwise_affine=False, eps=eps)`.
#[derive(Debug, Clone)]
pub struct LayerNormNoAffine {
    eps: f64,
}

impl LayerNormNoAffine {
    pub fn new(eps: f64) -> Self {
        Self { eps }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dtype = x.dtype();
        let x_f32 = match orig_dtype {
            DType::F32 | DType::F64 => x.clone(),
            _ => x.to_dtype(DType::F32)?,
        };
        let last_dim = x_f32.rank().saturating_sub(1);
        let mean = x_f32.mean_keepdim(last_dim)?;
        let centered = x_f32.broadcast_sub(&mean)?;
        let var = centered.sqr()?.mean_keepdim(last_dim)?;
        let denom = (var + self.eps)?.sqrt()?;
        let out = centered.broadcast_div(&denom)?;
        if orig_dtype != out.dtype() {
            out.to_dtype(orig_dtype)
        } else {
            Ok(out)
        }
    }
}
