use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{Linear, VarBuilder, linear_no_bias};

use super::AnimaConfig;
use super::adaln::AdalnLoraModulation;
use super::block::apply_linear_nd;
use crate::common::LayerNormNoAffine;

#[derive(Debug, Clone)]
pub(super) struct FinalLayer {
    layer_norm: LayerNormNoAffine,
    adaln_modulation: AdalnLoraModulation,
    linear: Linear,
    pub(super) hidden_size: usize,
}

impl FinalLayer {
    pub(super) fn new(cfg: &AnimaConfig, vb: VarBuilder) -> Result<Self> {
        let d = cfg.model_channels;
        let out_dim = cfg.patch_spatial * cfg.patch_spatial * cfg.patch_temporal * cfg.out_channels;
        Ok(Self {
            layer_norm: LayerNormNoAffine::new(1e-6),
            adaln_modulation: AdalnLoraModulation::new(
                d,
                cfg.adaln_lora_dim,
                2,
                vb.pp("adaln_modulation"),
                None,
                "",
            )?,
            linear: linear_no_bias(d, out_dim, vb.pp("linear"))?,
            hidden_size: d,
        })
    }

    pub(super) fn forward(
        &self,
        x: &Tensor,
        emb_silu: &Tensor,
        adaln_lora: &Tensor,
    ) -> Result<Tensor> {
        let d = self.hidden_size;
        let lora_2d = adaln_lora.narrow(2, 0, 2 * d)?;
        let sum = self
            .adaln_modulation
            .forward_from_silu(emb_silu)?
            .broadcast_add(&lora_2d)?;
        let (b, t, _) = sum.dims3()?;
        let modulated =
            if anima_cuda_ops::cuda_available() && x.device().is_cuda() && x.dtype() == DType::BF16
            {
                let mod_2d = sum.reshape((b * t, 2 * d))?;
                anima_cuda_ops::fused_adaln_layernorm_packed_bf16(x, &mod_2d, 1e-6)?
            } else {
                let shift = sum.narrow(2, 0, d)?.unsqueeze(2)?.unsqueeze(3)?;
                let scale = sum.narrow(2, d, d)?.unsqueeze(2)?.unsqueeze(3)?;
                self.layer_norm
                    .forward(x)?
                    .broadcast_mul(&(scale + 1.0)?)?
                    .broadcast_add(&shift)?
            };
        apply_linear_nd(&self.linear, &modulated)
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        self.adaln_modulation.estimated_bytes()
            + self.linear.weight().elem_count() * self.linear.weight().dtype().size_in_bytes()
    }

    pub(super) fn move_to_device(&mut self, device: &Device) -> Result<()> {
        self.adaln_modulation.move_to_device(device)?;
        self.linear = Linear::new(self.linear.weight().to_device(device)?, None);
        Ok(())
    }
}
