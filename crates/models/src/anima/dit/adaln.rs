use candle_core::{Device, Result, Tensor};
use candle_nn::VarBuilder;

use super::block::load_linear_layer;
use crate::common::{LinearLayer, NativeQuantWeights};

#[derive(Debug, Clone)]
pub(super) struct AdalnLoraModulation {
    pub(super) linear_1: LinearLayer,
    pub(super) linear_2: LinearLayer,
}

impl AdalnLoraModulation {
    pub(super) fn new(
        hidden_size: usize,
        lora_dim: usize,
        n_chunks: usize,
        vb: VarBuilder,
        quant: Option<&NativeQuantWeights>,
        key_prefix: &str,
    ) -> Result<Self> {
        Ok(Self {
            linear_1: load_linear_layer(
                hidden_size,
                lora_dim,
                vb.pp("1"),
                quant,
                &format!("{key_prefix}.1"),
            )?,
            linear_2: load_linear_layer(
                lora_dim,
                n_chunks * hidden_size,
                vb.pp("2"),
                quant,
                &format!("{key_prefix}.2"),
            )?,
        })
    }

    pub(super) fn forward_from_silu(&self, emb_silu: &Tensor) -> Result<Tensor> {
        let h = self.linear_1.forward(emb_silu)?;
        self.linear_2.forward(&h)
    }

    #[allow(dead_code)]
    pub(super) fn forward(&self, emb: &Tensor) -> Result<Tensor> {
        self.forward_from_silu(&emb.silu()?)
    }
}

#[derive(Debug, Clone)]
pub(super) struct GPT2FeedForward {
    pub(super) layer1: LinearLayer,
    pub(super) layer2: LinearLayer,
}

impl GPT2FeedForward {
    pub(super) fn new(
        d_model: usize,
        d_ff: usize,
        vb: VarBuilder,
        quant: Option<&NativeQuantWeights>,
        key_prefix: &str,
    ) -> Result<Self> {
        Ok(Self {
            layer1: load_linear_layer(
                d_model,
                d_ff,
                vb.pp("layer1"),
                quant,
                &format!("{key_prefix}.layer1"),
            )?,
            layer2: load_linear_layer(
                d_ff,
                d_model,
                vb.pp("layer2"),
                quant,
                &format!("{key_prefix}.layer2"),
            )?,
        })
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h_pre = self.layer1.forward(x)?;
        self.layer2.forward_after_gelu(&h_pre)
    }
}

#[derive(Debug, Clone)]
pub(super) enum AdalnModSet {
    FusedL1 {
        l1: LinearLayer,
        l2_sa: LinearLayer,
        l2_ca: LinearLayer,
        l2_mlp: LinearLayer,
        lora_dim: usize,
    },
    Separate {
        sa: AdalnLoraModulation,
        ca: AdalnLoraModulation,
        mlp: AdalnLoraModulation,
    },
}

pub(super) struct AdalnRawAndHiddens {
    pub(super) raw: (Tensor, Tensor, Tensor),
    pub(super) hiddens: (Tensor, Tensor, Tensor),
}

impl AdalnModSet {
    pub(super) fn from_three(
        sa: AdalnLoraModulation,
        ca: AdalnLoraModulation,
        mlp: AdalnLoraModulation,
        lora_dim: usize,
    ) -> Result<Self> {
        if let Some(l1) = LinearLayer::fuse_three(&sa.linear_1, &ca.linear_1, &mlp.linear_1)? {
            Ok(Self::FusedL1 {
                l1,
                l2_sa: sa.linear_2,
                l2_ca: ca.linear_2,
                l2_mlp: mlp.linear_2,
                lora_dim,
            })
        } else {
            Ok(Self::Separate { sa, ca, mlp })
        }
    }

    pub(super) fn forward_sa_raw(&self, emb_silu: &Tensor) -> Result<Tensor> {
        match self {
            Self::FusedL1 {
                l1,
                l2_sa,
                lora_dim,
                ..
            } => {
                let h_all = l1.forward(emb_silu)?;
                let last = h_all.rank() - 1;
                let h_sa = h_all.narrow(last, 0, *lora_dim)?.contiguous()?;
                l2_sa.forward(&h_sa)
            }
            Self::Separate { sa, .. } => sa.forward_from_silu(emb_silu),
        }
    }

    pub(super) fn forward_raw(&self, emb_silu: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        match self {
            Self::FusedL1 {
                l1,
                l2_sa,
                l2_ca,
                l2_mlp,
                lora_dim,
            } => {
                let h_all = l1.forward(emb_silu)?;
                let last = h_all.rank() - 1;
                let ld = *lora_dim;
                let h_sa = h_all.narrow(last, 0, ld)?.contiguous()?;
                let h_ca = h_all.narrow(last, ld, ld)?.contiguous()?;
                let h_mlp = h_all.narrow(last, 2 * ld, ld)?.contiguous()?;
                Ok((
                    l2_sa.forward(&h_sa)?,
                    l2_ca.forward(&h_ca)?,
                    l2_mlp.forward(&h_mlp)?,
                ))
            }
            Self::Separate { sa, ca, mlp } => Ok((
                sa.forward_from_silu(emb_silu)?,
                ca.forward_from_silu(emb_silu)?,
                mlp.forward_from_silu(emb_silu)?,
            )),
        }
    }

    pub(super) fn forward_raw_with_hiddens(&self, emb_silu: &Tensor) -> Result<AdalnRawAndHiddens> {
        match self {
            Self::FusedL1 {
                l1,
                l2_sa,
                l2_ca,
                l2_mlp,
                lora_dim,
            } => {
                let h_all = l1.forward(emb_silu)?;
                let last = h_all.rank() - 1;
                let ld = *lora_dim;
                let h_sa = h_all.narrow(last, 0, ld)?.contiguous()?;
                let h_ca = h_all.narrow(last, ld, ld)?.contiguous()?;
                let h_mlp = h_all.narrow(last, 2 * ld, ld)?.contiguous()?;
                let raw = (
                    l2_sa.forward(&h_sa)?,
                    l2_ca.forward(&h_ca)?,
                    l2_mlp.forward(&h_mlp)?,
                );
                Ok(AdalnRawAndHiddens {
                    raw,
                    hiddens: (h_sa, h_ca, h_mlp),
                })
            }
            Self::Separate { sa, ca, mlp } => {
                let h_sa = sa.linear_1.forward(emb_silu)?;
                let h_ca = ca.linear_1.forward(emb_silu)?;
                let h_mlp = mlp.linear_1.forward(emb_silu)?;
                let raw = (
                    sa.linear_2.forward(&h_sa)?,
                    ca.linear_2.forward(&h_ca)?,
                    mlp.linear_2.forward(&h_mlp)?,
                );
                Ok(AdalnRawAndHiddens {
                    raw,
                    hiddens: (h_sa, h_ca, h_mlp),
                })
            }
        }
    }

    pub(super) fn forward_packed(
        &self,
        emb_silu: &Tensor,
        adaln_lora: &Tensor,
        bt: usize,
        d3: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (r_sa, r_ca, r_mlp) = self.forward_raw(emb_silu)?;
        Ok((
            r_sa.broadcast_add(adaln_lora)?.reshape((bt, d3))?,
            r_ca.broadcast_add(adaln_lora)?.reshape((bt, d3))?,
            r_mlp.broadcast_add(adaln_lora)?.reshape((bt, d3))?,
        ))
    }

    pub(super) fn has_timestep_gated_lora(&self) -> bool {
        match self {
            Self::FusedL1 {
                l1,
                l2_sa,
                l2_ca,
                l2_mlp,
                ..
            } => {
                l1.has_timestep_gated_lora()
                    || l2_sa.has_timestep_gated_lora()
                    || l2_ca.has_timestep_gated_lora()
                    || l2_mlp.has_timestep_gated_lora()
            }
            Self::Separate { sa, ca, mlp } => {
                sa.linear_1.has_timestep_gated_lora()
                    || sa.linear_2.has_timestep_gated_lora()
                    || ca.linear_1.has_timestep_gated_lora()
                    || ca.linear_2.has_timestep_gated_lora()
                    || mlp.linear_1.has_timestep_gated_lora()
                    || mlp.linear_2.has_timestep_gated_lora()
            }
        }
    }

    pub(super) fn update_lora_strengths(&mut self, strengths: &[f32]) -> Result<bool> {
        match self {
            Self::FusedL1 {
                l1,
                l2_sa,
                l2_ca,
                l2_mlp,
                ..
            } => Ok(l1.update_lora_strengths(strengths)?
                && l2_sa.update_lora_strengths(strengths)?
                && l2_ca.update_lora_strengths(strengths)?
                && l2_mlp.update_lora_strengths(strengths)?),
            Self::Separate { sa, ca, mlp } => Ok(sa.linear_1.update_lora_strengths(strengths)?
                && sa.linear_2.update_lora_strengths(strengths)?
                && ca.linear_1.update_lora_strengths(strengths)?
                && ca.linear_2.update_lora_strengths(strengths)?
                && mlp.linear_1.update_lora_strengths(strengths)?
                && mlp.linear_2.update_lora_strengths(strengths)?),
        }
    }

    pub(super) fn estimated_bytes(&self) -> usize {
        match self {
            Self::FusedL1 {
                l1,
                l2_sa,
                l2_ca,
                l2_mlp,
                ..
            } => {
                l1.estimated_bytes()
                    + l2_sa.estimated_bytes()
                    + l2_ca.estimated_bytes()
                    + l2_mlp.estimated_bytes()
            }
            Self::Separate { sa, ca, mlp } => {
                sa.estimated_bytes() + ca.estimated_bytes() + mlp.estimated_bytes()
            }
        }
    }

    pub(super) fn move_to_device(&mut self, device: &Device) -> Result<()> {
        match self {
            Self::FusedL1 {
                l1,
                l2_sa,
                l2_ca,
                l2_mlp,
                ..
            } => {
                l1.move_to_device(device)?;
                l2_sa.move_to_device(device)?;
                l2_ca.move_to_device(device)?;
                l2_mlp.move_to_device(device)
            }
            Self::Separate { sa, ca, mlp } => {
                sa.move_to_device(device)?;
                ca.move_to_device(device)?;
                mlp.move_to_device(device)
            }
        }
    }

    pub(super) fn pin_cpu_tensors(
        &self,
        out: &mut Vec<std::sync::Arc<anima_cuda_ops::PinnedHostGuard>>,
    ) {
        match self {
            Self::FusedL1 {
                l1,
                l2_sa,
                l2_ca,
                l2_mlp,
                ..
            } => {
                l1.pin_cpu_tensors(out);
                l2_sa.pin_cpu_tensors(out);
                l2_ca.pin_cpu_tensors(out);
                l2_mlp.pin_cpu_tensors(out);
            }
            Self::Separate { sa, ca, mlp } => {
                sa.pin_cpu_tensors(out);
                ca.pin_cpu_tensors(out);
                mlp.pin_cpu_tensors(out);
            }
        }
    }

    pub(super) fn clone_to_gpu_async(&self, gpu: &Device) -> Result<Self> {
        match self {
            Self::FusedL1 {
                l1,
                l2_sa,
                l2_ca,
                l2_mlp,
                lora_dim,
            } => Ok(Self::FusedL1 {
                l1: l1.clone_to_gpu_async(gpu)?,
                l2_sa: l2_sa.clone_to_gpu_async(gpu)?,
                l2_ca: l2_ca.clone_to_gpu_async(gpu)?,
                l2_mlp: l2_mlp.clone_to_gpu_async(gpu)?,
                lora_dim: *lora_dim,
            }),
            Self::Separate { sa, ca, mlp } => Ok(Self::Separate {
                sa: sa.clone_to_gpu_async(gpu)?,
                ca: ca.clone_to_gpu_async(gpu)?,
                mlp: mlp.clone_to_gpu_async(gpu)?,
            }),
        }
    }
}
