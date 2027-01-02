use std::sync::{Arc, RwLock};

use anima_core::{
    AutoEncoder, ConditioningEntry, Offloadable, ParsedPrompt, TextEncoder, TilingConfig,
};
use anima_models::anima::{AnimaDiT, Qwen3TextEncoder, Wan21VaeDecoder};
use anima_models::common::{CommonQwen3TextEncoder, Flux1Vae};
use anima_models::flux3::Flux3DiT;
use anima_models::moss::{Flux2Vae, MossImageDiT, Qwen35TextEncoder};
use anima_models::zimage::ZImageDiT;
use anyhow::Result;
use candle_core::{Device, Tensor};

pub enum LoadedDit {
    Anima(Arc<RwLock<AnimaDiT>>),
    Moss(Arc<RwLock<MossImageDiT>>),
    Flux3(Arc<RwLock<Flux3DiT>>),
    ZImage(Arc<RwLock<ZImageDiT>>),
}

impl LoadedDit {
    pub fn clone_handle(&self) -> Self {
        match self {
            LoadedDit::Anima(m) => LoadedDit::Anima(Arc::clone(m)),
            LoadedDit::Moss(m) => LoadedDit::Moss(Arc::clone(m)),
            LoadedDit::Flux3(m) => LoadedDit::Flux3(Arc::clone(m)),
            LoadedDit::ZImage(m) => LoadedDit::ZImage(Arc::clone(m)),
        }
    }

    pub fn is_on_gpu(&self) -> bool {
        match self {
            LoadedDit::Anima(m) => m.read().unwrap_or_else(|e| e.into_inner()).is_on_gpu(),
            LoadedDit::Moss(m) => m.read().unwrap_or_else(|e| e.into_inner()).is_on_gpu(),
            LoadedDit::Flux3(m) => m.read().unwrap_or_else(|e| e.into_inner()).is_on_gpu(),
            LoadedDit::ZImage(m) => m.read().unwrap_or_else(|e| e.into_inner()).is_on_gpu(),
        }
    }

    pub fn is_streaming_offload(&self) -> bool {
        match self {
            LoadedDit::Anima(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .is_streaming_offload(),
            LoadedDit::Moss(m) => {
                let g = m.read().unwrap_or_else(|e| e.into_inner());
                !g.all_blocks_on_gpu() && g.gpu_block_count() > 0
            }
            LoadedDit::Flux3(m) => {
                let g = m.read().unwrap_or_else(|e| e.into_inner());
                !g.all_blocks_on_gpu() && g.gpu_block_count() > 0
            }
            LoadedDit::ZImage(m) => {
                let g = m.read().unwrap_or_else(|e| e.into_inner());
                !g.all_blocks_on_gpu() && g.gpu_block_count() > 0
            }
        }
    }

    pub fn estimated_bytes(&self) -> usize {
        match self {
            LoadedDit::Anima(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .estimated_bytes(),
            LoadedDit::Moss(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .estimated_bytes(),
            LoadedDit::Flux3(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .estimated_bytes(),
            LoadedDit::ZImage(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .estimated_bytes(),
        }
    }

    pub fn move_to_device(&self, device: &Device) -> Result<()> {
        match self {
            LoadedDit::Anima(m) => m
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .move_to_device(device),
            LoadedDit::Moss(m) => m
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .move_to_device(device),
            LoadedDit::Flux3(m) => m
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .move_to_device(device),
            LoadedDit::ZImage(m) => m
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .move_to_device(device),
        }
    }

    pub fn total_block_count(&self) -> usize {
        match self {
            LoadedDit::Anima(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .total_block_count(),
            LoadedDit::Moss(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .total_block_count(),
            LoadedDit::Flux3(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .total_block_count(),
            LoadedDit::ZImage(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .total_block_count(),
        }
    }
}

pub enum LoadedTe {
    Qwen3(Arc<RwLock<Qwen3TextEncoder>>),
    Qwen3Common(Arc<RwLock<CommonQwen3TextEncoder>>),
    Qwen35(Arc<RwLock<Qwen35TextEncoder>>),
}

impl LoadedTe {
    pub fn clone_handle(&self) -> Self {
        match self {
            LoadedTe::Qwen3(m) => LoadedTe::Qwen3(Arc::clone(m)),
            LoadedTe::Qwen3Common(m) => LoadedTe::Qwen3Common(Arc::clone(m)),
            LoadedTe::Qwen35(m) => LoadedTe::Qwen35(Arc::clone(m)),
        }
    }

    pub fn name(&self) -> &str {
        match self {
            LoadedTe::Qwen3(_) => "qwen3-0.6b-anima",
            LoadedTe::Qwen3Common(_) => "qwen3-common",
            LoadedTe::Qwen35(_) => "qwen3.5-9b-moss",
        }
    }

    pub fn is_on_gpu(&self) -> bool {
        match self {
            LoadedTe::Qwen3(m) => m.read().unwrap_or_else(|e| e.into_inner()).is_on_gpu(),
            LoadedTe::Qwen3Common(m) => m.read().unwrap_or_else(|e| e.into_inner()).is_on_gpu(),
            LoadedTe::Qwen35(m) => m.read().unwrap_or_else(|e| e.into_inner()).is_on_gpu(),
        }
    }

    pub fn estimated_bytes(&self) -> usize {
        match self {
            LoadedTe::Qwen3(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .estimated_bytes(),
            LoadedTe::Qwen3Common(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .estimated_bytes(),
            LoadedTe::Qwen35(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .estimated_bytes(),
        }
    }

    pub fn move_to_device(&self, device: &Device) -> Result<()> {
        match self {
            LoadedTe::Qwen3(m) => m
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .move_to_device(device),
            LoadedTe::Qwen3Common(m) => m
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .move_to_device(device),
            LoadedTe::Qwen35(m) => m
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .move_to_device(device),
        }
    }

    pub fn encode(&self, prompt: &ParsedPrompt, device: &Device) -> Result<Vec<ConditioningEntry>> {
        match self {
            LoadedTe::Qwen3(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .encode(prompt, device),
            LoadedTe::Qwen3Common(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .encode(prompt, device),
            LoadedTe::Qwen35(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .encode(prompt, device),
        }
    }
}

pub enum LoadedVae {
    Wan21(Arc<RwLock<Wan21VaeDecoder>>),
    Flux1(Arc<RwLock<Flux1Vae>>),
    Flux2(Arc<RwLock<Flux2Vae>>),
}

impl LoadedVae {
    pub fn clone_handle(&self) -> Self {
        match self {
            LoadedVae::Wan21(m) => LoadedVae::Wan21(Arc::clone(m)),
            LoadedVae::Flux1(m) => LoadedVae::Flux1(Arc::clone(m)),
            LoadedVae::Flux2(m) => LoadedVae::Flux2(Arc::clone(m)),
        }
    }

    pub fn latent_channels(&self) -> usize {
        match self {
            LoadedVae::Wan21(_) => 16,
            LoadedVae::Flux1(_) => 16,
            LoadedVae::Flux2(_) => 128,
        }
    }

    pub fn downscale_factor(&self) -> usize {
        match self {
            LoadedVae::Wan21(_) => 8,
            LoadedVae::Flux1(_) => 8,
            LoadedVae::Flux2(_) => 16,
        }
    }

    pub fn is_on_gpu(&self) -> bool {
        match self {
            LoadedVae::Wan21(m) => m.read().unwrap_or_else(|e| e.into_inner()).is_on_gpu(),
            LoadedVae::Flux1(m) => m.read().unwrap_or_else(|e| e.into_inner()).is_on_gpu(),
            LoadedVae::Flux2(m) => m.read().unwrap_or_else(|e| e.into_inner()).is_on_gpu(),
        }
    }

    pub fn estimated_bytes(&self) -> usize {
        match self {
            LoadedVae::Wan21(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .estimated_bytes(),
            LoadedVae::Flux1(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .estimated_bytes(),
            LoadedVae::Flux2(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .estimated_bytes(),
        }
    }

    pub fn move_to_device(&self, device: &Device) -> Result<()> {
        match self {
            LoadedVae::Wan21(m) => m
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .move_to_device(device),
            LoadedVae::Flux1(m) => m
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .move_to_device(device),
            LoadedVae::Flux2(m) => m
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .move_to_device(device),
        }
    }

    pub fn encode(&self, image: &Tensor, tiling: Option<TilingConfig>) -> Result<Tensor> {
        match self {
            LoadedVae::Wan21(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .encode(image, tiling),
            LoadedVae::Flux1(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .encode(image, tiling),
            LoadedVae::Flux2(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .encode(image, tiling),
        }
    }

    pub fn decode(&self, latent: &Tensor, tiling: Option<TilingConfig>) -> Result<Tensor> {
        match self {
            LoadedVae::Wan21(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .decode(latent, tiling),
            LoadedVae::Flux1(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .decode(latent, tiling),
            LoadedVae::Flux2(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .decode(latent, tiling),
        }
    }

    pub fn decode_rgb_u8(
        &self,
        latent: &Tensor,
        tiling: Option<TilingConfig>,
    ) -> Result<(usize, usize, Vec<u8>)> {
        match self {
            LoadedVae::Wan21(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .decode_rgb_u8(latent, tiling),
            LoadedVae::Flux1(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .decode_rgb_u8(latent, tiling),
            LoadedVae::Flux2(m) => m
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .decode_rgb_u8(latent, tiling),
        }
    }
}
