use std::any::Any;
use std::collections::HashMap;

use anyhow::Result;
use candle_core::{Device, Tensor};

use crate::types::ConditioningEntry;

/// Parsed prompt chunk with optional emphasis weight (e.g. `(tag:1.2)`).
#[derive(Debug, Clone, PartialEq)]
pub struct PromptSegment {
    pub text: String,
    pub weight: f32,
}

#[derive(Debug, Clone, Default)]
pub struct ParsedPrompt {
    pub raw: String,
    pub segments: Vec<PromptSegment>,
}

impl ParsedPrompt {
    pub fn plain(text: impl Into<String>) -> Self {
        let raw = text.into();
        Self {
            segments: vec![PromptSegment {
                text: raw.clone(),
                weight: 1.0,
            }],
            raw,
        }
    }
}

/// Optional tiling parameters for high-resolution VAE encode/decode.
#[derive(Debug, Clone, Copy)]
pub struct TilingConfig {
    pub tile_size: usize,
    pub overlap: usize,
}

impl Default for TilingConfig {
    fn default() -> Self {
        Self {
            tile_size: 512,
            overlap: 64,
        }
    }
}

/// Hook container passed into `DenoiserModel::forward` to allow future
/// ControlNet, IP-Adapter, Regional Attention, and TeaCache extensions.
#[derive(Default)]
pub struct ForwardHooks {
    pub extras: HashMap<String, Box<dyn Any + Send + Sync>>,
}

/// Component whose weights can be asynchronously moved between CPU pinned RAM
/// and GPU VRAM by the orchestrator.
pub trait Offloadable: Send + Sync {
    fn name(&self) -> &str;
    fn estimated_bytes(&self) -> usize;
    fn is_on_gpu(&self) -> bool;
    fn move_to_device(&mut self, device: &Device) -> Result<()>;
}

/// Architecture-agnostic text encoder (Qwen3, T5, CLIP, Gemma, ...).
pub trait TextEncoder: Send + Sync {
    fn name(&self) -> &str;
    fn encode(&self, prompt: &ParsedPrompt, device: &Device) -> Result<Vec<ConditioningEntry>>;
}

/// Architecture-agnostic denoising backbone (Anima DiT, Cosmos, Flux, SDXL, ...).
pub trait DenoiserModel: Send + Sync {
    fn name(&self) -> &str;
    fn forward(
        &self,
        latent: &Tensor,
        timestep: &Tensor,
        cond: &[ConditioningEntry],
        hooks: &mut ForwardHooks,
    ) -> Result<Tensor>;

    fn offloadable_blocks(&mut self) -> Vec<&mut dyn Offloadable> {
        Vec::new()
    }
}

/// Architecture-agnostic VAE (Wan2.1/Qwen 16ch, Flux 16ch, SDXL 4ch, ...).
pub trait AutoEncoder: Send + Sync {
    fn latent_channels(&self) -> usize;
    fn downscale_factor(&self) -> usize;
    fn encode(&self, image: &Tensor, tiling: Option<TilingConfig>) -> Result<Tensor>;
    fn decode(&self, latent: &Tensor, tiling: Option<TilingConfig>) -> Result<Tensor>;
}

/// Noise / flow-matching schedule converting normalized time `t` <-> `sigma`.
pub trait NoiseSchedule: Send + Sync {
    fn sigma(&self, timestep: f32) -> f32;
    fn timesteps(&self, steps: usize) -> Vec<f32>;
}
