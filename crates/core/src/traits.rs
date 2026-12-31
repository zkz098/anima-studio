use std::any::Any;
use std::collections::HashMap;

use anyhow::Result;
use candle_core::{Device, Tensor};

/// A single conditioning entry in a ComfyUI-compatible conditioning list.
#[derive(Debug, Clone)]
pub struct ConditioningEntry {
    pub embeds: Tensor,
    pub t5xxl_ids: Option<Tensor>,
    pub t5xxl_weights: Option<Tensor>,
    pub pooled_output: Option<Tensor>,
    pub mask: Option<Tensor>,
    pub timestep_range: Option<(f32, f32)>,
    pub extra: HashMap<String, Tensor>,
}

impl ConditioningEntry {
    pub fn new(embeds: Tensor) -> Self {
        Self {
            embeds,
            t5xxl_ids: None,
            t5xxl_weights: None,
            pooled_output: None,
            mask: None,
            timestep_range: None,
            extra: HashMap::new(),
        }
    }
}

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
    fn as_any(&self) -> Option<&dyn Any> {
        None
    }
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

    /// Fast packed RGB `u8` decode (`(width, height, rgb_bytes)`).
    /// Implementations with GPU postprocessing override this to avoid F32 DtoH transfers.
    fn decode_rgb_u8(
        &self,
        latent: &Tensor,
        tiling: Option<TilingConfig>,
    ) -> Result<(usize, usize, Vec<u8>)> {
        let img = self.decode(latent, tiling)?;
        let img = if img.rank() == 4 {
            img.narrow(0, 0, 1)?.squeeze(0)?
        } else {
            img
        };
        let (h, w, c) = img.dims3()?;
        anyhow::ensure!(c == 3, "expected 3 RGB channels, got {c}");
        let vals = img
            .to_dtype(candle_core::DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let bytes = vals
            .into_iter()
            .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        Ok((w, h, bytes))
    }
}

/// Noise / flow-matching schedule converting normalized time `t` <-> `sigma`.
pub trait NoiseSchedule: Send + Sync {
    fn sigma(&self, timestep: f32) -> f32;
    fn timesteps(&self, steps: usize) -> Vec<f32>;
}
