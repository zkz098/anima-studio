use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;

use anima_tensor::{DType, Device, Tensor};
use anyhow::{Result, bail};

use crate::traits::{ForwardHooks, ParsedPrompt, TilingConfig};
use crate::types::{ModelHandle, ScalarValue};

/// Zero-Candle conditioning entry backed by `anima_tensor::Tensor`.
#[derive(Clone)]
pub struct NativeConditioningEntry {
    pub embeds: Tensor,
    pub t5xxl_ids: Option<Tensor>,
    pub t5xxl_weights: Option<Tensor>,
    pub pooled_output: Option<Tensor>,
    pub mask: Option<Tensor>,
    pub timestep_range: Option<(f32, f32)>,
    pub extra: HashMap<String, Tensor>,
}

impl NativeConditioningEntry {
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

/// Zero-Candle latent tensor paired with architecture-agnostic spatial metadata.
#[derive(Clone)]
pub struct NativeLatentTensor {
    pub tensor: Tensor,
    pub channels: usize,
    pub downscale_factor: usize,
    pub noise_mask: Option<Tensor>,
}

impl NativeLatentTensor {
    pub fn new(tensor: Tensor, channels: usize, downscale_factor: usize) -> Self {
        Self {
            tensor,
            channels,
            downscale_factor,
            noise_mask: None,
        }
    }

    pub fn with_noise_mask(mut self, mask: Tensor) -> Self {
        self.noise_mask = Some(mask);
        self
    }
}

/// Zero-Candle offloadable component moving weights between CPU pinned RAM and CUDA VRAM.
pub trait NativeOffloadable: Send + Sync {
    fn name(&self) -> &str;
    fn estimated_bytes(&self) -> usize;
    fn is_on_gpu(&self) -> bool;
    fn move_to_device(&mut self, device: &Device) -> Result<()>;
}

/// Zero-Candle text encoder trait backed by `anima_tensor`.
pub trait NativeTextEncoder: Send + Sync {
    fn name(&self) -> &str;
    fn encode(
        &self,
        prompt: &ParsedPrompt,
        device: &Device,
    ) -> Result<Vec<NativeConditioningEntry>>;
    fn as_any(&self) -> Option<&dyn Any> {
        None
    }
}

/// Zero-Candle denoising backbone trait backed by `anima_tensor`.
pub trait NativeDenoiserModel: Send + Sync {
    fn name(&self) -> &str;
    fn forward(
        &self,
        latent: &Tensor,
        timestep: &[f32],
        cond: &[NativeConditioningEntry],
        hooks: &mut ForwardHooks,
    ) -> Result<Tensor>;

    fn offloadable_blocks(&mut self) -> Vec<&mut dyn NativeOffloadable> {
        Vec::new()
    }
}

/// Zero-Candle VAE trait backed by `anima_tensor`.
pub trait NativeAutoEncoder: Send + Sync {
    fn latent_channels(&self) -> usize;
    fn downscale_factor(&self) -> usize;
    fn encode(&self, image: &Tensor, tiling: Option<TilingConfig>) -> Result<Tensor>;
    fn decode(&self, latent: &Tensor, tiling: Option<TilingConfig>) -> Result<Tensor>;

    /// Fast packed RGB `u8` decode (`(width, height, rgb_bytes)`) from NHWC `[B, H, W, 3]` or `[H, W, 3]`.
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
        if c != 3 {
            bail!("expected 3 RGB channels, got {c}");
        }
        let vals = img.contiguous()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        let bytes = vals
            .into_iter()
            .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        Ok((w, h, bytes))
    }
}

/// Zero-Candle runtime value passed along native DAG edges.
#[derive(Clone)]
pub enum NativeValue {
    Model(Arc<dyn ModelHandle>),
    Denoiser(Arc<dyn NativeDenoiserModel>),
    TextEncoder(Arc<dyn NativeTextEncoder>),
    Vae(Arc<dyn NativeAutoEncoder>),
    Conditioning(Arc<Vec<NativeConditioningEntry>>),
    Latent(Arc<NativeLatentTensor>),
    Image(Arc<Tensor>),
    Mask(Arc<Tensor>),
    Scalar(ScalarValue),
}
