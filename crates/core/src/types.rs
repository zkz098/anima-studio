use std::any::Any;
use std::sync::Arc;

use candle_core::Tensor;
use serde::{Deserialize, Serialize};

pub use crate::traits::ConditioningEntry;
use crate::traits::{AutoEncoder, DenoiserModel, TextEncoder};

/// Opaque handle to a base model plus a lazy patch stack (LoRA/DoRA/etc.).
///
/// The concrete `ModelPatcher` lives in `anima-weights`; wrapping it here as
/// `Arc<dyn ModelHandle>` keeps `anima-core` free of upward dependencies.
pub trait ModelHandle: Send + Sync {
    fn architecture_name(&self) -> &str;
    fn source_path(&self) -> Option<&str>;
    fn as_any(&self) -> &dyn Any;
}

/// Scalar parameter passed between nodes or configured via UI widgets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value")]
pub enum ScalarValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    String(String),
}

/// Latent tensor paired with architecture-agnostic spatial metadata.
#[derive(Debug, Clone)]
pub struct LatentTensor {
    pub tensor: Tensor,
    pub channels: usize,
    pub downscale_factor: usize,
    pub noise_mask: Option<Tensor>,
}

impl LatentTensor {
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

/// Runtime value passed along DAG edges (zero-copy via `Arc`).
#[derive(Clone)]
pub enum Value {
    Model(Arc<dyn ModelHandle>),
    Denoiser(Arc<dyn DenoiserModel>),
    TextEncoder(Arc<dyn TextEncoder>),
    Vae(Arc<dyn AutoEncoder>),
    Conditioning(Arc<Vec<ConditioningEntry>>),
    Latent(Arc<LatentTensor>),
    Image(Arc<Tensor>),
    Mask(Arc<Tensor>),
    Scalar(ScalarValue),
}

impl std::fmt::Debug for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Value::Model(m) => write!(f, "Value::Model({})", m.architecture_name()),
            Value::Denoiser(d) => write!(f, "Value::Denoiser({})", d.name()),
            Value::TextEncoder(t) => write!(f, "Value::TextEncoder({})", t.name()),
            Value::Vae(v) => write!(f, "Value::Vae(ch={})", v.latent_channels()),
            Value::Conditioning(c) => write!(f, "Value::Conditioning(len={})", c.len()),
            Value::Latent(l) => write!(
                f,
                "Value::Latent(shape={:?}, ch={}, ds={})",
                l.tensor.shape(),
                l.channels,
                l.downscale_factor
            ),
            Value::Image(i) => write!(f, "Value::Image(shape={:?})", i.shape()),
            Value::Mask(m) => write!(f, "Value::Mask(shape={:?})", m.shape()),
            Value::Scalar(s) => write!(f, "Value::Scalar({s:?})"),
        }
    }
}

pub const DEFAULT_VRAM_BUDGET_PERCENT: u8 = 85;
pub const MIN_VRAM_BUDGET_PERCENT: u8 = 50;
pub const MAX_VRAM_BUDGET_PERCENT: u8 = 95;

/// Explicit memory management strategy for NVIDIA GPU + CPU systems.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VramStrategy {
    AutoBudget,
    HighVram,
    NormalVram,
    LowVram,
}
