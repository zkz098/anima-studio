use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;

use candle_core::Tensor;
use serde::{Deserialize, Serialize};
use ts_rs::TS;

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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS)]
#[serde(tag = "kind", content = "value")]
#[ts(export, export_to = "../../../web/src/generated/")]
pub enum ScalarValue {
    #[ts(type = "number")]
    Int(i64),
    Float(f64),
    Bool(bool),
    String(String),
}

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

/// Latent tensor paired with architecture-agnostic spatial metadata.
#[derive(Debug, Clone)]
pub struct LatentTensor {
    pub tensor: Tensor,
    pub channels: usize,
    pub downscale_factor: usize,
}

impl LatentTensor {
    pub fn new(tensor: Tensor, channels: usize, downscale_factor: usize) -> Self {
        Self {
            tensor,
            channels,
            downscale_factor,
        }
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

/// Explicit memory management strategy for NVIDIA GPU + CPU systems.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../../web/src/generated/")]
pub enum VramStrategy {
    HighVram,
    NormalVram,
    LowVram,
}
