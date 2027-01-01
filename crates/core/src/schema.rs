use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Wire type for node inputs/outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PortType {
    Model,
    TextEncoder,
    Vae,
    Conditioning,
    Latent,
    Image,
    Mask,
    Int,
    Float,
    String,
    Bool,
}

/// Declarative UI widget definition for node input controls.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum WidgetConfig {
    IntSlider {
        min: i64,
        max: i64,
        step: i64,
        default: i64,
    },
    FloatSlider {
        min: f64,
        max: f64,
        step: f64,
        default: f64,
    },
    Text {
        default: String,
        placeholder: Option<String>,
    },
    MultilineText {
        default: String,
        placeholder: Option<String>,
    },
    Combo {
        options: Vec<String>,
        default: String,
    },
    Toggle {
        default: bool,
    },
    Seed {
        default: i64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortSchema {
    pub name: String,
    pub port_type: PortType,
    pub optional: bool,
    pub widget: Option<WidgetConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeSchema {
    pub id: String,
    pub display_name: String,
    pub category: String,
    pub description: String,
    pub inputs: Vec<PortSchema>,
    pub outputs: Vec<PortSchema>,
    pub custom_ui: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeInstance {
    pub id: String,
    pub node_type: String,
    pub title: Option<String>,
    pub x: f64,
    pub y: f64,
    pub params: HashMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EdgeBinding {
    pub id: String,
    pub from_node: String,
    pub from_port: String,
    pub to_node: String,
    pub to_port: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorkflowGraph {
    pub nodes: Vec<NodeInstance>,
    pub edges: Vec<EdgeBinding>,
}

/// Realtime execution events emitted by the DAG executor to `anima-desktop`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event")]
pub enum ServerEvent {
    JobQueued {
        job_id: String,
    },
    NodeStarted {
        job_id: String,
        node_id: String,
        node_type: String,
    },
    NodeCached {
        job_id: String,
        node_id: String,
    },
    StepProgress {
        job_id: String,
        node_id: String,
        step: usize,
        total_steps: usize,
        it_per_sec: f32,
    },
    ImagePreview {
        job_id: String,
        node_id: String,
        data_url: String,
    },
    /// Zero-copy in-process RGB8 preview payload (skips JPEG/PNG + Base64 round-trip).
    #[serde(skip)]
    ImagePreviewRaw {
        job_id: String,
        node_id: String,
        width: usize,
        height: usize,
        rgb: Arc<Vec<u8>>,
    },
    NodeFinished {
        job_id: String,
        node_id: String,
        elapsed_ms: u64,
    },
    WorkflowFinished {
        job_id: String,
        elapsed_ms: u64,
    },
    WorkflowCancelled {
        job_id: String,
    },
    Error {
        job_id: Option<String>,
        node_id: Option<String>,
        message: String,
    },
}
