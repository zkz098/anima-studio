use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use ts_rs::TS;

/// Wire type for node inputs/outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../../web/src/generated/")]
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

/// Declarative UI widget definition sent from backend to SolidJS frontend.
#[derive(Debug, Clone, Serialize, Deserialize, TS)]
#[serde(tag = "type")]
#[ts(export, export_to = "../../../web/src/generated/")]
pub enum WidgetConfig {
    IntSlider {
        #[ts(type = "number")]
        min: i64,
        #[ts(type = "number")]
        max: i64,
        #[ts(type = "number")]
        step: i64,
        #[ts(type = "number")]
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
        #[ts(type = "number")]
        default: i64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../../web/src/generated/")]
pub struct PortSchema {
    pub name: String,
    pub port_type: PortType,
    pub optional: bool,
    pub widget: Option<WidgetConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../../web/src/generated/")]
pub struct NodeSchema {
    pub id: String,
    pub display_name: String,
    pub category: String,
    pub description: String,
    pub inputs: Vec<PortSchema>,
    pub outputs: Vec<PortSchema>,
    pub custom_ui: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../../web/src/generated/")]
pub struct NodeInstance {
    pub id: String,
    pub node_type: String,
    pub title: Option<String>,
    pub x: f64,
    pub y: f64,
    #[ts(type = "Record<string, unknown>")]
    pub params: HashMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../../web/src/generated/")]
pub struct EdgeBinding {
    pub id: String,
    pub from_node: String,
    pub from_port: String,
    pub to_node: String,
    pub to_port: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, TS)]
#[ts(export, export_to = "../../../web/src/generated/")]
pub struct WorkflowGraph {
    pub nodes: Vec<NodeInstance>,
    pub edges: Vec<EdgeBinding>,
}

/// Realtime events pushed over WebSocket from `anima-server` to SolidJS.
#[derive(Debug, Clone, Serialize, Deserialize, TS)]
#[serde(tag = "event")]
#[ts(export, export_to = "../../../web/src/generated/")]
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
    NodeFinished {
        job_id: String,
        node_id: String,
        #[ts(type = "number")]
        elapsed_ms: u64,
    },
    WorkflowFinished {
        job_id: String,
        #[ts(type = "number")]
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ScalarValue, VramStrategy};

    #[test]
    fn export_ts_bindings() {
        let cfg = ts_rs::Config::from_env();
        PortType::export_all(&cfg).expect("export PortType");
        WidgetConfig::export_all(&cfg).expect("export WidgetConfig");
        PortSchema::export_all(&cfg).expect("export PortSchema");
        NodeSchema::export_all(&cfg).expect("export NodeSchema");
        NodeInstance::export_all(&cfg).expect("export NodeInstance");
        EdgeBinding::export_all(&cfg).expect("export EdgeBinding");
        WorkflowGraph::export_all(&cfg).expect("export WorkflowGraph");
        ServerEvent::export_all(&cfg).expect("export ServerEvent");
        ScalarValue::export_all(&cfg).expect("export ScalarValue");
        VramStrategy::export_all(&cfg).expect("export VramStrategy");
    }
}
