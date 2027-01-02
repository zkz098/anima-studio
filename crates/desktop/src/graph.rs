use std::collections::HashMap;

use foldhash::{HashMap as FastMap, HashMapExt as _};

use anima_core::{
    EdgeBinding, NodeInstance, NodeMode, NodeSchema, PortType, WidgetConfig, WorkflowGraph,
    WorkflowGroup,
};
use egui::Color32;
use egui_snarl::{InPinId, NodeId, OutPinId, Snarl};
use serde_json::json;

#[derive(Debug, Clone)]
pub struct UiNode {
    pub id: String,
    pub node_type: String,
    pub title: Option<String>,
    pub params: HashMap<String, serde_json::Value>,
    pub mode: NodeMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NodeRunState {
    #[default]
    Idle,
    Running,
    Cached,
    Skipped(NodeMode),
    Done,
    Error,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct NodeProgress {
    pub step: usize,
    pub total: usize,
    pub it_per_sec: f32,
}

pub const fn port_color(port_type: PortType, dark_mode: bool) -> Color32 {
    if dark_mode {
        match port_type {
            PortType::Model => Color32::from_rgb(0x60, 0xa5, 0xfa),
            PortType::TextEncoder => Color32::from_rgb(0xf5, 0x9e, 0x0b),
            PortType::Vae => Color32::from_rgb(0xec, 0x48, 0x99),
            PortType::Conditioning => Color32::from_rgb(0xfb, 0xbf, 0x24),
            PortType::Latent => Color32::from_rgb(0xa7, 0x8b, 0xfa),
            PortType::Image => Color32::from_rgb(0x34, 0xd3, 0x99),
            PortType::Mask => Color32::from_rgb(0xe5, 0xe7, 0xeb),
            PortType::Int => Color32::from_rgb(0x38, 0xbd, 0xf8),
            PortType::Float => Color32::from_rgb(0x2d, 0xd4, 0xbf),
            PortType::String => Color32::from_rgb(0xfb, 0x92, 0x3c),
            PortType::Bool => Color32::from_rgb(0xf4, 0x72, 0xb6),
        }
    } else {
        match port_type {
            PortType::Model => Color32::from_rgb(0x25, 0x63, 0xeb),
            PortType::TextEncoder => Color32::from_rgb(0xd9, 0x77, 0x06),
            PortType::Vae => Color32::from_rgb(0xdb, 0x27, 0x77),
            PortType::Conditioning => Color32::from_rgb(0xca, 0x8a, 0x04),
            PortType::Latent => Color32::from_rgb(0x7c, 0x3a, 0xed),
            PortType::Image => Color32::from_rgb(0x05, 0x96, 0x69),
            PortType::Mask => Color32::from_rgb(0x64, 0x74, 0x8b),
            PortType::Int => Color32::from_rgb(0x02, 0x84, 0xc7),
            PortType::Float => Color32::from_rgb(0x0d, 0x94, 0x88),
            PortType::String => Color32::from_rgb(0xea, 0x58, 0x0c),
            PortType::Bool => Color32::from_rgb(0xe1, 0x1d, 0x48),
        }
    }
}

pub fn default_widget_value(widget: &WidgetConfig) -> serde_json::Value {
    match widget {
        WidgetConfig::IntSlider { default, .. } | WidgetConfig::Seed { default } => {
            json!(*default)
        }
        WidgetConfig::FloatSlider { default, .. } => json!(*default),
        WidgetConfig::Text { default, .. }
        | WidgetConfig::MultilineText { default, .. }
        | WidgetConfig::Combo { default, .. } => json!(default),
        WidgetConfig::Toggle { default } => json!(*default),
    }
}

pub fn new_node_from_schema(schema: &NodeSchema, id: String) -> UiNode {
    let mut params = HashMap::new();
    for input in &schema.inputs {
        if let Some(widget) = &input.widget {
            params.insert(input.name.clone(), default_widget_value(widget));
        }
    }
    UiNode {
        id,
        node_type: schema.id.clone(),
        title: None,
        params,
        mode: NodeMode::Active,
    }
}

fn make_node(
    id: &str,
    node_type: &str,
    title: Option<&str>,
    x: f64,
    y: f64,
    params: serde_json::Value,
) -> NodeInstance {
    let params_map = params
        .as_object()
        .map(|obj| obj.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
        .unwrap_or_default();
    NodeInstance {
        id: id.to_string(),
        node_type: node_type.to_string(),
        title: title.map(str::to_string),
        x,
        y,
        params: params_map,
        mode: NodeMode::Active,
    }
}

fn make_edge(
    id: &str,
    from_node: &str,
    from_port: &str,
    to_node: &str,
    to_port: &str,
) -> EdgeBinding {
    EdgeBinding {
        id: id.to_string(),
        from_node: from_node.to_string(),
        from_port: from_port.to_string(),
        to_node: to_node.to_string(),
        to_port: to_port.to_string(),
    }
}

pub fn default_workflow() -> WorkflowGraph {
    WorkflowGraph {
        nodes: vec![
            make_node(
                "n_dit",
                "anima.LoadDiffusionModel",
                None,
                40.0,
                40.0,
                json!({ "model_name": "miaomiaoRealskin_anima13.safetensors" }),
            ),
            make_node(
                "n_te",
                "anima.LoadTextEncoder",
                None,
                40.0,
                220.0,
                json!({ "te_name": "qwen_3_06b_base.safetensors" }),
            ),
            make_node(
                "n_vae",
                "anima.LoadVAE",
                None,
                40.0,
                400.0,
                json!({ "vae_name": "qwen_image_vae.safetensors" }),
            ),
            make_node(
                "n_pos",
                "anima.TextEncode",
                Some("Positive Prompt"),
                400.0,
                20.0,
                json!({ "text": "masterpiece, best quality, 1girl, silver hair, soft rim light, detailed eyes" }),
            ),
            make_node(
                "n_neg",
                "anima.TextEncode",
                Some("Negative Prompt"),
                400.0,
                270.0,
                json!({ "text": "lowres, bad anatomy, blurry, text, watermark" }),
            ),
            make_node(
                "n_latent",
                "anima.EmptyLatentImage",
                None,
                400.0,
                520.0,
                json!({ "width": 1024, "height": 1024 }),
            ),
            make_node(
                "n_sampler",
                "anima.KSampler",
                None,
                780.0,
                140.0,
                json!({ "sampler_name": "dpmpp_2m", "seed": 42, "steps": 24, "cfg": 4.5, "shift": 3.0 }),
            ),
            make_node(
                "n_decode",
                "anima.VAEDecode",
                None,
                1160.0,
                220.0,
                json!({ "tiled": true }),
            ),
            make_node(
                "n_preview",
                "anima.PreviewImage",
                None,
                1500.0,
                190.0,
                json!({}),
            ),
        ],
        edges: vec![
            make_edge("e1", "n_te", "text_encoder", "n_pos", "text_encoder"),
            make_edge("e2", "n_te", "text_encoder", "n_neg", "text_encoder"),
            make_edge("e3", "n_dit", "model", "n_sampler", "model"),
            make_edge("e4", "n_pos", "conditioning", "n_sampler", "positive"),
            make_edge("e5", "n_neg", "conditioning", "n_sampler", "negative"),
            make_edge("e6", "n_latent", "latent", "n_sampler", "latent_image"),
            make_edge("e7", "n_sampler", "latent", "n_decode", "latent"),
            make_edge("e8", "n_vae", "vae", "n_decode", "vae"),
            make_edge("e9", "n_decode", "image", "n_preview", "image"),
        ],
        groups: vec![],
    }
}

pub fn workflow_to_snarl(
    workflow: &WorkflowGraph,
    schemas: &FastMap<String, NodeSchema>,
) -> Snarl<UiNode> {
    let mut snarl = Snarl::new();
    let mut id_map: FastMap<&str, NodeId> = FastMap::new();

    for inst in &workflow.nodes {
        let ui_node = UiNode {
            id: inst.id.clone(),
            node_type: inst.node_type.clone(),
            title: inst.title.clone(),
            params: inst.params.clone(),
            mode: inst.mode,
        };
        let pos = egui::pos2(inst.x as f32, inst.y as f32);
        let snarl_id = snarl.insert_node(pos, ui_node);
        id_map.insert(inst.id.as_str(), snarl_id);
    }

    for edge in &workflow.edges {
        let Some(&src_id) = id_map.get(edge.from_node.as_str()) else {
            continue;
        };
        let Some(&dst_id) = id_map.get(edge.to_node.as_str()) else {
            continue;
        };
        let Some(src_node) = snarl.get_node(src_id) else {
            continue;
        };
        let Some(dst_node) = snarl.get_node(dst_id) else {
            continue;
        };
        let Some(src_schema) = schemas.get(&src_node.node_type) else {
            continue;
        };
        let Some(dst_schema) = schemas.get(&dst_node.node_type) else {
            continue;
        };
        let Some(out_idx) = src_schema
            .outputs
            .iter()
            .position(|p| p.name == edge.from_port)
        else {
            continue;
        };
        let Some(in_idx) = dst_schema
            .inputs
            .iter()
            .position(|p| p.name == edge.to_port)
        else {
            continue;
        };
        snarl.connect(
            OutPinId {
                node: src_id,
                output: out_idx,
            },
            InPinId {
                node: dst_id,
                input: in_idx,
            },
        );
    }

    snarl
}

pub fn snarl_to_workflow(
    snarl: &Snarl<UiNode>,
    schemas: &FastMap<String, NodeSchema>,
    groups: &[WorkflowGroup],
) -> WorkflowGraph {
    let mut nodes = Vec::new();
    for (_snarl_id, pos, node) in snarl.nodes_pos_ids() {
        nodes.push(NodeInstance {
            id: node.id.clone(),
            node_type: node.node_type.clone(),
            title: node.title.clone(),
            x: f64::from(pos.x),
            y: f64::from(pos.y),
            params: node.params.clone(),
            mode: node.mode,
        });
    }

    let mut edges = Vec::new();
    for (idx, (out_pin, in_pin)) in snarl.wires().enumerate() {
        let Some(src_node) = snarl.get_node(out_pin.node) else {
            continue;
        };
        let Some(dst_node) = snarl.get_node(in_pin.node) else {
            continue;
        };
        let Some(src_schema) = schemas.get(&src_node.node_type) else {
            continue;
        };
        let Some(dst_schema) = schemas.get(&dst_node.node_type) else {
            continue;
        };
        let Some(out_port) = src_schema.outputs.get(out_pin.output) else {
            continue;
        };
        let Some(in_port) = dst_schema.inputs.get(in_pin.input) else {
            continue;
        };
        edges.push(EdgeBinding {
            id: format!("e_{idx}"),
            from_node: src_node.id.clone(),
            from_port: out_port.name.clone(),
            to_node: dst_node.id.clone(),
            to_port: in_port.name.clone(),
        });
    }

    WorkflowGraph {
        nodes,
        edges,
        groups: groups.to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anima_core::PortSchema;
    use std::collections::HashSet;

    fn test_schemas() -> FastMap<String, NodeSchema> {
        let list = vec![
            NodeSchema {
                id: "anima.LoadDiffusionModel".into(),
                display_name: "Load Diffusion Model".into(),
                category: "loaders".into(),
                description: String::new(),
                inputs: vec![PortSchema {
                    name: "model_name".into(),
                    port_type: PortType::String,
                    optional: false,
                    widget: Some(WidgetConfig::Combo {
                        options: vec!["a.safetensors".into()],
                        default: "a.safetensors".into(),
                    }),
                }],
                outputs: vec![PortSchema {
                    name: "model".into(),
                    port_type: PortType::Model,
                    optional: false,
                    widget: None,
                }],
                custom_ui: None,
            },
            NodeSchema {
                id: "anima.LoadTextEncoder".into(),
                display_name: "Load Text Encoder".into(),
                category: "loaders".into(),
                description: String::new(),
                inputs: vec![],
                outputs: vec![PortSchema {
                    name: "text_encoder".into(),
                    port_type: PortType::TextEncoder,
                    optional: false,
                    widget: None,
                }],
                custom_ui: None,
            },
            NodeSchema {
                id: "anima.LoadVAE".into(),
                display_name: "Load VAE".into(),
                category: "loaders".into(),
                description: String::new(),
                inputs: vec![],
                outputs: vec![PortSchema {
                    name: "vae".into(),
                    port_type: PortType::Vae,
                    optional: false,
                    widget: None,
                }],
                custom_ui: None,
            },
            NodeSchema {
                id: "anima.TextEncode".into(),
                display_name: "Text Encode".into(),
                category: "conditioning".into(),
                description: String::new(),
                inputs: vec![PortSchema {
                    name: "text_encoder".into(),
                    port_type: PortType::TextEncoder,
                    optional: false,
                    widget: None,
                }],
                outputs: vec![PortSchema {
                    name: "conditioning".into(),
                    port_type: PortType::Conditioning,
                    optional: false,
                    widget: None,
                }],
                custom_ui: None,
            },
            NodeSchema {
                id: "anima.EmptyLatentImage".into(),
                display_name: "Empty Latent".into(),
                category: "latent".into(),
                description: String::new(),
                inputs: vec![],
                outputs: vec![PortSchema {
                    name: "latent".into(),
                    port_type: PortType::Latent,
                    optional: false,
                    widget: None,
                }],
                custom_ui: None,
            },
            NodeSchema {
                id: "anima.KSampler".into(),
                display_name: "KSampler".into(),
                category: "sampling".into(),
                description: String::new(),
                inputs: vec![
                    PortSchema {
                        name: "model".into(),
                        port_type: PortType::Model,
                        optional: false,
                        widget: None,
                    },
                    PortSchema {
                        name: "positive".into(),
                        port_type: PortType::Conditioning,
                        optional: false,
                        widget: None,
                    },
                    PortSchema {
                        name: "negative".into(),
                        port_type: PortType::Conditioning,
                        optional: false,
                        widget: None,
                    },
                    PortSchema {
                        name: "latent_image".into(),
                        port_type: PortType::Latent,
                        optional: false,
                        widget: None,
                    },
                ],
                outputs: vec![PortSchema {
                    name: "latent".into(),
                    port_type: PortType::Latent,
                    optional: false,
                    widget: None,
                }],
                custom_ui: None,
            },
            NodeSchema {
                id: "anima.VAEDecode".into(),
                display_name: "VAE Decode".into(),
                category: "latent".into(),
                description: String::new(),
                inputs: vec![
                    PortSchema {
                        name: "latent".into(),
                        port_type: PortType::Latent,
                        optional: false,
                        widget: None,
                    },
                    PortSchema {
                        name: "vae".into(),
                        port_type: PortType::Vae,
                        optional: false,
                        widget: None,
                    },
                ],
                outputs: vec![PortSchema {
                    name: "image".into(),
                    port_type: PortType::Image,
                    optional: false,
                    widget: None,
                }],
                custom_ui: None,
            },
            NodeSchema {
                id: "anima.PreviewImage".into(),
                display_name: "Preview Image".into(),
                category: "image".into(),
                description: String::new(),
                inputs: vec![PortSchema {
                    name: "image".into(),
                    port_type: PortType::Image,
                    optional: false,
                    widget: None,
                }],
                outputs: vec![],
                custom_ui: Some("image_preview".into()),
            },
        ];
        list.into_iter().map(|s| (s.id.clone(), s)).collect()
    }

    #[test]
    fn workflow_snarl_roundtrip_preserves_nodes_params_and_edges() {
        let schemas = test_schemas();
        let original = default_workflow();
        let snarl = workflow_to_snarl(&original, &schemas);
        let roundtripped = snarl_to_workflow(&snarl, &schemas, &original.groups);

        assert_eq!(roundtripped.nodes.len(), original.nodes.len());
        assert_eq!(roundtripped.edges.len(), original.edges.len());

        let orig_nodes: FastMap<&str, &NodeInstance> =
            original.nodes.iter().map(|n| (n.id.as_str(), n)).collect();
        for node in &roundtripped.nodes {
            let expected = orig_nodes.get(node.id.as_str()).expect("node exists");
            assert_eq!(node.node_type, expected.node_type);
            assert_eq!(node.title, expected.title);
            assert_eq!(node.params, expected.params);
            assert!((node.x - expected.x).abs() < 1e-4);
            assert!((node.y - expected.y).abs() < 1e-4);
        }

        let orig_edges: HashSet<(&str, &str, &str, &str)> = original
            .edges
            .iter()
            .map(|e| {
                (
                    e.from_node.as_str(),
                    e.from_port.as_str(),
                    e.to_node.as_str(),
                    e.to_port.as_str(),
                )
            })
            .collect();
        let rt_edges: HashSet<(&str, &str, &str, &str)> = roundtripped
            .edges
            .iter()
            .map(|e| {
                (
                    e.from_node.as_str(),
                    e.from_port.as_str(),
                    e.to_node.as_str(),
                    e.to_port.as_str(),
                )
            })
            .collect();
        assert_eq!(rt_edges, orig_edges);
    }

    #[test]
    fn port_color_adapts_for_light_mode_contrast() {
        let light_mask = port_color(PortType::Mask, false);
        let light_luma = 0.2126 * f32::from(light_mask.r())
            + 0.7152 * f32::from(light_mask.g())
            + 0.0722 * f32::from(light_mask.b());
        assert!(light_luma < 140.0);

        let dark_mask = port_color(PortType::Mask, true);
        assert_eq!(dark_mask, Color32::from_rgb(0xe5, 0xe7, 0xeb));
    }
}
