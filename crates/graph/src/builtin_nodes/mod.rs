mod flux3_node;
mod image_nodes;
mod image_schemas;
mod moss_node;
#[cfg(feature = "cuda")]
pub mod native_nodes;
mod nodes;
mod pool;
mod pool_budget;
mod pool_handles;
mod upscale_node;
mod vram_budget;
mod zimage_node;

use std::path::PathBuf;
use std::sync::Arc;

use anima_core::{NodeSchema, PortSchema, PortType, WidgetConfig};
use anima_weights::ModelInfo;
use candle_core::{DType, Device};

pub use self::image_nodes::flush_pending_image_saves;
use self::nodes::{
    EmptyLatentImageNode, KSamplerNode, LoadDiffusionModelNode, LoadLoraNode, LoadTextEncoderNode,
    LoadVaeNode, PreviewImageNode, TextEncodeNode, VaeDecodeNode,
};
pub use self::pool::ModelPool;
use crate::registry::NodeRegistry;

fn combo_options(models: &[ModelInfo], category: &str) -> Vec<String> {
    models
        .iter()
        .filter(|m| m.category == category)
        .map(|m| m.filename.clone())
        .collect()
}

fn default_combo(options: &[String], fallback: &str) -> String {
    options
        .first()
        .cloned()
        .unwrap_or_else(|| fallback.to_string())
}

fn select_device_and_dtype() -> (Device, DType) {
    #[cfg(feature = "cuda")]
    {
        if let Ok(dev) = Device::new_cuda(0) {
            return (dev, DType::BF16);
        }
    }
    (Device::Cpu, DType::F32)
}

/// Build a `NodeRegistry` populated with the core Anima workflow nodes.
pub fn build_default_registry(models: &[ModelInfo], models_dir: PathBuf) -> NodeRegistry {
    build_default_registry_with_pool(models, models_dir).0
}

/// Build a `NodeRegistry` and return the shared `ModelPool` for runtime VRAM controls.
pub fn build_default_registry_with_pool(
    models: &[ModelInfo],
    models_dir: PathBuf,
) -> (NodeRegistry, Arc<ModelPool>) {
    let mut reg = NodeRegistry::new();
    let (device, dtype) = select_device_and_dtype();
    let pool = Arc::new(ModelPool::default());
    let pool_ret = Arc::clone(&pool);

    let dit_opts = combo_options(models, "diffusion_models");
    let te_opts = combo_options(models, "text_encoders");
    let vae_opts = combo_options(models, "vae");
    let lora_opts = combo_options(models, "loras");
    let upscale_opts = combo_options(models, "upscale_models");

    reg.register(LoadDiffusionModelNode {
        models_dir: models_dir.clone(),
        schema: NodeSchema {
            id: "anima.LoadDiffusionModel".into(),
            display_name: "Load Diffusion Model".into(),
            category: "loaders".into(),
            description: "Load an Anima / Cosmos-Predict2 DiT checkpoint (BF16/F16/MXFP8/NVFP4)."
                .into(),
            inputs: vec![PortSchema {
                name: "model_name".into(),
                port_type: PortType::String,
                optional: false,
                widget: Some(WidgetConfig::Combo {
                    default: default_combo(&dit_opts, "miaomiaoRealskin_anima13.safetensors"),
                    options: dit_opts,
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
    });

    reg.register(LoadLoraNode {
        models_dir: models_dir.clone(),
        schema: NodeSchema {
            id: "anima.LoadLoRA".into(),
            display_name: "Load LoRA".into(),
            category: "loaders".into(),
            description:
                "Stack a lazy LoRA/LyCORIS patch onto an Anima DiT (and optional Qwen3 TE).".into(),
            inputs: vec![
                PortSchema {
                    name: "model".into(),
                    port_type: PortType::Model,
                    optional: false,
                    widget: None,
                },
                PortSchema {
                    name: "text_encoder".into(),
                    port_type: PortType::TextEncoder,
                    optional: true,
                    widget: None,
                },
                PortSchema {
                    name: "lora_name".into(),
                    port_type: PortType::String,
                    optional: false,
                    widget: Some(WidgetConfig::Combo {
                        default: default_combo(&lora_opts, ""),
                        options: lora_opts,
                    }),
                },
                PortSchema {
                    name: "strength_model".into(),
                    port_type: PortType::Float,
                    optional: false,
                    widget: Some(WidgetConfig::FloatSlider {
                        min: -2.0,
                        max: 2.0,
                        step: 0.05,
                        default: 1.0,
                    }),
                },
                PortSchema {
                    name: "strength_clip".into(),
                    port_type: PortType::Float,
                    optional: true,
                    widget: Some(WidgetConfig::FloatSlider {
                        min: -2.0,
                        max: 2.0,
                        step: 0.05,
                        default: 1.0,
                    }),
                },
                PortSchema {
                    name: "timestep_start".into(),
                    port_type: PortType::Float,
                    optional: true,
                    widget: Some(WidgetConfig::FloatSlider {
                        min: 0.0,
                        max: 1.0,
                        step: 0.05,
                        default: 0.0,
                    }),
                },
                PortSchema {
                    name: "timestep_end".into(),
                    port_type: PortType::Float,
                    optional: true,
                    widget: Some(WidgetConfig::FloatSlider {
                        min: 0.0,
                        max: 1.0,
                        step: 0.05,
                        default: 1.0,
                    }),
                },
            ],
            outputs: vec![
                PortSchema {
                    name: "model".into(),
                    port_type: PortType::Model,
                    optional: false,
                    widget: None,
                },
                PortSchema {
                    name: "text_encoder".into(),
                    port_type: PortType::TextEncoder,
                    optional: true,
                    widget: None,
                },
            ],
            custom_ui: None,
        },
    });

    reg.register(LoadTextEncoderNode {
        models_dir: models_dir.clone(),
        device: device.clone(),
        dtype,
        pool: Arc::clone(&pool),
        schema: NodeSchema {
            id: "anima.LoadTextEncoder".into(),
            display_name: "Load Text Encoder".into(),
            category: "loaders".into(),
            description: "Load Qwen3-0.6B text encoder for Anima.".into(),
            inputs: vec![PortSchema {
                name: "te_name".into(),
                port_type: PortType::String,
                optional: false,
                widget: Some(WidgetConfig::Combo {
                    default: default_combo(&te_opts, "qwen_3_06b_base.safetensors"),
                    options: te_opts,
                }),
            }],
            outputs: vec![PortSchema {
                name: "text_encoder".into(),
                port_type: PortType::TextEncoder,
                optional: false,
                widget: None,
            }],
            custom_ui: None,
        },
    });

    reg.register(LoadVaeNode {
        models_dir: models_dir.clone(),
        device: device.clone(),
        dtype,
        pool: Arc::clone(&pool),
        schema: NodeSchema {
            id: "anima.LoadVAE".into(),
            display_name: "Load VAE".into(),
            category: "loaders".into(),
            description: "Load Qwen-Image / Wan2.1 16-channel VAE.".into(),
            inputs: vec![PortSchema {
                name: "vae_name".into(),
                port_type: PortType::String,
                optional: false,
                widget: Some(WidgetConfig::Combo {
                    default: default_combo(&vae_opts, "qwen_image_vae.safetensors"),
                    options: vae_opts,
                }),
            }],
            outputs: vec![PortSchema {
                name: "vae".into(),
                port_type: PortType::Vae,
                optional: false,
                widget: None,
            }],
            custom_ui: None,
        },
    });

    reg.register(TextEncodeNode {
        device: device.clone(),
        schema: NodeSchema {
            id: "anima.TextEncode".into(),
            display_name: "Anima Text Encode".into(),
            category: "conditioning".into(),
            description: "Encode Danbooru tags and natural language prompt via Qwen3 + T5XXL IDs."
                .into(),
            inputs: vec![
                PortSchema {
                    name: "text_encoder".into(),
                    port_type: PortType::TextEncoder,
                    optional: false,
                    widget: None,
                },
                PortSchema {
                    name: "text".into(),
                    port_type: PortType::String,
                    optional: false,
                    widget: Some(WidgetConfig::MultilineText {
                        default: "masterpiece, best quality, anime girl, soft lighting".into(),
                        placeholder: Some("Enter tags or natural language prompt...".into()),
                    }),
                },
            ],
            outputs: vec![PortSchema {
                name: "conditioning".into(),
                port_type: PortType::Conditioning,
                optional: false,
                widget: None,
            }],
            custom_ui: None,
        },
    });

    reg.register(EmptyLatentImageNode {
        schema: NodeSchema {
            id: "anima.EmptyLatentImage".into(),
            display_name: "Empty Latent Image".into(),
            category: "latent".into(),
            description: "Create an empty 16-channel Wan2.1 latent tensor.".into(),
            inputs: vec![
                PortSchema {
                    name: "width".into(),
                    port_type: PortType::Int,
                    optional: false,
                    widget: Some(WidgetConfig::IntSlider {
                        min: 256,
                        max: 2048,
                        step: 64,
                        default: 1024,
                    }),
                },
                PortSchema {
                    name: "height".into(),
                    port_type: PortType::Int,
                    optional: false,
                    widget: Some(WidgetConfig::IntSlider {
                        min: 256,
                        max: 2048,
                        step: 64,
                        default: 1024,
                    }),
                },
                PortSchema {
                    name: "batch_size".into(),
                    port_type: PortType::Int,
                    optional: true,
                    widget: Some(WidgetConfig::IntSlider {
                        min: 1,
                        max: 8,
                        step: 1,
                        default: 1,
                    }),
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
    });

    reg.register(KSamplerNode {
        models_dir: models_dir.clone(),
        device: device.clone(),
        dtype,
        pool: Arc::clone(&pool),
        schema: NodeSchema {
            id: "anima.KSampler".into(),
            display_name: "KSampler (Flow Matching)".into(),
            category: "sampling".into(),
            description: "Denoise latent using Anima flow-matching schedule (batched CFG).".into(),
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
                    optional: true,
                    widget: None,
                },
                PortSchema {
                    name: "latent_image".into(),
                    port_type: PortType::Latent,
                    optional: false,
                    widget: None,
                },
                PortSchema {
                    name: "sampler_name".into(),
                    port_type: PortType::String,
                    optional: false,
                    widget: Some(WidgetConfig::Combo {
                        default: "dpmpp_2m".into(),
                        options: vec![
                            "dpmpp_2m".into(),
                            "euler".into(),
                            "euler_a".into(),
                            "heun".into(),
                            "dpmpp_2m_sde".into(),
                            "unipc".into(),
                        ],
                    }),
                },
                PortSchema {
                    name: "scheduler".into(),
                    port_type: PortType::String,
                    optional: true,
                    widget: Some(WidgetConfig::Combo {
                        default: "simple".into(),
                        options: vec![
                            "simple".into(),
                            "beta".into(),
                            "karras".into(),
                            "linear_quadratic".into(),
                        ],
                    }),
                },
                PortSchema {
                    name: "seed".into(),
                    port_type: PortType::Int,
                    optional: false,
                    widget: Some(WidgetConfig::Seed { default: 42 }),
                },
                PortSchema {
                    name: "steps".into(),
                    port_type: PortType::Int,
                    optional: false,
                    widget: Some(WidgetConfig::IntSlider {
                        min: 1,
                        max: 100,
                        step: 1,
                        default: 24,
                    }),
                },
                PortSchema {
                    name: "cfg".into(),
                    port_type: PortType::Float,
                    optional: false,
                    widget: Some(WidgetConfig::FloatSlider {
                        min: 1.0,
                        max: 15.0,
                        step: 0.5,
                        default: 4.5,
                    }),
                },
                PortSchema {
                    name: "shift".into(),
                    port_type: PortType::Float,
                    optional: false,
                    widget: Some(WidgetConfig::FloatSlider {
                        min: 0.5,
                        max: 10.0,
                        step: 0.1,
                        default: 3.0,
                    }),
                },
                PortSchema {
                    name: "denoise".into(),
                    port_type: PortType::Float,
                    optional: true,
                    widget: Some(WidgetConfig::FloatSlider {
                        min: 0.0,
                        max: 1.0,
                        step: 0.05,
                        default: 1.0,
                    }),
                },
                PortSchema {
                    name: "cfg_end_percent".into(),
                    port_type: PortType::Float,
                    optional: true,
                    widget: Some(WidgetConfig::FloatSlider {
                        min: 0.1,
                        max: 1.0,
                        step: 0.05,
                        default: 1.0,
                    }),
                },
                PortSchema {
                    name: "fbcache_threshold".into(),
                    port_type: PortType::Float,
                    optional: true,
                    widget: Some(WidgetConfig::FloatSlider {
                        min: 0.0,
                        max: 0.3,
                        step: 0.01,
                        default: 0.0,
                    }),
                },
                PortSchema {
                    name: "teacache_threshold".into(),
                    port_type: PortType::Float,
                    optional: true,
                    widget: Some(WidgetConfig::FloatSlider {
                        min: 0.0,
                        max: 0.6,
                        step: 0.01,
                        default: 0.0,
                    }),
                },
                PortSchema {
                    name: "slg_layer".into(),
                    port_type: PortType::Int,
                    optional: true,
                    widget: Some(WidgetConfig::IntSlider {
                        min: -1,
                        max: 41,
                        step: 1,
                        default: 22,
                    }),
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
    });

    reg.register(VaeDecodeNode {
        pool: Arc::clone(&pool),
        schema: NodeSchema {
            id: "anima.VAEDecode".into(),
            display_name: "VAE Decode".into(),
            category: "latent".into(),
            description: "Decode 16-channel latent into RGB image with optional spatial tiling."
                .into(),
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
                PortSchema {
                    name: "tiled".into(),
                    port_type: PortType::Bool,
                    optional: true,
                    widget: Some(WidgetConfig::Toggle { default: false }),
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
    });

    reg.register(PreviewImageNode {
        schema: NodeSchema {
            id: "anima.PreviewImage".into(),
            display_name: "Preview Image".into(),
            category: "output".into(),
            description: "Display generated image and step-by-step latent previews.".into(),
            inputs: vec![PortSchema {
                name: "image".into(),
                port_type: PortType::Image,
                optional: false,
                widget: None,
            }],
            outputs: vec![],
            custom_ui: Some("image_preview".into()),
        },
    });

    image_schemas::register_image_and_latent_nodes(&mut reg);

    reg.register(upscale_node::NeuralUpscaleNode {
        schema: upscale_node::NeuralUpscaleNode::build_schema(upscale_opts),
        models_dir,
        device,
        dtype,
    });
    reg.register(upscale_node::NoteNode {
        schema: upscale_node::NoteNode::build_schema(),
    });

    (reg, pool_ret)
}
