use anima_core::{NodeSchema, PortSchema, PortType, WidgetConfig};

use super::image_nodes::{
    ImageUpscaleNode, LatentUpscaleNode, LoadImageNode, SaveImageNode, SetLatentNoiseMaskNode,
    VaeEncodeNode,
};
use crate::registry::NodeRegistry;

fn load_image_schema() -> NodeSchema {
    NodeSchema {
        id: "anima.LoadImage".into(),
        display_name: "Load Image".into(),
        category: "image".into(),
        description: "Load an RGB image and optional alpha mask for img2img or inpainting.".into(),
        inputs: vec![PortSchema {
            name: "image_path".into(),
            port_type: PortType::String,
            optional: false,
            widget: Some(WidgetConfig::Text {
                default: String::new(),
                placeholder: Some("Path to PNG/WebP/JPG image...".into()),
            }),
        }],
        outputs: vec![
            PortSchema {
                name: "image".into(),
                port_type: PortType::Image,
                optional: false,
                widget: None,
            },
            PortSchema {
                name: "mask".into(),
                port_type: PortType::Mask,
                optional: false,
                widget: None,
            },
        ],
        custom_ui: None,
    }
}

fn vae_encode_schema() -> NodeSchema {
    NodeSchema {
        id: "anima.VAEEncode".into(),
        display_name: "VAE Encode".into(),
        category: "latent".into(),
        description: "Encode an RGB image into a scaled 16-channel Wan2.1 latent tensor.".into(),
        inputs: vec![
            PortSchema {
                name: "image".into(),
                port_type: PortType::Image,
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
            name: "latent".into(),
            port_type: PortType::Latent,
            optional: false,
            widget: None,
        }],
        custom_ui: None,
    }
}

fn set_mask_schema() -> NodeSchema {
    NodeSchema {
        id: "anima.SetLatentNoiseMask".into(),
        display_name: "Set Latent Noise Mask".into(),
        category: "latent".into(),
        description: "Attach an inpainting noise mask to a latent tensor (1 = denoise).".into(),
        inputs: vec![
            PortSchema {
                name: "latent".into(),
                port_type: PortType::Latent,
                optional: false,
                widget: None,
            },
            PortSchema {
                name: "mask".into(),
                port_type: PortType::Mask,
                optional: false,
                widget: None,
            },
            PortSchema {
                name: "invert".into(),
                port_type: PortType::Bool,
                optional: true,
                widget: Some(WidgetConfig::Toggle { default: false }),
            },
            PortSchema {
                name: "feather".into(),
                port_type: PortType::Int,
                optional: true,
                widget: Some(WidgetConfig::IntSlider {
                    min: 0,
                    max: 64,
                    step: 1,
                    default: 0,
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
    }
}

fn latent_upscale_schema() -> NodeSchema {
    NodeSchema {
        id: "anima.LatentUpscale".into(),
        display_name: "Latent Upscale".into(),
        category: "latent".into(),
        description: "Resize a latent tensor for hires-fix second-pass sampling.".into(),
        inputs: vec![
            PortSchema {
                name: "latent".into(),
                port_type: PortType::Latent,
                optional: false,
                widget: None,
            },
            PortSchema {
                name: "upscale_method".into(),
                port_type: PortType::String,
                optional: false,
                widget: Some(WidgetConfig::Combo {
                    default: "bilinear".into(),
                    options: vec!["bilinear".into(), "nearest".into()],
                }),
            },
            PortSchema {
                name: "scale_by".into(),
                port_type: PortType::Float,
                optional: false,
                widget: Some(WidgetConfig::FloatSlider {
                    min: 0.25,
                    max: 4.0,
                    step: 0.25,
                    default: 1.5,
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
    }
}

fn image_upscale_schema() -> NodeSchema {
    NodeSchema {
        id: "anima.ImageUpscale".into(),
        display_name: "Image Upscale".into(),
        category: "image".into(),
        description: "Resize an RGB image using Lanczos3, bilinear, or nearest filtering.".into(),
        inputs: vec![
            PortSchema {
                name: "image".into(),
                port_type: PortType::Image,
                optional: false,
                widget: None,
            },
            PortSchema {
                name: "upscale_method".into(),
                port_type: PortType::String,
                optional: false,
                widget: Some(WidgetConfig::Combo {
                    default: "lanczos3".into(),
                    options: vec!["lanczos3".into(), "bilinear".into(), "nearest".into()],
                }),
            },
            PortSchema {
                name: "scale_by".into(),
                port_type: PortType::Float,
                optional: false,
                widget: Some(WidgetConfig::FloatSlider {
                    min: 0.25,
                    max: 4.0,
                    step: 0.25,
                    default: 2.0,
                }),
            },
        ],
        outputs: vec![PortSchema {
            name: "image".into(),
            port_type: PortType::Image,
            optional: false,
            widget: None,
        }],
        custom_ui: None,
    }
}

fn save_image_schema() -> NodeSchema {
    NodeSchema {
        id: "anima.SaveImage".into(),
        display_name: "Save Image".into(),
        category: "output".into(),
        description: "Save generated images with optional embedded workflow PNG/WebP metadata."
            .into(),
        inputs: vec![
            PortSchema {
                name: "image".into(),
                port_type: PortType::Image,
                optional: false,
                widget: None,
            },
            PortSchema {
                name: "filename_prefix".into(),
                port_type: PortType::String,
                optional: false,
                widget: Some(WidgetConfig::Text {
                    default: "anima".into(),
                    placeholder: Some("Filename prefix".into()),
                }),
            },
            PortSchema {
                name: "format".into(),
                port_type: PortType::String,
                optional: false,
                widget: Some(WidgetConfig::Combo {
                    default: "png".into(),
                    options: vec!["png".into(), "webp".into(), "jpeg".into()],
                }),
            },
            PortSchema {
                name: "embed_workflow".into(),
                port_type: PortType::Bool,
                optional: true,
                widget: Some(WidgetConfig::Toggle { default: true }),
            },
        ],
        outputs: vec![],
        custom_ui: Some("image_preview".into()),
    }
}

pub(super) fn register_image_and_latent_nodes(reg: &mut NodeRegistry) {
    reg.register(LoadImageNode {
        schema: load_image_schema(),
    });
    reg.register(VaeEncodeNode {
        schema: vae_encode_schema(),
    });
    reg.register(SetLatentNoiseMaskNode {
        schema: set_mask_schema(),
    });
    reg.register(LatentUpscaleNode {
        schema: latent_upscale_schema(),
    });
    reg.register(ImageUpscaleNode {
        schema: image_upscale_schema(),
    });
    reg.register(SaveImageNode {
        schema: save_image_schema(),
    });
}
