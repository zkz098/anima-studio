use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use anima_core::{NodeSchema, PortSchema, PortType, Value, WidgetConfig};
use anima_models::common::NeuralUpscaler;
use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};

use crate::registry::{ExecutionContext, NodeExecutor};

pub(super) struct NeuralUpscaleNode {
    pub(super) schema: NodeSchema,
    pub(super) models_dir: PathBuf,
    pub(super) device: Device,
    pub(super) dtype: DType,
}

impl NeuralUpscaleNode {
    pub(super) fn build_schema(model_options: Vec<String>) -> NodeSchema {
        let default = model_options.first().cloned().unwrap_or_default();
        NodeSchema {
            id: "anima.NeuralUpscale".into(),
            display_name: "Neural Upscale".into(),
            category: "image".into(),
            description: "Super-resolve an RGB image with Real-ESRGAN / SRVGG / SPAN / PLKSR / RealPLKSR / SwinIR tiled inference.".into(),
            inputs: vec![
                PortSchema {
                    name: "image".into(),
                    port_type: PortType::Image,
                    optional: false,
                    widget: None,
                },
                PortSchema {
                    name: "model_name".into(),
                    port_type: PortType::String,
                    optional: false,
                    widget: Some(WidgetConfig::Combo {
                        default,
                        options: model_options,
                    }),
                },
                PortSchema {
                    name: "tile_size".into(),
                    port_type: PortType::Int,
                    optional: true,
                    widget: Some(WidgetConfig::IntSlider {
                        min: 128,
                        max: 1024,
                        step: 64,
                        default: 512,
                    }),
                },
                PortSchema {
                    name: "tile_overlap".into(),
                    port_type: PortType::Int,
                    optional: true,
                    widget: Some(WidgetConfig::IntSlider {
                        min: 8,
                        max: 128,
                        step: 8,
                        default: 32,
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
}

fn nhwc_to_nchw_f32(img: &Tensor) -> Result<Tensor> {
    let img_4d = match img.rank() {
        4 => img.clone(),
        3 => img.unsqueeze(0)?,
        r => bail!("NeuralUpscale expected 3D or 4D image tensor, got rank {r}"),
    };
    let f32_img = if img_4d.dtype() == DType::U8 {
        (img_4d.to_dtype(DType::F32)? / 255.0)?
    } else {
        img_4d.to_dtype(DType::F32)?
    };
    Ok(f32_img.permute((0, 3, 1, 2))?.contiguous()?)
}

impl NodeExecutor for NeuralUpscaleNode {
    fn schema(&self) -> NodeSchema {
        self.schema.clone()
    }

    fn execute(
        &self,
        _ctx: &ExecutionContext<'_>,
        inputs: &HashMap<String, Value>,
        params: &HashMap<String, serde_json::Value>,
    ) -> Result<HashMap<String, Value>> {
        let image = match inputs.get("image") {
            Some(Value::Image(img)) => img,
            _ => bail!("NeuralUpscale requires an Image input"),
        };
        let model_name = params
            .get("model_name")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .trim();
        if model_name.is_empty() {
            bail!(
                "NeuralUpscale requires a model_name (.safetensors file in models/upscale_models/)"
            );
        }
        let tile_size = params
            .get("tile_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(512)
            .clamp(64, 2048) as usize;
        let tile_overlap = params
            .get("tile_overlap")
            .and_then(|v| v.as_u64())
            .unwrap_or(32)
            .clamp(0, (tile_size / 2) as u64) as usize;

        let path = self.models_dir.join("upscale_models").join(model_name);
        let upscaler = NeuralUpscaler::load_safetensors(&path, &self.device, self.dtype)
            .with_context(|| format!("failed to load upscale model {}", path.display()))?;

        let nchw = nhwc_to_nchw_f32(image.as_ref())?;
        let upscaled_nchw = upscaler.upscale_tiled(&nchw, tile_size, tile_overlap)?;
        let out_nhwc = upscaled_nchw
            .permute((0, 2, 3, 1))?
            .contiguous()?
            .to_device(&Device::Cpu)?;

        Ok(HashMap::from([(
            "image".into(),
            Value::Image(Arc::new(out_nhwc)),
        )]))
    }
}

pub(super) struct NoteNode {
    pub(super) schema: NodeSchema,
}

impl NoteNode {
    pub(super) fn build_schema() -> NodeSchema {
        NodeSchema {
            id: "anima.Note".into(),
            display_name: "Note".into(),
            category: "utility".into(),
            description:
                "Sticky note annotation on the workflow canvas (skipped during execution).".into(),
            inputs: vec![PortSchema {
                name: "text".into(),
                port_type: PortType::String,
                optional: true,
                widget: Some(WidgetConfig::MultilineText {
                    default: String::new(),
                    placeholder: Some("Write a workflow note...".into()),
                }),
            }],
            outputs: vec![],
            custom_ui: Some("note".into()),
        }
    }
}

impl NodeExecutor for NoteNode {
    fn schema(&self) -> NodeSchema {
        self.schema.clone()
    }

    fn is_cacheable(&self) -> bool {
        false
    }

    fn is_parallel_safe(&self) -> bool {
        true
    }

    fn execute(
        &self,
        _ctx: &ExecutionContext<'_>,
        _inputs: &HashMap<String, Value>,
        _params: &HashMap<String, serde_json::Value>,
    ) -> Result<HashMap<String, Value>> {
        Ok(HashMap::new())
    }
}
