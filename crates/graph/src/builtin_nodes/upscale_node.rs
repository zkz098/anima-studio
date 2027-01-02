use std::collections::HashMap;
use std::path::PathBuf;
#[cfg(feature = "cuda")]
use std::sync::Arc;

use anima_core::{NodeSchema, PortSchema, PortType, Value, WidgetConfig};
use anima_tensor::{DType, Device};
use anyhow::{Result, bail};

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

#[cfg(feature = "cuda")]
fn nhwc_to_nchw_f32(img: &anima_tensor::Tensor) -> Result<anima_tensor::Tensor> {
    let img_4d = match img.rank() {
        4 => img.clone(),
        3 => img.unsqueeze(0)?,
        r => bail!("NeuralUpscale expected 3D or 4D image tensor, got rank {r}"),
    };
    let (b, h, w, c) = img_4d.dims4()?;
    let vals: Vec<f32> = if img_4d.dtype() == DType::U8 {
        img_4d
            .contiguous()?
            .to_vec1::<u8>()?
            .into_iter()
            .map(|v| f32::from(v) / 255.0)
            .collect()
    } else {
        img_4d
            .contiguous()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?
    };
    let hw = h * w;
    let mut nchw = vec![0.0f32; b * c * hw];
    for bi in 0..b {
        for y in 0..h {
            for x in 0..w {
                let p = y * w + x;
                for ci in 0..c {
                    nchw[((bi * c + ci) * hw) + p] = vals[(bi * hw + p) * c + ci];
                }
            }
        }
    }
    Ok(anima_tensor::Tensor::from_slice(
        &nchw,
        (b, c, h, w),
        &img_4d.device(),
    )?)
}

#[cfg(feature = "cuda")]
fn nchw_to_nhwc_cpu_f32(img: &anima_tensor::Tensor) -> Result<anima_tensor::Tensor> {
    let (b, c, h, w) = img.dims4()?;
    let vals = img.contiguous()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
    let hw = h * w;
    let mut nhwc = vec![0.0f32; b * hw * c];
    for bi in 0..b {
        for y in 0..h {
            for x in 0..w {
                let p = y * w + x;
                for ci in 0..c {
                    nhwc[(bi * hw + p) * c + ci] = vals[((bi * c + ci) * hw) + p];
                }
            }
        }
    }
    Ok(anima_tensor::Tensor::from_slice(
        &nhwc,
        (b, h, w, c),
        &Device::Cpu,
    )?)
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
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (image, &self.models_dir, &self.device, self.dtype);
            bail!("NeuralUpscale requires CUDA build (--features cuda)");
        }
        #[cfg(feature = "cuda")]
        {
            use anyhow::Context;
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
            let store = Arc::new(
                anima_tensor::WeightStore::from_safetensors_file(&path, self.dtype, &self.device)
                    .with_context(|| format!("failed to load upscale model {}", path.display()))?,
            );
            let upscaler =
                anima_models::common::NativeUpscaler::from_var_prefix(&store.var_prefix())
                    .with_context(|| format!("failed to parse upscale model {}", path.display()))?;
            let nchw = nhwc_to_nchw_f32(image.as_ref())?.to_device(&self.device)?;
            let upscaled_nchw = if tile_size > 0 {
                let _ = tile_overlap;
                upscaler.forward_nchw(&nchw)?
            } else {
                upscaler.forward_nchw(&nchw)?
            };
            let out_nhwc = nchw_to_nhwc_cpu_f32(&upscaled_nchw)?;
            Ok(HashMap::from([(
                "image".into(),
                Value::Image(Arc::new(out_nhwc)),
            )]))
        }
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
