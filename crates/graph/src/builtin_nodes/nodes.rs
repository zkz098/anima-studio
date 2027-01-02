use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use anima_core::{AutoEncoder, LatentTensor, NodeSchema, ParsedPrompt, ServerEvent, Value};
#[cfg(feature = "cuda")]
use anima_core::{ConditioningEntry, TextEncoder};
use anima_tensor::{DType, Device, Tensor};
use anima_weights::{LoraPatch, ModelArchitecture, ModelPatcher, inspect_safetensors};
use anyhow::{Context, Result, bail};
use image::{Rgb, RgbImage};

use super::image_nodes::{PendingImageSave, SaveImageFormat, enqueue_image_save};
use super::pool::ModelPool;
use super::vram_budget::resolve_vae_tiling;
use crate::registry::{ExecutionContext, NodeExecutor};

pub(super) fn tensor_to_rgb_image(img: &Tensor) -> Result<RgbImage> {
    let img = if img.rank() == 4 {
        img.narrow(0, 0, 1)?.squeeze(0)?
    } else {
        img.clone()
    };
    let (h, w, c) = img.dims3()?;
    if c != 3 {
        bail!("expected 3 RGB channels, got {c}");
    }
    if img.dtype() == DType::U8 {
        let bytes = img.contiguous()?.to_vec1::<u8>()?;
        return RgbImage::from_raw(w as u32, h as u32, bytes).context("invalid RGB u8 buffer size");
    }
    let data = img.contiguous()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
    let mut rgb = RgbImage::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            let r = (data[idx].clamp(0.0, 1.0) * 255.0).round() as u8;
            let g = (data[idx + 1].clamp(0.0, 1.0) * 255.0).round() as u8;
            let b = (data[idx + 2].clamp(0.0, 1.0) * 255.0).round() as u8;
            rgb.put_pixel(x as u32, y as u32, Rgb([r, g, b]));
        }
    }
    Ok(rgb)
}

pub(super) struct LoadDiffusionModelNode {
    pub(super) schema: NodeSchema,
    pub(super) models_dir: PathBuf,
}

impl NodeExecutor for LoadDiffusionModelNode {
    fn schema(&self) -> NodeSchema {
        self.schema.clone()
    }

    fn is_parallel_safe(&self) -> bool {
        true
    }

    fn execute(
        &self,
        _ctx: &ExecutionContext<'_>,
        _inputs: &HashMap<String, Value>,
        params: &HashMap<String, serde_json::Value>,
    ) -> Result<HashMap<String, Value>> {
        let name = params
            .get("model_name")
            .and_then(|v| v.as_str())
            .unwrap_or("miaomiaoRealskin_anima13.safetensors");
        let path = self.models_dir.join("diffusion_models").join(name);
        if !path.exists() {
            bail!("diffusion model not found: {}", path.display());
        }
        let arch_name = match inspect_safetensors(&path, "diffusion_models").map(|i| i.architecture)
        {
            Ok(ModelArchitecture::MossImageDiT) => "moss_image",
            Ok(ModelArchitecture::Flux3DiT) => "flux3",
            Ok(ModelArchitecture::ZImageDiT) => "z_image",
            _ => "anima",
        };
        let patcher = Arc::new(ModelPatcher::new(arch_name, &path));
        Ok(HashMap::from([("model".into(), Value::Model(patcher))]))
    }
}

pub(super) struct LoadLoraNode {
    pub(super) schema: NodeSchema,
    pub(super) models_dir: PathBuf,
}

impl NodeExecutor for LoadLoraNode {
    fn schema(&self) -> NodeSchema {
        self.schema.clone()
    }

    fn execute(
        &self,
        _ctx: &ExecutionContext<'_>,
        inputs: &HashMap<String, Value>,
        params: &HashMap<String, serde_json::Value>,
    ) -> Result<HashMap<String, Value>> {
        let model_handle = match inputs.get("model") {
            Some(Value::Model(m)) => m,
            _ => bail!("LoadLoRA requires a Model input"),
        };
        let patcher = model_handle
            .as_any()
            .downcast_ref::<ModelPatcher>()
            .context("LoadLoRA expected a ModelPatcher handle")?;
        let name = params
            .get("lora_name")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let strength_model = params
            .get("strength_model")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;
        let strength_clip = params
            .get("strength_clip")
            .and_then(|v| v.as_f64())
            .unwrap_or(strength_model as f64) as f32;
        let ts_start = params
            .get("timestep_start")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32;
        let ts_end = params
            .get("timestep_end")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;
        let timestep_range = if ts_start > 0.0 || ts_end < 1.0 {
            Some((ts_start.min(ts_end), ts_start.max(ts_end)))
        } else {
            None
        };
        let te_in = inputs.get("text_encoder").and_then(|v| match v {
            Value::TextEncoder(te) => Some(Arc::clone(te)),
            _ => None,
        });
        if name.is_empty() {
            let mut out = HashMap::from([("model".into(), Value::Model(Arc::clone(model_handle)))]);
            if let Some(te) = te_in {
                out.insert("text_encoder".into(), Value::TextEncoder(te));
            }
            return Ok(out);
        }
        let path = self.models_dir.join("loras").join(name);
        if !path.exists() {
            bail!("LoRA file not found: {}", path.display());
        }
        let patch = LoraPatch {
            path,
            strength_model,
            strength_clip,
            timestep_range,
        };
        let updated = patcher.with_patch(patch);
        let mut out = HashMap::from([("model".into(), Value::Model(Arc::new(updated)))]);
        if let Some(te) = te_in {
            out.insert("text_encoder".into(), Value::TextEncoder(te));
        }
        Ok(out)
    }
}

#[cfg(feature = "cuda")]
struct PooledNativeTe {
    inner: super::native_nodes::LoadedNativeTe,
    anima_tok: Option<Arc<anima_models::anima::AnimaTokenizer>>,
}

#[cfg(feature = "cuda")]
impl TextEncoder for PooledNativeTe {
    fn name(&self) -> &str {
        match &self.inner {
            super::native_nodes::LoadedNativeTe::Qwen3(_) => "qwen3-native",
            super::native_nodes::LoadedNativeTe::Qwen35(_) => "qwen3.5-native",
        }
    }

    fn encode(&self, prompt: &ParsedPrompt, device: &Device) -> Result<Vec<ConditioningEntry>> {
        match &self.inner {
            super::native_nodes::LoadedNativeTe::Qwen3(m) => {
                let te = m.read().unwrap_or_else(|e| e.into_inner());
                if let Some(tok) = &self.anima_tok {
                    let (qwen_ids, t5_ids, t5_weights) = tok.encode(&prompt.raw)?;
                    let embeds = te.encode_token_ids(&qwen_ids, device)?;
                    let mut entry = ConditioningEntry::new(embeds);
                    entry.t5xxl_ids =
                        Some(Tensor::from_slice(&t5_ids, (t5_ids.len(),), &Device::Cpu)?);
                    entry.t5xxl_weights = Some(Tensor::from_slice(
                        &t5_weights,
                        (t5_weights.len(),),
                        &Device::Cpu,
                    )?);
                    Ok(vec![entry])
                } else {
                    let embeds = te.encode_text(&prompt.raw, device)?;
                    Ok(vec![ConditioningEntry::new(embeds)])
                }
            }
            super::native_nodes::LoadedNativeTe::Qwen35(m) => {
                let te = m.read().unwrap_or_else(|e| e.into_inner());
                let (_ids, embeds) = te.encode_prompt_with_ids(&prompt.raw, device)?;
                Ok(vec![ConditioningEntry::new(embeds)])
            }
        }
    }
}

#[cfg(feature = "cuda")]
fn prepare_anima_context(
    dit: &anima_models::anima::dit::native_dit::NativeAnimaDiT,
    entry: &ConditioningEntry,
    device: &Device,
) -> Result<Tensor> {
    let embeds = entry.embeds.to_device(device)?.to_dtype(DType::BF16)?;
    if let Some(ids_t) = &entry.t5xxl_ids {
        let t5_ids = ids_t.to_device(&Device::Cpu)?.to_vec1::<u32>()?;
        let t5_weights = entry
            .t5xxl_weights
            .as_ref()
            .map(|w| -> Result<Vec<f32>> {
                Ok(w.to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .to_vec1::<f32>()?)
            })
            .transpose()?;
        return dit.preprocess_text_embeds(&embeds, &t5_ids, t5_weights.as_deref());
    }
    Ok(embeds)
}

pub(super) struct LoadTextEncoderNode {
    pub(super) schema: NodeSchema,
    pub(super) models_dir: PathBuf,
    pub(super) device: Device,
    pub(super) dtype: DType,
    pub(super) pool: Arc<ModelPool>,
}

impl NodeExecutor for LoadTextEncoderNode {
    fn schema(&self) -> NodeSchema {
        self.schema.clone()
    }

    fn execute(
        &self,
        _ctx: &ExecutionContext<'_>,
        _inputs: &HashMap<String, Value>,
        params: &HashMap<String, serde_json::Value>,
    ) -> Result<HashMap<String, Value>> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                params,
                &self.models_dir,
                &self.device,
                self.dtype,
                &self.pool,
            );
            bail!("LoadTextEncoder requires CUDA build (--features cuda)");
        }
        #[cfg(feature = "cuda")]
        {
            use anima_models::anima::AnimaTokenizer;
            use anima_models::common::{Qwen3OutputMode, Qwen3PromptProfile};

            let name = params
                .get("te_name")
                .and_then(|v| v.as_str())
                .unwrap_or("qwen_3_06b_base.safetensors");
            let path = self.models_dir.join("text_encoders").join(name);
            let arch = inspect_safetensors(&path, "text_encoders")
                .map(|i| i.architecture)
                .unwrap_or(ModelArchitecture::Qwen3TextEncoder);
            let tok_dir = if arch == ModelArchitecture::Qwen35TextEncoder {
                let local = self.models_dir.join("qwen35_tokenizer");
                if local.exists() {
                    local
                } else {
                    PathBuf::from("/home/zkz098/ComfyUI/comfy/text_encoders/qwen35_tokenizer")
                }
            } else {
                AnimaTokenizer::resolve_dir(Some(&self.models_dir))
            };
            let (out_mode, profile) = match arch {
                ModelArchitecture::Qwen34BTextEncoder => (
                    Qwen3OutputMode::HiddenLayer(-2),
                    Qwen3PromptProfile::ZImage { thinking: true },
                ),
                ModelArchitecture::Qwen3VLTextEncoder => (
                    Qwen3OutputMode::MultiLayerConcat(vec![4, 8, 12, 16, 20, 24, 28, 32]),
                    Qwen3PromptProfile::Flux3,
                ),
                _ => (
                    Qwen3OutputMode::LastHiddenNormed,
                    Qwen3PromptProfile::Qwen3VLInstruct,
                ),
            };
            let loaded = self.pool.get_or_load_native_te(
                &path,
                &tok_dir,
                out_mode,
                profile,
                &self.device,
                self.dtype,
            )?;
            let anima_tok = if arch == ModelArchitecture::Qwen3TextEncoder {
                Some(Arc::new(AnimaTokenizer::from_dir(&tok_dir)?))
            } else {
                None
            };
            let te: Arc<dyn TextEncoder> = Arc::new(PooledNativeTe {
                inner: loaded,
                anima_tok,
            });
            Ok(HashMap::from([(
                "text_encoder".into(),
                Value::TextEncoder(te),
            )]))
        }
    }
}

#[cfg(feature = "cuda")]
struct PooledNativeVae(Arc<dyn AutoEncoder>);

#[cfg(feature = "cuda")]
impl AutoEncoder for PooledNativeVae {
    fn latent_channels(&self) -> usize {
        self.0.latent_channels()
    }

    fn downscale_factor(&self) -> usize {
        self.0.downscale_factor()
    }

    fn encode(&self, image: &Tensor, tiling: Option<anima_core::TilingConfig>) -> Result<Tensor> {
        self.0.encode(image, tiling)
    }

    fn decode(&self, latent: &Tensor, tiling: Option<anima_core::TilingConfig>) -> Result<Tensor> {
        self.0.decode(latent, tiling)
    }

    fn decode_rgb_u8(
        &self,
        latent: &Tensor,
        tiling: Option<anima_core::TilingConfig>,
    ) -> Result<(usize, usize, Vec<u8>)> {
        self.0.decode_rgb_u8(latent, tiling)
    }
}

pub(super) struct LoadVaeNode {
    pub(super) schema: NodeSchema,
    pub(super) models_dir: PathBuf,
    pub(super) device: Device,
    pub(super) dtype: DType,
    pub(super) pool: Arc<ModelPool>,
}

impl NodeExecutor for LoadVaeNode {
    fn schema(&self) -> NodeSchema {
        self.schema.clone()
    }

    fn execute(
        &self,
        _ctx: &ExecutionContext<'_>,
        _inputs: &HashMap<String, Value>,
        params: &HashMap<String, serde_json::Value>,
    ) -> Result<HashMap<String, Value>> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                params,
                &self.models_dir,
                &self.device,
                self.dtype,
                &self.pool,
            );
            bail!("LoadVAE requires CUDA build (--features cuda)");
        }
        #[cfg(feature = "cuda")]
        {
            let name = params
                .get("vae_name")
                .and_then(|v| v.as_str())
                .unwrap_or("qwen_image_vae.safetensors");
            let path = self.models_dir.join("vae").join(name);
            let inner = self
                .pool
                .get_or_load_native_vae(&path, &self.device, self.dtype)?;
            let vae: Arc<dyn AutoEncoder> = Arc::new(PooledNativeVae(inner));
            Ok(HashMap::from([("vae".into(), Value::Vae(vae))]))
        }
    }
}

pub(super) struct TextEncodeNode {
    pub(super) schema: NodeSchema,
    pub(super) device: Device,
}

impl NodeExecutor for TextEncodeNode {
    fn schema(&self) -> NodeSchema {
        self.schema.clone()
    }

    fn execute(
        &self,
        _ctx: &ExecutionContext<'_>,
        inputs: &HashMap<String, Value>,
        params: &HashMap<String, serde_json::Value>,
    ) -> Result<HashMap<String, Value>> {
        let te = match inputs.get("text_encoder") {
            Some(Value::TextEncoder(te)) => te,
            _ => bail!("TextEncode requires a TextEncoder input"),
        };
        let text = params
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let entries = te.encode(&ParsedPrompt::plain(text), &self.device)?;
        Ok(HashMap::from([(
            "conditioning".into(),
            Value::Conditioning(Arc::new(entries)),
        )]))
    }
}

pub(super) struct EmptyLatentImageNode {
    pub(super) schema: NodeSchema,
}

impl NodeExecutor for EmptyLatentImageNode {
    fn schema(&self) -> NodeSchema {
        self.schema.clone()
    }

    fn is_parallel_safe(&self) -> bool {
        true
    }

    fn execute(
        &self,
        _ctx: &ExecutionContext<'_>,
        _inputs: &HashMap<String, Value>,
        params: &HashMap<String, serde_json::Value>,
    ) -> Result<HashMap<String, Value>> {
        let width = params.get("width").and_then(|v| v.as_u64()).unwrap_or(1024) as usize;
        let height = params
            .get("height")
            .and_then(|v| v.as_u64())
            .unwrap_or(1024) as usize;
        let batch_size = params
            .get("batch_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(1)
            .clamp(1, 8) as usize;
        let lh = (height / 8).max(2);
        let lw = (width / 8).max(2);
        let tensor = Tensor::zeros((batch_size, 16, 1, lh, lw), DType::F32, &Device::Cpu)?;
        Ok(HashMap::from([(
            "latent".into(),
            Value::Latent(Arc::new(LatentTensor::new(tensor, 16, 8))),
        )]))
    }
}

pub(super) struct KSamplerNode {
    pub(super) schema: NodeSchema,
    pub(super) device: Device,
    pub(super) dtype: DType,
    pub(super) pool: Arc<ModelPool>,
}

impl NodeExecutor for KSamplerNode {
    fn schema(&self) -> NodeSchema {
        self.schema.clone()
    }

    fn execute(
        &self,
        ctx: &ExecutionContext<'_>,
        inputs: &HashMap<String, Value>,
        params: &HashMap<String, serde_json::Value>,
    ) -> Result<HashMap<String, Value>> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (ctx, inputs, params, &self.device, self.dtype, &self.pool);
            bail!("KSampler requires CUDA build (--features cuda)");
        }
        #[cfg(feature = "cuda")]
        {
            use std::str::FromStr;

            use anima_models::common::SchedulerKind;
            use anima_models::common::native::{
                NativeSamplerKind, NativeSamplerOptions, native_cfg_blend,
                native_integrate_flow_matching, prepare_native_flow_init,
            };

            use super::native_nodes::{
                LoadedNativeDit, execute_native_flux3_ksampler, execute_native_moss_ksampler,
                execute_native_zimage_ksampler,
            };

            let model_handle = match inputs.get("model") {
                Some(Value::Model(m)) => m,
                _ => bail!("KSampler requires a Model input"),
            };
            let model_path = model_handle
                .source_path()
                .context("model handle has no source path")?;
            let positive: &ConditioningEntry = match inputs.get("positive") {
                Some(Value::Conditioning(c)) => {
                    c.first().context("positive conditioning list is empty")?
                }
                _ => bail!("KSampler requires a positive Conditioning input"),
            };
            let negative: Option<&ConditioningEntry> = match inputs.get("negative") {
                Some(Value::Conditioning(c)) => c.first(),
                _ => None,
            };
            let latent_in = match inputs.get("latent_image") {
                Some(Value::Latent(l)) => l,
                _ => bail!("KSampler requires a Latent input"),
            };

            let dims = latent_in.tensor.dims();
            let (lh, lw) = match dims.len() {
                5 => (dims[3], dims[4]),
                4 => (dims[2], dims[3]),
                r => bail!("unexpected latent rank {r}"),
            };
            let ds = latent_in.downscale_factor;
            let width = lw * ds;
            let height = lh * ds;
            let steps = params.get("steps").and_then(|v| v.as_u64()).unwrap_or(24) as usize;
            let cfg = params.get("cfg").and_then(|v| v.as_f64()).unwrap_or(4.5) as f32;
            let shift = params.get("shift").and_then(|v| v.as_f64()).unwrap_or(3.0) as f32;
            let seed = params.get("seed").and_then(|v| v.as_u64()).unwrap_or(42);
            let denoise = params
                .get("denoise")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0)
                .clamp(0.0, 1.0) as f32;
            let sampler = match params
                .get("sampler_name")
                .and_then(|v| v.as_str())
                .unwrap_or("dpmpp_2m")
                .to_ascii_lowercase()
                .as_str()
            {
                "euler" | "euler_a" | "euler_ancestral" => NativeSamplerKind::Euler,
                "heun" => NativeSamplerKind::Heun,
                _ => NativeSamplerKind::DpmPlusPlus2M,
            };
            let scheduler = params
                .get("scheduler")
                .and_then(|v| v.as_str())
                .and_then(|s| SchedulerKind::from_str(s).ok())
                .unwrap_or_default();
            let opts = NativeSamplerOptions {
                width,
                height,
                steps: steps.max(1),
                cfg,
                shift,
                seed,
                sampler,
                scheduler,
                denoise,
                init_latent: (denoise < 1.0 - 1e-6).then(|| latent_in.tensor.clone()),
                noise_mask: latent_in.noise_mask.clone(),
                ..Default::default()
            };

            let dit = self.pool.get_or_load_native_dit(
                std::path::Path::new(model_path),
                &self.device,
                self.dtype,
            )?;
            let out_latent = match &dit {
                LoadedNativeDit::ZImage(m) => {
                    execute_native_zimage_ksampler(m, positive, negative, &opts, &self.device)?
                }
                LoadedNativeDit::Flux3(m) => {
                    execute_native_flux3_ksampler(m, positive, negative, &opts, &self.device)?
                }
                LoadedNativeDit::Moss(m) => {
                    execute_native_moss_ksampler(m, positive, negative, &opts, &self.device)?
                }
                LoadedNativeDit::Anima(m) => {
                    let guard = m.read().unwrap_or_else(|e| e.into_inner());
                    let (sigmas, x_init, blend, done) =
                        prepare_native_flow_init(16, lh, lw, &opts, &self.device)?;
                    if done {
                        LatentTensor::new(x_init, 16, 8)
                    } else {
                        let pos_ctx = prepare_anima_context(&guard, positive, &self.device)?;
                        let neg_ctx = negative
                            .map(|n| prepare_anima_context(&guard, n, &self.device))
                            .transpose()?;
                        let use_cfg = neg_ctx.is_some() && (opts.cfg - 1.0).abs() > 1e-4;
                        let pos_cache = guard.prepare_run_cache(
                            1,
                            1,
                            lh,
                            lw,
                            None,
                            Some(&pos_ctx),
                            &self.device,
                        )?;
                        let neg_cache = if use_cfg {
                            neg_ctx
                                .as_ref()
                                .map(|nc| {
                                    guard.prepare_run_cache(
                                        1,
                                        1,
                                        lh,
                                        lw,
                                        None,
                                        Some(nc),
                                        &self.device,
                                    )
                                })
                                .transpose()?
                        } else {
                            None
                        };
                        let sampled = native_integrate_flow_matching(
                            x_init,
                            &sigmas,
                            opts.sampler,
                            blend.as_ref(),
                            |x_cur, sigma_val, _| {
                                let x5 = x_cur.to_dtype(DType::BF16)?.unsqueeze(2)?;
                                let v_pos = guard
                                    .forward_video_cached(&x5, &[sigma_val], &pos_ctx, &pos_cache)?
                                    .squeeze(2)?;
                                if use_cfg
                                    && let Some(neg_c) = &neg_ctx
                                    && let Some(nc) = &neg_cache
                                {
                                    let v_neg = guard
                                        .forward_video_cached(&x5, &[sigma_val], neg_c, nc)?
                                        .squeeze(2)?;
                                    return native_cfg_blend(&v_pos, &v_neg, opts.cfg);
                                }
                                Ok(v_pos.to_dtype(DType::F32)?)
                            },
                            |step, total, it_per_sec, _| {
                                ctx.emit_event(ServerEvent::StepProgress {
                                    job_id: ctx.job_id.to_string(),
                                    node_id: ctx.node_id.to_string(),
                                    step,
                                    total_steps: total,
                                    it_per_sec,
                                });
                                !ctx.is_cancelled()
                            },
                        )?;
                        LatentTensor::new(sampled.unsqueeze(2)?, 16, 8)
                    }
                }
            };
            Ok(HashMap::from([(
                "latent".into(),
                Value::Latent(Arc::new(out_latent)),
            )]))
        }
    }
}

pub(super) struct VaeDecodeNode {
    pub(super) schema: NodeSchema,
    pub(super) pool: Arc<ModelPool>,
}

impl NodeExecutor for VaeDecodeNode {
    fn schema(&self) -> NodeSchema {
        self.schema.clone()
    }

    fn execute(
        &self,
        _ctx: &ExecutionContext<'_>,
        inputs: &HashMap<String, Value>,
        params: &HashMap<String, serde_json::Value>,
    ) -> Result<HashMap<String, Value>> {
        let latent = match inputs.get("latent") {
            Some(Value::Latent(l)) => l,
            _ => bail!("VAEDecode requires a Latent input"),
        };
        let vae = match inputs.get("vae") {
            Some(Value::Vae(v)) => v,
            _ => bail!("VAEDecode requires a VAE input"),
        };
        let dims = latent.tensor.dims();
        let (lh, lw) = match dims.len() {
            5 => (dims[3], dims[4]),
            4 => (dims[2], dims[3]),
            r => bail!("unexpected latent rank {r}"),
        };
        let tiled = params
            .get("tiled")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let tiling = resolve_vae_tiling(&self.pool, lw, lh, tiled);

        let latent_fmt = anima_models::common::Wan21LatentFormat::default();
        let unscaled = if latent.channels == 16 {
            latent_fmt.process_out(&latent.tensor)?
        } else {
            latent.tensor.clone()
        };
        let batch = dims[0];
        let mut all_bytes = Vec::new();
        let mut out_w = 0usize;
        let mut out_h = 0usize;
        for b in 0..batch {
            let item = unscaled.narrow(0, b, 1)?.contiguous()?;
            let (w, h, rgb_bytes) = AutoEncoder::decode_rgb_u8(vae.as_ref(), &item, tiling)?;
            out_w = w;
            out_h = h;
            all_bytes.extend_from_slice(&rgb_bytes);
        }
        let image = Tensor::from_slice(&all_bytes, (batch, out_h, out_w, 3), &Device::Cpu)?;
        let _ = anima_models::cuda_mempool_trim(0);
        Ok(HashMap::from([(
            "image".into(),
            Value::Image(Arc::new(image)),
        )]))
    }
}

pub(super) struct PreviewImageNode {
    pub(super) schema: NodeSchema,
}

impl NodeExecutor for PreviewImageNode {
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
        ctx: &ExecutionContext<'_>,
        inputs: &HashMap<String, Value>,
        _params: &HashMap<String, serde_json::Value>,
    ) -> Result<HashMap<String, Value>> {
        let image = match inputs.get("image") {
            Some(Value::Image(img)) => img,
            _ => bail!("PreviewImage requires an Image input"),
        };
        let out_dir = PathBuf::from("output");
        let _ = std::fs::create_dir_all(&out_dir);
        let batch = if image.rank() == 4 {
            image.dims()[0]
        } else {
            1
        };
        let workflow_json = ctx.workflow_json.map(str::to_string);
        for b in 0..batch {
            let slice = if image.rank() == 4 {
                image.narrow(0, b, 1)?
            } else {
                image.as_ref().clone()
            };
            let rgb = tensor_to_rgb_image(&slice)?;
            let (width, height) = rgb.dimensions();
            let raw = Arc::new(rgb.into_raw());
            if b == 0 {
                ctx.emit_event(ServerEvent::ImagePreviewRaw {
                    job_id: ctx.job_id.to_string(),
                    node_id: ctx.node_id.to_string(),
                    width: width as usize,
                    height: height as usize,
                    rgb: Arc::clone(&raw),
                });
            }
            let out_path = if batch == 1 {
                out_dir.join(format!("{}.png", ctx.job_id))
            } else {
                out_dir.join(format!("{}_{b}.png", ctx.job_id))
            };
            enqueue_image_save(PendingImageSave {
                path: out_path,
                width,
                height,
                rgb: raw,
                format: SaveImageFormat::Png,
                workflow_json: workflow_json.clone(),
            });
        }
        Ok(HashMap::new())
    }
}
