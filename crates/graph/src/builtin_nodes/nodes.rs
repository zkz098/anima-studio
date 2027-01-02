use std::collections::HashMap;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;

use anima_core::{
    AutoEncoder, ConditioningEntry, LatentTensor, NodeSchema, ParsedPrompt, ServerEvent,
    TextEncoder, TilingConfig, Value, VramStrategy,
};
use anima_models::anima::{
    AnimaTokenizer, FBCacheConfig, SamplerKind, SamplerOptions, TeaCacheConfig,
    sample_flow_matching,
};
use anima_weights::{LoraPatch, ModelArchitecture, ModelPatcher, inspect_safetensors};
use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use image::{Rgb, RgbImage};

use super::image_nodes::{PendingImageSave, SaveImageFormat, enqueue_image_save};
use super::pool::{LoadedDit, ManagedTe, ManagedVae, ModelPool};
use super::vram_budget::{
    estimate_sampler_peak_bytes, estimate_vae_decode_peak_bytes, plan_auto_sampler_options,
};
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
        let bytes = img.flatten_all()?.to_vec1::<u8>()?;
        return RgbImage::from_raw(w as u32, h as u32, bytes).context("invalid RGB u8 buffer size");
    }
    let data = img.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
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
        let updated = patcher.with_patch(patch.clone());
        let mut out = HashMap::from([("model".into(), Value::Model(Arc::new(updated)))]);
        if let Some(te) = te_in {
            let patched_te = if let Some(mte) =
                te.as_any().and_then(|a| a.downcast_ref::<ManagedTe>())
                && patch.strength_clip.abs() >= 1e-6
            {
                let mut patches = mte.patches.clone();
                patches.push(patch);
                let inner = mte.pool.get_or_load_te_with_patches(
                    &mte.path,
                    &mte.tok_dir,
                    &patches,
                    &mte.device,
                    mte.dtype,
                )?;
                Arc::new(ManagedTe {
                    pool: Arc::clone(&mte.pool),
                    path: mte.path.clone(),
                    tok_dir: mte.tok_dir.clone(),
                    patches,
                    dtype: mte.dtype,
                    inner,
                    device: mte.device.clone(),
                }) as Arc<dyn TextEncoder>
            } else {
                te
            };
            out.insert("text_encoder".into(), Value::TextEncoder(patched_te));
        }
        Ok(out)
    }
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
        let inner = self
            .pool
            .get_or_load_te(&path, &tok_dir, &self.device, self.dtype)?;
        let te: Arc<dyn TextEncoder> = Arc::new(ManagedTe {
            pool: Arc::clone(&self.pool),
            path,
            tok_dir,
            patches: Vec::new(),
            dtype: self.dtype,
            inner,
            device: self.device.clone(),
        });
        Ok(HashMap::from([(
            "text_encoder".into(),
            Value::TextEncoder(te),
        )]))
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
        let name = params
            .get("vae_name")
            .and_then(|v| v.as_str())
            .unwrap_or("qwen_image_vae.safetensors");
        let path = self.models_dir.join("vae").join(name);
        let inner = self.pool.get_or_load_vae(&path, &self.device, self.dtype)?;
        let vae: Arc<dyn AutoEncoder> = Arc::new(ManagedVae {
            pool: Arc::clone(&self.pool),
            inner,
            device: self.device.clone(),
        });
        Ok(HashMap::from([("vae".into(), Value::Vae(vae))]))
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
    pub(super) models_dir: PathBuf,
    pub(super) device: Device,
    pub(super) dtype: DType,
    pub(super) pool: Arc<ModelPool>,
}

impl KSamplerNode {
    fn prepare_dit_and_sampler_opts(
        &self,
        dit_lock: &LoadedDit,
        lw: usize,
        lh: usize,
        base_opts: &mut SamplerOptions,
    ) -> Result<()> {
        if self.device.is_cuda() && self.pool.vram_strategy() == VramStrategy::AutoBudget {
            let has_step_cache = base_opts.fbcache.is_some() || base_opts.teacache.is_some();
            let initial_peak = estimate_sampler_peak_bytes(
                lw * 8,
                lh * 8,
                base_opts.batched_cfg,
                base_opts.use_cuda_graph,
                has_step_cache,
            );
            self.pool
                .ensure_dit_ready_with_peak(dit_lock, &self.device, initial_peak)?;
            if let Some(budget_free) = self.pool.budget_free_vram_bytes() {
                let plan = plan_auto_sampler_options(
                    budget_free,
                    lw * 8,
                    lh * 8,
                    base_opts.use_cuda_graph,
                    base_opts.batched_cfg,
                    has_step_cache,
                );
                if plan.use_cuda_graph != base_opts.use_cuda_graph
                    || plan.batched_cfg != base_opts.batched_cfg
                {
                    tracing::info!(
                        budget_free_mb = budget_free / (1024 * 1024),
                        est_peak_mb = plan.estimated_peak_bytes / (1024 * 1024),
                        use_cuda_graph = plan.use_cuda_graph,
                        batched_cfg = plan.batched_cfg,
                        "AutoBudget: adjusted KSampler options to fit VRAM budget"
                    );
                    base_opts.use_cuda_graph = plan.use_cuda_graph;
                    base_opts.batched_cfg = plan.batched_cfg;
                }
            }
            return Ok(());
        }
        self.pool.ensure_dit_ready(dit_lock, &self.device)?;
        if base_opts.use_cuda_graph
            && self.device.is_cuda()
            && let Ok((free, total)) = anima_models::cuda_mem_info()
            && total > 0
            && free < 512 * 1024 * 1024
        {
            tracing::warn!(
                free_mb = free / (1024 * 1024),
                total_mb = total / (1024 * 1024),
                "low free VRAM (< 512 MiB) before KSampler; disabling CUDA Graph for this run"
            );
            base_opts.use_cuda_graph = false;
        }
        Ok(())
    }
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
        let model_handle = match inputs.get("model") {
            Some(Value::Model(m)) => m,
            _ => bail!("KSampler requires a Model input"),
        };
        let model_path = model_handle
            .source_path()
            .context("model handle has no source path")?;
        let patches: &[LoraPatch] = model_handle
            .as_any()
            .downcast_ref::<ModelPatcher>()
            .map(|p| p.patches.as_slice())
            .unwrap_or(&[]);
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
        let (batch_size, lh, lw) = match dims.len() {
            5 => (dims[0], dims[3], dims[4]),
            4 => (dims[0], dims[2], dims[3]),
            r => bail!("unexpected latent rank {r}"),
        };

        let dit_handle = self.pool.get_or_load_dit(
            std::path::Path::new(model_path),
            patches,
            &self.device,
            self.dtype,
        )?;
        let num_blocks = dit_handle.total_block_count();
        let ds = latent_in.downscale_factor;
        let pixel_w = lw * ds;
        let pixel_h = lh * ds;

        if let LoadedDit::Moss(moss_lock) = &dit_handle {
            self.pool.ensure_dit_ready(&dit_handle, &self.device)?;
            return super::moss_node::execute_moss_ksampler(
                ctx,
                moss_lock,
                positive,
                negative,
                latent_in,
                params,
                batch_size,
                pixel_w,
                pixel_h,
                &self.device,
                self.dtype,
            );
        }

        let LoadedDit::Anima(dit_lock) = &dit_handle else {
            unreachable!()
        };
        let latent_fmt = anima_models::common::Wan21LatentFormat::default();
        let custom_teacache = anima_models::anima::lookup_teacache_coeffs(
            &self.models_dir,
            std::path::Path::new(model_path),
        );
        let mut base_opts =
            parse_base_sampler_opts(params, pixel_w, pixel_h, num_blocks, custom_teacache);
        self.prepare_dit_and_sampler_opts(&dit_handle, lw, lh, &mut base_opts)?;
        let dit_guard = dit_lock.read().unwrap_or_else(|e| e.into_inner());
        let dit = &*dit_guard;
        let use_init = base_opts.denoise < 1.0 - 1e-6 || latent_in.noise_mask.is_some();

        // Offload CPU RGB conversion to a bounded worker thread so preview
        // generation never stalls the GPU sampling loop (drops stale frames) and
        // pass raw RGB8 directly to UI without JPEG/Base64 encode/decode overhead.
        let (preview_tx, preview_rx) = std::sync::mpsc::sync_channel::<Tensor>(1);
        let (result_tx, result_rx) = std::sync::mpsc::channel::<(usize, usize, Arc<Vec<u8>>)>();
        let preview_worker = std::thread::spawn(move || {
            while let Ok(rgb_t) = preview_rx.recv() {
                if let Ok(rgb) = tensor_to_rgb_image(&rgb_t) {
                    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
                    let _ = result_tx.send((w, h, Arc::new(rgb.into_raw())));
                }
            }
        });

        let mut batch_outputs = Vec::with_capacity(batch_size);
        for b in 0..batch_size {
            if ctx.is_cancelled() {
                break;
            }
            let opts = build_item_sampler_opts(&base_opts, latent_in, b, use_init)?;
            let sample = sample_flow_matching(
                dit,
                positive,
                negative,
                &opts,
                &self.device,
                self.dtype,
                |step, total, it_per_sec, x| {
                    ctx.emit_event(ServerEvent::StepProgress {
                        job_id: ctx.job_id.to_string(),
                        node_id: ctx.node_id.to_string(),
                        step,
                        total_steps: total,
                        it_per_sec,
                    });
                    drain_preview_events(ctx, &result_rx);
                    if (step % 2 == 0 || step == total)
                        && let Ok(rgb_t) = latent_fmt.latent_to_rgb_preview(x)
                    {
                        let _ = preview_tx.try_send(rgb_t);
                    }
                    !ctx.is_cancelled()
                },
            );
            match sample {
                Ok(t) => batch_outputs.push(t),
                Err(err) => {
                    drop(preview_tx);
                    let _ = preview_worker.join();
                    drain_preview_events(ctx, &result_rx);
                    return Err(err);
                }
            }
        }
        drop(preview_tx);
        let _ = preview_worker.join();
        drain_preview_events(ctx, &result_rx);
        if batch_outputs.is_empty() {
            bail!("sampling cancelled before producing any latent");
        }
        let sampled = if batch_outputs.len() == 1 {
            batch_outputs.remove(0)
        } else {
            let refs: Vec<&Tensor> = batch_outputs.iter().collect();
            Tensor::cat(&refs, 0)?
        };

        Ok(HashMap::from([(
            "latent".into(),
            Value::Latent(Arc::new(LatentTensor::new(sampled, 16, 8))),
        )]))
    }
}

fn parse_base_sampler_opts(
    params: &HashMap<String, serde_json::Value>,
    width: usize,
    height: usize,
    num_blocks: usize,
    custom_teacache_coeffs: Option<[f32; 5]>,
) -> SamplerOptions {
    let steps = params.get("steps").and_then(|v| v.as_u64()).unwrap_or(24) as usize;
    let cfg = params.get("cfg").and_then(|v| v.as_f64()).unwrap_or(4.5) as f32;
    let shift = params.get("shift").and_then(|v| v.as_f64()).unwrap_or(3.0) as f32;
    let seed = params.get("seed").and_then(|v| v.as_u64()).unwrap_or(42);
    let denoise = params
        .get("denoise")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0)
        .clamp(0.0, 1.0) as f32;
    let sampler = params
        .get("sampler_name")
        .and_then(|v| v.as_str())
        .and_then(|s| SamplerKind::from_str(s).ok())
        .unwrap_or(SamplerKind::DpmPlusPlus2M);
    let scheduler = params
        .get("scheduler")
        .and_then(|v| v.as_str())
        .and_then(|s| anima_models::common::SchedulerKind::from_str(s).ok())
        .unwrap_or_default();
    let use_cuda_graph = params
        .get("use_cuda_graph")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let cfg_end_percent = params
        .get("cfg_end_percent")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0) as f32;
    let fbcache_threshold = params
        .get("fbcache_threshold")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as f32;
    let fbcache = (fbcache_threshold > 0.0).then(|| FBCacheConfig::new(fbcache_threshold));
    let teacache_threshold = params
        .get("teacache_threshold")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as f32;
    let teacache = (teacache_threshold > 0.0).then(|| match custom_teacache_coeffs {
        Some(coeffs) => TeaCacheConfig::with_coefficients(teacache_threshold, coeffs),
        None => TeaCacheConfig::for_num_blocks(teacache_threshold, num_blocks),
    });
    SamplerOptions {
        width,
        height,
        steps: steps.max(1),
        cfg,
        shift,
        seed,
        sampler,
        scheduler,
        batched_cfg: true,
        use_cuda_graph,
        cfg_start_percent: 0.0,
        cfg_end_percent,
        fbcache,
        teacache,
        denoise,
        init_latent: None,
        noise_mask: None,
    }
}

fn build_item_sampler_opts(
    base_opts: &SamplerOptions,
    latent_in: &LatentTensor,
    batch_idx: usize,
    use_init: bool,
) -> Result<SamplerOptions> {
    let mut opts = base_opts.clone();
    opts.seed = base_opts.seed.wrapping_add(batch_idx as u64);
    if use_init {
        let item = latent_in.tensor.narrow(0, batch_idx, 1)?;
        opts.init_latent = Some(if item.rank() == 4 {
            item.unsqueeze(2)?
        } else {
            item
        });
    }
    if let Some(mask) = &latent_in.noise_mask {
        let idx = if mask.dims()[0] > batch_idx {
            batch_idx
        } else {
            0
        };
        opts.noise_mask = Some(mask.narrow(0, idx, 1)?);
    }
    Ok(opts)
}

pub(super) fn drain_preview_events(
    ctx: &ExecutionContext<'_>,
    result_rx: &std::sync::mpsc::Receiver<(usize, usize, Arc<Vec<u8>>)>,
) {
    while let Ok((width, height, rgb)) = result_rx.try_recv() {
        ctx.emit_event(ServerEvent::ImagePreviewRaw {
            job_id: ctx.job_id.to_string(),
            node_id: ctx.node_id.to_string(),
            width,
            height,
            rgb,
        });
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
        let mut tiling = if tiled || lh * 8 > 1536 || lw * 8 > 1536 {
            Some(TilingConfig::default())
        } else {
            None
        };
        if tiling.is_none()
            && self.pool.vram_strategy() == VramStrategy::AutoBudget
            && let Some(budget_free) = self.pool.budget_free_vram_bytes()
        {
            let peak = estimate_vae_decode_peak_bytes(lw * 8, lh * 8);
            if budget_free < peak {
                tracing::info!(
                    budget_free_mb = budget_free / (1024 * 1024),
                    est_peak_mb = peak / (1024 * 1024),
                    width = lw * 8,
                    height = lh * 8,
                    "AutoBudget: enabling tiled VAE decode to fit VRAM budget"
                );
                tiling = Some(TilingConfig::default());
            }
        }

        let latent_fmt = anima_models::common::Wan21LatentFormat::default();
        let unscaled = latent_fmt.process_out(&latent.tensor)?;
        let batch = dims[0];
        let mut all_bytes = Vec::new();
        let mut out_w = 0usize;
        let mut out_h = 0usize;
        for b in 0..batch {
            let item = unscaled.narrow(0, b, 1)?;
            let (w, h, rgb_bytes) = AutoEncoder::decode_rgb_u8(vae.as_ref(), &item, tiling)?;
            out_w = w;
            out_h = h;
            all_bytes.extend_from_slice(&rgb_bytes);
        }
        let image = Tensor::from_vec(all_bytes, (batch, out_h, out_w, 3), &Device::Cpu)?;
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
