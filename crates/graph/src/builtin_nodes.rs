use std::collections::HashMap;
use std::io::Cursor;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::{Arc, Mutex, RwLock};

use anima_core::{
    AutoEncoder, ConditioningEntry, LatentTensor, NodeSchema, Offloadable, ParsedPrompt,
    PortSchema, PortType, ServerEvent, TextEncoder, TilingConfig, Value, VramStrategy,
    WidgetConfig,
};
use anima_models::anima::{
    AnimaDiT, AnimaTokenizer, FBCacheConfig, Qwen3TextEncoder, SamplerKind, SamplerOptions,
    Wan21VaeDecoder, sample_flow_matching,
};
use anima_weights::{LoraPatch, ModelInfo, ModelPatcher};
use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use candle_core::{DType, Device, Tensor};
use image::{ImageFormat, Rgb, RgbImage};

use crate::registry::{ExecutionContext, NodeExecutor, NodeRegistry};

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

fn tensor_to_rgb_image(img: &Tensor) -> Result<RgbImage> {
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
        return RgbImage::from_raw(w as u32, h as u32, bytes)
            .context("invalid RGB u8 buffer size");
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

fn encode_data_url(rgb: &RgbImage, format: ImageFormat, mime: &str) -> Result<String> {
    let mut buf = Cursor::new(Vec::new());
    rgb.write_to(&mut buf, format)?;
    Ok(format!("data:{mime};base64,{}", BASE64.encode(buf.into_inner())))
}

const VRAM_HEADROOM_BYTES: usize = 1536 * 1024 * 1024;

fn default_vram_strategy() -> VramStrategy {
    match std::env::var("ANIMA_VRAM_STRATEGY")
        .unwrap_or_else(|_| "normal".to_string())
        .to_ascii_lowercase()
        .as_str()
    {
        "high" | "highvram" => VramStrategy::HighVram,
        "low" | "lowvram" => VramStrategy::LowVram,
        _ => VramStrategy::NormalVram,
    }
}

/// ComfyUI-style smart model pool with 1-slot-per-family warm CPU RAM cache,
/// `cudaMemGetInfo` budget checks, automatic idle model offloading, and `LowVram`
/// block-level streaming for `AnimaDiT`.
pub struct ModelPool {
    strategy: VramStrategy,
    te: Mutex<Option<(PathBuf, Arc<RwLock<Qwen3TextEncoder>>)>>,
    vae: Mutex<Option<(PathBuf, Arc<RwLock<Wan21VaeDecoder>>)>>,
    dit: Mutex<Option<(String, Arc<RwLock<AnimaDiT>>)>>,
}

impl Default for ModelPool {
    fn default() -> Self {
        Self {
            strategy: default_vram_strategy(),
            te: Mutex::new(None),
            vae: Mutex::new(None),
            dit: Mutex::new(None),
        }
    }
}

struct ManagedTe {
    pool: Arc<ModelPool>,
    inner: Arc<RwLock<Qwen3TextEncoder>>,
    device: Device,
}

impl TextEncoder for ManagedTe {
    fn name(&self) -> &str {
        "qwen3-0.6b-anima"
    }

    fn encode(&self, prompt: &ParsedPrompt, device: &Device) -> Result<Vec<ConditioningEntry>> {
        self.pool.ensure_te_on_gpu(&self.inner, &self.device)?;
        let te = self.inner.read().unwrap_or_else(|e| e.into_inner());
        te.encode(prompt, device)
    }
}

struct ManagedVae {
    pool: Arc<ModelPool>,
    inner: Arc<RwLock<Wan21VaeDecoder>>,
    device: Device,
}

impl AutoEncoder for ManagedVae {
    fn latent_channels(&self) -> usize {
        16
    }

    fn downscale_factor(&self) -> usize {
        8
    }

    fn encode(&self, image: &Tensor, tiling: Option<TilingConfig>) -> Result<Tensor> {
        self.pool.ensure_vae_on_gpu(&self.inner, &self.device)?;
        let vae = self.inner.read().unwrap_or_else(|e| e.into_inner());
        vae.encode(image, tiling)
    }

    fn decode(&self, latent: &Tensor, tiling: Option<TilingConfig>) -> Result<Tensor> {
        self.pool.ensure_vae_on_gpu(&self.inner, &self.device)?;
        let vae = self.inner.read().unwrap_or_else(|e| e.into_inner());
        vae.decode(latent, tiling)
    }

    fn decode_rgb_u8(
        &self,
        latent: &Tensor,
        tiling: Option<TilingConfig>,
    ) -> Result<(usize, usize, Vec<u8>)> {
        self.pool.ensure_vae_on_gpu(&self.inner, &self.device)?;
        let vae = self.inner.read().unwrap_or_else(|e| e.into_inner());
        vae.decode_rgb_u8(latent, tiling)
    }
}

impl ModelPool {
    fn free_vram_bytes() -> Option<usize> {
        let _ = anima_models::cuda_mempool_trim(0);
        anima_models::cuda_mem_info()
            .ok()
            .and_then(|(free, total)| (total > 0).then_some(free))
    }

    fn offload_te_if_gpu(&self) {
        if let Some((_, te)) = self.te.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            let mut guard = te.write().unwrap_or_else(|e| e.into_inner());
            if guard.is_on_gpu() {
                let _ = guard.move_to_device(&Device::Cpu);
                let _ = anima_models::cuda_mempool_trim(0);
            }
        }
    }

    fn offload_vae_if_gpu(&self) {
        if let Some((_, vae)) = self.vae.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            let mut guard = vae.write().unwrap_or_else(|e| e.into_inner());
            if guard.is_on_gpu() {
                let _ = guard.move_to_device(&Device::Cpu);
                let _ = anima_models::cuda_mempool_trim(0);
            }
        }
    }

    fn offload_dit_if_gpu(&self) {
        if let Some((_, dit)) = self.dit.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            let mut guard = dit.write().unwrap_or_else(|e| e.into_inner());
            if guard.is_on_gpu() || guard.is_streaming_offload() {
                let _ = guard.move_to_device(&Device::Cpu);
                let _ = anima_models::cuda_mempool_trim(0);
            }
        }
    }

    fn ensure_te_on_gpu(
        &self,
        inner: &Arc<RwLock<Qwen3TextEncoder>>,
        device: &Device,
    ) -> Result<()> {
        if !device.is_cuda() {
            return Ok(());
        }
        let need = inner.read().unwrap_or_else(|e| e.into_inner()).estimated_bytes();
        if self.strategy != VramStrategy::HighVram
            && let Some(free) = Self::free_vram_bytes()
            && free < need + VRAM_HEADROOM_BYTES
        {
            self.offload_vae_if_gpu();
            self.offload_dit_if_gpu();
        }
        let mut guard = inner.write().unwrap_or_else(|e| e.into_inner());
        if !guard.is_on_gpu() {
            guard.move_to_device(device)?;
        }
        Ok(())
    }

    fn ensure_vae_on_gpu(
        &self,
        inner: &Arc<RwLock<Wan21VaeDecoder>>,
        device: &Device,
    ) -> Result<()> {
        if !device.is_cuda() {
            return Ok(());
        }
        let need = inner.read().unwrap_or_else(|e| e.into_inner()).estimated_bytes();
        if self.strategy != VramStrategy::HighVram
            && let Some(free) = Self::free_vram_bytes()
            && free < need + VRAM_HEADROOM_BYTES
        {
            self.offload_te_if_gpu();
            self.offload_dit_if_gpu();
        }
        let mut guard = inner.write().unwrap_or_else(|e| e.into_inner());
        if !guard.is_on_gpu() {
            guard.move_to_device(device)?;
        }
        Ok(())
    }

    fn ensure_dit_ready(&self, inner: &Arc<RwLock<AnimaDiT>>, device: &Device) -> Result<()> {
        if !device.is_cuda() {
            return Ok(());
        }
        let need = inner.read().unwrap_or_else(|e| e.into_inner()).estimated_bytes();
        if self.strategy != VramStrategy::HighVram {
            if let Some(free) = Self::free_vram_bytes()
                && free < need + VRAM_HEADROOM_BYTES
            {
                self.offload_te_if_gpu();
                self.offload_vae_if_gpu();
            }
        }
        let mut guard = inner.write().unwrap_or_else(|e| e.into_inner());
        if self.strategy == VramStrategy::LowVram {
            if let Some(free) = Self::free_vram_bytes() {
                let budget = free.saturating_sub(VRAM_HEADROOM_BYTES);
                let _ = guard.configure_lowvram_budget(budget, device)?;
            }
        } else if let Some(free) = Self::free_vram_bytes()
            && !guard.is_on_gpu()
            && self.strategy == VramStrategy::NormalVram
            && free < need + VRAM_HEADROOM_BYTES
        {
            let budget = free.saturating_sub(VRAM_HEADROOM_BYTES);
            let _ = guard.configure_lowvram_budget(budget, device)?;
        } else if !guard.is_on_gpu() || guard.is_streaming_offload() {
            guard.move_to_device(device)?;
        }
        Ok(())
    }

    pub fn get_or_load_te(
        &self,
        path: &std::path::Path,
        tok_dir: &std::path::Path,
        device: &Device,
        dtype: DType,
    ) -> Result<Arc<RwLock<Qwen3TextEncoder>>> {
        let mut slot = self.te.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((cached_path, cached)) = slot.as_ref()
            && cached_path == path
        {
            return Ok(Arc::clone(cached));
        }
        *slot = None;
        if self.strategy != VramStrategy::HighVram && device.is_cuda() {
            self.offload_vae_if_gpu();
            self.offload_dit_if_gpu();
        }
        let te = Arc::new(RwLock::new(Qwen3TextEncoder::from_safetensors(
            path, tok_dir, device, dtype,
        )?));
        *slot = Some((path.to_path_buf(), Arc::clone(&te)));
        Ok(te)
    }

    pub fn get_or_load_vae(
        &self,
        path: &std::path::Path,
        device: &Device,
        dtype: DType,
    ) -> Result<Arc<RwLock<Wan21VaeDecoder>>> {
        let mut slot = self.vae.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((cached_path, cached)) = slot.as_ref()
            && cached_path == path
        {
            return Ok(Arc::clone(cached));
        }
        *slot = None;
        if self.strategy != VramStrategy::HighVram && device.is_cuda() {
            self.offload_te_if_gpu();
            self.offload_dit_if_gpu();
        }
        let vae = Arc::new(RwLock::new(Wan21VaeDecoder::from_safetensors(
            path, device, dtype,
        )?));
        *slot = Some((path.to_path_buf(), Arc::clone(&vae)));
        Ok(vae)
    }

    pub fn get_or_load_dit(
        &self,
        path: &std::path::Path,
        patches: &[LoraPatch],
        device: &Device,
        dtype: DType,
    ) -> Result<Arc<RwLock<AnimaDiT>>> {
        let mut fp = path.to_string_lossy().into_owned();
        for p in patches {
            fp.push('|');
            fp.push_str(&p.path.to_string_lossy());
            fp.push(':');
            fp.push_str(&format!("{:.4}", p.strength_model));
        }
        let mut slot = self.dit.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((cached_fp, cached)) = slot.as_ref()
            && cached_fp == &fp
        {
            return Ok(Arc::clone(cached));
        }
        // Drop previous DiT and offload idle TE/VAE before loading the new DiT.
        *slot = None;
        if self.strategy != VramStrategy::HighVram && device.is_cuda() {
            self.offload_te_if_gpu();
            self.offload_vae_if_gpu();
            let _ = anima_models::cuda_mempool_trim(0);
        }
        let resident_blocks = if device.is_cuda() {
            if self.strategy == VramStrategy::LowVram {
                Self::free_vram_bytes().and_then(|free| {
                    let budget = free.saturating_sub(VRAM_HEADROOM_BYTES);
                    AnimaDiT::estimate_lowvram_blocks(path, budget).ok()
                })
            } else if self.strategy == VramStrategy::NormalVram
                && let Some(free) = Self::free_vram_bytes()
                && let Ok(meta) = std::fs::metadata(path)
                && free < (meta.len() as usize) + VRAM_HEADROOM_BYTES
            {
                let budget = free.saturating_sub(VRAM_HEADROOM_BYTES);
                AnimaDiT::estimate_lowvram_blocks(path, budget).ok()
            } else {
                None
            }
        } else {
            None
        };
        let dit = Arc::new(RwLock::new(AnimaDiT::from_safetensors_with_options(
            path,
            patches,
            device,
            dtype,
            resident_blocks,
        )?));
        *slot = Some((fp, Arc::clone(&dit)));
        Ok(dit)
    }
}

struct LoadDiffusionModelNode {
    schema: NodeSchema,
    models_dir: PathBuf,
}

impl NodeExecutor for LoadDiffusionModelNode {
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
            .get("model_name")
            .and_then(|v| v.as_str())
            .unwrap_or("miaomiaoRealskin_anima13.safetensors");
        let path = self.models_dir.join("diffusion_models").join(name);
        if !path.exists() {
            bail!("diffusion model not found: {}", path.display());
        }
        let patcher = Arc::new(ModelPatcher::new("anima", &path));
        Ok(HashMap::from([("model".into(), Value::Model(patcher))]))
    }
}

struct LoadLoraNode {
    schema: NodeSchema,
    models_dir: PathBuf,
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
        let strength = params
            .get("strength_model")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;
        if name.is_empty() {
            return Ok(HashMap::from([("model".into(), Value::Model(Arc::clone(model_handle)))]));
        }
        let path = self.models_dir.join("loras").join(name);
        if !path.exists() {
            bail!("LoRA file not found: {}", path.display());
        }
        let updated = patcher.with_patch(LoraPatch {
            path,
            strength_model: strength,
            strength_clip: strength,
            timestep_range: None,
        });
        Ok(HashMap::from([("model".into(), Value::Model(Arc::new(updated)))]))
    }
}

struct LoadTextEncoderNode {
    schema: NodeSchema,
    models_dir: PathBuf,
    device: Device,
    dtype: DType,
    pool: Arc<ModelPool>,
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
        let tok_dir = AnimaTokenizer::default_comfy_dir();
        let inner = self
            .pool
            .get_or_load_te(&path, &tok_dir, &self.device, self.dtype)?;
        let te: Arc<dyn TextEncoder> = Arc::new(ManagedTe {
            pool: Arc::clone(&self.pool),
            inner,
            device: self.device.clone(),
        });
        Ok(HashMap::from([("text_encoder".into(), Value::TextEncoder(te))]))
    }
}

struct LoadVaeNode {
    schema: NodeSchema,
    models_dir: PathBuf,
    device: Device,
    dtype: DType,
    pool: Arc<ModelPool>,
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

struct TextEncodeNode {
    schema: NodeSchema,
    device: Device,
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

struct EmptyLatentImageNode {
    schema: NodeSchema,
}

impl NodeExecutor for EmptyLatentImageNode {
    fn schema(&self) -> NodeSchema {
        self.schema.clone()
    }

    fn execute(
        &self,
        _ctx: &ExecutionContext<'_>,
        _inputs: &HashMap<String, Value>,
        params: &HashMap<String, serde_json::Value>,
    ) -> Result<HashMap<String, Value>> {
        let width = params.get("width").and_then(|v| v.as_u64()).unwrap_or(1024) as usize;
        let height = params.get("height").and_then(|v| v.as_u64()).unwrap_or(1024) as usize;
        let lh = (height / 8).max(2);
        let lw = (width / 8).max(2);
        let tensor = Tensor::zeros((1, 16, 1, lh, lw), DType::F32, &Device::Cpu)?;
        Ok(HashMap::from([(
            "latent".into(),
            Value::Latent(Arc::new(LatentTensor::new(tensor, 16, 8))),
        )]))
    }
}

struct KSamplerNode {
    schema: NodeSchema,
    device: Device,
    dtype: DType,
    pool: Arc<ModelPool>,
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
            Some(Value::Conditioning(c)) => c
                .first()
                .context("positive conditioning list is empty")?,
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

        let steps = params.get("steps").and_then(|v| v.as_u64()).unwrap_or(24) as usize;
        let cfg = params.get("cfg").and_then(|v| v.as_f64()).unwrap_or(4.5) as f32;
        let shift = params.get("shift").and_then(|v| v.as_f64()).unwrap_or(3.0) as f32;
        let seed = params.get("seed").and_then(|v| v.as_u64()).unwrap_or(42);
        let sampler = params
            .get("sampler_name")
            .and_then(|v| v.as_str())
            .and_then(|s| SamplerKind::from_str(s).ok())
            .unwrap_or(SamplerKind::DpmPlusPlus2M);

        let dit_lock = self.pool.get_or_load_dit(
            std::path::Path::new(model_path),
            patches,
            &self.device,
            self.dtype,
        )?;
        self.pool.ensure_dit_ready(&dit_lock, &self.device)?;
        let dit_guard = dit_lock.read().unwrap_or_else(|e| e.into_inner());
        let dit = &*dit_guard;
        let latent_fmt = anima_models::common::Wan21LatentFormat::default();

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
        let fbcache = if fbcache_threshold > 0.0 {
            Some(FBCacheConfig::new(fbcache_threshold))
        } else {
            None
        };
        let opts = SamplerOptions {
            width: lw * 8,
            height: lh * 8,
            steps: steps.max(1),
            cfg,
            shift,
            seed,
            sampler,
            batched_cfg: true,
            use_cuda_graph,
            cfg_start_percent: 0.0,
            cfg_end_percent,
            fbcache,
        };

        // Offload CPU RGB conversion + JPEG encoding to a bounded worker thread so
        // preview encoding never stalls the GPU sampling loop (drops stale frames).
        let (preview_tx, preview_rx) = std::sync::mpsc::sync_channel::<Tensor>(1);
        let (result_tx, result_rx) = std::sync::mpsc::channel::<String>();
        let preview_worker = std::thread::spawn(move || {
            while let Ok(rgb_t) = preview_rx.recv() {
                if let Ok(rgb) = tensor_to_rgb_image(&rgb_t)
                    && let Ok(data_url) = encode_data_url(&rgb, ImageFormat::Jpeg, "image/jpeg")
                {
                    let _ = result_tx.send(data_url);
                }
            }
        });

        let sampled = sample_flow_matching(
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

                while let Ok(data_url) = result_rx.try_recv() {
                    ctx.emit_event(ServerEvent::ImagePreview {
                        job_id: ctx.job_id.to_string(),
                        node_id: ctx.node_id.to_string(),
                        data_url,
                    });
                }

                if step % 2 == 0 || step == total {
                    if let Ok(rgb_t) = latent_fmt.latent_to_rgb_preview(x) {
                        let _ = preview_tx.try_send(rgb_t);
                    }
                }
                !ctx.is_cancelled()
            },
        );
        drop(preview_tx);
        let _ = preview_worker.join();
        while let Ok(data_url) = result_rx.try_recv() {
            ctx.emit_event(ServerEvent::ImagePreview {
                job_id: ctx.job_id.to_string(),
                node_id: ctx.node_id.to_string(),
                data_url,
            });
        }
        let sampled = sampled?;

        Ok(HashMap::from([(
            "latent".into(),
            Value::Latent(Arc::new(LatentTensor::new(sampled, 16, 8))),
        )]))
    }
}

struct VaeDecodeNode {
    schema: NodeSchema,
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
        let tiling = if tiled || lh * 8 > 1536 || lw * 8 > 1536 {
            Some(TilingConfig::default())
        } else {
            None
        };

        let latent_fmt = anima_models::common::Wan21LatentFormat::default();
        let unscaled = latent_fmt.process_out(&latent.tensor)?;
        let (img_w, img_h, rgb_bytes) = AutoEncoder::decode_rgb_u8(vae.as_ref(), &unscaled, tiling)?;
        let image = Tensor::from_vec(rgb_bytes, (1, img_h, img_w, 3), &Device::Cpu)?;
        Ok(HashMap::from([("image".into(), Value::Image(Arc::new(image)))]))
    }
}

struct PreviewImageNode {
    schema: NodeSchema,
}

impl NodeExecutor for PreviewImageNode {
    fn schema(&self) -> NodeSchema {
        self.schema.clone()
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
        let rgb = tensor_to_rgb_image(image)?;
        let out_dir = PathBuf::from("output");
        let _ = std::fs::create_dir_all(&out_dir);
        let out_path = out_dir.join(format!("{}.png", ctx.job_id));
        let _ = rgb.save(&out_path);

        let data_url = encode_data_url(&rgb, ImageFormat::Png, "image/png")?;
        ctx.emit_event(ServerEvent::ImagePreview {
            job_id: ctx.job_id.to_string(),
            node_id: ctx.node_id.to_string(),
            data_url,
        });
        Ok(HashMap::new())
    }
}

/// Build a `NodeRegistry` populated with the core Anima workflow nodes.
pub fn build_default_registry(models: &[ModelInfo], models_dir: PathBuf) -> NodeRegistry {
    let mut reg = NodeRegistry::new();
    let (device, dtype) = select_device_and_dtype();
    let pool = Arc::new(ModelPool::default());

    let dit_opts = combo_options(models, "diffusion_models");
    let te_opts = combo_options(models, "text_encoders");
    let vae_opts = combo_options(models, "vae");
    let lora_opts = combo_options(models, "loras");

    reg.register(LoadDiffusionModelNode {
        models_dir: models_dir.clone(),
        schema: NodeSchema {
            id: "anima.LoadDiffusionModel".into(),
            display_name: "Load Diffusion Model".into(),
            category: "loaders".into(),
            description: "Load an Anima / Cosmos-Predict2 DiT checkpoint (BF16/F16/MXFP8/NVFP4).".into(),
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
            description: "Stack a lazy LoRA patch onto an Anima model handle.".into(),
            inputs: vec![
                PortSchema {
                    name: "model".into(),
                    port_type: PortType::Model,
                    optional: false,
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
            ],
            outputs: vec![PortSchema {
                name: "model".into(),
                port_type: PortType::Model,
                optional: false,
                widget: None,
            }],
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
        models_dir,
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
            description: "Encode Danbooru tags and natural language prompt via Qwen3 + T5XXL IDs.".into(),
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
        device,
        dtype,
        pool,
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
                        options: vec!["dpmpp_2m".into(), "euler".into(), "heun".into()],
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
        schema: NodeSchema {
            id: "anima.VAEDecode".into(),
            display_name: "VAE Decode".into(),
            category: "latent".into(),
            description: "Decode 16-channel latent into RGB image with optional spatial tiling.".into(),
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

    reg
}
