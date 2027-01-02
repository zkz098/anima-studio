use std::collections::HashMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
use std::time::{SystemTime, UNIX_EPOCH};

use anima_core::{
    LatentTensor, NodeSchema, ServerEvent, TilingConfig, Value, WORKFLOW_PNG_KEY,
    embed_png_text_chunk, embed_webp_text_chunk,
};
use anima_tensor::{DType, Device, Tensor};
use anyhow::{Context, Result, bail};
use image::imageops::{self, FilterType};
use image::{ImageFormat, RgbImage};

use super::nodes::tensor_to_rgb_image;
use crate::registry::{ExecutionContext, NodeExecutor};

pub(super) enum SaveImageFormat {
    Png,
    WebP,
    Jpeg,
}

pub(super) struct PendingImageSave {
    pub(super) path: PathBuf,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) rgb: Arc<Vec<u8>>,
    pub(super) format: SaveImageFormat,
    pub(super) workflow_json: Option<String>,
}

struct AsyncImageSaver {
    tx: Mutex<mpsc::Sender<PendingImageSave>>,
    pending: Arc<(Mutex<usize>, Condvar)>,
}

static IMAGE_SAVER: OnceLock<AsyncImageSaver> = OnceLock::new();

fn image_saver() -> &'static AsyncImageSaver {
    IMAGE_SAVER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<PendingImageSave>();
        let pending = Arc::new((Mutex::new(0usize), Condvar::new()));
        let worker_pending = Arc::clone(&pending);
        let _ = std::thread::Builder::new()
            .name("anima-image-saver".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    if let Err(err) = write_pending_image_save(job) {
                        tracing::warn!(error = %err, "background image save failed");
                    }
                    let (lock, cvar) = &*worker_pending;
                    let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        cvar.notify_all();
                    }
                }
            });
        AsyncImageSaver {
            tx: Mutex::new(tx),
            pending,
        }
    })
}

fn write_pending_image_save(job: PendingImageSave) -> Result<()> {
    let raw = Arc::try_unwrap(job.rgb).unwrap_or_else(|arc| (*arc).clone());
    let rgb = RgbImage::from_raw(job.width, job.height, raw)
        .context("invalid RGB buffer size for background image save")?;
    let wf = job.workflow_json.as_deref();
    match job.format {
        SaveImageFormat::Jpeg => {
            rgb.save(&job.path)?;
        }
        SaveImageFormat::WebP => {
            let bytes = encode_webp_with_metadata(&rgb, wf)?;
            std::fs::write(&job.path, bytes)?;
        }
        SaveImageFormat::Png => {
            if let Ok(bytes) = encode_png_with_metadata(&rgb, wf) {
                std::fs::write(&job.path, bytes)?;
            } else {
                rgb.save(&job.path)?;
            }
        }
    }
    Ok(())
}

pub(super) fn enqueue_image_save(job: PendingImageSave) {
    let saver = image_saver();
    {
        let (lock, _) = &*saver.pending;
        let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
        *count += 1;
    }
    let send_res = saver.tx.lock().unwrap_or_else(|e| e.into_inner()).send(job);
    if let Err(mpsc::SendError(job)) = send_res {
        if let Err(err) = write_pending_image_save(job) {
            tracing::warn!(error = %err, "fallback synchronous image save failed");
        }
        let (lock, cvar) = &*saver.pending;
        let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
        *count = count.saturating_sub(1);
        if *count == 0 {
            cvar.notify_all();
        }
    }
}

/// Block until all background image encode/save tasks queued by `SaveImage` / `PreviewImage` finish.
pub fn flush_pending_image_saves() {
    if let Some(saver) = IMAGE_SAVER.get() {
        let (lock, cvar) = &*saver.pending;
        let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *count > 0 {
            count = cvar.wait(count).unwrap_or_else(|e| e.into_inner());
        }
    }
}

fn resolve_image_path(raw: &str) -> PathBuf {
    let direct = PathBuf::from(raw);
    if direct.exists() || direct.is_absolute() {
        return direct;
    }
    let in_output = Path::new("output").join(raw);
    if in_output.exists() {
        return in_output;
    }
    direct
}

fn sanitize_prefix(raw: &str) -> String {
    let filtered: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        .collect();
    if filtered.is_empty() {
        "anima".to_string()
    } else {
        filtered
    }
}

fn parse_latent_5d(t: &Tensor) -> Result<(Tensor, usize, usize, usize, usize)> {
    let t5 = match t.rank() {
        5 => t.clone(),
        4 => t.unsqueeze(2)?,
        r => bail!("expected latent rank 4 or 5, got {r}"),
    };
    let (b, c, frames, h, w) = t5.dims5()?;
    if frames != 1 {
        bail!("expected single-frame latent (T=1), got T={frames}");
    }
    Ok((t5, b, c, h, w))
}

fn resize_plane_2d(
    src: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
    nearest: bool,
) -> Vec<f32> {
    let mut dst = vec![0.0f32; dst_h * dst_w];
    if nearest {
        for y in 0..dst_h {
            let sy = ((y as f32 + 0.5) * src_h as f32 / dst_h as f32).floor() as usize;
            let sy = sy.min(src_h.saturating_sub(1));
            for x in 0..dst_w {
                let sx = ((x as f32 + 0.5) * src_w as f32 / dst_w as f32).floor() as usize;
                let sx = sx.min(src_w.saturating_sub(1));
                dst[y * dst_w + x] = src[sy * src_w + sx];
            }
        }
        return dst;
    }

    let scale_y = if dst_h > 1 {
        (src_h.saturating_sub(1)) as f32 / (dst_h - 1) as f32
    } else {
        0.0
    };
    let scale_x = if dst_w > 1 {
        (src_w.saturating_sub(1)) as f32 / (dst_w - 1) as f32
    } else {
        0.0
    };
    for y in 0..dst_h {
        let fy = y as f32 * scale_y;
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h.saturating_sub(1));
        let wy = fy - y0 as f32;
        for x in 0..dst_w {
            let fx = x as f32 * scale_x;
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w.saturating_sub(1));
            let wx = fx - x0 as f32;
            let v00 = src[y0 * src_w + x0];
            let v01 = src[y0 * src_w + x1];
            let v10 = src[y1 * src_w + x0];
            let v11 = src[y1 * src_w + x1];
            let top = v00 * (1.0 - wx) + v01 * wx;
            let bot = v10 * (1.0 - wx) + v11 * wx;
            dst[y * dst_w + x] = top * (1.0 - wy) + bot * wy;
        }
    }
    dst
}

fn resize_tensor_5d(t: &Tensor, dst_h: usize, dst_w: usize, nearest: bool) -> Result<Tensor> {
    let (t5, b, c, src_h, src_w) = parse_latent_5d(t)?;
    let data = t5
        .contiguous()?
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?;
    let src_plane = src_h * src_w;
    let dst_plane = dst_h * dst_w;
    let mut out = Vec::with_capacity(b * c * dst_plane);
    for idx in 0..(b * c) {
        let slice = &data[idx * src_plane..(idx + 1) * src_plane];
        out.extend(resize_plane_2d(slice, src_h, src_w, dst_h, dst_w, nearest));
    }
    Ok(Tensor::from_slice(
        &out,
        (b, c, 1, dst_h, dst_w),
        &Device::Cpu,
    )?)
}

fn box_blur_2d(data: &[f32], h: usize, w: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || h == 0 || w == 0 {
        return data.to_vec();
    }
    let mut tmp = vec![0.0f32; h * w];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius).min(w - 1);
            let mut sum = 0.0f32;
            for xi in x0..=x1 {
                sum += data[row + xi];
            }
            tmp[row + x] = sum / (x1 - x0 + 1) as f32;
        }
    }
    let mut out = vec![0.0f32; h * w];
    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius).min(h - 1);
        let count = (y1 - y0 + 1) as f32;
        for x in 0..w {
            let mut sum = 0.0f32;
            for yi in y0..=y1 {
                sum += tmp[yi * w + x];
            }
            out[y * w + x] = sum / count;
        }
    }
    out
}

pub(super) struct LoadImageNode {
    pub(super) schema: NodeSchema,
}

impl NodeExecutor for LoadImageNode {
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
        let raw_path = params
            .get("image_path")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .trim();
        if raw_path.is_empty() {
            bail!("LoadImage requires a non-empty image_path");
        }
        let path = resolve_image_path(raw_path);
        let rgba = image::open(&path)
            .with_context(|| format!("failed to open image {}", path.display()))?
            .to_rgba8();
        let (w, h) = rgba.dimensions();
        let (w_us, h_us) = (w as usize, h as usize);
        let mut rgb = Vec::with_capacity(w_us * h_us * 3);
        let mut mask = Vec::with_capacity(w_us * h_us);
        let mut has_alpha = false;
        for px in rgba.pixels() {
            rgb.push(f32::from(px[0]) / 255.0);
            rgb.push(f32::from(px[1]) / 255.0);
            rgb.push(f32::from(px[2]) / 255.0);
            if px[3] < 255 {
                has_alpha = true;
            }
            mask.push(1.0 - f32::from(px[3]) / 255.0);
        }
        if !has_alpha {
            mask.fill(1.0);
        }

        let img_t = Tensor::from_slice(&rgb, (1, h_us, w_us, 3), &Device::Cpu)?;
        let mask_t = Tensor::from_slice(&mask, (1, h_us, w_us), &Device::Cpu)?;
        Ok(HashMap::from([
            ("image".into(), Value::Image(Arc::new(img_t))),
            ("mask".into(), Value::Mask(Arc::new(mask_t))),
        ]))
    }
}

pub(super) struct VaeEncodeNode {
    pub(super) schema: NodeSchema,
}

impl NodeExecutor for VaeEncodeNode {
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
            _ => bail!("VAEEncode requires an Image input"),
        };
        let vae = match inputs.get("vae") {
            Some(Value::Vae(v)) => v,
            _ => bail!("VAEEncode requires a VAE input"),
        };
        let dims = image.dims();
        let (h, w) = match dims.len() {
            4 => (dims[1], dims[2]),
            3 => (dims[0], dims[1]),
            r => bail!("unexpected image rank {r}"),
        };
        let tiled = params
            .get("tiled")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let tiling = if tiled || h > 1536 || w > 1536 {
            Some(TilingConfig::default())
        } else {
            None
        };
        let raw_latent = vae.encode(image.as_ref(), tiling)?;
        let latent_fmt = anima_models::common::Wan21LatentFormat::default();
        let scaled = latent_fmt.process_in(&raw_latent)?;
        Ok(HashMap::from([(
            "latent".into(),
            Value::Latent(Arc::new(LatentTensor::new(scaled, 16, 8))),
        )]))
    }
}

pub(super) struct SetLatentNoiseMaskNode {
    pub(super) schema: NodeSchema,
}

impl NodeExecutor for SetLatentNoiseMaskNode {
    fn schema(&self) -> NodeSchema {
        self.schema.clone()
    }

    fn is_parallel_safe(&self) -> bool {
        true
    }

    fn execute(
        &self,
        _ctx: &ExecutionContext<'_>,
        inputs: &HashMap<String, Value>,
        params: &HashMap<String, serde_json::Value>,
    ) -> Result<HashMap<String, Value>> {
        let latent = match inputs.get("latent") {
            Some(Value::Latent(l)) => l,
            _ => bail!("SetLatentNoiseMask requires a Latent input"),
        };
        let mask_t = match inputs.get("mask") {
            Some(Value::Mask(m)) => m,
            _ => bail!("SetLatentNoiseMask requires a Mask input"),
        };
        let invert = params
            .get("invert")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let feather = params.get("feather").and_then(|v| v.as_u64()).unwrap_or(0) as usize;

        let (_t5, _b, _c, lh, lw) = parse_latent_5d(&latent.tensor)?;
        let (mh, mw) = match mask_t.rank() {
            3 => {
                let (_mb, h, w) = mask_t.dims3()?;
                (h, w)
            }
            2 => mask_t.dims2()?,
            r => bail!("expected mask rank 2 or 3, got {r}"),
        };
        let mask_2d = if mask_t.rank() == 3 {
            mask_t.narrow(0, 0, 1)?.squeeze(0)?
        } else {
            mask_t.as_ref().clone()
        };
        let raw = mask_2d
            .contiguous()?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        let mut resized = resize_plane_2d(&raw, mh, mw, lh, lw, false);
        if invert {
            for v in &mut resized {
                *v = 1.0 - *v;
            }
        }
        if feather > 0 {
            // Scale pixel-space feather hint softly into latent space (at least 1 cell).
            let radius = feather.div_ceil(8).max(1);
            resized = box_blur_2d(&resized, lh, lw, radius);
        }
        for v in &mut resized {
            *v = v.clamp(0.0, 1.0);
        }
        let mask_5d = Tensor::from_slice(&resized, (1, 1, 1, lh, lw), &Device::Cpu)?;
        let out = latent.as_ref().clone().with_noise_mask(mask_5d);
        Ok(HashMap::from([(
            "latent".into(),
            Value::Latent(Arc::new(out)),
        )]))
    }
}

pub(super) struct LatentUpscaleNode {
    pub(super) schema: NodeSchema,
}

impl NodeExecutor for LatentUpscaleNode {
    fn schema(&self) -> NodeSchema {
        self.schema.clone()
    }

    fn is_parallel_safe(&self) -> bool {
        true
    }

    fn execute(
        &self,
        _ctx: &ExecutionContext<'_>,
        inputs: &HashMap<String, Value>,
        params: &HashMap<String, serde_json::Value>,
    ) -> Result<HashMap<String, Value>> {
        let latent = match inputs.get("latent") {
            Some(Value::Latent(l)) => l,
            _ => bail!("LatentUpscale requires a Latent input"),
        };
        let method = params
            .get("upscale_method")
            .and_then(|v| v.as_str())
            .unwrap_or("bilinear");
        let scale_by = params
            .get("scale_by")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.5)
            .clamp(0.25, 4.0);
        let nearest = method.eq_ignore_ascii_case("nearest");
        let (_t5, _b, _c, lh, lw) = parse_latent_5d(&latent.tensor)?;
        let new_h = ((((lh as f64) * scale_by).round() as usize).max(2) / 2) * 2;
        let new_w = ((((lw as f64) * scale_by).round() as usize).max(2) / 2) * 2;
        let resized = resize_tensor_5d(&latent.tensor, new_h, new_w, nearest)?;
        let mut out = LatentTensor::new(resized, latent.channels, latent.downscale_factor);
        if let Some(mask) = &latent.noise_mask {
            out.noise_mask = Some(resize_tensor_5d(mask, new_h, new_w, nearest)?);
        }
        Ok(HashMap::from([(
            "latent".into(),
            Value::Latent(Arc::new(out)),
        )]))
    }
}

pub(super) struct ImageUpscaleNode {
    pub(super) schema: NodeSchema,
}

impl NodeExecutor for ImageUpscaleNode {
    fn schema(&self) -> NodeSchema {
        self.schema.clone()
    }

    fn is_parallel_safe(&self) -> bool {
        true
    }

    fn execute(
        &self,
        _ctx: &ExecutionContext<'_>,
        inputs: &HashMap<String, Value>,
        params: &HashMap<String, serde_json::Value>,
    ) -> Result<HashMap<String, Value>> {
        let image = match inputs.get("image") {
            Some(Value::Image(img)) => img,
            _ => bail!("ImageUpscale requires an Image input"),
        };
        let method = params
            .get("upscale_method")
            .and_then(|v| v.as_str())
            .unwrap_or("lanczos3");
        let scale_by = params
            .get("scale_by")
            .and_then(|v| v.as_f64())
            .unwrap_or(2.0)
            .clamp(0.25, 4.0);
        let filter = match method.to_ascii_lowercase().as_str() {
            "nearest" => FilterType::Nearest,
            "bilinear" | "triangle" => FilterType::Triangle,
            _ => FilterType::Lanczos3,
        };
        let dims = image.dims();
        let (batch, h, w) = match dims.len() {
            4 => (dims[0], dims[1], dims[2]),
            3 => (1, dims[0], dims[1]),
            r => bail!("unexpected image rank {r}"),
        };
        let new_h = ((h as f64) * scale_by).round().max(1.0) as u32;
        let new_w = ((w as f64) * scale_by).round().max(1.0) as u32;
        let mut bytes = Vec::with_capacity(batch * new_h as usize * new_w as usize * 3);
        for b in 0..batch {
            let slice = if dims.len() == 4 {
                image.narrow(0, b, 1)?
            } else {
                image.as_ref().clone()
            };
            let rgb = tensor_to_rgb_image(&slice)?;
            let resized = imageops::resize(&rgb, new_w, new_h, filter);
            bytes.extend_from_slice(resized.as_raw());
        }
        let out = Tensor::from_slice(
            &bytes,
            (batch, new_h as usize, new_w as usize, 3),
            &Device::Cpu,
        )?;
        Ok(HashMap::from([(
            "image".into(),
            Value::Image(Arc::new(out)),
        )]))
    }
}

pub(super) struct SaveImageNode {
    pub(super) schema: NodeSchema,
}

pub(super) fn encode_png_with_metadata(
    rgb: &RgbImage,
    workflow_json: Option<&str>,
) -> Result<Vec<u8>> {
    let mut buf = Cursor::new(Vec::new());
    rgb.write_to(&mut buf, ImageFormat::Png)?;
    let bytes = buf.into_inner();
    if let Some(wf) = workflow_json {
        return embed_png_text_chunk(&bytes, WORKFLOW_PNG_KEY, wf);
    }
    Ok(bytes)
}

pub(super) fn encode_webp_with_metadata(
    rgb: &RgbImage,
    workflow_json: Option<&str>,
) -> Result<Vec<u8>> {
    let mut buf = Cursor::new(Vec::new());
    rgb.write_to(&mut buf, ImageFormat::WebP)?;
    let bytes = buf.into_inner();
    if let Some(wf) = workflow_json {
        return embed_webp_text_chunk(&bytes, WORKFLOW_PNG_KEY, wf);
    }
    Ok(bytes)
}

impl NodeExecutor for SaveImageNode {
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
        params: &HashMap<String, serde_json::Value>,
    ) -> Result<HashMap<String, Value>> {
        let image = match inputs.get("image") {
            Some(Value::Image(img)) => img,
            _ => bail!("SaveImage requires an Image input"),
        };
        let prefix = sanitize_prefix(
            params
                .get("filename_prefix")
                .and_then(|v| v.as_str())
                .unwrap_or("anima"),
        );
        let format = params
            .get("format")
            .and_then(|v| v.as_str())
            .unwrap_or("png");
        let embed_workflow = params
            .get("embed_workflow")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let is_jpeg = format.eq_ignore_ascii_case("jpeg") || format.eq_ignore_ascii_case("jpg");
        let is_webp = format.eq_ignore_ascii_case("webp");
        let (ext, save_fmt) = if is_jpeg {
            ("jpg", SaveImageFormat::Jpeg)
        } else if is_webp {
            ("webp", SaveImageFormat::WebP)
        } else {
            ("png", SaveImageFormat::Png)
        };
        let stamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let out_dir = PathBuf::from("output");
        let _ = std::fs::create_dir_all(&out_dir);

        let batch = if image.rank() == 4 {
            image.dims()[0]
        } else {
            1
        };
        let workflow_json = if embed_workflow {
            ctx.workflow_json.map(str::to_string)
        } else {
            None
        };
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
            let out_path = out_dir.join(format!("{prefix}_{stamp_ms}_{b}.{ext}"));
            enqueue_image_save(PendingImageSave {
                path: out_path,
                width,
                height,
                rgb: raw,
                format: match save_fmt {
                    SaveImageFormat::Png => SaveImageFormat::Png,
                    SaveImageFormat::WebP => SaveImageFormat::WebP,
                    SaveImageFormat::Jpeg => SaveImageFormat::Jpeg,
                },
                workflow_json: workflow_json.clone(),
            });
        }
        Ok(HashMap::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtin_nodes::image_schemas::register_image_and_latent_nodes;
    use crate::registry::NodeRegistry;
    use anima_core::extract_png_text_chunk;
    use tokio_util::sync::CancellationToken;

    fn dummy_ctx<'a>(
        cancel: &'a CancellationToken,
        emit: &'a (dyn Fn(ServerEvent) + Send + Sync),
    ) -> ExecutionContext<'a> {
        ExecutionContext {
            job_id: "test-job",
            node_id: "n1",
            workflow_json: Some(r#"{"nodes":[],"edges":[]}"#),
            cancel,
            emit,
        }
    }

    #[test]
    fn load_image_and_set_mask_and_upscale_roundtrip() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("anima_node_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let img_path = dir.join("sample.png");
        let mut rgba = image::RgbaImage::new(16, 16);
        for (x, y, px) in rgba.enumerate_pixels_mut() {
            let alpha = if x < 8 { 0 } else { 255 };
            *px = image::Rgba([(x * 16) as u8, (y * 16) as u8, 128, alpha]);
        }
        rgba.save(&img_path)?;

        let cancel = CancellationToken::new();
        let emit = |_: ServerEvent| {};
        let ctx = dummy_ctx(&cancel, &emit);
        let mut reg = NodeRegistry::new();
        register_image_and_latent_nodes(&mut reg);

        let load_out = reg.get("anima.LoadImage").expect("LoadImage").execute(
            &ctx,
            &HashMap::new(),
            &HashMap::from([("image_path".into(), serde_json::json!(img_path))]),
        )?;
        let mask = load_out.get("mask").expect("mask");
        let image_val = load_out.get("image").expect("image");

        let lat = Tensor::zeros((1, 16, 1, 2, 2), DType::F32, &Device::Cpu)?;
        let mask_out = reg
            .get("anima.SetLatentNoiseMask")
            .expect("SetLatentNoiseMask")
            .execute(
                &ctx,
                &HashMap::from([
                    (
                        "latent".into(),
                        Value::Latent(Arc::new(LatentTensor::new(lat, 16, 8))),
                    ),
                    ("mask".into(), mask.clone()),
                ]),
                &HashMap::from([("invert".into(), serde_json::json!(false))]),
            )?;
        let masked_lat = match mask_out.get("latent") {
            Some(Value::Latent(l)) => l,
            _ => bail!("expected latent"),
        };
        assert!(masked_lat.noise_mask.is_some());

        let up_lat = reg
            .get("anima.LatentUpscale")
            .expect("LatentUpscale")
            .execute(
                &ctx,
                &HashMap::from([("latent".into(), Value::Latent(Arc::clone(masked_lat)))]),
                &HashMap::from([
                    ("scale_by".into(), serde_json::json!(2.0)),
                    ("upscale_method".into(), serde_json::json!("bilinear")),
                ]),
            )?;
        if let Some(Value::Latent(l)) = up_lat.get("latent") {
            assert_eq!(l.tensor.dims(), &[1, 16, 1, 4, 4]);
            assert_eq!(
                l.noise_mask.as_ref().expect("mask").dims(),
                &[1, 1, 1, 4, 4]
            );
        } else {
            bail!("expected latent output");
        }

        let up_img = reg
            .get("anima.ImageUpscale")
            .expect("ImageUpscale")
            .execute(
                &ctx,
                &HashMap::from([("image".into(), image_val.clone())]),
                &HashMap::from([
                    ("scale_by".into(), serde_json::json!(2.0)),
                    ("upscale_method".into(), serde_json::json!("nearest")),
                ]),
            )?;
        if let Some(Value::Image(i)) = up_img.get("image") {
            assert_eq!(i.dims(), &[1, 32, 32, 3]);
        } else {
            bail!("expected image output");
        }

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn encode_png_with_metadata_roundtrips_workflow() -> Result<()> {
        let mut rgb = RgbImage::new(2, 2);
        rgb.put_pixel(0, 0, image::Rgb([10, 20, 30]));
        let wf = r#"{"nodes":[],"edges":[]}"#;
        let bytes = encode_png_with_metadata(&rgb, Some(wf))?;
        assert_eq!(
            extract_png_text_chunk(&bytes, WORKFLOW_PNG_KEY).as_deref(),
            Some(wf)
        );
        Ok(())
    }

    #[test]
    fn encode_webp_with_metadata_roundtrips_workflow_and_pixels() -> Result<()> {
        let mut rgb = RgbImage::new(4, 3);
        for (x, y, px) in rgb.enumerate_pixels_mut() {
            *px = image::Rgb([(x * 60) as u8, (y * 80) as u8, 123]);
        }
        let wf = r#"{"nodes":[{"id":"n1"}],"edges":[]}"#;
        let bytes = encode_webp_with_metadata(&rgb, Some(wf))?;
        assert_eq!(
            anima_core::extract_workflow_from_image_bytes(&bytes).as_deref(),
            Some(wf)
        );
        let decoded = image::load_from_memory(&bytes)?.to_rgb8();
        assert_eq!(decoded.dimensions(), rgb.dimensions());
        assert_eq!(decoded.as_raw(), rgb.as_raw());
        Ok(())
    }
}
