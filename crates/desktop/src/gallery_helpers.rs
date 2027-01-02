use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use anima_core::WorkflowGraph;
use egui::{ColorImage, CornerRadius, Stroke, Ui};
use image::imageops::FilterType;

use crate::i18n::{Language, tr};
use crate::theme::Palette;
use crate::workflow_io;

#[derive(Debug, Clone)]
pub struct GalleryItem {
    pub path: PathBuf,
    pub filename: String,
    pub width: u32,
    pub height: u32,
    pub size_bytes: u64,
    pub modified_secs: u64,
    pub has_workflow: bool,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct WorkflowMetaSummary {
    pub(crate) prompt: Option<String>,
    pub(crate) negative_prompt: Option<String>,
    pub(crate) model: Option<String>,
    pub(crate) sampler: Option<String>,
    pub(crate) steps: Option<i64>,
    pub(crate) cfg: Option<f64>,
    pub(crate) seed: Option<i64>,
}

fn normalized_ext(path: &Path) -> Option<String> {
    path.extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
}

fn is_jpeg_ext(ext: &str) -> bool {
    matches!(ext, "jpg" | "jpeg")
}

pub(crate) fn save_image_to_path(src: &Path, dst: &Path) -> Result<PathBuf, String> {
    let src_ext = normalized_ext(src).unwrap_or_else(|| "png".to_string());
    let target = if dst.extension().is_none() {
        dst.with_extension(&src_ext)
    } else {
        dst.to_path_buf()
    };

    if let Some(parent) = target.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|err| err.to_string())?;
    }

    if target.exists() {
        let same_file = match (std::fs::canonicalize(src), std::fs::canonicalize(&target)) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        };
        if same_file {
            return Ok(target);
        }
    }

    let dst_ext = normalized_ext(&target).unwrap_or_default();
    let same_format = dst_ext == src_ext
        || (is_jpeg_ext(&src_ext) && is_jpeg_ext(&dst_ext))
        || !matches!(dst_ext.as_str(), "png" | "jpg" | "jpeg" | "webp");

    if same_format {
        std::fs::copy(src, &target).map_err(|err| err.to_string())?;
    } else {
        let img = image::open(src).map_err(|err| err.to_string())?;
        if is_jpeg_ext(&dst_ext) {
            img.to_rgb8().save(&target).map_err(|err| err.to_string())?;
        } else {
            img.save(&target).map_err(|err| err.to_string())?;
        }
    }
    Ok(target)
}

pub(crate) fn prompt_save_image_as(src: &Path) -> Option<Result<PathBuf, String>> {
    let picked = crate::file_dialog::save_file(
        &src.to_string_lossy(),
        "Image",
        &["png", "webp", "jpg", "jpeg"],
    )?;
    Some(save_image_to_path(src, Path::new(&picked)))
}

pub(crate) fn render_workflow_summary_card(
    ui: &mut Ui,
    meta: &WorkflowMetaSummary,
    p: &Palette,
    lang: Language,
) {
    let has_any = meta.prompt.is_some()
        || meta.model.is_some()
        || meta.seed.is_some()
        || meta.steps.is_some();
    if !has_any {
        return;
    }
    let frame = egui::Frame::new()
        .fill(p.surface_recessed)
        .stroke(Stroke::new(1.0, p.border_subtle))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::same(8));
    frame.show(ui, |ui| {
        ui.label(
            egui::RichText::new(tr("Generation Parameters", lang))
                .strong()
                .size(11.5)
                .color(p.text_secondary),
        );
        let mut chips = Vec::new();
        if let Some(m) = &meta.model {
            chips.push(format!("Model: {m}"));
        }
        if let Some(s) = &meta.sampler {
            chips.push(format!("Sampler: {s}"));
        }
        if let Some(st) = meta.steps {
            chips.push(format!("Steps: {st}"));
        }
        if let Some(cfg) = meta.cfg {
            chips.push(format!("CFG: {cfg:.1}"));
        }
        if let Some(seed) = meta.seed {
            chips.push(format!("Seed: {seed}"));
        }
        if !chips.is_empty() {
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new(chips.join(" · "))
                    .size(11.0)
                    .color(p.text_muted),
            );
        }
        if let Some(prompt) = &meta.prompt {
            ui.add_space(4.0);
            ui.label(egui::RichText::new(prompt).size(11.5).color(p.text_primary));
        }
        if let Some(neg) = &meta.negative_prompt
            && !neg.trim().is_empty()
        {
            ui.add_space(3.0);
            ui.label(
                egui::RichText::new(format!("Negative: {neg}"))
                    .size(11.0)
                    .color(p.text_muted),
            );
        }
    });
}

pub(crate) fn extract_workflow_summary(wf: &WorkflowGraph) -> WorkflowMetaSummary {
    let mut out = WorkflowMetaSummary::default();
    for node in &wf.nodes {
        if out.prompt.is_none()
            && let Some(val) = node
                .params
                .get("prompt")
                .or_else(|| node.params.get("text"))
                .and_then(|v| v.as_str())
            && !val.trim().is_empty()
        {
            out.prompt = Some(val.trim().to_string());
        }
        if out.negative_prompt.is_none()
            && let Some(val) = node.params.get("negative_prompt").and_then(|v| v.as_str())
            && !val.trim().is_empty()
        {
            out.negative_prompt = Some(val.trim().to_string());
        }
        if out.model.is_none()
            && let Some(val) = node
                .params
                .get("model_name")
                .or_else(|| node.params.get("checkpoint"))
                .and_then(|v| v.as_str())
            && !val.trim().is_empty()
        {
            out.model = Some(val.trim().to_string());
        }
        if out.sampler.is_none()
            && let Some(val) = node
                .params
                .get("sampler_name")
                .or_else(|| node.params.get("sampler"))
                .and_then(|v| v.as_str())
            && !val.trim().is_empty()
        {
            out.sampler = Some(val.trim().to_string());
        }
        if out.steps.is_none() {
            out.steps = node.params.get("steps").and_then(|v| v.as_i64());
        }
        if out.cfg.is_none() {
            out.cfg = node.params.get("cfg").and_then(|v| v.as_f64());
        }
        if out.seed.is_none() {
            out.seed = node.params.get("seed").and_then(|v| v.as_i64());
        }
    }
    out
}

pub(crate) fn decode_thumb_image(path: &Path) -> Option<ColorImage> {
    let img = image::open(path).ok()?;
    let thumb = img.resize(220, 220, FilterType::Triangle).to_rgba8();
    let size = [thumb.width() as usize, thumb.height() as usize];
    Some(ColorImage::from_rgba_unmultiplied(size, thumb.as_raw()))
}

pub(crate) fn reveal_in_file_manager(path: &Path) {
    let abs = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    #[cfg(target_os = "windows")]
    {
        let _ = std::process::Command::new("explorer")
            .arg(format!("/select,{}", abs.display()))
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open")
            .arg("-R")
            .arg(&abs)
            .spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let target = abs.parent().unwrap_or(&abs);
        let _ = std::process::Command::new("xdg-open").arg(target).spawn();
    }
}

pub(crate) fn scan_output_dir(dir: &Path) -> Vec<GalleryItem> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut items: Vec<GalleryItem> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let ext = normalized_ext(&path).unwrap_or_default();
            if !matches!(ext.as_str(), "png" | "webp" | "jpg" | "jpeg") || !path.is_file() {
                return None;
            }
            let meta = entry.metadata().ok()?;
            let modified_secs = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let (width, height) = image::image_dimensions(&path).unwrap_or((0, 0));
            let filename = path
                .file_name()
                .and_then(|n| n.to_str())
                .map(str::to_string)
                .unwrap_or_default();
            let has_workflow = workflow_io::has_embedded_workflow(&path);
            Some(GalleryItem {
                path,
                filename,
                width,
                height,
                size_bytes: meta.len(),
                modified_secs,
                has_workflow,
            })
        })
        .collect();
    items.sort_by(|a, b| {
        b.modified_secs
            .cmp(&a.modified_secs)
            .then_with(|| a.filename.cmp(&b.filename))
    });
    items
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgba};
    use uuid::Uuid;

    fn make_temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("anima-gallery-{label}-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_sample_rgba_png(path: &Path) -> Vec<u8> {
        let img = ImageBuffer::from_fn(4, 4, |x, y| {
            Rgba([(x * 60) as u8, (y * 60) as u8, ((x + y) * 30) as u8, 200])
        });
        img.save(path).unwrap();
        std::fs::read(path).unwrap()
    }

    #[test]
    fn save_image_same_ext_preserves_exact_bytes() {
        let dir = make_temp_dir("same-ext");
        let src = dir.join("src.png");
        let dst = dir.join("nested").join("copy.png");
        let original = write_sample_rgba_png(&src);

        let saved = save_image_to_path(&src, &dst).unwrap();
        assert_eq!(saved, dst);
        assert_eq!(std::fs::read(&saved).unwrap(), original);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_image_missing_ext_appends_source_ext() {
        let dir = make_temp_dir("missing-ext");
        let src = dir.join("src.png");
        let dst = dir.join("exported");
        let original = write_sample_rgba_png(&src);

        let saved = save_image_to_path(&src, &dst).unwrap();
        assert_eq!(saved, dir.join("exported.png"));
        assert_eq!(std::fs::read(&saved).unwrap(), original);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_image_same_path_does_not_truncate() {
        let dir = make_temp_dir("same-path");
        let src = dir.join("src.png");
        let original = write_sample_rgba_png(&src);

        let saved = save_image_to_path(&src, &src).unwrap();
        assert_eq!(saved, src);
        assert_eq!(std::fs::read(&src).unwrap(), original);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_image_cross_format_rgba_png_to_jpg_succeeds() {
        let dir = make_temp_dir("png-to-jpg");
        let src = dir.join("src.png");
        let dst = dir.join("converted.jpg");
        let _ = write_sample_rgba_png(&src);

        let saved = save_image_to_path(&src, &dst).unwrap();
        assert_eq!(saved, dst);
        let dims = image::image_dimensions(&saved).unwrap();
        assert_eq!(dims, (4, 4));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
