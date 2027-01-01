use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver};
use std::time::Instant;

use anima_models::common::{
    ImageQualityReport, LpipsAlexNet, evaluate_image_pair, rgb_u8_to_nchw_f32,
};
use anyhow::{Context, Result};
use candle_core::Device;
use egui::{ColorImage, TextureHandle, TextureOptions, Ui};

use crate::i18n::{Language, tr, tr_fmt};

pub type PreviewRgb = (String, Arc<Vec<u8>>, usize, usize);

#[derive(Debug, Clone)]
pub enum ImageSource {
    File(PathBuf),
    Memory {
        label: String,
        rgb: Arc<Vec<u8>>,
        width: usize,
        height: usize,
    },
}

impl ImageSource {
    fn label(&self) -> String {
        match self {
            ImageSource::File(p) => p
                .file_name()
                .and_then(|n| n.to_str())
                .map(str::to_string)
                .unwrap_or_else(|| p.display().to_string()),
            ImageSource::Memory { label, .. } => label.clone(),
        }
    }
}

pub struct QualityEvalRow {
    pub label: String,
    pub report: ImageQualityReport,
    pub elapsed_ms: f32,
    pub cand_rgb: Arc<Vec<u8>>,
    pub width: usize,
    pub height: usize,
}

enum QualityEvent {
    Finished {
        ref_rgb: Arc<Vec<u8>>,
        ref_w: usize,
        ref_h: usize,
        rows: Vec<QualityEvalRow>,
        device_label: String,
        used_lpips: bool,
    },
    Failed(String),
}

pub struct QualityPanelState {
    ref_path: String,
    ref_memory: Option<ImageSource>,
    cand_input: String,
    candidates: Vec<ImageSource>,
    lpips_path: String,
    force_cpu: bool,
    is_running: bool,
    event_rx: Option<Receiver<QualityEvent>>,
    last_error: Option<String>,
    rows: Vec<QualityEvalRow>,
    selected_row: usize,
    device_label: String,
    used_lpips: bool,
    ref_rgb: Option<(Arc<Vec<u8>>, usize, usize)>,
    diff_gain: f32,
    last_diff_key: Option<(usize, u32)>,
    ref_tex: Option<TextureHandle>,
    cand_tex: Option<TextureHandle>,
    diff_tex: Option<TextureHandle>,
    discovered_images: Vec<PathBuf>,
}

impl QualityPanelState {
    pub fn new(models_dir: &Path) -> Self {
        let lpips_default = models_dir.join("lpips_alex.safetensors");
        let lpips_path = if lpips_default.exists() {
            lpips_default.to_string_lossy().to_string()
        } else {
            String::new()
        };
        let discovered_images = scan_image_files();
        let ref_path = discovered_images
            .first()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default();
        Self {
            ref_path,
            ref_memory: None,
            cand_input: String::new(),
            candidates: Vec::new(),
            lpips_path,
            force_cpu: false,
            is_running: false,
            event_rx: None,
            last_error: None,
            rows: Vec::new(),
            selected_row: 0,
            device_label: String::new(),
            used_lpips: false,
            ref_rgb: None,
            diff_gain: 8.0,
            last_diff_key: None,
            ref_tex: None,
            cand_tex: None,
            diff_tex: None,
            discovered_images,
        }
    }

    pub fn set_models_dir(&mut self, models_dir: &Path) {
        let lpips_default = models_dir.join("lpips_alex.safetensors");
        if self.lpips_path.trim().is_empty() || self.lpips_path.ends_with("lpips_alex.safetensors")
        {
            self.lpips_path = if lpips_default.exists() {
                lpips_default.to_string_lossy().to_string()
            } else {
                String::new()
            };
        }
    }

    pub fn poll(&mut self, ctx: &egui::Context) {
        let mut done = false;
        let mut finished = false;
        if let Some(rx) = &self.event_rx {
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    QualityEvent::Finished {
                        ref_rgb,
                        ref_w,
                        ref_h,
                        rows,
                        device_label,
                        used_lpips,
                    } => {
                        self.ref_rgb = Some((ref_rgb, ref_w, ref_h));
                        self.rows = rows;
                        self.selected_row = 0;
                        self.device_label = device_label;
                        self.used_lpips = used_lpips;
                        self.last_diff_key = None;
                        self.ref_tex = None;
                        self.cand_tex = None;
                        self.diff_tex = None;
                        self.last_error = None;
                        self.is_running = false;
                        done = true;
                        finished = true;
                    }
                    QualityEvent::Failed(msg) => {
                        self.last_error = Some(msg);
                        self.is_running = false;
                        done = true;
                    }
                }
            }
        }
        if done {
            self.event_rx = None;
        }
        if finished {
            self.ensure_textures(ctx);
        }
    }

    pub fn start_eval(&mut self, ctx: egui::Context) {
        let reference = if let Some(mem) = &self.ref_memory {
            mem.clone()
        } else if !self.ref_path.trim().is_empty() {
            ImageSource::File(PathBuf::from(self.ref_path.trim()))
        } else {
            self.last_error = Some("Reference image is required".to_string());
            return;
        };
        if self.candidates.is_empty() {
            self.last_error = Some("Add at least one candidate image".to_string());
            return;
        }
        let candidates = self.candidates.clone();
        let lpips_path = self.lpips_path.trim().to_string();
        let force_cpu = self.force_cpu;
        let (tx, rx) = mpsc::channel::<QualityEvent>();

        self.is_running = true;
        self.last_error = None;
        self.event_rx = Some(rx);

        let spawn_res = std::thread::Builder::new()
            .name("anima-quality-worker".into())
            .spawn(move || {
                run_quality_worker(reference, candidates, lpips_path, force_cpu, tx, ctx);
            });
        if let Err(err) = spawn_res {
            self.is_running = false;
            self.event_rx = None;
            self.last_error = Some(err.to_string());
        }
    }

    pub fn set_reference_file(&mut self, path: PathBuf) {
        let full = path.to_string_lossy().to_string();
        self.ref_memory = None;
        self.ref_path = full;
        if !self.discovered_images.iter().any(|p| p == &path) {
            self.discovered_images.push(path);
        }
    }

    pub fn add_candidate_file(&mut self, path: PathBuf) {
        let exists = self
            .candidates
            .iter()
            .any(|c| matches!(c, ImageSource::File(p) if p == &path));
        if !exists {
            self.candidates.push(ImageSource::File(path));
        }
    }

    pub fn ui(&mut self, ui: &mut Ui, latest_preview: Option<&PreviewRgb>, lang: Language) {
        egui::ScrollArea::vertical()
            .id_salt("quality-panel-scroll")
            .show(ui, |ui| {
                ui.heading(tr("Image Quality Inspection", lang));
                ui.add_space(4.0);
                self.render_reference_selector(ui, latest_preview, lang);
                ui.add_space(6.0);
                self.render_candidate_manager(ui, latest_preview, lang);
                ui.add_space(6.0);
                self.render_eval_controls(ui, lang);
                if let Some(err) = &self.last_error {
                    ui.add_space(4.0);
                    ui.colored_label(egui::Color32::from_rgb(0xef, 0x44, 0x44), err);
                }
                if !self.rows.is_empty() {
                    ui.add_space(10.0);
                    ui.separator();
                    self.render_results_table(ui, lang);
                    ui.add_space(8.0);
                    self.ensure_textures(ui.ctx());
                    self.render_visual_compare(ui, lang);
                }
            });
    }

    fn render_reference_selector(
        &mut self,
        ui: &mut Ui,
        latest_preview: Option<&PreviewRgb>,
        lang: Language,
    ) {
        ui.horizontal_wrapped(|ui| {
            ui.label(tr("Reference:", lang));
            let combo_text = if let Some(mem) = &self.ref_memory {
                mem.label()
            } else {
                Path::new(&self.ref_path)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(tr("Select image", lang))
                    .to_string()
            };
            egui::ComboBox::from_id_salt("quality-ref-combo")
                .width(240.0)
                .selected_text(combo_text)
                .show_ui(ui, |ui| {
                    for p in &self.discovered_images {
                        let full = p.to_string_lossy().to_string();
                        let label = p.display().to_string();
                        if ui
                            .selectable_value(&mut self.ref_path, full, label)
                            .changed()
                        {
                            self.ref_memory = None;
                        }
                    }
                });
            let edit = ui.add(
                egui::TextEdit::singleline(&mut self.ref_path)
                    .desired_width(300.0)
                    .hint_text(tr("Path to reference PNG/JPG", lang)),
            );
            if edit.changed() {
                self.ref_memory = None;
            }
            if ui.button(tr("Browse...", lang)).clicked()
                && let Some(p) = crate::file_dialog::pick_file(
                    &self.ref_path,
                    "Images",
                    &["png", "jpg", "jpeg", "webp"],
                )
            {
                self.ref_path = p;
                self.ref_memory = None;
            }
            if let Some((label, rgb, w, h)) = latest_preview
                && ui.button(tr("Use Workflow Preview", lang)).clicked()
            {
                self.ref_memory = Some(ImageSource::Memory {
                    label: label.clone(),
                    rgb: Arc::clone(rgb),
                    width: *w,
                    height: *h,
                });
            }
        });
    }

    fn render_candidate_manager(
        &mut self,
        ui: &mut Ui,
        latest_preview: Option<&PreviewRgb>,
        lang: Language,
    ) {
        ui.horizontal_wrapped(|ui| {
            ui.label(tr("Candidate:", lang));
            egui::ComboBox::from_id_salt("quality-cand-combo")
                .width(240.0)
                .selected_text(
                    Path::new(&self.cand_input)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or(tr("Select image", lang)),
                )
                .show_ui(ui, |ui| {
                    for p in &self.discovered_images {
                        let full = p.to_string_lossy().to_string();
                        ui.selectable_value(&mut self.cand_input, full, p.display().to_string());
                    }
                });
            ui.add(
                egui::TextEdit::singleline(&mut self.cand_input)
                    .desired_width(260.0)
                    .hint_text(tr("Path to candidate PNG/JPG", lang)),
            );
            if ui.button(tr("Browse...", lang)).clicked()
                && let Some(p) = crate::file_dialog::pick_file(
                    &self.cand_input,
                    "Images",
                    &["png", "jpg", "jpeg", "webp"],
                )
            {
                self.cand_input = p;
            }
            if ui.button(tr("Add Candidate", lang)).clicked() {
                let p = self.cand_input.trim();
                if !p.is_empty() {
                    self.candidates.push(ImageSource::File(PathBuf::from(p)));
                }
            }
            if let Some((label, rgb, w, h)) = latest_preview
                && ui.button(tr("Add Workflow Preview", lang)).clicked()
            {
                self.candidates.push(ImageSource::Memory {
                    label: label.clone(),
                    rgb: Arc::clone(rgb),
                    width: *w,
                    height: *h,
                });
            }
            if ui.button(tr("Clear", lang)).clicked() {
                self.candidates.clear();
            }
        });

        self.render_candidate_chips(ui);
    }

    fn render_candidate_chips(&mut self, ui: &mut Ui) {
        if self.candidates.is_empty() {
            return;
        }
        let mut remove_idx = None;
        ui.horizontal_wrapped(|ui| {
            for (i, c) in self.candidates.iter().enumerate() {
                if ui.small_button(format!("{} ×", c.label())).clicked() {
                    remove_idx = Some(i);
                }
            }
        });
        if let Some(i) = remove_idx {
            self.candidates.remove(i);
        }
    }

    fn render_eval_controls(&mut self, ui: &mut Ui, lang: Language) {
        ui.horizontal_wrapped(|ui| {
            ui.label(tr("LPIPS weights:", lang));
            ui.add(
                egui::TextEdit::singleline(&mut self.lpips_path)
                    .desired_width(340.0)
                    .hint_text(tr("Optional lpips_alex.safetensors", lang)),
            );
            if ui.button(tr("Browse...", lang)).clicked()
                && let Some(p) =
                    crate::file_dialog::pick_file(&self.lpips_path, "Safetensors", &["safetensors"])
            {
                self.lpips_path = p;
            }
            ui.checkbox(&mut self.force_cpu, tr("Force CPU", lang));
            let eval_btn =
                ui.add_enabled(!self.is_running, egui::Button::new(tr("Evaluate", lang)));
            if eval_btn.clicked() {
                self.start_eval(ui.ctx().clone());
            }
            if ui.button(tr("Rescan Images", lang)).clicked() {
                self.discovered_images = scan_image_files();
            }
            if self.is_running {
                ui.spinner();
            }
        });
    }

    fn render_results_table(&mut self, ui: &mut Ui, lang: Language) {
        let lpips_state = if self.used_lpips { "on" } else { "off" };
        ui.small(tr_fmt(
            "Device: {} · LPIPS: {}",
            lang,
            &[&self.device_label, &lpips_state],
        ));
        ui.add_space(4.0);
        egui::Grid::new("quality-results-grid")
            .striped(true)
            .num_columns(7)
            .spacing([14.0, 4.0])
            .show(ui, |ui| {
                ui.strong(tr("Candidate", lang));
                ui.strong("PSNR (dB)");
                ui.strong("SSIM");
                ui.strong("MAE (/255)");
                ui.strong("MSE");
                ui.strong("LPIPS");
                ui.strong(tr("Time (ms)", lang));
                ui.end_row();
                for (idx, row) in self.rows.iter().enumerate() {
                    let selected = idx == self.selected_row;
                    if ui.selectable_label(selected, &row.label).clicked() {
                        self.selected_row = idx;
                        self.last_diff_key = None;
                        self.cand_tex = None;
                    }
                    let psnr = if row.report.psnr_db.is_infinite() {
                        "inf".to_string()
                    } else {
                        format!("{:.2}", row.report.psnr_db)
                    };
                    let lpips = row
                        .report
                        .lpips
                        .map(|v| format!("{v:.5}"))
                        .unwrap_or_else(|| "-".into());
                    ui.monospace(psnr);
                    ui.monospace(format!("{:.5}", row.report.ssim));
                    ui.monospace(format!("{:.2}", row.report.mae_255));
                    ui.monospace(format!("{:.6}", row.report.mse));
                    ui.monospace(lpips);
                    ui.monospace(format!("{:.1}", row.elapsed_ms));
                    ui.end_row();
                }
            });
    }

    fn ensure_textures(&mut self, ctx: &egui::Context) {
        let Some((ref_rgb, ref_w, ref_h)) = &self.ref_rgb else {
            return;
        };
        if self.ref_tex.is_none() {
            let img = rgb_to_color_image(ref_rgb, *ref_w, *ref_h);
            self.ref_tex = Some(ctx.load_texture("quality-ref", img, TextureOptions::LINEAR));
        }
        let Some(row) = self.rows.get(self.selected_row) else {
            return;
        };
        if self.cand_tex.is_none() {
            let img = rgb_to_color_image(&row.cand_rgb, row.width, row.height);
            self.cand_tex = Some(ctx.load_texture("quality-cand", img, TextureOptions::LINEAR));
        }
        let gain_key = (self.diff_gain * 10.0).round() as u32;
        if self.last_diff_key != Some((self.selected_row, gain_key))
            && row.width == *ref_w
            && row.height == *ref_h
        {
            let diff = compute_diff_heatmap(ref_rgb, &row.cand_rgb, *ref_w, *ref_h, self.diff_gain);
            self.diff_tex = Some(ctx.load_texture("quality-diff", diff, TextureOptions::LINEAR));
            self.last_diff_key = Some((self.selected_row, gain_key));
        }
    }

    fn render_visual_compare(&mut self, ui: &mut Ui, lang: Language) {
        ui.horizontal(|ui| {
            ui.label(tr("Diff Gain:", lang));
            if ui
                .add(egui::Slider::new(&mut self.diff_gain, 1.0..=20.0).suffix("×"))
                .changed()
            {
                self.last_diff_key = None;
            }
        });
        ui.add_space(4.0);
        let max_w = ((ui.available_width() - 24.0) / 3.0).clamp(160.0, 420.0);
        ui.columns(3, |cols| {
            cols[0].strong(tr("Reference", lang));
            if let Some(tex) = &self.ref_tex {
                cols[0].add(egui::Image::from_texture(tex).max_width(max_w));
            }
            cols[1].strong(tr("Candidate", lang));
            if let Some(tex) = &self.cand_tex {
                cols[1].add(egui::Image::from_texture(tex).max_width(max_w));
            }
            cols[2].strong(tr("Amplified Diff", lang));
            if let Some(tex) = &self.diff_tex {
                cols[2].add(egui::Image::from_texture(tex).max_width(max_w));
            }
        });
    }
}

fn select_eval_device(force_cpu: bool) -> (Device, String) {
    #[cfg(feature = "cuda")]
    if !force_cpu && let Ok(dev) = Device::new_cuda(0) {
        return (dev, "cuda:0".to_string());
    }
    let _ = force_cpu;
    (Device::Cpu, "cpu".to_string())
}

fn load_source_rgb(src: &ImageSource) -> Result<(String, Arc<Vec<u8>>, usize, usize)> {
    match src {
        ImageSource::File(p) => {
            let img = image::open(p)
                .with_context(|| format!("failed to open image: {}", p.display()))?
                .to_rgb8();
            let (w, h) = img.dimensions();
            Ok((
                src.label(),
                Arc::new(img.into_raw()),
                w as usize,
                h as usize,
            ))
        }
        ImageSource::Memory {
            label,
            rgb,
            width,
            height,
        } => Ok((label.clone(), Arc::clone(rgb), *width, *height)),
    }
}

fn run_quality_worker(
    reference: ImageSource,
    candidates: Vec<ImageSource>,
    lpips_path: String,
    force_cpu: bool,
    tx: mpsc::Sender<QualityEvent>,
    ctx: egui::Context,
) {
    let res = (|| -> Result<QualityEvent> {
        let (device, device_label) = select_eval_device(force_cpu);
        let lpips = if !lpips_path.is_empty() && Path::new(&lpips_path).exists() {
            Some(LpipsAlexNet::from_safetensors(
                Path::new(&lpips_path),
                &device,
            )?)
        } else {
            None
        };
        let used_lpips = lpips.is_some();
        let (_ref_label, ref_rgb, ref_w, ref_h) = load_source_rgb(&reference)?;
        let ref_t = rgb_u8_to_nchw_f32(&ref_rgb, ref_h, ref_w, &device)?;

        let mut rows = Vec::with_capacity(candidates.len());
        for cand in &candidates {
            let (label, cand_rgb, cw, ch) = load_source_rgb(cand)?;
            let cand_t = rgb_u8_to_nchw_f32(&cand_rgb, ch, cw, &device)?;
            let t0 = Instant::now();
            let report = evaluate_image_pair(&ref_t, &cand_t, lpips.as_ref())?;
            #[cfg(feature = "cuda")]
            if device.is_cuda() {
                device.synchronize()?;
            }
            rows.push(QualityEvalRow {
                label,
                report,
                elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
                cand_rgb,
                width: cw,
                height: ch,
            });
        }
        Ok(QualityEvent::Finished {
            ref_rgb,
            ref_w,
            ref_h,
            rows,
            device_label,
            used_lpips,
        })
    })();

    match res {
        Ok(ev) => {
            let _ = tx.send(ev);
        }
        Err(err) => {
            let _ = tx.send(QualityEvent::Failed(err.to_string()));
        }
    }
    ctx.request_repaint();
}

pub fn compute_diff_heatmap(
    ref_rgb: &[u8],
    cand_rgb: &[u8],
    width: usize,
    height: usize,
    gain: f32,
) -> ColorImage {
    let pixels = width * height;
    let mut rgba = vec![0u8; pixels * 4];
    for i in 0..pixels {
        let s = i * 3;
        let d = i * 4;
        let dr = (f32::from(ref_rgb[s]) - f32::from(cand_rgb[s])).abs() * gain;
        let dg = (f32::from(ref_rgb[s + 1]) - f32::from(cand_rgb[s + 1])).abs() * gain;
        let db = (f32::from(ref_rgb[s + 2]) - f32::from(cand_rgb[s + 2])).abs() * gain;
        rgba[d] = dr.round().clamp(0.0, 255.0) as u8;
        rgba[d + 1] = dg.round().clamp(0.0, 255.0) as u8;
        rgba[d + 2] = db.round().clamp(0.0, 255.0) as u8;
        rgba[d + 3] = 255;
    }
    ColorImage::from_rgba_unmultiplied([width, height], &rgba)
}

fn rgb_to_color_image(rgb: &[u8], width: usize, height: usize) -> ColorImage {
    let pixels = width * height;
    let mut rgba = vec![255u8; pixels * 4];
    for i in 0..pixels {
        let s = i * 3;
        let d = i * 4;
        rgba[d] = rgb[s];
        rgba[d + 1] = rgb[s + 1];
        rgba[d + 2] = rgb[s + 2];
    }
    ColorImage::from_rgba_unmultiplied([width, height], &rgba)
}

fn scan_image_files() -> Vec<PathBuf> {
    let mut found = Vec::new();
    for dir in [Path::new("output"), Path::new(".")] {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let is_img = path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                matches!(
                    e.to_ascii_lowercase().as_str(),
                    "png" | "webp" | "jpg" | "jpeg"
                )
            });
            if is_img {
                found.push(path);
            }
        }
    }
    found.sort();
    found.dedup();
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_heatmap_identical_is_black() {
        let rgb = vec![100u8, 150, 200, 10, 20, 30];
        let img = compute_diff_heatmap(&rgb, &rgb, 2, 1, 8.0);
        assert_eq!(img.resolution(), [2, 1]);
        for p in img.pixels() {
            assert_eq!(p.r(), 0);
            assert_eq!(p.g(), 0);
            assert_eq!(p.b(), 0);
            assert_eq!(p.a(), 255);
        }
    }

    #[test]
    fn diff_heatmap_applies_gain_and_clamps() {
        let a = vec![10u8, 50, 200];
        let b = vec![20u8, 10, 250];
        let img = compute_diff_heatmap(&a, &b, 1, 1, 10.0);
        let p = img.pixels()[0];
        assert_eq!((p.r(), p.g(), p.b(), p.a()), (100, 255, 255, 255));
    }

    #[test]
    fn evaluate_memory_pair_metrics() -> Result<()> {
        let (w, h) = (16usize, 16usize);
        let ref_rgb = vec![128u8; w * h * 3];
        let cand_rgb = vec![128u8; w * h * 3];
        let ref_t = rgb_u8_to_nchw_f32(&ref_rgb, h, w, &Device::Cpu)?;
        let cand_t = rgb_u8_to_nchw_f32(&cand_rgb, h, w, &Device::Cpu)?;
        let report = evaluate_image_pair(&ref_t, &cand_t, None)?;
        assert!(report.psnr_db.is_infinite());
        assert!((report.ssim - 1.0).abs() < 1e-4);
        assert_eq!(report.mae_255, 0.0);
        Ok(())
    }
}
