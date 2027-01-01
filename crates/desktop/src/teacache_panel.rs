use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};

use anima_models::anima::{
    DEFAULT_CALIB_NEG, TeaCacheCalibConfig, TeaCacheCalibProfile, TeaCacheCalibProgress,
    calibrate_teacache_with_progress, default_calib_prompts, delete_teacache_profile,
    eval_poly_f64, load_teacache_profiles, save_teacache_profile,
};
use anima_weights::ModelInfo;
use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, Vec2};

use crate::i18n::{Language, tr, tr_fmt};

enum CalibEvent {
    Progress(TeaCacheCalibProgress),
    Finished(TeaCacheCalibProfile),
    Failed(String),
}

pub struct TeaCachePanelState {
    models_dir: PathBuf,
    dit_name: String,
    te_name: String,
    width: usize,
    height: usize,
    steps: usize,
    cfg: f32,
    shift: f32,
    seed: u64,
    prompts_text: String,
    neg_prompt: String,
    is_running: bool,
    progress: Option<TeaCacheCalibProgress>,
    cancel_flag: Option<Arc<AtomicBool>>,
    event_rx: Option<Receiver<CalibEvent>>,
    last_profile: Option<TeaCacheCalibProfile>,
    saved_profiles: BTreeMap<String, TeaCacheCalibProfile>,
    last_error: Option<String>,
    status_msg: Option<String>,
}

impl TeaCachePanelState {
    pub fn new(models_dir: &Path, models: &[ModelInfo]) -> Self {
        let dit_name = first_model_name(models, "diffusion_models");
        let te_name = first_model_name(models, "text_encoders");
        let saved_profiles = load_teacache_profiles(models_dir);
        Self {
            models_dir: models_dir.to_path_buf(),
            dit_name,
            te_name,
            width: 1024,
            height: 1024,
            steps: 24,
            cfg: 4.5,
            shift: 3.0,
            seed: 42,
            prompts_text: default_calib_prompts().join("\n"),
            neg_prompt: DEFAULT_CALIB_NEG.to_string(),
            is_running: false,
            progress: None,
            cancel_flag: None,
            event_rx: None,
            last_profile: None,
            saved_profiles,
            last_error: None,
            status_msg: None,
        }
    }

    pub fn set_models_dir(&mut self, models_dir: &Path, models: &[ModelInfo]) {
        self.models_dir = models_dir.to_path_buf();
        self.saved_profiles = load_teacache_profiles(models_dir);
        if self.dit_name.trim().is_empty() {
            self.dit_name = first_model_name(models, "diffusion_models");
        }
        if self.te_name.trim().is_empty() {
            self.te_name = first_model_name(models, "text_encoders");
        }
    }

    pub fn poll(&mut self, ctx: &egui::Context) {
        let mut done = false;
        if let Some(rx) = &self.event_rx {
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    CalibEvent::Progress(p) => {
                        self.progress = Some(p);
                        ctx.request_repaint();
                    }
                    CalibEvent::Finished(prof) => {
                        self.status_msg = Some(format!(
                            "R²={:.4} · RMSE={:.4} ({:.1}s)",
                            prof.r2, prof.rmse, prof.elapsed_secs
                        ));
                        self.last_profile = Some(prof);
                        self.last_error = None;
                        self.is_running = false;
                        done = true;
                        ctx.request_repaint();
                    }
                    CalibEvent::Failed(msg) => {
                        self.last_error = Some(msg);
                        self.is_running = false;
                        done = true;
                        ctx.request_repaint();
                    }
                }
            }
        }
        if done {
            self.event_rx = None;
            self.cancel_flag = None;
        }
    }

    pub fn start(&mut self, ctx: egui::Context) {
        if self.dit_name.trim().is_empty() || self.te_name.trim().is_empty() {
            self.last_error = Some("Select diffusion model and text encoder first".to_string());
            return;
        }
        let prompts: Vec<String> = self
            .prompts_text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect();
        if prompts.is_empty() {
            self.last_error = Some("Provide at least one calibration prompt".to_string());
            return;
        }
        let cfg = TeaCacheCalibConfig {
            dit_path: self
                .models_dir
                .join("diffusion_models")
                .join(&self.dit_name),
            te_path: self.models_dir.join("text_encoders").join(&self.te_name),
            models_dir: self.models_dir.clone(),
            width: self.width.max(64),
            height: self.height.max(64),
            steps: self.steps.max(2),
            cfg: self.cfg,
            shift: self.shift,
            seed: self.seed,
            prompts,
            negative_prompt: self.neg_prompt.clone(),
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_cancel = Arc::clone(&cancel);
        let (tx, rx) = mpsc::channel::<CalibEvent>();

        self.is_running = true;
        self.progress = None;
        self.last_error = None;
        self.status_msg = None;
        self.cancel_flag = Some(cancel);
        self.event_rx = Some(rx);

        let spawn_res = std::thread::Builder::new()
            .name("anima-teacache-calib".into())
            .spawn(move || {
                crate::logging::ensure_thread_stack_guarantee();
                anima_core::diag::stage("teacache_panel: worker started");
                let res = calibrate_teacache_with_progress(&cfg, &worker_cancel, |p| {
                    let _ = tx.send(CalibEvent::Progress(p));
                    ctx.request_repaint();
                });
                match res {
                    Ok(prof) => {
                        anima_core::diag::stage("teacache_panel: worker finished ok");
                        let _ = tx.send(CalibEvent::Finished(prof));
                    }
                    Err(err) => {
                        anima_core::diag::stage(format!("teacache_panel: worker error: {err}"));
                        let _ = tx.send(CalibEvent::Failed(err.to_string()));
                    }
                }
                ctx.request_repaint();
            });
        if let Err(err) = spawn_res {
            self.is_running = false;
            self.event_rx = None;
            self.cancel_flag = None;
            self.last_error = Some(err.to_string());
        }
    }

    /// Render the TeaCache Calibration workspace panel. Returns `true` when the caller
    /// should unload active GPU models before starting calibration.
    pub fn ui(&mut self, ui: &mut Ui, models: &[ModelInfo], lang: Language) -> bool {
        let mut request_start = false;
        egui::ScrollArea::vertical()
            .id_salt("teacache-panel-scroll")
            .show(ui, |ui| {
                ui.heading(tr("TeaCache Calibration", lang));
                ui.small(tr(
                    "Saved profiles are applied automatically by KSampler when teacache_threshold > 0.",
                    lang,
                ));
                ui.add_space(6.0);
                self.render_config(ui, models, lang);
                ui.add_space(6.0);
                request_start = self.render_actions(ui, lang);
                if let Some(err) = &self.last_error {
                    ui.colored_label(Color32::from_rgb(0xef, 0x44, 0x44), err);
                }
                if let Some(msg) = &self.status_msg {
                    ui.colored_label(Color32::from_rgb(0x10, 0xb9, 0x81), msg);
                }
                if let Some(prof) = self.last_profile.clone() {
                    ui.add_space(8.0);
                    ui.separator();
                    self.render_result(ui, &prof, lang);
                }
                ui.add_space(8.0);
                ui.separator();
                self.render_saved_profiles(ui, lang);
            });
        request_start
    }

    fn render_config(&mut self, ui: &mut Ui, models: &[ModelInfo], lang: Language) {
        ui.group(|ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(tr("Model:", lang));
                render_model_combo(
                    ui,
                    "tc-dit-combo",
                    models,
                    "diffusion_models",
                    &mut self.dit_name,
                );
                ui.label(tr("Text Encoders", lang));
                render_model_combo(
                    ui,
                    "tc-te-combo",
                    models,
                    "text_encoders",
                    &mut self.te_name,
                );
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(tr("Size", lang));
                if ui.small_button("512×512").clicked() {
                    self.width = 512;
                    self.height = 512;
                }
                if ui.small_button("1024×1024").clicked() {
                    self.width = 1024;
                    self.height = 1024;
                }
                ui.add(
                    egui::DragValue::new(&mut self.width)
                        .range(256..=2048)
                        .speed(64.0)
                        .prefix("W:"),
                );
                ui.add(
                    egui::DragValue::new(&mut self.height)
                        .range(256..=2048)
                        .speed(64.0)
                        .prefix("H:"),
                );
                ui.add(
                    egui::DragValue::new(&mut self.steps)
                        .range(4..=64)
                        .prefix("Steps:"),
                );
                ui.add(
                    egui::DragValue::new(&mut self.cfg)
                        .range(1.0..=15.0)
                        .speed(0.1)
                        .prefix("CFG:"),
                );
                ui.add(
                    egui::DragValue::new(&mut self.shift)
                        .range(0.5..=10.0)
                        .speed(0.1)
                        .prefix("Shift:"),
                );
                ui.add(egui::DragValue::new(&mut self.seed).prefix("Seed:"));
            });
            ui.label(tr("Calibration Prompts (one per line):", lang));
            ui.add(
                egui::TextEdit::multiline(&mut self.prompts_text)
                    .desired_rows(3)
                    .desired_width(f32::INFINITY),
            );
            ui.horizontal(|ui| {
                ui.label(tr("Negative:", lang));
                ui.add(
                    egui::TextEdit::singleline(&mut self.neg_prompt).desired_width(f32::INFINITY),
                );
            });
        });
    }

    fn render_actions(&mut self, ui: &mut Ui, lang: Language) -> bool {
        let mut request_start = false;
        ui.horizontal(|ui| {
            let start_btn = ui.add_enabled(
                !self.is_running,
                egui::Button::new(tr("Start Calibration", lang)),
            );
            if start_btn.clicked() {
                request_start = true;
            }
            let cancel_btn = ui.add_enabled(self.is_running, egui::Button::new(tr("Cancel", lang)));
            if cancel_btn.clicked()
                && let Some(flag) = &self.cancel_flag
            {
                flag.store(true, Ordering::Relaxed);
            }
            if let Some(p) = &self.progress {
                let frac = if p.total_prompts > 0 && p.total_steps > 0 {
                    let done = (p.prompt_idx.saturating_sub(1) * p.total_steps + p.step) as f32;
                    let total = (p.total_prompts * p.total_steps).max(1) as f32;
                    (done / total).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let label = format!(
                    "{} · {}/{} · step {}/{} ({})",
                    p.stage,
                    p.prompt_idx,
                    p.total_prompts,
                    p.step,
                    p.total_steps,
                    p.samples_collected
                );
                ui.add(egui::ProgressBar::new(frac).text(label));
            }
        });
        request_start
    }

    fn render_result(&mut self, ui: &mut Ui, prof: &TeaCacheCalibProfile, lang: Language) {
        ui.horizontal_wrapped(|ui| {
            ui.strong(&prof.model_filename);
            ui.separator();
            ui.monospace(format!(
                "R²={:.4} · RMSE={:.5} · n={} · {:.1}s",
                prof.r2, prof.rmse, prof.sample_count, prof.elapsed_secs
            ));
            if ui.button(tr("Save Profile", lang)).clicked() {
                match save_teacache_profile(&self.models_dir, prof) {
                    Ok(path) => {
                        self.saved_profiles = load_teacache_profiles(&self.models_dir);
                        let p = path.display().to_string();
                        self.status_msg = Some(tr_fmt("Saved {}", lang, &[&p]));
                        self.last_error = None;
                    }
                    Err(err) => {
                        self.last_error = Some(err.to_string());
                    }
                }
            }
            if ui.button(tr("Copy Rust Const", lang)).clicked() {
                ui.ctx().copy_text(prof.format_rust_const());
                self.status_msg = Some(tr("Copied coefficients", lang).to_string());
            }
        });
        ui.monospace(prof.format_rust_const());
        if !prof.samples.is_empty() {
            ui.add_space(6.0);
            render_fit_plot(ui, prof);
        }
    }

    fn render_saved_profiles(&mut self, ui: &mut Ui, lang: Language) {
        ui.strong(tr_fmt(
            "Saved Profiles ({})",
            lang,
            &[&self.saved_profiles.len()],
        ));
        if self.saved_profiles.is_empty() {
            ui.small(tr("No saved TeaCache profiles", lang));
            return;
        }
        let mut to_load: Option<TeaCacheCalibProfile> = None;
        let mut to_delete: Option<String> = None;
        egui::Grid::new("tc-saved-profiles-grid")
            .striped(true)
            .spacing([12.0, 6.0])
            .show(ui, |ui| {
                ui.strong(tr("Model:", lang));
                ui.strong("Blocks");
                ui.strong("R²");
                ui.strong("RMSE");
                ui.strong(tr("Size", lang));
                ui.strong("");
                ui.end_row();
                for (name, prof) in &self.saved_profiles {
                    ui.label(name);
                    ui.monospace(format!("{}", prof.num_blocks));
                    ui.monospace(format!("{:.4}", prof.r2));
                    ui.monospace(format!("{:.5}", prof.rmse));
                    ui.monospace(format!("{}x{} ({})", prof.width, prof.height, prof.steps));
                    ui.horizontal(|ui| {
                        if ui.small_button(tr("Load Preview", lang)).clicked() {
                            to_load = Some(prof.clone());
                        }
                        if ui.small_button(tr("Delete", lang)).clicked() {
                            to_delete = Some(name.clone());
                        }
                    });
                    ui.end_row();
                }
            });
        if let Some(prof) = to_load {
            self.last_profile = Some(prof);
        }
        if let Some(name) = to_delete {
            if let Err(err) = delete_teacache_profile(&self.models_dir, &name) {
                self.last_error = Some(err.to_string());
            } else {
                self.saved_profiles = load_teacache_profiles(&self.models_dir);
            }
        }
    }
}

fn first_model_name(models: &[ModelInfo], category: &str) -> String {
    models
        .iter()
        .find(|m| m.category == category)
        .map(|m| m.filename.clone())
        .unwrap_or_default()
}

fn render_model_combo(
    ui: &mut Ui,
    id: &str,
    models: &[ModelInfo],
    category: &str,
    selected: &mut String,
) {
    let label = if selected.is_empty() {
        "(none)"
    } else {
        selected.as_str()
    };
    egui::ComboBox::from_id_salt(id)
        .width(240.0)
        .selected_text(label)
        .show_ui(ui, |ui| {
            for m in models.iter().filter(|m| m.category == category) {
                ui.selectable_value(selected, m.filename.clone(), &m.filename);
            }
        });
}

fn render_fit_plot(ui: &mut Ui, prof: &TeaCacheCalibProfile) {
    let desired = Vec2::new(ui.available_width().clamp(320.0, 720.0), 220.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    let painter = ui.painter_at(rect);
    let bg = if ui.visuals().dark_mode {
        Color32::from_rgb(0x11, 0x18, 0x27)
    } else {
        Color32::from_rgb(0xf8, 0xfa, 0xfc)
    };
    let border = ui.visuals().widgets.noninteractive.bg_stroke.color;
    painter.rect_filled(rect, 4.0, bg);
    painter.rect_stroke(rect, 4.0, Stroke::new(1.0, border), StrokeKind::Inside);

    let pad_l = 44.0;
    let pad_r = 14.0;
    let pad_t = 12.0;
    let pad_b = 24.0;
    let plot = Rect::from_min_max(
        Pos2::new(rect.left() + pad_l, rect.top() + pad_t),
        Pos2::new(rect.right() - pad_r, rect.bottom() - pad_b),
    );
    if plot.width() <= 10.0 || plot.height() <= 10.0 {
        return;
    }

    let max_x = prof
        .samples
        .iter()
        .map(|s| s.rel_l1_mod)
        .fold(0.05f64, f64::max)
        * 1.05;
    let max_y = prof
        .samples
        .iter()
        .flat_map(|s| [s.rel_l1_res, s.predicted.max(0.0)])
        .fold(0.05f64, f64::max)
        * 1.08;

    let to_pos = |x: f64, y: f64| -> Pos2 {
        let tx = (x / max_x).clamp(0.0, 1.0) as f32;
        let ty = (y / max_y).clamp(0.0, 1.0) as f32;
        Pos2::new(
            plot.left() + tx * plot.width(),
            plot.bottom() - ty * plot.height(),
        )
    };

    let c64 = prof.coefficients.map(f64::from);
    let curve_pts: Vec<Pos2> = (0..=64)
        .map(|i| {
            let x = max_x * (i as f64 / 64.0);
            let y = eval_poly_f64(&c64, x).max(0.0);
            to_pos(x, y)
        })
        .collect();
    painter.add(egui::Shape::line(
        curve_pts,
        Stroke::new(2.0, Color32::from_rgb(0x3b, 0x82, 0xf6)),
    ));

    for s in &prof.samples {
        painter.circle_filled(
            to_pos(s.rel_l1_mod, s.rel_l1_res),
            3.5,
            Color32::from_rgb(0x10, 0xb9, 0x81),
        );
    }

    let text_col = ui.visuals().text_color();
    let font = FontId::monospace(10.0);
    painter.text(
        Pos2::new(plot.left() - 4.0, plot.top()),
        Align2::RIGHT_TOP,
        format!("{max_y:.2}"),
        font.clone(),
        text_col,
    );
    painter.text(
        Pos2::new(plot.left() - 4.0, plot.bottom()),
        Align2::RIGHT_BOTTOM,
        "0",
        font.clone(),
        text_col,
    );
    painter.text(
        Pos2::new(plot.right(), plot.bottom() + 4.0),
        Align2::RIGHT_TOP,
        format!("mod_l1={max_x:.2}"),
        font,
        text_col,
    );
}
