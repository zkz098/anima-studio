use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};

use anima_models::common::{
    CalibrationDataset, LayerQuantMetrics, LayerQuantStatus, QuantFormat, QuantizeConfig,
    QuantizeProgress, QuantizeReport, ScaleCalibration, quantize_safetensors_file_with_progress,
};
use anima_weights::ModelInfo;
use egui::{Color32, RichText, Ui};

use crate::i18n::{Language, tr, tr_fmt};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantPreset {
    Mxfp8Mse,
    Nvfp4MixedAnima,
    Nvfp4Svd64Hybrid,
    Nvfp4FastAmax,
}

impl QuantPreset {
    fn suffix(self) -> &'static str {
        match self {
            QuantPreset::Mxfp8Mse => "mxfp8_mse",
            QuantPreset::Nvfp4MixedAnima => "nvfp4_mixed",
            QuantPreset::Nvfp4Svd64Hybrid => "nvfp4_svd64_hybrid",
            QuantPreset::Nvfp4FastAmax => "nvfp4_amax",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LayerFilter {
    #[default]
    All,
    Quantized,
    KeptDense,
}

enum QuantEvent {
    Progress(QuantizeProgress),
    Finished {
        report: QuantizeReport,
        output_path: PathBuf,
    },
    Failed(String),
}

pub struct QuantizePanelState {
    input_path: String,
    output_path: String,
    calib_path: String,
    format: QuantFormat,
    calibration: ScaleCalibration,
    only_blocks: bool,
    skip_adaln: bool,
    fallback_to_mxfp8: bool,
    use_min_sqnr: bool,
    min_sqnr_db: f32,
    edge_blocks_mxfp8: usize,
    svd_rank: usize,
    svd_iters: usize,
    keep_patterns: String,
    mxfp8_patterns: String,
    is_running: bool,
    progress: Option<QuantizeProgress>,
    cancel_flag: Option<Arc<AtomicBool>>,
    event_rx: Option<Receiver<QuantEvent>>,
    last_report: Option<(PathBuf, QuantizeReport)>,
    last_error: Option<String>,
    saved_json_msg: Option<String>,
    layer_filter: LayerFilter,
    sort_worst_first: bool,
    search_query: String,
}

impl QuantizePanelState {
    pub fn new(models: &[ModelInfo]) -> Self {
        let initial_input = pick_default_diffusion_model(models);
        let mut state = Self {
            input_path: initial_input,
            output_path: String::new(),
            calib_path: String::new(),
            format: QuantFormat::Nvfp4,
            calibration: ScaleCalibration::MseSearch,
            only_blocks: true,
            skip_adaln: false,
            fallback_to_mxfp8: true,
            use_min_sqnr: true,
            min_sqnr_db: 23.5,
            edge_blocks_mxfp8: 0,
            svd_rank: 64,
            svd_iters: 3,
            keep_patterns: String::new(),
            mxfp8_patterns: String::new(),
            is_running: false,
            progress: None,
            cancel_flag: None,
            event_rx: None,
            last_report: None,
            last_error: None,
            saved_json_msg: None,
            layer_filter: LayerFilter::All,
            sort_worst_first: true,
            search_query: String::new(),
        };
        state.apply_preset(QuantPreset::Nvfp4Svd64Hybrid);
        state
    }

    pub fn apply_preset(&mut self, preset: QuantPreset) {
        let cfg = match preset {
            QuantPreset::Mxfp8Mse => {
                let mut c = QuantizeConfig::new(QuantFormat::Mxfp8);
                c.scale_calibration = ScaleCalibration::MseSearch;
                c
            }
            QuantPreset::Nvfp4MixedAnima => QuantizeConfig::anima_nvfp4_mixed(),
            QuantPreset::Nvfp4Svd64Hybrid => {
                let mut c = QuantizeConfig::new(QuantFormat::Nvfp4);
                c.scale_calibration = ScaleCalibration::MseSearch;
                c.fallback_to_mxfp8 = true;
                c.min_sqnr_db = Some(23.5);
                c.svd_rank = 64;
                c.svd_iters = 3;
                c
            }
            QuantPreset::Nvfp4FastAmax => QuantizeConfig::new(QuantFormat::Nvfp4),
        };
        self.apply_config(&cfg);
        if !self.input_path.trim().is_empty() {
            self.output_path = suggest_output_path(&self.input_path, preset);
        }
    }

    fn apply_config(&mut self, cfg: &QuantizeConfig) {
        self.format = cfg.format;
        self.calibration = cfg.scale_calibration;
        self.only_blocks = cfg.only_blocks;
        self.skip_adaln = cfg.skip_adaln;
        self.fallback_to_mxfp8 = cfg.fallback_to_mxfp8;
        self.use_min_sqnr = cfg.min_sqnr_db.is_some();
        self.min_sqnr_db = cfg.min_sqnr_db.unwrap_or(23.5);
        self.edge_blocks_mxfp8 = cfg.edge_blocks_mxfp8;
        self.svd_rank = cfg.svd_rank;
        self.svd_iters = cfg.svd_iters;
        self.keep_patterns = cfg.keep_patterns.join(", ");
        self.mxfp8_patterns = cfg.mxfp8_patterns.join(", ");
    }

    pub fn build_config(&self) -> QuantizeConfig {
        let mut cfg = QuantizeConfig::new(self.format);
        cfg.scale_calibration = self.calibration;
        cfg.only_blocks = self.only_blocks;
        cfg.skip_adaln = self.skip_adaln;
        cfg.fallback_to_mxfp8 = self.fallback_to_mxfp8;
        cfg.min_sqnr_db = self.use_min_sqnr.then_some(self.min_sqnr_db);
        cfg.edge_blocks_mxfp8 = self.edge_blocks_mxfp8;
        cfg.svd_rank = self.svd_rank;
        cfg.svd_iters = self.svd_iters.max(1);
        cfg.keep_patterns = split_patterns(&self.keep_patterns);
        cfg.mxfp8_patterns = split_patterns(&self.mxfp8_patterns);
        cfg
    }

    pub fn start_job(&mut self, ctx: egui::Context) {
        let input = self.input_path.trim().to_string();
        let output = self.output_path.trim().to_string();
        if input.is_empty() || output.is_empty() {
            self.last_error = Some("Input and output paths are required".to_string());
            return;
        }
        let cfg = self.build_config();
        let calib = self.calib_path.trim().to_string();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let worker_cancel = Arc::clone(&cancel_flag);
        let (tx, rx) = mpsc::channel::<QuantEvent>();

        self.is_running = true;
        self.progress = None;
        self.last_error = None;
        self.saved_json_msg = None;
        self.cancel_flag = Some(cancel_flag);
        self.event_rx = Some(rx);

        let spawn_res = std::thread::Builder::new()
            .name("anima-quant-worker".into())
            .spawn(move || {
                run_quant_worker(input, output, calib, cfg, worker_cancel, tx, ctx);
            });
        if let Err(err) = spawn_res {
            self.is_running = false;
            self.cancel_flag = None;
            self.event_rx = None;
            self.last_error = Some(err.to_string());
        }
    }

    pub fn poll(&mut self) -> bool {
        let mut finished_ok = false;
        let mut done = false;
        if let Some(rx) = &self.event_rx {
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    QuantEvent::Progress(p) => {
                        self.progress = Some(p);
                    }
                    QuantEvent::Finished {
                        report,
                        output_path,
                    } => {
                        self.last_report = Some((output_path, report));
                        self.last_error = None;
                        self.is_running = false;
                        self.cancel_flag = None;
                        finished_ok = true;
                        done = true;
                    }
                    QuantEvent::Failed(msg) => {
                        self.last_error = Some(msg);
                        self.is_running = false;
                        self.cancel_flag = None;
                        done = true;
                    }
                }
            }
        }
        if done {
            self.event_rx = None;
        }
        finished_ok
    }

    pub fn ui(&mut self, ui: &mut Ui, models: &[ModelInfo], lang: Language) -> bool {
        let mut refresh_requested = false;
        egui::ScrollArea::vertical()
            .id_salt("quant-panel-scroll")
            .show(ui, |ui| {
                ui.heading(tr("Model Quantization", lang));
                ui.add_space(4.0);
                self.render_presets(ui, lang);
                ui.add_space(6.0);
                self.render_paths(ui, models, lang);
                ui.add_space(6.0);
                self.render_params(ui, lang);
                ui.add_space(8.0);
                self.render_actions(ui, lang);
                if self.last_report.is_some() {
                    ui.add_space(10.0);
                    ui.separator();
                    refresh_requested = self.render_report(ui, lang);
                }
            });
        refresh_requested
    }

    fn render_presets(&mut self, ui: &mut Ui, lang: Language) {
        ui.horizontal_wrapped(|ui| {
            ui.label(tr("Presets:", lang));
            if ui
                .add_enabled(!self.is_running, egui::Button::new("MXFP8 (MSE)"))
                .clicked()
            {
                self.apply_preset(QuantPreset::Mxfp8Mse);
            }
            if ui
                .add_enabled(
                    !self.is_running,
                    egui::Button::new(tr("NVFP4 Mixed (Anima)", lang)),
                )
                .clicked()
            {
                self.apply_preset(QuantPreset::Nvfp4MixedAnima);
            }
            if ui
                .add_enabled(
                    !self.is_running,
                    egui::Button::new(tr("NVFP4 SVD64 Hybrid", lang)),
                )
                .clicked()
            {
                self.apply_preset(QuantPreset::Nvfp4Svd64Hybrid);
            }
            if ui
                .add_enabled(
                    !self.is_running,
                    egui::Button::new(tr("NVFP4 Fast (Amax)", lang)),
                )
                .clicked()
            {
                self.apply_preset(QuantPreset::Nvfp4FastAmax);
            }
        });
    }

    fn render_paths(&mut self, ui: &mut Ui, models: &[ModelInfo], lang: Language) {
        let diff_models: Vec<&ModelInfo> = models
            .iter()
            .filter(|m| m.category == "diffusion_models")
            .collect();
        egui::Grid::new("quant-paths-grid")
            .num_columns(2)
            .spacing([10.0, 6.0])
            .show(ui, |ui| {
                ui.label(tr("Model:", lang));
                let selected_label = diff_models
                    .iter()
                    .find(|m| m.path == self.input_path)
                    .map(|m| m.filename.as_str())
                    .unwrap_or(tr("Custom path", lang));
                egui::ComboBox::from_id_salt("quant-model-select")
                    .width(360.0)
                    .selected_text(selected_label)
                    .show_ui(ui, |ui| {
                        for m in &diff_models {
                            if ui
                                .selectable_value(&mut self.input_path, m.path.clone(), &m.filename)
                                .changed()
                            {
                                self.output_path =
                                    suggest_output_path(&self.input_path, self.current_preset());
                            }
                        }
                    });
                ui.end_row();

                ui.label(tr("Input path:", lang));
                ui.add_enabled_ui(!self.is_running, |ui| {
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.input_path).desired_width(440.0),
                        );
                        if ui.button(tr("Browse...", lang)).clicked()
                            && let Some(p) = crate::file_dialog::pick_file(
                                &self.input_path,
                                "Safetensors",
                                &["safetensors"],
                            )
                        {
                            self.input_path = p;
                            self.output_path =
                                suggest_output_path(&self.input_path, self.current_preset());
                        }
                    });
                });
                ui.end_row();

                ui.label(tr("Output path:", lang));
                ui.add_enabled_ui(!self.is_running, |ui| {
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.output_path).desired_width(440.0),
                        );
                        if ui.button(tr("Browse...", lang)).clicked()
                            && let Some(p) = crate::file_dialog::save_file(
                                &self.output_path,
                                "Safetensors",
                                &["safetensors"],
                            )
                        {
                            self.output_path = p;
                        }
                    });
                });
                ui.end_row();

                ui.label(tr("Calibration file:", lang));
                ui.add_enabled_ui(!self.is_running, |ui| {
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.calib_path)
                                .desired_width(440.0)
                                .hint_text(tr("Optional calib.safetensors (AWQ/GPTQ)", lang)),
                        );
                        if ui.button(tr("Browse...", lang)).clicked()
                            && let Some(p) = crate::file_dialog::pick_file(
                                &self.calib_path,
                                "Safetensors",
                                &["safetensors"],
                            )
                        {
                            self.calib_path = p;
                        }
                    });
                });
                ui.end_row();
            });
    }

    fn current_preset(&self) -> QuantPreset {
        match (self.format, self.calibration, self.svd_rank) {
            (QuantFormat::Mxfp8, _, _) => QuantPreset::Mxfp8Mse,
            (QuantFormat::Nvfp4, ScaleCalibration::Amax, 0) => QuantPreset::Nvfp4FastAmax,
            (QuantFormat::Nvfp4, _, r) if r > 0 => QuantPreset::Nvfp4Svd64Hybrid,
            _ => QuantPreset::Nvfp4MixedAnima,
        }
    }

    fn render_params(&mut self, ui: &mut Ui, lang: Language) {
        egui::CollapsingHeader::new(tr("Parameters", lang))
            .default_open(true)
            .show(ui, |ui| {
                ui.add_enabled_ui(!self.is_running, |ui| {
                    render_param_grid_core(self, ui, lang);
                    ui.add_space(4.0);
                    render_param_grid_patterns(self, ui, lang);
                });
            });
    }

    fn render_actions(&mut self, ui: &mut Ui, lang: Language) {
        ui.horizontal(|ui| {
            let start_btn = ui.add_enabled(
                !self.is_running,
                egui::Button::new(tr("Start Quantize", lang)),
            );
            if start_btn.clicked() {
                self.start_job(ui.ctx().clone());
            }
            let cancel_btn = ui.add_enabled(self.is_running, egui::Button::new(tr("Cancel", lang)));
            if cancel_btn.clicked()
                && let Some(flag) = &self.cancel_flag
            {
                flag.store(true, Ordering::Relaxed);
            }
        });

        if let Some(p) = &self.progress
            && self.is_running
        {
            let frac = if p.total == 0 {
                0.0
            } else {
                (p.processed as f32 / p.total as f32).clamp(0.0, 1.0)
            };
            let text = format!(
                "{}/{} · NVFP4:{} MXFP8:{} Dense:{} · {}",
                p.processed,
                p.total,
                p.nvfp4_layers,
                p.mxfp8_layers,
                p.kept_dense_layers,
                p.current_layer
            );
            ui.add_space(4.0);
            ui.add(egui::ProgressBar::new(frac).text(text));
        }

        if let Some(err) = &self.last_error {
            ui.add_space(4.0);
            ui.colored_label(Color32::from_rgb(0xef, 0x44, 0x44), err);
        }
    }

    fn render_report(&mut self, ui: &mut Ui, lang: Language) -> bool {
        let Some((out_path, report)) = self.last_report.clone() else {
            return false;
        };
        render_report_summary(ui, &out_path, &report, lang);

        ui.horizontal(|ui| {
            if ui.button(tr("Save JSON Report", lang)).clicked() {
                let json_path = PathBuf::from(format!("{}.quant_report.json", out_path.display()));
                match std::fs::write(&json_path, report.to_json_string()) {
                    Ok(()) => {
                        self.saved_json_msg =
                            Some(tr_fmt("Saved {}", lang, &[&json_path.display()]));
                    }
                    Err(err) => {
                        self.saved_json_msg = Some(tr_fmt("Error: {}", lang, &[&err]));
                    }
                }
            }
            ui.separator();
            ui.selectable_value(&mut self.layer_filter, LayerFilter::All, tr("All", lang));
            ui.selectable_value(
                &mut self.layer_filter,
                LayerFilter::Quantized,
                tr("Quantized", lang),
            );
            ui.selectable_value(
                &mut self.layer_filter,
                LayerFilter::KeptDense,
                tr("Kept Dense", lang),
            );
            ui.checkbox(
                &mut self.sort_worst_first,
                tr("Sort worst SQNR first", lang),
            );
            ui.add(
                egui::TextEdit::singleline(&mut self.search_query)
                    .desired_width(180.0)
                    .hint_text(tr("Filter layer...", lang)),
            );
        });
        if let Some(msg) = &self.saved_json_msg {
            ui.small(msg);
        }
        ui.add_space(4.0);
        let rows = filter_and_sort_layers(
            &report.layers,
            self.layer_filter,
            self.sort_worst_first,
            &self.search_query,
        );
        render_layer_table(ui, &rows, lang);
        false
    }
}

fn render_param_grid_core(state: &mut QuantizePanelState, ui: &mut Ui, lang: Language) {
    egui::Grid::new("quant-params-grid")
        .num_columns(4)
        .spacing([14.0, 6.0])
        .show(ui, |ui| {
            ui.label(tr("Format:", lang));
            egui::ComboBox::from_id_salt("quant-format-combo")
                .selected_text(state.format.as_str())
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut state.format, QuantFormat::Nvfp4, "nvfp4");
                    ui.selectable_value(&mut state.format, QuantFormat::Mxfp8, "mxfp8");
                });
            ui.label(tr("Calibration:", lang));
            egui::ComboBox::from_id_salt("quant-cal-combo")
                .selected_text(state.calibration.as_str())
                .show_ui(ui, |ui| {
                    for c in [
                        ScaleCalibration::Amax,
                        ScaleCalibration::MseSearch,
                        ScaleCalibration::AwqMse,
                        ScaleCalibration::Gptq,
                    ] {
                        ui.selectable_value(&mut state.calibration, c, c.as_str());
                    }
                });
            ui.end_row();

            ui.checkbox(&mut state.only_blocks, tr("Only blocks.*", lang));
            ui.checkbox(&mut state.skip_adaln, tr("Skip AdaLN", lang));
            ui.checkbox(&mut state.fallback_to_mxfp8, tr("Fallback to MXFP8", lang));
            ui.end_row();

            ui.checkbox(&mut state.use_min_sqnr, tr("Min SQNR (dB)", lang));
            ui.add_enabled(
                state.use_min_sqnr,
                egui::DragValue::new(&mut state.min_sqnr_db)
                    .range(0.0..=60.0)
                    .speed(0.1),
            );
            ui.label(tr("Edge blocks MXFP8:", lang));
            ui.add(egui::DragValue::new(&mut state.edge_blocks_mxfp8).range(0..=16));
            ui.end_row();

            ui.label(tr("SVD Rank:", lang));
            ui.add(egui::DragValue::new(&mut state.svd_rank).range(0..=256));
            ui.label(tr("SVD Iters:", lang));
            ui.add(egui::DragValue::new(&mut state.svd_iters).range(1..=10));
            ui.end_row();
        });
}

fn render_param_grid_patterns(state: &mut QuantizePanelState, ui: &mut Ui, lang: Language) {
    egui::Grid::new("quant-patterns-grid")
        .num_columns(2)
        .spacing([10.0, 6.0])
        .show(ui, |ui| {
            ui.label(tr("Keep patterns:", lang));
            ui.add(egui::TextEdit::singleline(&mut state.keep_patterns).desired_width(480.0));
            ui.end_row();
            ui.label(tr("MXFP8 patterns:", lang));
            ui.add(egui::TextEdit::singleline(&mut state.mxfp8_patterns).desired_width(480.0));
            ui.end_row();
        });
}

fn render_report_summary(ui: &mut Ui, out_path: &Path, report: &QuantizeReport, lang: Language) {
    let orig_mib = report.total_orig_bytes as f64 / (1024.0 * 1024.0);
    let out_mib = report.total_out_bytes as f64 / (1024.0 * 1024.0);
    let ratio = if report.total_out_bytes > 0 {
        report.total_orig_bytes as f64 / report.total_out_bytes as f64
    } else {
        0.0
    };
    ui.heading(tr("Quantization Report", lang));
    ui.small(out_path.display().to_string());
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(format!("{orig_mib:.1} → {out_mib:.1} MiB ({ratio:.2}×)")).strong());
        ui.separator();
        ui.label(format!(
            "SQNR: {:.2} / {:.2} dB",
            report.mean_sqnr_db, report.min_sqnr_db
        ));
        ui.separator();
        ui.label(format!(
            "NVFP4: {} · MXFP8: {} · Dense: {}",
            report.nvfp4_layers, report.mxfp8_layers, report.kept_dense_layers
        ));
        ui.separator();
        ui.label(format!("{:.2}s", report.elapsed_secs));
    });
    if let Some(worst) = &report.worst_layer {
        ui.small(tr_fmt("Worst layer: {}", lang, &[worst]));
    }
    ui.add_space(4.0);
}

fn render_layer_table(ui: &mut Ui, rows: &[&LayerQuantMetrics], lang: Language) {
    egui::ScrollArea::vertical()
        .id_salt("quant-layer-table")
        .max_height(320.0)
        .show(ui, |ui| {
            egui::Grid::new("quant-layers-grid")
                .striped(true)
                .num_columns(7)
                .spacing([12.0, 3.0])
                .show(ui, |ui| {
                    ui.strong(tr("Layer", lang));
                    ui.strong(tr("Shape", lang));
                    ui.strong(tr("Status", lang));
                    ui.strong("SQNR (dB)");
                    ui.strong("RMSE");
                    ui.strong(tr("Max Err", lang));
                    ui.strong(tr("Size", lang));
                    ui.end_row();
                    for l in rows {
                        let status = match l.status {
                            LayerQuantStatus::Quantized(f) => f.as_str().to_string(),
                            LayerQuantStatus::KeptDense(r) => format!("dense ({})", r.as_str()),
                        };
                        let sqnr = l
                            .sqnr_db
                            .map(|v| format!("{v:.2}"))
                            .unwrap_or_else(|| "-".into());
                        let rmse = l
                            .rmse
                            .map(|v| format!("{v:.5}"))
                            .unwrap_or_else(|| "-".into());
                        let maxe = l
                            .max_abs_err
                            .map(|v| format!("{v:.4}"))
                            .unwrap_or_else(|| "-".into());
                        let orig_mb = l.orig_bytes as f64 / (1024.0 * 1024.0);
                        let out_mb = l.out_bytes as f64 / (1024.0 * 1024.0);
                        ui.monospace(&l.name);
                        ui.monospace(format!("{}×{}", l.shape[0], l.shape[1]));
                        ui.label(status);
                        ui.monospace(sqnr);
                        ui.monospace(rmse);
                        ui.monospace(maxe);
                        ui.monospace(format!("{orig_mb:.2}→{out_mb:.2}M"));
                        ui.end_row();
                    }
                });
        });
}

fn run_quant_worker(
    input: String,
    output: String,
    calib_path: String,
    cfg: QuantizeConfig,
    cancel: Arc<AtomicBool>,
    tx: mpsc::Sender<QuantEvent>,
    ctx: egui::Context,
) {
    crate::logging::ensure_thread_stack_guarantee();
    anima_core::diag::stage("quant_panel: worker started");
    let calib = if calib_path.is_empty() {
        None
    } else {
        match CalibrationDataset::load_safetensors(Path::new(&calib_path)) {
            Ok(ds) => Some(ds),
            Err(err) => {
                let _ = tx.send(QuantEvent::Failed(format!(
                    "failed to load calibration: {err}"
                )));
                ctx.request_repaint();
                return;
            }
        }
    };
    let out_buf = PathBuf::from(&output);
    let result = quantize_safetensors_file_with_progress(
        Path::new(&input),
        &out_buf,
        &cfg,
        calib.as_ref(),
        |p| {
            let keep_going = !cancel.load(Ordering::Relaxed);
            let _ = tx.send(QuantEvent::Progress(p));
            ctx.request_repaint();
            keep_going
        },
    );
    match result {
        Ok(report) => {
            let _ = tx.send(QuantEvent::Finished {
                report,
                output_path: out_buf,
            });
        }
        Err(err) => {
            let _ = tx.send(QuantEvent::Failed(err.to_string()));
        }
    }
    ctx.request_repaint();
}

fn pick_default_diffusion_model(models: &[ModelInfo]) -> String {
    if let Some(m) = models.iter().find(|m| {
        m.category == "diffusion_models" && !m.anima_meta.as_ref().is_some_and(|a| a.is_quantized)
    }) {
        return m.path.clone();
    }
    models
        .iter()
        .find(|m| m.category == "diffusion_models")
        .map(|m| m.path.clone())
        .unwrap_or_default()
}

pub fn suggest_output_path(input: &str, preset: QuantPreset) -> String {
    let path = Path::new(input);
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("safetensors");
    let filename = format!("{stem}_{}.{ext}", preset.suffix());
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => {
            parent.join(filename).to_string_lossy().to_string()
        }
        _ => filename,
    }
}

fn split_patterns(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

pub fn filter_and_sort_layers<'a>(
    layers: &'a [LayerQuantMetrics],
    filter: LayerFilter,
    sort_worst_first: bool,
    query: &str,
) -> Vec<&'a LayerQuantMetrics> {
    let needle = query.trim().to_ascii_lowercase();
    let mut out: Vec<&LayerQuantMetrics> = layers
        .iter()
        .filter(|l| match filter {
            LayerFilter::All => true,
            LayerFilter::Quantized => matches!(l.status, LayerQuantStatus::Quantized(_)),
            LayerFilter::KeptDense => matches!(l.status, LayerQuantStatus::KeptDense(_)),
        })
        .filter(|l| needle.is_empty() || l.name.to_ascii_lowercase().contains(&needle))
        .collect();
    if sort_worst_first {
        out.sort_by(|a, b| {
            let sa = a.sqnr_db.unwrap_or(f32::INFINITY);
            let sb = b.sqnr_db.unwrap_or(f32::INFINITY);
            sa.total_cmp(&sb)
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use anima_models::common::KeepReason;

    #[test]
    fn suggest_output_path_appends_suffix() {
        let out = suggest_output_path(
            "/models/diffusion_models/anima.safetensors",
            QuantPreset::Nvfp4Svd64Hybrid,
        );
        assert_eq!(
            out,
            "/models/diffusion_models/anima_nvfp4_svd64_hybrid.safetensors"
        );
    }

    #[test]
    fn preset_svd64_hybrid_config_matches_expected() {
        let mut state = QuantizePanelState::new(&[]);
        state.apply_preset(QuantPreset::Nvfp4Svd64Hybrid);
        let cfg = state.build_config();
        assert_eq!(cfg.format, QuantFormat::Nvfp4);
        assert_eq!(cfg.scale_calibration, ScaleCalibration::MseSearch);
        assert_eq!(cfg.svd_rank, 64);
        assert_eq!(cfg.svd_iters, 3);
        assert!(cfg.fallback_to_mxfp8);
        assert_eq!(cfg.min_sqnr_db, Some(23.5));
    }

    #[test]
    fn filter_and_sort_layers_orders_worst_first() {
        let layers = vec![
            LayerQuantMetrics {
                name: "b.layer".into(),
                shape: [16, 16],
                status: LayerQuantStatus::Quantized(QuantFormat::Mxfp8),
                sqnr_db: Some(30.0),
                rmse: None,
                max_abs_err: None,
                orig_bytes: 512,
                out_bytes: 256,
            },
            LayerQuantMetrics {
                name: "a.layer".into(),
                shape: [16, 16],
                status: LayerQuantStatus::Quantized(QuantFormat::Nvfp4),
                sqnr_db: Some(21.0),
                rmse: None,
                max_abs_err: None,
                orig_bytes: 512,
                out_bytes: 128,
            },
            LayerQuantMetrics {
                name: "c.dense".into(),
                shape: [16, 16],
                status: LayerQuantStatus::KeptDense(KeepReason::ExcludedByPattern),
                sqnr_db: None,
                rmse: None,
                max_abs_err: None,
                orig_bytes: 512,
                out_bytes: 512,
            },
        ];
        let q = filter_and_sort_layers(&layers, LayerFilter::Quantized, true, "");
        assert_eq!(q.len(), 2);
        assert_eq!(q[0].name, "a.layer");
        assert_eq!(q[1].name, "b.layer");
    }
}
