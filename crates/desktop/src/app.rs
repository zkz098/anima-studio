use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;

use anima_core::{NodeSchema, ServerEvent};
use anima_weights::ModelInfo;
use anyhow::Result;
use egui::{Color32, Context, CornerRadius, Frame, Margin, Stroke, TextureHandle, TextureOptions};
use egui_snarl::Snarl;
use egui_snarl::ui::{NodeLayout, PinPlacement, SnarlStyle, SnarlWidget};

use crate::fonts;
use crate::graph::{
    NodeProgress, NodeRunState, UiNode, default_workflow, snarl_to_workflow, workflow_to_snarl,
};
use crate::i18n::{Language, tr, tr_fmt};
use crate::quality_panel::{PreviewRgb, QualityPanelState};
use crate::quant_panel::QuantizePanelState;
use crate::viewer::AnimaSnarlViewer;
use crate::widgets;
use crate::worker::DesktopBackend;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum WorkspaceTab {
    #[default]
    Workflow,
    Quantize,
    Quality,
}

pub struct AnimaDesktopApp {
    backend: DesktopBackend,
    snarl: Snarl<UiNode>,
    schema_map: HashMap<String, NodeSchema>,
    run_states: HashMap<String, NodeRunState>,
    progress: HashMap<String, NodeProgress>,
    previews: HashMap<String, TextureHandle>,
    status_text: String,
    is_running: bool,
    next_node_seq: u64,
    renderer_name: &'static str,
    lang: Language,
    active_tab: WorkspaceTab,
    quant_panel: QuantizePanelState,
    quality_panel: QualityPanelState,
    latest_preview_rgb: Option<PreviewRgb>,
}

impl AnimaDesktopApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        models_dir: PathBuf,
        renderer_name: &'static str,
    ) -> Result<Self> {
        fonts::install_fonts(&cc.egui_ctx);
        let lang = Language::from_env();
        let backend = DesktopBackend::new(models_dir, cc.egui_ctx.clone())?;
        let schema_map: HashMap<String, NodeSchema> = backend
            .schemas()
            .iter()
            .cloned()
            .map(|s| (s.id.clone(), s))
            .collect();
        let snarl = workflow_to_snarl(&default_workflow(), &schema_map);
        let status_text = tr_fmt(
            "Ready ({} models, {})",
            lang,
            &[&backend.models().len(), &backend.models_dir().display()],
        );
        let quant_panel = QuantizePanelState::new(backend.models());
        let quality_panel = QualityPanelState::new(backend.models_dir());

        Ok(Self {
            backend,
            snarl,
            schema_map,
            run_states: HashMap::new(),
            progress: HashMap::new(),
            previews: HashMap::new(),
            status_text,
            is_running: false,
            next_node_seq: 1,
            renderer_name,
            lang,
            active_tab: WorkspaceTab::Workflow,
            quant_panel,
            quality_panel,
            latest_preview_rgb: None,
        })
    }

    fn refresh_models(&mut self) {
        self.backend.refresh_models();
        self.schema_map = self
            .backend
            .schemas()
            .iter()
            .cloned()
            .map(|s| (s.id.clone(), s))
            .collect();
        if !self.is_running {
            self.status_text = tr_fmt(
                "Ready ({} models, {})",
                self.lang,
                &[
                    &self.backend.models().len(),
                    &self.backend.models_dir().display(),
                ],
            );
        }
    }

    fn poll_events(&mut self, ctx: &Context) {
        for event in self.backend.drain_events() {
            self.handle_event(ctx, event);
        }
        if self.quant_panel.poll() {
            self.refresh_models();
        }
        self.quality_panel.poll(ctx);
    }

    fn handle_event(&mut self, ctx: &Context, event: ServerEvent) {
        match event {
            ServerEvent::JobQueued { job_id } => {
                self.is_running = true;
                let short_id = &job_id[..job_id.len().min(8)];
                self.status_text = tr_fmt("Queued {}", self.lang, &[&short_id]);
            }
            ServerEvent::NodeStarted {
                node_id, node_type, ..
            } => {
                self.run_states.insert(node_id, NodeRunState::Running);
                self.status_text = tr_fmt("Running {}", self.lang, &[&node_type]);
            }
            ServerEvent::NodeCached { node_id, .. } => {
                self.run_states.insert(node_id, NodeRunState::Cached);
            }
            ServerEvent::StepProgress {
                node_id,
                step,
                total_steps,
                it_per_sec,
                ..
            } => {
                self.progress.insert(
                    node_id,
                    NodeProgress {
                        step,
                        total: total_steps,
                        it_per_sec,
                    },
                );
                let ips = format!("{it_per_sec:.2}");
                self.status_text = tr_fmt(
                    "Sampling {}/{} ({} it/s)",
                    self.lang,
                    &[&step, &total_steps, &ips],
                );
            }
            ServerEvent::ImagePreview {
                node_id, data_url, ..
            } => {
                if let Some(color_image) = widgets::decode_data_url_to_color_image(&data_url) {
                    let [w, h] = color_image.resolution();
                    let mut rgb = Vec::with_capacity(w * h * 3);
                    for px in color_image.pixels() {
                        rgb.push(px.r());
                        rgb.push(px.g());
                        rgb.push(px.b());
                    }
                    self.latest_preview_rgb =
                        Some((format!("preview_{node_id}"), Arc::new(rgb), w, h));
                    let tex = ctx.load_texture(
                        format!("preview-{node_id}"),
                        color_image,
                        TextureOptions::LINEAR,
                    );
                    self.previews.insert(node_id, tex);
                }
            }
            ServerEvent::NodeFinished { node_id, .. } => {
                self.run_states.insert(node_id, NodeRunState::Done);
            }
            ServerEvent::WorkflowFinished { elapsed_ms, .. } => {
                self.is_running = false;
                self.status_text = tr_fmt("Done in {} ms", self.lang, &[&elapsed_ms]);
            }
            ServerEvent::WorkflowCancelled { .. } => {
                self.is_running = false;
                self.status_text = tr("Cancelled", self.lang).to_string();
            }
            ServerEvent::Error {
                node_id, message, ..
            } => {
                self.is_running = false;
                if let Some(id) = node_id {
                    self.run_states.insert(id, NodeRunState::Error);
                }
                self.status_text = tr_fmt("Error: {}", self.lang, &[&message]);
            }
        }
    }

    fn reset_workflow(&mut self) {
        self.snarl = workflow_to_snarl(&default_workflow(), &self.schema_map);
        self.run_states.clear();
        self.progress.clear();
        self.previews.clear();
        self.status_text = tr("Workflow reset", self.lang).to_string();
    }

    fn submit_workflow(&mut self) {
        self.run_states.clear();
        self.progress.clear();
        let workflow = snarl_to_workflow(&self.snarl, &self.schema_map);
        match self.backend.submit(workflow) {
            Ok(job_id) => {
                self.is_running = true;
                let short_id = &job_id[..job_id.len().min(8)];
                self.status_text = tr_fmt("Submitting {}", self.lang, &[&short_id]);
            }
            Err(err) => {
                self.is_running = false;
                self.status_text = tr_fmt("Submit failed: {}", self.lang, &[&err]);
            }
        }
    }

    fn render_topbar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("topbar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.strong("Anima Studio");
                ui.separator();
                ui.selectable_value(
                    &mut self.active_tab,
                    WorkspaceTab::Workflow,
                    tr("Workflow", self.lang),
                );
                ui.selectable_value(
                    &mut self.active_tab,
                    WorkspaceTab::Quantize,
                    tr("Quantize", self.lang),
                );
                ui.selectable_value(
                    &mut self.active_tab,
                    WorkspaceTab::Quality,
                    tr("Quality", self.lang),
                );
                ui.separator();
                ui.monospace(self.renderer_name);
                ui.separator();
                ui.label(&self.status_text);

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let run_btn = ui.add_enabled(
                        !self.is_running,
                        egui::Button::new(tr("Run Workflow", self.lang)),
                    );
                    if run_btn.clicked() {
                        self.submit_workflow();
                    }
                    let cancel_btn =
                        ui.add_enabled(self.is_running, egui::Button::new(tr("Cancel", self.lang)));
                    if cancel_btn.clicked() && self.backend.cancel() {
                        self.status_text = tr("Cancelling...", self.lang).to_string();
                    }
                    if ui.button(tr("Reset", self.lang)).clicked() {
                        self.reset_workflow();
                    }
                    if ui.button(self.lang.toggle().short_label()).clicked() {
                        self.lang = self.lang.toggle();
                        if !self.is_running {
                            self.status_text = tr_fmt(
                                "Ready ({} models, {})",
                                self.lang,
                                &[
                                    &self.backend.models().len(),
                                    &self.backend.models_dir().display(),
                                ],
                            );
                        }
                    }
                });
            });
        });
    }

    fn render_sidebar(&mut self, ui: &mut egui::Ui) {
        let mut do_refresh = false;
        let lang = self.lang;
        let models = self.backend.models();
        let categories = ordered_model_categories(models);

        egui::Panel::left("sidebar")
            .default_size(260.0)
            .resizable(true)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.heading(tr_fmt("Models ({})", lang, &[&models.len()]));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button(tr("Refresh", lang)).clicked() {
                                do_refresh = true;
                            }
                        });
                    });
                    ui.add_space(4.0);
                    for (cat, items) in categories {
                        let header =
                            format!("{} ({})", category_display_name(cat, lang), items.len());
                        egui::CollapsingHeader::new(header)
                            .id_salt(cat)
                            .default_open(!items.is_empty())
                            .show(ui, |ui| {
                                if items.is_empty() {
                                    ui.small(tr("No models found", lang));
                                } else {
                                    for model in items {
                                        render_model_card(ui, model);
                                    }
                                }
                            });
                    }
                    ui.add_space(8.0);
                    ui.separator();
                    ui.small(tr("Tip: right-click canvas to add nodes", lang));
                });
            });

        if do_refresh {
            self.refresh_models();
        }
    }
}

impl eframe::App for AnimaDesktopApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_events(ui.ctx());
        self.render_topbar(ui);
        self.render_sidebar(ui);

        let mut refresh_from_quant = false;
        egui::CentralPanel::default().show(ui, |ui| match self.active_tab {
            WorkspaceTab::Workflow => {
                let mut viewer = AnimaSnarlViewer {
                    schemas: &self.schema_map,
                    schema_list: self.backend.schemas(),
                    run_states: &self.run_states,
                    progress: &self.progress,
                    previews: &self.previews,
                    next_node_seq: &mut self.next_node_seq,
                    lang: self.lang,
                };
                let snarl_style = build_snarl_style(ui.visuals().dark_mode);
                SnarlWidget::new()
                    .id(egui::Id::unique("anima-snarl"))
                    .style(snarl_style)
                    .show(&mut self.snarl, &mut viewer, ui);
            }
            WorkspaceTab::Quantize => {
                refresh_from_quant = self.quant_panel.ui(ui, self.backend.models(), self.lang);
            }
            WorkspaceTab::Quality => {
                self.quality_panel
                    .ui(ui, self.latest_preview_rgb.as_ref(), self.lang);
            }
        });
        if refresh_from_quant {
            self.refresh_models();
        }
    }
}

fn category_display_name(category: &str, lang: Language) -> &str {
    match category {
        "diffusion_models" => tr("Diffusion Models", lang),
        "text_encoders" => tr("Text Encoders", lang),
        "vae" => tr("VAE", lang),
        "loras" => tr("LoRAs", lang),
        other => other,
    }
}

fn ordered_model_categories(models: &[ModelInfo]) -> Vec<(&str, Vec<&ModelInfo>)> {
    const KNOWN: [&str; 4] = ["diffusion_models", "text_encoders", "vae", "loras"];
    let mut grouped: BTreeMap<&str, Vec<&ModelInfo>> = BTreeMap::new();
    for cat in KNOWN {
        grouped.insert(cat, Vec::new());
    }
    for model in models {
        grouped
            .entry(model.category.as_str())
            .or_default()
            .push(model);
    }

    let mut ordered = Vec::with_capacity(grouped.len());
    for cat in KNOWN {
        if let Some(items) = grouped.remove(cat) {
            ordered.push((cat, items));
        }
    }
    for (cat, items) in grouped {
        ordered.push((cat, items));
    }
    ordered
}

fn render_model_card(ui: &mut egui::Ui, model: &ModelInfo) {
    ui.group(|ui| {
        ui.strong(&model.filename);
        let mut meta = format!("{:?} · {}", model.architecture, model.dtype);
        if let Some(anima) = &model.anima_meta {
            meta.push_str(&format!(" · {}b", anima.num_blocks));
            if anima.is_quantized {
                meta.push_str(" · quant");
            }
        }
        ui.small(meta);
    });
}

fn build_snarl_style(dark_mode: bool) -> SnarlStyle {
    let (node_fill, node_stroke, bg_fill, bg_pattern_stroke) = if dark_mode {
        (
            Color32::from_rgb(0x1f, 0x24, 0x30),
            Color32::from_rgb(0x33, 0x41, 0x55),
            Color32::from_rgb(0x0f, 0x17, 0x2a),
            Color32::from_rgb(0x1e, 0x29, 0x3b),
        )
    } else {
        (
            Color32::from_rgb(0xff, 0xff, 0xff),
            Color32::from_rgb(0xcb, 0xd5, 0xe1),
            Color32::from_rgb(0xf1, 0xf5, 0xf9),
            Color32::from_rgb(0xe2, 0xe8, 0xf0),
        )
    };

    SnarlStyle {
        node_layout: Some(NodeLayout::coil()),
        pin_placement: Some(PinPlacement::Edge),
        pin_size: Some(7.0),
        node_frame: Some(Frame {
            inner_margin: Margin::symmetric(12, 8),
            outer_margin: Margin::ZERO,
            corner_radius: CornerRadius::same(8),
            fill: node_fill,
            stroke: Stroke::new(1.0, node_stroke),
            shadow: egui::Shadow::NONE,
        }),
        bg_frame: Some(Frame {
            inner_margin: Margin::ZERO,
            outer_margin: Margin::ZERO,
            corner_radius: CornerRadius::ZERO,
            fill: bg_fill,
            stroke: Stroke::NONE,
            shadow: egui::Shadow::NONE,
        }),
        bg_pattern_stroke: Some(Stroke::new(1.0, bg_pattern_stroke)),
        ..SnarlStyle::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn luma(color: Color32) -> f32 {
        0.2126 * f32::from(color.r())
            + 0.7152 * f32::from(color.g())
            + 0.0722 * f32::from(color.b())
    }

    #[test]
    fn build_snarl_style_light_mode_uses_light_palette() {
        let style = build_snarl_style(false);
        let node_frame = style.node_frame.expect("node_frame set");
        let bg_frame = style.bg_frame.expect("bg_frame set");
        let pattern_stroke = style.bg_pattern_stroke.expect("bg_pattern_stroke set");

        assert!(luma(node_frame.fill) > 220.0);
        assert!(luma(bg_frame.fill) > 220.0);
        assert!(luma(pattern_stroke.color) > 180.0);
    }

    #[test]
    fn build_snarl_style_dark_mode_uses_dark_palette() {
        let style = build_snarl_style(true);
        let node_frame = style.node_frame.expect("node_frame set");
        let bg_frame = style.bg_frame.expect("bg_frame set");
        let pattern_stroke = style.bg_pattern_stroke.expect("bg_pattern_stroke set");

        assert!(luma(node_frame.fill) < 80.0);
        assert!(luma(bg_frame.fill) < 60.0);
        assert!(luma(pattern_stroke.color) < 80.0);
    }
}
