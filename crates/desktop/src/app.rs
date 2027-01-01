use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anima_core::{NodeSchema, ServerEvent, WorkflowGraph};
use anyhow::Result;
use egui::{Context, Pos2, TextureHandle};
use egui_snarl::Snarl;
use egui_snarl::ui::SnarlWidget;

use crate::app_helpers::{
    apply_seed_policy_to_snarl, build_snarl_style, decode_preview_texture, icon_pill_button,
    render_sidebar_panel, render_workflow_io_contents, set_or_spawn_load_image_node, theme_icon,
    topbar_tab_labels,
};
use crate::canvas_shader;
use crate::command_palette::{CommandPaletteState, PaletteCommand};
use egui_remixicon::icons;

use crate::fonts;
use crate::gallery_panel::{GalleryAction, GalleryPanelState};
use crate::graph::{
    NodeProgress, NodeRunState, UiNode, default_workflow, new_node_from_schema, snarl_to_workflow,
    workflow_to_snarl,
};
use crate::i18n::{Language, tr, tr_fmt};
use crate::motion::{self, ToastKind, ToastManager};
use crate::quality_panel::{PreviewRgb, QualityPanelState};
use crate::quant_panel::QuantizePanelState;
use crate::settings::{AppSettings, VramStrategySetting};
use crate::settings_panel::{SettingsAction, SettingsPanelState};
use crate::teacache_panel::TeaCachePanelState;
use crate::theme::{self, Palette};
use crate::ui_kit::{self, TabItem};
use crate::updater::UpdaterPanelState;
use crate::viewer::AnimaSnarlViewer;
use crate::worker::DesktopBackend;
use crate::workflow_io::{self, DroppedAction};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum WorkspaceTab {
    #[default]
    Workflow,
    Gallery,
    Quantize,
    TeaCache,
    Quality,
    Settings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum SeedMode {
    Fixed,
    #[default]
    Increment,
    Randomize,
}

impl SeedMode {
    fn label(self, lang: Language) -> &'static str {
        match self {
            SeedMode::Fixed => tr("Fixed", lang),
            SeedMode::Increment => tr("Increment", lang),
            SeedMode::Randomize => tr("Randomize", lang),
        }
    }
}

pub struct AnimaDesktopApp {
    backend: DesktopBackend,
    snarl: Snarl<UiNode>,
    schema_map: HashMap<String, NodeSchema>,
    run_states: HashMap<String, NodeRunState>,
    progress: HashMap<String, NodeProgress>,
    previews: HashMap<String, TextureHandle>,
    node_sizes: HashMap<String, egui::Vec2>,
    status_text: String,
    is_running: bool,
    pending_jobs: usize,
    next_node_seq: u64,
    renderer_name: &'static str,
    lang: Language,
    active_tab: WorkspaceTab,
    seed_mode: SeedMode,
    queue_count: usize,
    workflow_path_input: String,
    show_workflow_io: bool,
    saved_workflows: Vec<PathBuf>,
    last_vram_poll: Instant,
    cached_vram_mb: Option<(usize, usize)>,
    gallery_panel: GalleryPanelState,
    quant_panel: QuantizePanelState,
    teacache_panel: TeaCachePanelState,
    quality_panel: QualityPanelState,
    settings: AppSettings,
    settings_panel: SettingsPanelState,
    updater: UpdaterPanelState,
    latest_preview_rgb: Option<PreviewRgb>,
    toasts: ToastManager,
    command_palette: CommandPaletteState,
    canvas_shader_ready: bool,
}

impl AnimaDesktopApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        models_dir: PathBuf,
        renderer_name: &'static str,
        settings: AppSettings,
    ) -> Result<Self> {
        fonts::install_fonts(&cc.egui_ctx);
        theme::install_theme(&cc.egui_ctx);
        theme::apply_theme_preference(&cc.egui_ctx, settings.general.theme);
        let canvas_shader_ready = canvas_shader::init_canvas_shader(cc);
        let lang = settings.resolved_language();
        let backend = DesktopBackend::new(models_dir, cc.egui_ctx.clone())?;
        sync_backend_perf(&backend, &settings);
        let schema_map = build_schema_map(&backend);
        let snarl = workflow_to_snarl(&default_workflow(), &schema_map);
        let status_text = tr_fmt(
            "Ready ({} models, {})",
            lang,
            &[&backend.models().len(), &backend.models_dir().display()],
        );
        let quant_panel = QuantizePanelState::new(backend.models());
        let teacache_panel = TeaCachePanelState::new(backend.models_dir(), backend.models());
        let quality_panel = QualityPanelState::new(backend.models_dir());
        let settings_panel = SettingsPanelState::new(&settings);
        let cached_vram_mb = backend.vram_info_mb();
        let saved_workflows = workflow_io::list_saved_workflows(std::path::Path::new("workflows"));

        Ok(Self {
            backend,
            snarl,
            schema_map,
            run_states: HashMap::new(),
            progress: HashMap::new(),
            previews: HashMap::new(),
            node_sizes: HashMap::new(),
            status_text,
            is_running: false,
            pending_jobs: 0,
            next_node_seq: 1,
            renderer_name,
            lang,
            active_tab: WorkspaceTab::Workflow,
            seed_mode: SeedMode::Increment,
            queue_count: 1,
            workflow_path_input: "workflows/default.json".to_string(),
            show_workflow_io: false,
            saved_workflows,
            last_vram_poll: Instant::now(),
            cached_vram_mb,
            gallery_panel: GalleryPanelState::new(),
            quant_panel,
            teacache_panel,
            quality_panel,
            settings,
            settings_panel,
            updater: UpdaterPanelState::new(),
            latest_preview_rgb: None,
            toasts: ToastManager::default(),
            command_palette: CommandPaletteState::default(),
            canvas_shader_ready,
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
        self.teacache_panel.poll(ctx);
        self.quality_panel.poll(ctx);
        self.updater.poll();
        if self.last_vram_poll.elapsed() >= Duration::from_secs(1) {
            self.cached_vram_mb = self.backend.vram_info_mb();
            self.last_vram_poll = Instant::now();
        }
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
                if let Some((rgb, tex)) = decode_preview_texture(ctx, &node_id, &data_url) {
                    self.latest_preview_rgb = Some(rgb);
                    self.previews.insert(node_id, tex);
                }
            }
            ServerEvent::NodeFinished { node_id, .. } => {
                self.run_states.insert(node_id, NodeRunState::Done);
            }
            ServerEvent::WorkflowFinished { elapsed_ms, .. } => {
                self.pending_jobs = self.pending_jobs.saturating_sub(1);
                self.is_running = self.pending_jobs > 0;
                self.gallery_panel.mark_dirty();
                let msg = tr_fmt("Done in {} ms", self.lang, &[&elapsed_ms]);
                self.toasts.push(ToastKind::Success, msg.clone());
                self.status_text = msg;
            }
            ServerEvent::WorkflowCancelled { .. } => {
                self.pending_jobs = self.pending_jobs.saturating_sub(1);
                self.is_running = self.pending_jobs > 0;
                let msg = tr("Cancelled", self.lang).to_string();
                self.toasts.push(ToastKind::Warning, msg.clone());
                self.status_text = msg;
            }
            ServerEvent::Error {
                node_id, message, ..
            } => {
                self.pending_jobs = self.pending_jobs.saturating_sub(1);
                self.is_running = self.pending_jobs > 0;
                if let Some(id) = node_id {
                    self.run_states.insert(id, NodeRunState::Error);
                }
                let msg = tr_fmt("Error: {}", self.lang, &[&message]);
                self.toasts.push(ToastKind::Error, msg.clone());
                self.status_text = msg;
            }
        }
    }

    fn reset_workflow(&mut self) {
        self.snarl = workflow_to_snarl(&default_workflow(), &self.schema_map);
        self.run_states.clear();
        self.progress.clear();
        self.previews.clear();
        self.node_sizes.clear();
        self.status_text = tr("Workflow reset", self.lang).to_string();
    }

    fn apply_seed_policy(&mut self) {
        if self.seed_mode != SeedMode::Fixed {
            apply_seed_policy_to_snarl(&mut self.snarl, self.seed_mode == SeedMode::Randomize);
        }
    }

    fn load_workflow(&mut self, workflow: &WorkflowGraph, label: &str) {
        self.snarl = workflow_to_snarl(workflow, &self.schema_map);
        self.run_states.clear();
        self.progress.clear();
        self.node_sizes.clear();
        self.active_tab = WorkspaceTab::Workflow;
        self.status_text = tr_fmt("Loaded {}", self.lang, &[&label]);
    }

    fn set_or_spawn_load_image(&mut self, path: &std::path::Path) {
        set_or_spawn_load_image_node(
            &mut self.snarl,
            &self.schema_map,
            &mut self.next_node_seq,
            path,
        );
        self.active_tab = WorkspaceTab::Workflow;
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("image");
        self.status_text = tr_fmt("Loaded image {}", self.lang, &[&name]);
    }

    fn handle_dropped_files(&mut self, ctx: &Context) {
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        for file in dropped {
            let path = file.path();
            match workflow_io::inspect_dropped_file(path) {
                Ok(DroppedAction::LoadWorkflow(wf, label)) => {
                    self.load_workflow(&wf, &label);
                }
                Ok(DroppedAction::LoadImagePath(img_path)) => {
                    self.set_or_spawn_load_image(&img_path);
                }
                Err(err) => {
                    self.status_text = tr_fmt("Error: {}", self.lang, &[&err]);
                }
            }
        }
    }

    fn submit_workflow(&mut self) {
        self.run_states.clear();
        self.progress.clear();
        let count = self.queue_count.clamp(1, 16);
        let mut last_id = String::new();
        for i in 0..count {
            if i > 0 || self.seed_mode == SeedMode::Randomize {
                self.apply_seed_policy();
            }
            let workflow = snarl_to_workflow(&self.snarl, &self.schema_map);
            match self.backend.submit(workflow) {
                Ok(job_id) => {
                    self.pending_jobs += 1;
                    self.is_running = true;
                    last_id = job_id;
                }
                Err(err) => {
                    self.status_text = tr_fmt("Submit failed: {}", self.lang, &[&err]);
                    return;
                }
            }
        }
        if self.seed_mode == SeedMode::Increment {
            self.apply_seed_policy();
        }
        let short_id = &last_id[..last_id.len().min(8)];
        if count > 1 {
            self.status_text = tr_fmt("Queued {} jobs", self.lang, &[&count]);
        } else {
            self.status_text = tr_fmt("Submitting {}", self.lang, &[&short_id]);
        }
    }

    fn render_topbar_tabs(&mut self, ui: &mut egui::Ui) {
        let p = Palette::from_ui(ui);
        ui.label(
            egui::RichText::new("Anima Studio")
                .strong()
                .size(14.5)
                .color(p.text_primary),
        )
        .on_hover_text(self.renderer_name);
        let dot = self.updater.has_available_update().then_some(p.success);
        let labels = topbar_tab_labels(self.lang);
        let tabs = [
            TabItem {
                value: WorkspaceTab::Workflow,
                label: &labels[0],
                dot_color: None,
            },
            TabItem {
                value: WorkspaceTab::Gallery,
                label: &labels[1],
                dot_color: None,
            },
            TabItem {
                value: WorkspaceTab::Quantize,
                label: &labels[2],
                dot_color: None,
            },
            TabItem {
                value: WorkspaceTab::TeaCache,
                label: &labels[3],
                dot_color: None,
            },
            TabItem {
                value: WorkspaceTab::Quality,
                label: &labels[4],
                dot_color: None,
            },
            TabItem {
                value: WorkspaceTab::Settings,
                label: &labels[5],
                dot_color: dot,
            },
        ];
        ui_kit::segmented_tabs(ui, "topbar-workspace-tabs", &mut self.active_tab, &tabs);
        ui_kit::status_pill(ui, &self.status_text, self.is_running);
    }

    fn render_topbar_actions(&mut self, ui: &mut egui::Ui) {
        let run_text = tr("Run Workflow", self.lang);
        let run_lbl = format!("{} {run_text}", icons::PLAY_FILL);
        if ui_kit::accent_button(ui, &run_lbl, !self.is_running, true).clicked() {
            self.submit_workflow();
        }
        let cancel_text = tr("Cancel", self.lang);
        let cancel_lbl = format!("{} {cancel_text}", icons::STOP_FILL);
        if ui_kit::accent_button(ui, &cancel_lbl, self.is_running, false).clicked()
            && self.backend.cancel()
        {
            self.status_text = tr("Cancelling...", self.lang).to_string();
        }
        ui.add(
            egui::DragValue::new(&mut self.queue_count)
                .range(1..=16)
                .prefix("x"),
        );
        egui::ComboBox::from_id_salt("topbar-seed-mode")
            .width(86.0)
            .selected_text(self.seed_mode.label(self.lang))
            .show_ui(ui, |ui| {
                for mode in [SeedMode::Fixed, SeedMode::Increment, SeedMode::Randomize] {
                    ui.selectable_value(&mut self.seed_mode, mode, mode.label(self.lang));
                }
            });
        if icon_pill_button(ui, icons::SAVE_3_LINE, None, tr("Save / Load", self.lang)).clicked() {
            self.show_workflow_io = !self.show_workflow_io;
            if self.show_workflow_io {
                self.saved_workflows =
                    workflow_io::list_saved_workflows(std::path::Path::new("workflows"));
            }
        }
        if icon_pill_button(ui, icons::RESTART_LINE, None, tr("Reset", self.lang)).clicked() {
            self.reset_workflow();
        }
        if icon_pill_button(
            ui,
            theme_icon(self.settings.general.theme),
            None,
            tr("Theme (System / Dark / Light)", self.lang),
        )
        .clicked()
        {
            self.cycle_theme(ui.ctx());
        }
        if icon_pill_button(
            ui,
            icons::SEARCH_LINE,
            Some("Ctrl+K"),
            tr("Command Palette", self.lang),
        )
        .clicked()
        {
            self.command_palette.toggle();
        }
    }

    fn cycle_theme(&mut self, ctx: &Context) {
        self.settings.general.theme = self.settings.general.theme.cycle();
        theme::apply_theme_preference(ctx, self.settings.general.theme);
        let _ = self.settings.save();
    }

    fn exec_palette_command(&mut self, ctx: &Context, cmd: PaletteCommand) {
        match cmd {
            PaletteCommand::SwitchTab(idx) => {
                self.active_tab = match idx {
                    0 => WorkspaceTab::Workflow,
                    1 => WorkspaceTab::Gallery,
                    2 => WorkspaceTab::Quantize,
                    3 => WorkspaceTab::TeaCache,
                    4 => WorkspaceTab::Quality,
                    _ => WorkspaceTab::Settings,
                };
            }
            PaletteCommand::AddNode(id) => {
                if let Some(schema) = self.schema_map.get(&id) {
                    let nid = format!("n_{}", self.next_node_seq);
                    self.next_node_seq += 1;
                    self.snarl
                        .insert_node(Pos2::new(220.0, 220.0), new_node_from_schema(schema, nid));
                    self.active_tab = WorkspaceTab::Workflow;
                }
            }
            PaletteCommand::RunWorkflow if !self.is_running => self.submit_workflow(),
            PaletteCommand::CancelWorkflow if self.is_running => {
                if self.backend.cancel() {
                    self.status_text = tr("Cancelling...", self.lang).to_string();
                }
            }
            PaletteCommand::ToggleWorkflowIo => {
                self.show_workflow_io = !self.show_workflow_io;
            }
            PaletteCommand::ResetWorkflow => self.reset_workflow(),
            PaletteCommand::UnloadVram => {
                self.backend.unload_models();
                self.cached_vram_mb = self.backend.vram_info_mb();
                self.toasts
                    .push(ToastKind::Info, tr("VRAM unloaded", self.lang));
            }
            PaletteCommand::RefreshModels => self.refresh_models(),
            PaletteCommand::CycleTheme => self.cycle_theme(ctx),
            PaletteCommand::OpenWorkflow(path) => self.open_workflow_path(&path),
            _ => {}
        }
    }

    fn apply_settings_action(&mut self, ctx: &Context, action: SettingsAction) {
        if action.reset_defaults {
            self.settings = AppSettings::default();
            self.settings_panel.sync_inputs(&self.settings);
            self.settings.apply_runtime_overrides();
            theme::apply_theme_preference(ctx, self.settings.general.theme);
            self.lang = self.settings.resolved_language();
            self.backend
                .set_models_dir(self.settings.resolved_models_dir());
            self.backend
                .set_cache_max_entries(self.settings.performance.cache_max_entries);
            self.sync_panels_models_dir();
            self.save_settings_with_notice(
                tr("Settings reset to defaults.", self.lang).to_string(),
            );
            return;
        }
        if action.theme_changed {
            theme::apply_theme_preference(ctx, self.settings.general.theme);
        }
        if action.language_changed {
            self.lang = self.settings.resolved_language();
            self.refresh_ready_status();
        }
        if action.models_dir_changed {
            self.backend
                .set_models_dir(self.settings.resolved_models_dir());
            self.sync_panels_models_dir();
        }
        if action.runtime_changed {
            self.settings.apply_runtime_overrides();
            sync_backend_perf(&self.backend, &self.settings);
        }
        if action.clear_cache {
            self.backend.clear_cache();
            self.settings_panel
                .set_notice(tr("Execution cache cleared.", self.lang).to_string());
        }
        if action.save {
            self.save_settings_with_notice(tr("Settings saved.", self.lang).to_string());
        }
    }

    fn sync_panels_models_dir(&mut self) {
        let dir = self.backend.models_dir().to_path_buf();
        let models = self.backend.models();
        self.teacache_panel.set_models_dir(&dir, models);
        self.quality_panel.set_models_dir(&dir);
        self.schema_map = build_schema_map(&self.backend);
        self.refresh_ready_status();
    }

    fn refresh_ready_status(&mut self) {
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

    fn save_settings_with_notice(&mut self, ok_msg: String) {
        match self.settings.save() {
            Ok(()) => {
                self.toasts.push(ToastKind::Success, ok_msg.clone());
                self.settings_panel.set_notice(ok_msg);
            }
            Err(err) => {
                let msg = tr_fmt("Save failed: {}", self.lang, &[&err]);
                self.toasts.push(ToastKind::Error, msg.clone());
                self.settings_panel.set_error(msg);
            }
        }
    }

    fn render_topbar(&mut self, ui: &mut egui::Ui) {
        let p = Palette::from_ui(ui);
        let frame = egui::Frame::new()
            .fill(p.panel_bg)
            .inner_margin(egui::Margin::symmetric(12, 8))
            .stroke(egui::Stroke::new(1.0, p.border_subtle));
        egui::Panel::top("topbar").frame(frame).show(ui, |ui| {
            ui.horizontal(|ui| {
                self.render_topbar_tabs(ui);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    self.render_topbar_actions(ui);
                });
            });
        });
    }

    fn save_current_workflow(&mut self) {
        let path = PathBuf::from(self.workflow_path_input.trim());
        let wf = snarl_to_workflow(&self.snarl, &self.schema_map);
        match workflow_io::save_workflow_json(&path, &wf) {
            Ok(()) => {
                let label = path.display().to_string();
                let msg = tr_fmt("Saved {}", self.lang, &[&label]);
                self.toasts.push(ToastKind::Success, msg.clone());
                self.status_text = msg;
                self.saved_workflows =
                    workflow_io::list_saved_workflows(std::path::Path::new("workflows"));
            }
            Err(err) => {
                let msg = tr_fmt("Error: {}", self.lang, &[&err]);
                self.toasts.push(ToastKind::Error, msg.clone());
                self.status_text = msg;
            }
        }
    }

    fn open_workflow_path(&mut self, path: &std::path::Path) {
        match workflow_io::inspect_dropped_file(path) {
            Ok(DroppedAction::LoadWorkflow(wf, label)) => self.load_workflow(&wf, &label),
            Ok(DroppedAction::LoadImagePath(img)) => self.set_or_spawn_load_image(&img),
            Err(err) => {
                self.status_text = tr_fmt("Error: {}", self.lang, &[&err]);
            }
        }
    }

    fn render_workflow_io_bar(&mut self, ui: &mut egui::Ui) {
        let mut res = None;
        motion::animated_drawer(ui, "workflow-io-drawer", self.show_workflow_io, |ui| {
            res = Some(render_workflow_io_contents(
                ui,
                &mut self.workflow_path_input,
                &self.saved_workflows,
                self.lang,
            ));
        });
        if let Some(r) = res {
            if r.close_bar {
                self.show_workflow_io = false;
            }
            if r.do_save {
                self.save_current_workflow();
            }
            if let Some(path) = r.load_path {
                self.open_workflow_path(&path);
            }
        }
    }

    fn render_sidebar(&mut self, ui: &mut egui::Ui) {
        let prev_strategy = self.backend.vram_strategy();
        let prev_budget = self.backend.vram_budget_percent();
        let res = render_sidebar_panel(ui, &self.backend, self.cached_vram_mb, self.lang);
        let new_strategy = self.backend.vram_strategy();
        let new_budget = self.backend.vram_budget_percent();
        if new_strategy != prev_strategy || new_budget != prev_budget {
            self.settings.performance.vram_strategy =
                VramStrategySetting::from_strategy(new_strategy);
            self.settings.performance.vram_budget_percent = new_budget;
            let _ = self.settings.save();
        }
        if res.do_unload {
            self.backend.unload_models();
            self.cached_vram_mb = self.backend.vram_info_mb();
            let msg = tr("VRAM unloaded", self.lang).to_string();
            self.toasts.push(ToastKind::Info, msg.clone());
            self.status_text = msg;
        }
        if res.do_refresh {
            self.refresh_models();
        }
    }
}

fn sync_backend_perf(backend: &DesktopBackend, settings: &AppSettings) {
    backend.set_vram_strategy(settings.resolved_vram_strategy());
    backend.set_vram_budget_percent(settings.performance.vram_budget_percent);
    backend.set_cache_max_entries(settings.performance.cache_max_entries);
}

fn build_schema_map(backend: &DesktopBackend) -> HashMap<String, NodeSchema> {
    backend
        .schemas()
        .iter()
        .cloned()
        .map(|s| (s.id.clone(), s))
        .collect()
}

impl eframe::App for AnimaDesktopApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_events(ui.ctx());
        self.handle_dropped_files(ui.ctx());
        self.command_palette.handle_shortcut(ui.ctx());
        self.render_topbar(ui);
        self.render_sidebar(ui);

        let mut refresh_from_quant = false;
        let mut start_teacache_calib = false;
        let mut gallery_action: Option<GalleryAction> = None;
        let mut settings_action: Option<SettingsAction> = None;
        egui::CentralPanel::default().show(ui, |ui| {
            self.render_workflow_io_bar(ui);
            let tab_alpha = motion::reveal_alpha(
                ui.ctx(),
                egui::Id::unique("workspace-tab-fade"),
                motion::hash_key(self.active_tab as u8),
                0.16,
            );
            ui.multiply_opacity(tab_alpha);
            match self.active_tab {
                WorkspaceTab::Workflow => {
                    let mut viewer = AnimaSnarlViewer {
                        schemas: &self.schema_map,
                        schema_list: self.backend.schemas(),
                        run_states: &self.run_states,
                        progress: &self.progress,
                        previews: &self.previews,
                        node_sizes: &mut self.node_sizes,
                        output_max_y: HashMap::new(),
                        next_node_seq: &mut self.next_node_seq,
                        lang: self.lang,
                    };
                    let mut snarl_style = build_snarl_style(ui.visuals().dark_mode);
                    if self.canvas_shader_ready {
                        canvas_shader::paint_canvas_backdrop(
                            ui,
                            ui.available_rect_before_wrap(),
                            ui.visuals().dark_mode,
                            self.is_running,
                        );
                        if let Some(bg) = snarl_style.bg_frame.as_mut() {
                            bg.fill = egui::Color32::TRANSPARENT;
                        }
                        snarl_style.bg_pattern_stroke = Some(egui::Stroke::NONE);
                    }
                    SnarlWidget::new()
                        .id(egui::Id::unique("anima-snarl"))
                        .style(snarl_style)
                        .show(&mut self.snarl, &mut viewer, ui);
                }
                WorkspaceTab::Gallery => {
                    gallery_action = self.gallery_panel.ui(ui, self.lang);
                }
                WorkspaceTab::Quantize => {
                    refresh_from_quant = self.quant_panel.ui(ui, self.backend.models(), self.lang);
                }
                WorkspaceTab::TeaCache => {
                    start_teacache_calib =
                        self.teacache_panel.ui(ui, self.backend.models(), self.lang);
                }
                WorkspaceTab::Quality => {
                    self.quality_panel
                        .ui(ui, self.latest_preview_rgb.as_ref(), self.lang);
                }
                WorkspaceTab::Settings => {
                    let effective_dir = self.backend.models_dir().to_path_buf();
                    let model_count = self.backend.models().len();
                    settings_action = Some(self.settings_panel.ui(
                        ui,
                        &mut self.settings,
                        &mut self.updater,
                        &effective_dir,
                        model_count,
                        self.lang,
                    ));
                }
            }
        });
        if let Some(action) = settings_action {
            self.apply_settings_action(ui.ctx(), action);
        }
        if refresh_from_quant {
            self.refresh_models();
        }
        if start_teacache_calib {
            self.backend.unload_models();
            self.cached_vram_mb = self.backend.vram_info_mb();
            self.teacache_panel.start(ui.ctx().clone());
        }
        if let Some(action) = gallery_action {
            match action {
                GalleryAction::RestoreWorkflow(wf, name) => self.load_workflow(&wf, &name),
                GalleryAction::SendToQualityRef(path) => {
                    self.quality_panel.set_reference_file(path);
                    self.active_tab = WorkspaceTab::Quality;
                }
                GalleryAction::SendToQualityCand(path) => {
                    self.quality_panel.add_candidate_file(path);
                    self.active_tab = WorkspaceTab::Quality;
                }
                GalleryAction::UseAsImg2Img(path) => self.set_or_spawn_load_image(&path),
            }
        }
        let cmd = self.command_palette.ui(
            ui.ctx(),
            self.backend.schemas(),
            &self.saved_workflows,
            self.is_running,
            self.lang,
        );
        if let Some(cmd) = cmd {
            self.exec_palette_command(ui.ctx(), cmd);
        }
        self.toasts.render(ui.ctx());
    }
}
