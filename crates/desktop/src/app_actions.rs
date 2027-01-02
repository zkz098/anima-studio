use std::path::PathBuf;

use egui::Context;
use egui_remixicon::icons;
use egui_snarl::ui::SnarlWidget;
use foldhash::{HashMap, HashMapExt};

use super::{AnimaDesktopApp, WorkspaceTab, sync_backend_perf};
use crate::annotations::{self, EditorActionCtx, GlobalShortcut, ShortcutAction, ViewerAction};
use crate::app_helpers::{apply_preview_event, build_snarl_style, render_workflow_io_contents};
use crate::canvas_shader;
use crate::command_palette::PaletteCommand;
use crate::graph::{NodeProgress, NodeRunState, new_node_from_schema, snarl_to_workflow};
use crate::i18n::{tr, tr_fmt};
use crate::model_hub::{missing_starter_pack_ids, missing_summary, missing_tokenizer_ids};
use crate::motion::{self, ToastKind};
use crate::settings::AppSettings;
use crate::settings_panel::SettingsAction;
use crate::theme::{self, Palette};
use crate::viewer::AnimaSnarlViewer;
use crate::workflow_io::{self, DroppedAction};
use crate::workflow_layout::{self, MinimapAction};
use crate::workflow_panel::WorkflowPanelAction;

impl AnimaDesktopApp {
    pub(super) fn editor_ctx(&mut self) -> EditorActionCtx<'_> {
        EditorActionCtx {
            snarl: &mut self.snarl,
            groups: &mut self.groups,
            history: &mut self.history,
            clipboard: &mut self.clipboard,
            schema_map: &self.schema_map,
            next_node_seq: &mut self.next_node_seq,
            status_text: &mut self.status_text,
            lang: self.lang,
        }
    }

    pub(super) fn apply_undo(&mut self) {
        let mut ed = self.editor_ctx();
        annotations::apply_undo(&mut ed);
        self.autosave_dirty = true;
    }

    pub(super) fn apply_redo(&mut self) {
        let mut ed = self.editor_ctx();
        annotations::apply_redo(&mut ed);
        self.autosave_dirty = true;
    }

    pub(super) fn handle_global_shortcuts(&mut self, ctx: &Context) {
        if self.lightbox.is_open() {
            return;
        }
        let Some(action) = annotations::poll_global_shortcut(ctx) else {
            return;
        };
        match action {
            GlobalShortcut::RunWorkflow if !self.is_running => self.submit_workflow(),
            GlobalShortcut::RunWorkflow => {}
            GlobalShortcut::SaveWorkflow => self.quick_save_workflow(),
            GlobalShortcut::ToggleSidebar => self.sidebar_open = !self.sidebar_open,
        }
    }

    pub(super) fn quick_save_workflow(&mut self) {
        let wf = snarl_to_workflow(&self.snarl, &self.schema_map, &self.groups);
        match self.workflow_panel.quick_save_active(&wf) {
            Some(Ok(saved)) => {
                self.saved_baseline = wf;
                self.flush_autosave();
                let msg = tr_fmt("Saved {}", self.lang, &[&saved.name]);
                self.toasts.push(ToastKind::Success, msg.clone());
                self.status_text = msg;
            }
            Some(Err(err)) => {
                let msg = tr_fmt("Error: {}", self.lang, &[&err]);
                self.toasts.push(ToastKind::Error, msg.clone());
                self.status_text = msg;
            }
            None => {
                self.active_tab = WorkspaceTab::Workflow;
                self.workflow_panel.open_for_save();
                self.toasts.push(
                    ToastKind::Info,
                    tr("Enter a workflow name to save", self.lang),
                );
            }
        }
    }

    pub(super) fn flush_autosave(&mut self) {
        let wf = snarl_to_workflow(&self.snarl, &self.schema_map, &self.groups);
        self.workflow_panel.save_autosave(&wf);
        self.autosave_dirty = false;
        self.last_autosave = std::time::Instant::now();
    }

    pub(super) fn is_workflow_dirty(&self) -> bool {
        self.history.current() != Some(&self.saved_baseline)
    }

    pub(super) fn handle_event(&mut self, ctx: &Context, event: anima_core::ServerEvent) {
        match event {
            anima_core::ServerEvent::JobQueued { job_id } => {
                self.is_running = true;
                let short_id = &job_id[..job_id.len().min(8)];
                self.status_text = tr_fmt("Queued {}", self.lang, &[&short_id]);
            }
            anima_core::ServerEvent::NodeStarted {
                node_id, node_type, ..
            } => {
                self.run_states.insert(node_id, NodeRunState::Running);
                self.status_text = tr_fmt("Running {}", self.lang, &[&node_type]);
            }
            anima_core::ServerEvent::NodeCached { node_id, .. } => {
                self.run_states.insert(node_id, NodeRunState::Cached);
            }
            anima_core::ServerEvent::NodeSkipped { node_id, mode, .. } => {
                self.run_states.insert(node_id, NodeRunState::Skipped(mode));
            }
            anima_core::ServerEvent::StepProgress {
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
            ev @ (anima_core::ServerEvent::ImagePreview { .. }
            | anima_core::ServerEvent::ImagePreviewRaw { .. }) => {
                apply_preview_event(ctx, ev, &mut self.latest_preview_rgb, &mut self.previews);
            }
            anima_core::ServerEvent::NodeFinished { node_id, .. } => {
                self.run_states.insert(node_id, NodeRunState::Done);
            }
            anima_core::ServerEvent::WorkflowFinished { elapsed_ms, .. } => {
                self.pending_jobs = self.pending_jobs.saturating_sub(1);
                self.is_running = self.pending_jobs > 0;
                self.gallery_panel.mark_dirty();
                let msg = tr_fmt("Done in {} ms", self.lang, &[&elapsed_ms]);
                self.toasts.push(ToastKind::Success, msg.clone());
                self.status_text = msg;
            }
            anima_core::ServerEvent::WorkflowCancelled { .. } => {
                self.pending_jobs = self.pending_jobs.saturating_sub(1);
                self.is_running = self.pending_jobs > 0;
                let msg = tr("Cancelled", self.lang).to_string();
                self.toasts.push(ToastKind::Warning, msg.clone());
                self.status_text = msg;
            }
            anima_core::ServerEvent::Error {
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

    pub(super) fn request_fit_view(&mut self, ctx: &Context) {
        self.pending_auto_fit = 1;
        ctx.request_repaint();
    }

    pub(super) fn auto_layout_workflow(&mut self, ctx: &Context) {
        let count = workflow_layout::auto_layout_snarl(
            &mut self.snarl,
            &self.schema_map,
            &self.rendered_node_sizes,
            &self.node_sizes,
        );
        if count > 0 {
            self.history.push_if_changed(snarl_to_workflow(
                &self.snarl,
                &self.schema_map,
                &self.groups,
            ));
            self.pending_auto_fit = 2;
            ctx.request_repaint();
            self.status_text = tr("Auto layout applied", self.lang).to_string();
        }
    }

    pub(super) fn render_workflow_canvas(&mut self, ui: &mut egui::Ui) {
        if !self.lightbox.is_open()
            && let Some(action) = annotations::poll_workflow_shortcut(ui.ctx())
        {
            match action {
                ShortcutAction::AutoLayout => self.auto_layout_workflow(ui.ctx()),
                ShortcutAction::FitView => self.request_fit_view(ui.ctx()),
                other => {
                    let mut ed = self.editor_ctx();
                    annotations::execute_shortcut(ui.ctx(), other, &mut ed);
                    self.autosave_dirty = true;
                }
            }
        }
        let canvas_rect = ui.available_rect_before_wrap();
        self.last_canvas_rect = canvas_rect;
        if self.pending_auto_fit > 0 && canvas_rect.width() > 64.0 && canvas_rect.height() > 64.0 {
            if let Some(bounds) = workflow_layout::compute_graph_bounds(
                &self.snarl,
                &self.groups,
                &self.schema_map,
                &self.rendered_node_sizes,
                &self.node_sizes,
            ) {
                self.pending_transform =
                    Some(workflow_layout::compute_fit_transform(bounds, canvas_rect));
            }
            self.pending_auto_fit -= 1;
            if self.pending_auto_fit > 0 {
                ui.ctx().request_repaint();
            }
        }
        let dark_mode = ui.visuals().dark_mode;
        let mut viewer = AnimaSnarlViewer {
            schemas: &self.schema_map,
            schema_list: self.backend.schemas(),
            run_states: &self.run_states,
            progress: &self.progress,
            previews: &self.previews,
            node_sizes: &mut self.node_sizes,
            rendered_node_sizes: &mut self.rendered_node_sizes,
            output_max_y: HashMap::new(),
            next_node_seq: &mut self.next_node_seq,
            groups: &mut self.groups,
            to_global: self.last_snarl_transform,
            pending_transform: &mut self.pending_transform,
            pending_action: None,
            connect_error: None,
            dark_mode,
            lang: self.lang,
        };
        let mut snarl_style = build_snarl_style(dark_mode);
        if self.canvas_shader_ready {
            canvas_shader::paint_canvas_backdrop(ui, canvas_rect, dark_mode, self.is_running);
            if let Some(bg) = snarl_style.bg_frame.as_mut() {
                bg.fill = egui::Color32::TRANSPARENT;
            }
            snarl_style.bg_pattern_stroke = Some(egui::Stroke::NONE);
        }
        SnarlWidget::new()
            .id(egui::Id::unique("anima-snarl"))
            .style(snarl_style)
            .show(&mut self.snarl, &mut viewer, ui);
        self.last_snarl_transform = viewer.to_global;
        let pending = viewer.pending_action;
        if let Some(err) = viewer.connect_error {
            self.toasts.push(ToastKind::Warning, err.clone());
            self.status_text = err;
        }
        annotations::interact_groups_overlay(
            ui,
            &mut self.groups,
            &mut self.snarl,
            self.last_snarl_transform,
            canvas_rect,
            self.lang,
        );
        if let Some(action) = pending {
            match action {
                ViewerAction::AutoLayout => self.auto_layout_workflow(ui.ctx()),
                ViewerAction::FitView => self.request_fit_view(ui.ctx()),
                ViewerAction::OpenPreviewLightbox(title, tex) => {
                    self.lightbox.open(title, tex);
                }
                other => {
                    let mut ed = self.editor_ctx();
                    annotations::execute_viewer_action(ui.ctx(), other, &mut ed);
                    self.autosave_dirty = true;
                }
            }
        }
        match workflow_layout::render_minimap(
            ui,
            canvas_rect,
            &self.snarl,
            &self.groups,
            &self.schema_map,
            &self.run_states,
            &self.rendered_node_sizes,
            &self.node_sizes,
            self.last_snarl_transform,
            &mut self.minimap,
            self.lang,
        ) {
            MinimapAction::None => {}
            MinimapAction::PanToTransform(tf) => {
                self.pending_transform = Some(tf);
                self.pending_auto_fit = 0;
                ui.ctx().request_repaint();
            }
            MinimapAction::FitView => self.request_fit_view(ui.ctx()),
            MinimapAction::AutoLayout => self.auto_layout_workflow(ui.ctx()),
        }
        if !ui.ctx().input(|i| i.pointer.any_down())
            && self.history.push_if_changed(snarl_to_workflow(
                &self.snarl,
                &self.schema_map,
                &self.groups,
            ))
        {
            self.autosave_dirty = true;
        }
    }

    pub(super) fn exec_palette_command(&mut self, ctx: &Context, cmd: PaletteCommand) {
        match cmd {
            PaletteCommand::SwitchTab(idx) => {
                self.active_tab = match idx {
                    0 => WorkspaceTab::Workflow,
                    1 => WorkspaceTab::Gallery,
                    2 => WorkspaceTab::Quantize,
                    3 => WorkspaceTab::TeaCache,
                    4 => WorkspaceTab::Quality,
                    5 => WorkspaceTab::Models,
                    _ => WorkspaceTab::Settings,
                };
            }
            PaletteCommand::AddNode(id) => {
                if let Some(schema) = self.schema_map.get(&id) {
                    let nid = format!("n_{}", self.next_node_seq);
                    self.next_node_seq += 1;
                    let pos = workflow_layout::find_open_node_pos(
                        &self.snarl,
                        self.last_snarl_transform,
                        self.last_canvas_rect,
                    );
                    self.snarl
                        .insert_node(pos, new_node_from_schema(schema, nid));
                    self.active_tab = WorkspaceTab::Workflow;
                }
            }
            PaletteCommand::AutoLayout => {
                self.auto_layout_workflow(ctx);
                self.active_tab = WorkspaceTab::Workflow;
            }
            PaletteCommand::FitView => {
                self.request_fit_view(ctx);
                self.active_tab = WorkspaceTab::Workflow;
            }
            PaletteCommand::RunWorkflow if !self.is_running => self.submit_workflow(),
            PaletteCommand::CancelWorkflow if self.is_running => {
                if self.backend.cancel() {
                    self.status_text = tr("Cancelling...", self.lang).to_string();
                }
            }
            PaletteCommand::SaveWorkflow => self.quick_save_workflow(),
            PaletteCommand::ToggleSidebar => self.sidebar_open = !self.sidebar_open,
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
            PaletteCommand::OpenLibraryWorkflow(id) => {
                match self.workflow_panel.open_workflow_by_id(&id) {
                    Ok((meta, wf)) => {
                        self.load_workflow(&wf, &meta.name);
                        self.toasts.push(
                            ToastKind::Info,
                            tr_fmt("Loaded {}", self.lang, &[&meta.name]),
                        );
                    }
                    Err(err) => {
                        let msg = tr_fmt("Error: {}", self.lang, &[&err]);
                        self.toasts.push(ToastKind::Error, msg.clone());
                        self.status_text = msg;
                    }
                }
            }
            _ => {}
        }
    }

    pub(super) fn apply_settings_action(&mut self, ctx: &Context, action: SettingsAction) {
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

    pub(super) fn resolved_tokenizer_dir(&self) -> PathBuf {
        anima_models::anima::AnimaTokenizer::resolve_dir(Some(self.backend.models_dir()))
    }

    pub(super) fn poll_models_panel(&mut self) {
        let dl_poll = self.models_panel.poll();
        for name in dl_poll.completed_items {
            self.toasts.push(
                ToastKind::Success,
                tr_fmt("Downloaded {}", self.lang, &[&name]),
            );
        }
        if let Some(err) = dl_poll.failed_error {
            self.toasts.push(
                ToastKind::Error,
                tr_fmt("Download failed: {}", self.lang, &[&err]),
            );
        } else if dl_poll.cancelled {
            self.toasts
                .push(ToastKind::Warning, tr("Cancelled", self.lang));
        }
        if dl_poll.needs_model_refresh {
            self.refresh_models();
        }
    }

    pub(super) fn render_missing_assets_banner(&mut self, ui: &mut egui::Ui, ctx: &Context) {
        if self.dismissed_missing_banner || self.models_panel.is_downloading() {
            return;
        }
        let models_dir = self.backend.models_dir().to_path_buf();
        let tok_dir = self.resolved_tokenizer_dir();
        let summary = missing_summary(&models_dir, &tok_dir, self.backend.models());
        if !summary.any_missing() {
            return;
        }
        let msg = if summary.missing_tokenizers {
            tr(
                "Required tokenizers are missing. Download them to run workflows.",
                self.lang,
            )
        } else {
            tr(
                "Required model files are missing. Open Model Hub to download the starter pack.",
                self.lang,
            )
        };
        let p = Palette::from_ui(ui);
        let frame = egui::Frame::new()
            .fill(p.surface_recessed)
            .stroke(egui::Stroke::new(1.0, p.warning))
            .corner_radius(egui::CornerRadius::same(6))
            .inner_margin(egui::Margin::symmetric(10, 6));
        frame.show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(p.warning, icons::DOWNLOAD_CLOUD_2_LINE);
                ui.label(msg);
                if summary.missing_tokenizers
                    && ui.button(tr("Download Tokenizers", self.lang)).clicked()
                {
                    let ids = missing_tokenizer_ids(&models_dir, &tok_dir);
                    self.models_panel.start_download_ids(
                        ids,
                        models_dir.clone(),
                        tok_dir.clone(),
                        self.settings.downloads.mirror,
                        self.settings.downloads.hf_token.clone(),
                        ctx.clone(),
                    );
                }
                if ui.button(tr("Download Starter Pack", self.lang)).clicked() {
                    let ids =
                        missing_starter_pack_ids(&models_dir, &tok_dir, self.backend.models());
                    self.models_panel.start_download_ids(
                        ids,
                        models_dir.clone(),
                        tok_dir.clone(),
                        self.settings.downloads.mirror,
                        self.settings.downloads.hf_token.clone(),
                        ctx.clone(),
                    );
                }
                if ui.button(tr("Open Model Hub", self.lang)).clicked() {
                    self.active_tab = WorkspaceTab::Models;
                }
                if ui.small_button("×").clicked() {
                    self.dismissed_missing_banner = true;
                }
            });
        });
    }

    pub(super) fn save_current_workflow(&mut self) {
        let path = PathBuf::from(self.workflow_path_input.trim());
        let wf = snarl_to_workflow(&self.snarl, &self.schema_map, &self.groups);
        match workflow_io::save_workflow_file(&path, &wf) {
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

    pub(super) fn open_workflow_path(&mut self, path: &std::path::Path) {
        match workflow_io::inspect_dropped_file(path) {
            Ok(DroppedAction::LoadWorkflow(wf, label)) => self.load_workflow(&wf, &label),
            Ok(DroppedAction::LoadImagePath(img)) => self.set_or_spawn_load_image(&img),
            Err(err) => {
                self.status_text = tr_fmt("Error: {}", self.lang, &[&err]);
            }
        }
    }

    pub(super) fn render_workflow_io_bar(&mut self, ui: &mut egui::Ui) {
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

    pub(super) fn apply_workflow_panel_actions(&mut self, actions: Vec<WorkflowPanelAction>) {
        for action in actions {
            match action {
                WorkflowPanelAction::LoadWorkflow { name, workflow } => {
                    self.load_workflow(&workflow, &name);
                    self.toasts
                        .push(ToastKind::Info, tr_fmt("Loaded {}", self.lang, &[&name]));
                }
                WorkflowPanelAction::SaveCurrent {
                    update_id,
                    name,
                    description,
                    tags,
                } => {
                    let wf = snarl_to_workflow(&self.snarl, &self.schema_map, &self.groups);
                    match self.workflow_panel.save_workflow(
                        update_id.as_deref(),
                        &name,
                        &description,
                        tags,
                        &wf,
                    ) {
                        Ok(saved) => {
                            self.saved_baseline = wf;
                            self.flush_autosave();
                            let msg = tr_fmt("Saved {}", self.lang, &[&saved.name]);
                            self.toasts.push(ToastKind::Success, msg.clone());
                            self.status_text = msg;
                        }
                        Err(err) => {
                            let msg = tr_fmt("Error: {}", self.lang, &[&err]);
                            self.toasts.push(ToastKind::Error, msg.clone());
                            self.status_text = msg;
                        }
                    }
                }
                WorkflowPanelAction::ExportCurrentToFile(path) => {
                    let wf = snarl_to_workflow(&self.snarl, &self.schema_map, &self.groups);
                    match workflow_io::save_workflow_file(&path, &wf) {
                        Ok(()) => {
                            let label = path.display().to_string();
                            let msg = tr_fmt("Saved {}", self.lang, &[&label]);
                            self.toasts.push(ToastKind::Success, msg.clone());
                            self.status_text = msg;
                            self.saved_workflows = workflow_io::list_saved_workflows(
                                std::path::Path::new("workflows"),
                            );
                        }
                        Err(err) => {
                            let msg = tr_fmt("Error: {}", self.lang, &[&err]);
                            self.toasts.push(ToastKind::Error, msg.clone());
                            self.status_text = msg;
                        }
                    }
                }
                WorkflowPanelAction::ImportFile(path) => {
                    self.open_workflow_path(&path);
                }
                WorkflowPanelAction::ToastInfo(msg) => {
                    self.toasts.push(ToastKind::Info, msg.clone());
                    self.status_text = msg;
                }
                WorkflowPanelAction::ToastSuccess(msg) => {
                    self.toasts.push(ToastKind::Success, msg.clone());
                    self.status_text = msg;
                }
                WorkflowPanelAction::ToastError(err) => {
                    let msg = tr_fmt("Error: {}", self.lang, &[&err]);
                    self.toasts.push(ToastKind::Error, msg.clone());
                    self.status_text = msg;
                }
            }
        }
    }
}
