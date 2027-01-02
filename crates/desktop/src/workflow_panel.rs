use std::path::{Path, PathBuf};

use anima_core::WorkflowGraph;
use egui_remixicon::icons;

use crate::file_dialog;
use crate::i18n::{Language, tr, tr_fmt};
use crate::theme::Palette;
use crate::ui_kit;
use crate::workflow_io;
use crate::workflow_store::{WorkflowMeta, WorkflowStore, normalize_tags};

pub enum WorkflowPanelAction {
    LoadWorkflow {
        name: String,
        workflow: WorkflowGraph,
    },
    SaveCurrent {
        update_id: Option<String>,
        name: String,
        description: String,
        tags: Vec<String>,
    },
    ExportCurrentToFile(PathBuf),
    ImportFile(PathBuf),
    ToastInfo(String),
    ToastSuccess(String),
    ToastError(String),
}

pub struct WorkflowLibraryPanelState {
    pub open: bool,
    store: Option<WorkflowStore>,
    store_error: Option<String>,
    items: Vec<WorkflowMeta>,
    active_id: Option<String>,
    name_input: String,
    tags_input: String,
    desc_input: String,
    search_query: String,
    confirm_delete_id: Option<String>,
}

impl WorkflowLibraryPanelState {
    pub fn new() -> Self {
        let (store, store_error, items) = match WorkflowStore::open_default() {
            Ok(store) => {
                let _ = store.import_directory(Path::new("workflows"));
                let items = store.list_meta().unwrap_or_default();
                (Some(store), None, items)
            }
            Err(err) => {
                tracing::warn!(error = %err, "failed to open workflow redb store");
                (None, Some(err.to_string()), Vec::new())
            }
        };
        Self {
            open: false,
            store,
            store_error,
            items,
            active_id: None,
            name_input: String::new(),
            tags_input: String::new(),
            desc_input: String::new(),
            search_query: String::new(),
            confirm_delete_id: None,
        }
    }

    pub fn toggle(&mut self) {
        self.open = !self.open;
        if self.open {
            self.refresh();
        }
    }

    pub fn refresh(&mut self) {
        let Some(store) = &self.store else {
            return;
        };
        match store.list_meta() {
            Ok(items) => {
                self.items = items;
                self.store_error = None;
            }
            Err(err) => {
                self.store_error = Some(err.to_string());
            }
        }
    }

    pub fn clear_active(&mut self) {
        self.active_id = None;
    }

    pub fn items(&self) -> &[WorkflowMeta] {
        &self.items
    }

    pub fn open_for_save(&mut self) {
        self.open = true;
        self.refresh();
    }

    pub fn load_autosave(&self) -> Option<WorkflowGraph> {
        self.store
            .as_ref()
            .and_then(|s| s.load_autosave().ok().flatten())
            .filter(|wf| !wf.nodes.is_empty())
    }

    pub fn save_autosave(&self, workflow: &WorkflowGraph) {
        if let Some(store) = &self.store
            && let Err(err) = store.save_autosave(workflow)
        {
            tracing::warn!(error = %err, "failed to write autosave workflow");
        }
    }

    pub fn open_workflow_by_id(
        &mut self,
        id: &str,
    ) -> anyhow::Result<(WorkflowMeta, WorkflowGraph)> {
        let store = self
            .store
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("workflow database is unavailable"))?;
        let (meta, workflow) = store.get_workflow(id)?;
        self.active_id = Some(meta.id.clone());
        self.name_input = meta.name.clone();
        self.desc_input = meta.description.clone();
        self.tags_input = meta.tags.join(", ");
        Ok((meta, workflow))
    }

    pub fn quick_save_active(
        &mut self,
        workflow: &WorkflowGraph,
    ) -> Option<anyhow::Result<WorkflowMeta>> {
        let active_id = self.active_id.clone()?;
        let name = self.name_input.trim().to_string();
        if name.is_empty() {
            return None;
        }
        let desc = self.desc_input.trim().to_string();
        let tags = normalize_tags(&self.tags_input);
        Some(self.save_workflow(Some(&active_id), &name, &desc, tags, workflow))
    }

    pub fn save_workflow(
        &mut self,
        update_id: Option<&str>,
        name: &str,
        description: &str,
        tags: Vec<String>,
        workflow: &WorkflowGraph,
    ) -> anyhow::Result<WorkflowMeta> {
        let store = self
            .store
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("workflow database is unavailable"))?;
        let saved = match update_id {
            Some(id) => store.update_workflow(id, name, description, tags, workflow)?,
            None => store.save_new(name, description, tags, workflow)?,
        };
        self.active_id = Some(saved.id.clone());
        self.name_input = saved.name.clone();
        self.desc_input = saved.description.clone();
        self.tags_input = saved.tags.join(", ");
        self.refresh();
        Ok(saved)
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, lang: Language) -> Vec<WorkflowPanelAction> {
        if !self.open {
            return Vec::new();
        }
        let mut actions = Vec::new();
        let p = Palette::from_ui(ui);
        let frame = egui::Frame::new()
            .fill(p.panel_bg)
            .inner_margin(egui::Margin::symmetric(10, 10))
            .stroke(egui::Stroke::new(1.0, p.border_subtle));
        egui::Panel::right("workflow-library-drawer")
            .default_size(310.0)
            .min_size(250.0)
            .max_size(460.0)
            .resizable(true)
            .frame(frame)
            .show(ui, |ui| {
                self.render_header(ui, lang);
                ui.add_space(6.0);
                self.render_save_form(ui, lang, &mut actions);
                ui.add_space(6.0);
                ui.separator();
                self.render_search_and_list(ui, lang, &mut actions);
                ui.separator();
                self.render_file_io_footer(ui, lang, &mut actions);
            });
        actions
    }

    fn render_header(&mut self, ui: &mut egui::Ui, lang: Language) {
        ui.horizontal(|ui| {
            let title = tr("Workflow Library", lang);
            ui.strong(format!(
                "{} {title} ({})",
                icons::FLOW_CHART,
                self.items.len()
            ));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .small_button(icons::CLOSE_LINE)
                    .on_hover_text(tr("Close", lang))
                    .clicked()
                {
                    self.open = false;
                }
                if ui
                    .small_button(icons::REFRESH_LINE)
                    .on_hover_text(tr("Refresh", lang))
                    .clicked()
                {
                    self.refresh();
                }
            });
        });
        if let Some(store) = &self.store {
            let p = Palette::from_ui(ui);
            let path_str = store.db_path().display().to_string();
            ui.label(
                egui::RichText::new("redb · TOML")
                    .size(11.0)
                    .color(p.text_muted),
            )
            .on_hover_text(path_str);
        }
        if let Some(err) = &self.store_error {
            let p = Palette::from_ui(ui);
            ui.colored_label(p.error, err);
        }
    }

    fn render_save_form(
        &mut self,
        ui: &mut egui::Ui,
        lang: Language,
        actions: &mut Vec<WorkflowPanelAction>,
    ) {
        let p = Palette::from_ui(ui);
        let box_frame = egui::Frame::new()
            .fill(p.surface_recessed)
            .corner_radius(egui::CornerRadius::same(6))
            .inner_margin(egui::Margin::same(8))
            .stroke(egui::Stroke::new(1.0, p.border_subtle));
        box_frame.show(ui, |ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.name_input)
                    .desired_width(f32::INFINITY)
                    .hint_text(tr("Workflow name...", lang)),
            );
            ui.add_space(4.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.tags_input)
                    .desired_width(f32::INFINITY)
                    .hint_text(tr("Tags (comma-separated)", lang)),
            );
            ui.add_space(4.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.desc_input)
                    .desired_width(f32::INFINITY)
                    .hint_text(tr("Notes (optional)", lang)),
            );
            ui.add_space(6.0);
            let can_save = !self.name_input.trim().is_empty() && self.store.is_some();
            ui.horizontal(|ui| {
                let save_text = if self.active_id.is_some() {
                    tr("Update", lang)
                } else {
                    tr("Save to Library", lang)
                };
                let save_label = format!("{} {save_text}", icons::SAVE_3_LINE);
                if ui_kit::accent_button(ui, &save_label, can_save, true).clicked() {
                    actions.push(WorkflowPanelAction::SaveCurrent {
                        update_id: self.active_id.clone(),
                        name: self.name_input.trim().to_string(),
                        description: self.desc_input.trim().to_string(),
                        tags: normalize_tags(&self.tags_input),
                    });
                }
                if self.active_id.is_some()
                    && ui
                        .add_enabled(can_save, egui::Button::new(tr("Save as New", lang)))
                        .clicked()
                {
                    actions.push(WorkflowPanelAction::SaveCurrent {
                        update_id: None,
                        name: self.name_input.trim().to_string(),
                        description: self.desc_input.trim().to_string(),
                        tags: normalize_tags(&self.tags_input),
                    });
                }
            });
        });
    }

    fn render_search_and_list(
        &mut self,
        ui: &mut egui::Ui,
        lang: Language,
        actions: &mut Vec<WorkflowPanelAction>,
    ) {
        ui.horizontal(|ui| {
            ui.label(icons::SEARCH_LINE);
            ui.add(
                egui::TextEdit::singleline(&mut self.search_query)
                    .desired_width(f32::INFINITY)
                    .hint_text(tr("Search saved workflows...", lang)),
            );
        });
        ui.add_space(4.0);

        let query = self.search_query.trim().to_ascii_lowercase();
        let filtered: Vec<WorkflowMeta> = self
            .items
            .iter()
            .filter(|m| matches_query(m, &query))
            .cloned()
            .collect();

        let footer_reserve = 68.0;
        let list_height = (ui.available_height() - footer_reserve).max(120.0);
        egui::ScrollArea::vertical()
            .id_salt("workflow-library-scroll")
            .max_height(list_height)
            .show(ui, |ui| {
                if filtered.is_empty() {
                    let p = Palette::from_ui(ui);
                    ui.add_space(12.0);
                    ui.label(
                        egui::RichText::new(tr("No saved workflows yet", lang)).color(p.text_muted),
                    );
                    return;
                }
                for item in &filtered {
                    self.render_workflow_card(ui, item, lang, actions);
                    ui.add_space(6.0);
                }
            });
    }

    fn render_workflow_card(
        &mut self,
        ui: &mut egui::Ui,
        item: &WorkflowMeta,
        lang: Language,
        actions: &mut Vec<WorkflowPanelAction>,
    ) {
        let p = Palette::from_ui(ui);
        let is_active = self.active_id.as_deref() == Some(item.id.as_str());
        let stroke_color = if is_active { p.accent } else { p.border_subtle };
        let frame = egui::Frame::new()
            .fill(p.surface_recessed)
            .corner_radius(egui::CornerRadius::same(6))
            .inner_margin(egui::Margin::same(8))
            .stroke(egui::Stroke::new(1.0, stroke_color));
        frame.show(ui, |ui| {
            self.render_card_header(ui, item, is_active, lang, actions);
            if !item.description.is_empty() {
                ui.label(
                    egui::RichText::new(&item.description)
                        .size(11.5)
                        .color(p.text_secondary),
                );
            }
            if !item.tags.is_empty() {
                ui.horizontal_wrapped(|ui| {
                    for tag in &item.tags {
                        ui.label(
                            egui::RichText::new(format!("#{tag}"))
                                .size(11.0)
                                .color(p.accent),
                        );
                    }
                });
            }
            self.render_card_footer(ui, item, lang, actions);
        });
    }

    fn render_card_header(
        &mut self,
        ui: &mut egui::Ui,
        item: &WorkflowMeta,
        is_active: bool,
        lang: Language,
        actions: &mut Vec<WorkflowPanelAction>,
    ) {
        let p = Palette::from_ui(ui);
        ui.horizontal(|ui| {
            let pin_icon = if item.pinned {
                icons::STAR_FILL
            } else {
                icons::STAR_LINE
            };
            let pin_color = if item.pinned { p.warning } else { p.text_muted };
            if ui
                .add(egui::Button::new(egui::RichText::new(pin_icon).color(pin_color)).frame(false))
                .on_hover_text(tr("Pin / Unpin", lang))
                .clicked()
            {
                self.toggle_pin(&item.id, actions);
            }
            let name_color = if is_active { p.accent } else { p.text_primary };
            let title_btn =
                egui::Button::new(egui::RichText::new(&item.name).strong().color(name_color))
                    .frame(false);
            if ui
                .add(title_btn)
                .on_hover_text(tr("Click to open workflow", lang))
                .clicked()
            {
                self.open_item(&item.id, actions);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button(tr("Open", lang)).clicked() {
                    self.open_item(&item.id, actions);
                }
            });
        });
    }

    fn render_card_footer(
        &mut self,
        ui: &mut egui::Ui,
        item: &WorkflowMeta,
        lang: Language,
        actions: &mut Vec<WorkflowPanelAction>,
    ) {
        let p = Palette::from_ui(ui);
        ui.horizontal(|ui| {
            let nodes_text = tr_fmt("{} nodes", lang, &[&item.node_count]);
            ui.label(
                egui::RichText::new(nodes_text)
                    .size(11.0)
                    .color(p.text_muted),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let confirming = self.confirm_delete_id.as_deref() == Some(item.id.as_str());
                if confirming {
                    if ui
                        .small_button(egui::RichText::new(tr("Confirm", lang)).color(p.error))
                        .clicked()
                    {
                        self.delete_item(&item.id, lang, actions);
                        self.confirm_delete_id = None;
                    }
                    if ui.small_button(tr("Cancel", lang)).clicked() {
                        self.confirm_delete_id = None;
                    }
                } else {
                    if ui
                        .small_button(icons::DELETE_BIN_LINE)
                        .on_hover_text(tr("Delete", lang))
                        .clicked()
                    {
                        self.confirm_delete_id = Some(item.id.clone());
                    }
                    if ui
                        .small_button(icons::FILE_COPY_LINE)
                        .on_hover_text(tr("Duplicate", lang))
                        .clicked()
                    {
                        self.duplicate_item(&item.id, lang, actions);
                    }
                    if ui
                        .small_button(icons::DOWNLOAD_CLOUD_2_LINE)
                        .on_hover_text(tr("Export TOML / JSON", lang))
                        .clicked()
                    {
                        self.export_item(&item.id, &item.name, lang, actions);
                    }
                }
            });
        });
    }

    fn render_file_io_footer(
        &mut self,
        ui: &mut egui::Ui,
        lang: Language,
        actions: &mut Vec<WorkflowPanelAction>,
    ) {
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            let import_text = tr("Import File", lang);
            let import_lbl = format!("{} {import_text}", icons::FOLDER_OPEN_LINE);
            if ui.button(import_lbl).clicked()
                && let Some(path) = file_dialog::pick_file(
                    "workflows",
                    "Workflow / Image",
                    &["toml", "json", "png", "webp"],
                )
            {
                actions.push(WorkflowPanelAction::ImportFile(PathBuf::from(path)));
            }
            let export_text = tr("Export File", lang);
            let export_lbl = format!("{} {export_text}", icons::SAVE_3_LINE);
            if ui.button(export_lbl).clicked() {
                let suggested = suggested_export_path(&self.name_input);
                if let Some(path) =
                    file_dialog::save_file(&suggested, "Workflow (TOML / JSON)", &["toml", "json"])
                {
                    actions.push(WorkflowPanelAction::ExportCurrentToFile(PathBuf::from(
                        path,
                    )));
                }
            }
        });
    }

    fn open_item(&mut self, id: &str, actions: &mut Vec<WorkflowPanelAction>) {
        let Some(store) = &self.store else {
            return;
        };
        match store.get_workflow(id) {
            Ok((meta, workflow)) => {
                self.active_id = Some(meta.id.clone());
                self.name_input = meta.name.clone();
                self.desc_input = meta.description.clone();
                self.tags_input = meta.tags.join(", ");
                actions.push(WorkflowPanelAction::LoadWorkflow {
                    name: meta.name,
                    workflow,
                });
            }
            Err(err) => actions.push(WorkflowPanelAction::ToastError(err.to_string())),
        }
    }

    fn toggle_pin(&mut self, id: &str, actions: &mut Vec<WorkflowPanelAction>) {
        let Some(store) = &self.store else {
            return;
        };
        match store.toggle_pin(id) {
            Ok(_) => self.refresh(),
            Err(err) => actions.push(WorkflowPanelAction::ToastError(err.to_string())),
        }
    }

    fn duplicate_item(&mut self, id: &str, lang: Language, actions: &mut Vec<WorkflowPanelAction>) {
        let Some(store) = &self.store else {
            return;
        };
        match store.duplicate(id) {
            Ok(meta) => {
                self.refresh();
                actions.push(WorkflowPanelAction::ToastSuccess(tr_fmt(
                    "Saved {}",
                    lang,
                    &[&meta.name],
                )));
            }
            Err(err) => actions.push(WorkflowPanelAction::ToastError(err.to_string())),
        }
    }

    fn delete_item(&mut self, id: &str, lang: Language, actions: &mut Vec<WorkflowPanelAction>) {
        let Some(store) = &self.store else {
            return;
        };
        match store.delete(id) {
            Ok(_) => {
                if self.active_id.as_deref() == Some(id) {
                    self.active_id = None;
                }
                self.refresh();
                actions.push(WorkflowPanelAction::ToastInfo(
                    tr("Workflow deleted", lang).to_string(),
                ));
            }
            Err(err) => actions.push(WorkflowPanelAction::ToastError(err.to_string())),
        }
    }

    fn export_item(
        &self,
        id: &str,
        name: &str,
        lang: Language,
        actions: &mut Vec<WorkflowPanelAction>,
    ) {
        let Some(store) = &self.store else {
            return;
        };
        let suggested = suggested_export_path(name);
        let Some(path_str) =
            file_dialog::save_file(&suggested, "Workflow (TOML / JSON)", &["toml", "json"])
        else {
            return;
        };
        let path = PathBuf::from(path_str);
        match store
            .get_workflow(id)
            .and_then(|(_, wf)| workflow_io::save_workflow_file(&path, &wf))
        {
            Ok(()) => {
                let label = path.display().to_string();
                actions.push(WorkflowPanelAction::ToastSuccess(tr_fmt(
                    "Saved {}",
                    lang,
                    &[&label],
                )));
            }
            Err(err) => actions.push(WorkflowPanelAction::ToastError(err.to_string())),
        }
    }
}

fn matches_query(meta: &WorkflowMeta, query: &str) -> bool {
    if query.is_empty() {
        return true;
    }
    meta.name.to_ascii_lowercase().contains(query)
        || meta.description.to_ascii_lowercase().contains(query)
        || meta
            .tags
            .iter()
            .any(|t| t.to_ascii_lowercase().contains(query))
}

fn suggested_export_path(name: &str) -> String {
    let stem: String = name
        .trim()
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let clean = stem.trim_matches('_');
    let base = if clean.is_empty() { "workflow" } else { clean };
    format!("workflows/{base}.toml")
}
