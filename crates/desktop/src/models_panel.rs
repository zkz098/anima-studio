use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

use anima_weights::ModelInfo;
use egui::{Color32, RichText, Ui};
use egui_remixicon::icons;
use tokio_util::sync::CancellationToken;

use crate::app_helpers::category_display_name;
use crate::i18n::{Language, tr, tr_fmt};
use crate::model_hub::{
    AssetKind, CATALOG, CatalogEntry, DownloadOutcome, DownloadPhase, LocalAssetStatus,
    download_file_resumable, find_entry, format_bytes, mirror_display_name,
    missing_starter_pack_ids, missing_summary, missing_tokenizer_ids,
};
use crate::model_hub_custom::{
    CustomModelCategory, ResolvedCustomDownload, resolve_custom_download,
};
use crate::settings::ModelMirrorSetting;
use crate::theme::Palette;
use crate::ui_kit;

struct DownloadTask {
    id: String,
    name: String,
    url: String,
    dest_path: PathBuf,
    expected_size: u64,
    expected_sha256: Option<String>,
    auth_bearer: Option<String>,
    needs_model_refresh: bool,
    mirror: ModelMirrorSetting,
}

enum DownloadEvent {
    ItemStarted {
        id: String,
        name: String,
        index: usize,
        total_items: usize,
        expected_size: u64,
        mirror: ModelMirrorSetting,
    },
    ItemProgress {
        id: String,
        phase: DownloadPhase,
        downloaded: u64,
        total: u64,
        bytes_per_sec: f64,
    },
    ItemCompleted {
        id: String,
        name: String,
        needs_model_refresh: bool,
    },
    ItemFailed {
        name: String,
        error: String,
    },
    BatchCancelled,
    BatchFinished,
}

#[derive(Debug, Default)]
pub struct ModelsPollResult {
    pub completed_items: Vec<String>,
    pub failed_error: Option<String>,
    pub cancelled: bool,
    pub needs_model_refresh: bool,
}

#[derive(Debug, Default)]
pub struct ModelsPanelAction {
    pub mirror_changed: bool,
    pub refresh_models: bool,
}

struct ActiveJob {
    id: String,
    name: String,
    index: usize,
    total_items: usize,
    mirror: ModelMirrorSetting,
    phase: DownloadPhase,
    downloaded: u64,
    total: u64,
    bytes_per_sec: f64,
}

#[derive(Default)]
struct CustomDownloadForm {
    url: String,
    category: CustomModelCategory,
    filename: String,
    sha256: String,
}

pub struct ModelsPanelState {
    rx: Option<Receiver<DownloadEvent>>,
    cancel_token: Option<CancellationToken>,
    queued_ids: HashSet<String>,
    active: Option<ActiveJob>,
    last_error: Option<String>,
    last_cancelled: bool,
    custom_form: CustomDownloadForm,
}

impl Default for ModelsPanelState {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelsPanelState {
    pub fn new() -> Self {
        Self {
            rx: None,
            cancel_token: None,
            queued_ids: HashSet::new(),
            active: None,
            last_error: None,
            last_cancelled: false,
            custom_form: CustomDownloadForm::default(),
        }
    }

    pub fn is_downloading(&self) -> bool {
        self.rx.is_some()
    }

    pub fn has_missing_required(
        &self,
        models_dir: &Path,
        tokenizer_dir: &Path,
        models: &[ModelInfo],
    ) -> bool {
        missing_summary(models_dir, tokenizer_dir, models).any_missing()
    }

    pub fn start_download_ids(
        &mut self,
        ids: Vec<&'static str>,
        models_dir: PathBuf,
        tokenizer_dir: PathBuf,
        mirror: ModelMirrorSetting,
        hf_token: String,
        ctx: egui::Context,
    ) {
        if self.is_downloading() || ids.is_empty() {
            return;
        }
        let tasks: Vec<DownloadTask> = ids
            .into_iter()
            .filter_map(find_entry)
            .map(|e| DownloadTask {
                id: e.id.to_string(),
                name: e.name.to_string(),
                url: e.url_for(mirror),
                dest_path: e.dest_path(&models_dir, &tokenizer_dir),
                expected_size: e.size_bytes,
                expected_sha256: Some(e.sha256.to_string()),
                auth_bearer: e.auth_bearer_for(mirror, &hf_token).map(str::to_string),
                needs_model_refresh: e.kind != AssetKind::Tokenizer,
                mirror,
            })
            .collect();
        self.spawn_batch(tasks, ctx);
    }

    pub fn start_custom_download(
        &mut self,
        resolved: ResolvedCustomDownload,
        mirror: ModelMirrorSetting,
        hf_token: &str,
        ctx: egui::Context,
    ) {
        if self.is_downloading() {
            return;
        }
        let trimmed_tok = hf_token.trim();
        let auth_bearer = if resolved.send_hf_auth && !trimmed_tok.is_empty() {
            Some(trimmed_tok.to_string())
        } else {
            None
        };
        let task = DownloadTask {
            id: format!("custom:{}", resolved.filename),
            name: resolved.filename,
            url: resolved.url,
            dest_path: resolved.dest_path,
            expected_size: 0,
            expected_sha256: resolved.sha256,
            auth_bearer,
            needs_model_refresh: true,
            mirror,
        };
        self.spawn_batch(vec![task], ctx);
    }

    fn spawn_batch(&mut self, tasks: Vec<DownloadTask>, ctx: egui::Context) {
        if tasks.is_empty() {
            return;
        }
        let cancel = CancellationToken::new();
        self.cancel_token = Some(cancel.clone());
        self.queued_ids = tasks.iter().map(|t| t.id.clone()).collect();
        self.active = None;
        self.last_error = None;
        self.last_cancelled = false;

        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        let _ = thread::Builder::new()
            .name("anima-model-download".into())
            .spawn(move || {
                run_download_batch(tasks, cancel, tx, ctx);
            });
    }

    pub fn cancel(&mut self) {
        if let Some(token) = &self.cancel_token {
            token.cancel();
        }
    }

    pub fn poll(&mut self) -> ModelsPollResult {
        let mut out = ModelsPollResult::default();
        let mut events = Vec::new();
        let mut disconnected = false;

        if let Some(rx) = &self.rx {
            loop {
                match rx.try_recv() {
                    Ok(ev) => events.push(ev),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }

        for ev in events {
            self.apply_event(ev, &mut out);
        }

        if disconnected {
            self.finish_batch();
        }
        out
    }

    fn apply_event(&mut self, ev: DownloadEvent, out: &mut ModelsPollResult) {
        match ev {
            DownloadEvent::ItemStarted {
                id,
                name,
                index,
                total_items,
                expected_size,
                mirror,
            } => {
                self.queued_ids.remove(&id);
                self.active = Some(ActiveJob {
                    id,
                    name,
                    index,
                    total_items,
                    mirror,
                    phase: DownloadPhase::Downloading,
                    downloaded: 0,
                    total: expected_size,
                    bytes_per_sec: 0.0,
                });
            }
            DownloadEvent::ItemProgress {
                id,
                phase,
                downloaded,
                total,
                bytes_per_sec,
            } => {
                if let Some(active) = self.active.as_mut()
                    && active.id == id
                {
                    active.phase = phase;
                    active.downloaded = downloaded;
                    active.total = total;
                    active.bytes_per_sec = bytes_per_sec;
                }
            }
            DownloadEvent::ItemCompleted {
                id,
                name,
                needs_model_refresh,
            } => {
                self.queued_ids.remove(&id);
                out.completed_items.push(name);
                if needs_model_refresh {
                    out.needs_model_refresh = true;
                }
            }
            DownloadEvent::ItemFailed { name, error } => {
                let msg = format!("{name}: {error}");
                self.last_error = Some(msg.clone());
                out.failed_error = Some(msg);
                self.finish_batch();
            }
            DownloadEvent::BatchCancelled => {
                out.cancelled = true;
                self.last_cancelled = true;
                self.finish_batch();
            }
            DownloadEvent::BatchFinished => {
                self.finish_batch();
            }
        }
    }

    fn finish_batch(&mut self) {
        self.rx = None;
        self.cancel_token = None;
        self.active = None;
        self.queued_ids.clear();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ui(
        &mut self,
        ui: &mut Ui,
        models_dir: &Path,
        tokenizer_dir: &Path,
        models: &[ModelInfo],
        mirror: &mut ModelMirrorSetting,
        hf_token: &str,
        lang: Language,
    ) -> ModelsPanelAction {
        let mut action = ModelsPanelAction::default();
        let mut pending_ids: Option<Vec<&'static str>> = None;
        let mut pending_custom: Option<ResolvedCustomDownload> = None;
        let ctx = ui.ctx().clone();

        egui::ScrollArea::vertical().show(ui, |ui| {
            let hub_title = tr("Model Hub", lang);
            ui.heading(format!("{} {hub_title}", icons::DOWNLOAD_CLOUD_2_LINE));
            ui.add_space(4.0);
            self.render_header_bar(
                ui,
                models_dir,
                tokenizer_dir,
                models,
                mirror,
                lang,
                &mut action,
                &mut pending_ids,
            );
            self.render_feedback(ui, lang);
            if let Some(active) = &self.active {
                ui.add_space(6.0);
                render_active_progress_card(ui, active, lang);
            }
            ui.add_space(8.0);
            self.render_custom_download_section(ui, models_dir, *mirror, lang, &mut pending_custom);
            ui.add_space(8.0);
            self.render_catalog_groups(ui, models_dir, tokenizer_dir, lang, &mut pending_ids);
        });

        if let Some(ids) = pending_ids {
            self.start_download_ids(
                ids,
                models_dir.to_path_buf(),
                tokenizer_dir.to_path_buf(),
                *mirror,
                hf_token.to_string(),
                ctx,
            );
        } else if let Some(custom) = pending_custom {
            self.start_custom_download(custom, *mirror, hf_token, ctx);
        }
        action
    }

    #[allow(clippy::too_many_arguments)]
    fn render_header_bar(
        &mut self,
        ui: &mut Ui,
        models_dir: &Path,
        tokenizer_dir: &Path,
        models: &[ModelInfo],
        mirror: &mut ModelMirrorSetting,
        lang: Language,
        action: &mut ModelsPanelAction,
        pending_ids: &mut Option<Vec<&'static str>>,
    ) {
        let busy = self.is_downloading();
        let missing_tok = missing_tokenizer_ids(models_dir, tokenizer_dir);
        let missing_starter = missing_starter_pack_ids(models_dir, tokenizer_dir, models);

        ui.group(|ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.label(tr("Download Mirror:", lang));
                let prev = *mirror;
                ui_kit::segmented_control(
                    ui,
                    "models-hub-mirror",
                    mirror,
                    &[
                        (ModelMirrorSetting::HuggingFace, "HuggingFace"),
                        (ModelMirrorSetting::HfMirror, "HF-Mirror"),
                        (ModelMirrorSetting::ModelScope, "ModelScope"),
                    ],
                );
                if *mirror != prev {
                    action.mirror_changed = true;
                }
                ui.separator();
                if ui.button(tr("Rescan", lang)).clicked() {
                    action.refresh_models = true;
                }
            });
            ui.add_space(4.0);
            ui.small(tr_fmt(
                "Models directory: {}",
                lang,
                &[&models_dir.display()],
            ));
            ui.small(tr_fmt(
                "Tokenizer directory: {}",
                lang,
                &[&tokenizer_dir.display()],
            ));
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                let tok_lbl = tr("Download Missing Tokenizers", lang);
                if ui_kit::accent_button(ui, tok_lbl, !busy && !missing_tok.is_empty(), false)
                    .clicked()
                {
                    *pending_ids = Some(missing_tok);
                }
                let starter_lbl = tr("Download Starter Pack", lang);
                if ui_kit::accent_button(
                    ui,
                    starter_lbl,
                    !busy && !missing_starter.is_empty(),
                    true,
                )
                .clicked()
                {
                    *pending_ids = Some(missing_starter);
                }
                if busy && ui_kit::accent_button(ui, tr("Cancel", lang), true, false).clicked() {
                    self.cancel();
                }
            });
        });
    }

    fn render_custom_download_section(
        &mut self,
        ui: &mut Ui,
        models_dir: &Path,
        mirror: ModelMirrorSetting,
        lang: Language,
        pending_custom: &mut Option<ResolvedCustomDownload>,
    ) {
        let busy = self.is_downloading();
        let p = Palette::from_ui(ui);
        ui.group(|ui| {
            ui.set_width(ui.available_width());
            ui.strong(tr("Custom Download (URL / Repo)", lang));
            ui.add_space(4.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.custom_form.url)
                    .desired_width(ui.available_width())
                    .hint_text(tr(
                        "https://... or owner/repo:path/to/file.safetensors",
                        lang,
                    )),
            );
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(tr("Category:", lang));
                egui::ComboBox::from_id_salt("custom-download-category")
                    .selected_text(category_display_name(
                        self.custom_form.category.subdir(),
                        lang,
                    ))
                    .show_ui(ui, |ui| {
                        for cat in CustomModelCategory::all() {
                            ui.selectable_value(
                                &mut self.custom_form.category,
                                *cat,
                                category_display_name(cat.subdir(), lang),
                            );
                        }
                    });
                ui.label(tr("Filename:", lang));
                ui.add(
                    egui::TextEdit::singleline(&mut self.custom_form.filename)
                        .desired_width(180.0)
                        .hint_text(tr("Auto from URL", lang)),
                );
                ui.label("SHA-256:");
                ui.add(
                    egui::TextEdit::singleline(&mut self.custom_form.sha256)
                        .desired_width(220.0)
                        .hint_text(tr("Optional", lang)),
                );
            });
            if !self.custom_form.url.trim().is_empty() {
                ui.add_space(4.0);
                let resolved = resolve_custom_download(
                    &self.custom_form.url,
                    self.custom_form.category,
                    &self.custom_form.filename,
                    &self.custom_form.sha256,
                    mirror,
                    models_dir,
                );
                match resolved {
                    Ok(item) => {
                        ui.horizontal_wrapped(|ui| {
                            ui.small(RichText::new(&item.url).color(p.text_muted));
                        });
                        ui.horizontal(|ui| {
                            ui.small(
                                RichText::new(tr_fmt(
                                    "Save to: {}",
                                    lang,
                                    &[&item.dest_path.display()],
                                ))
                                .color(p.text_muted),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui_kit::accent_button(ui, tr("Download", lang), !busy, true)
                                        .clicked()
                                    {
                                        *pending_custom = Some(item);
                                    }
                                },
                            );
                        });
                    }
                    Err(err) => {
                        ui.colored_label(Color32::from_rgb(220, 90, 90), err.to_string());
                    }
                }
            }
        });
    }

    fn render_feedback(&self, ui: &mut Ui, lang: Language) {
        if let Some(err) = &self.last_error {
            ui.add_space(4.0);
            ui.colored_label(
                Color32::from_rgb(220, 90, 90),
                tr_fmt("Download failed: {}", lang, &[err]),
            );
        } else if self.last_cancelled {
            ui.add_space(4.0);
            ui.colored_label(Color32::from_rgb(220, 170, 80), tr("Cancelled", lang));
        }
    }

    fn render_catalog_groups(
        &self,
        ui: &mut Ui,
        models_dir: &Path,
        tokenizer_dir: &Path,
        lang: Language,
        pending_ids: &mut Option<Vec<&'static str>>,
    ) {
        let groups = [
            (
                tr("Tokenizers (Required)", lang),
                [AssetKind::Tokenizer].as_slice(),
            ),
            (
                tr("Core Components (Required)", lang),
                [AssetKind::TextEncoder, AssetKind::Vae].as_slice(),
            ),
            (
                tr("Diffusion Models (Anima Official)", lang),
                [AssetKind::DiffusionModel].as_slice(),
            ),
        ];

        let busy = self.is_downloading();
        for (title, kinds) in groups {
            ui.group(|ui| {
                ui.set_width(ui.available_width());
                ui.strong(title);
                ui.add_space(4.0);
                for entry in CATALOG.iter().filter(|e| kinds.contains(&e.kind)) {
                    self.render_catalog_row(
                        ui,
                        entry,
                        models_dir,
                        tokenizer_dir,
                        busy,
                        lang,
                        pending_ids,
                    );
                }
            });
            ui.add_space(6.0);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_catalog_row(
        &self,
        ui: &mut Ui,
        entry: &'static CatalogEntry,
        models_dir: &Path,
        tokenizer_dir: &Path,
        busy: bool,
        lang: Language,
        pending_ids: &mut Option<Vec<&'static str>>,
    ) {
        let p = Palette::from_ui(ui);
        let status = entry.local_status(models_dir, tokenizer_dir);
        let is_active = self.active.as_ref().is_some_and(|a| a.id == entry.id);
        let is_queued = self.queued_ids.contains(entry.id);

        ui.separator();
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.horizontal(|ui| {
                    ui.strong(entry.name);
                    if entry.recommended {
                        render_badge(ui, tr("Recommended", lang), p.accent);
                    }
                    render_entry_status_badge(ui, status, is_active, is_queued, &p, lang);
                });
                ui.small(entry.description);
                ui.small(
                    RichText::new(format!(
                        "{}  •  {}",
                        format_bytes(entry.size_bytes),
                        entry.local_rel_path
                    ))
                    .color(p.text_muted),
                );
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if status != LocalAssetStatus::Installed && !is_active && !is_queued {
                    let lbl = match status {
                        LocalAssetStatus::Partial(_) => tr("Resume", lang),
                        _ => tr("Download", lang),
                    };
                    if ui.add_enabled(!busy, egui::Button::new(lbl)).clicked() {
                        *pending_ids = Some(vec![entry.id]);
                    }
                }
            });
        });
    }
}

fn render_badge(ui: &mut Ui, text: &str, color: Color32) {
    ui.colored_label(color, RichText::new(format!("[{text}]")).small());
}

fn render_entry_status_badge(
    ui: &mut Ui,
    status: LocalAssetStatus,
    is_active: bool,
    is_queued: bool,
    p: &Palette,
    lang: Language,
) {
    if is_active {
        render_badge(ui, tr("Downloading", lang), p.accent);
    } else if is_queued {
        render_badge(ui, tr("Queued", lang), p.warning);
    } else {
        match status {
            LocalAssetStatus::Installed => render_badge(ui, tr("Installed", lang), p.success),
            LocalAssetStatus::Partial(bytes) => {
                let partial_lbl = tr("Partial", lang);
                let txt = format!("{partial_lbl} ({})", format_bytes(bytes));
                render_badge(ui, &txt, p.warning);
            }
            LocalAssetStatus::Missing => render_badge(ui, tr("Missing", lang), p.text_muted),
        }
    }
}

fn render_active_progress_card(ui: &mut Ui, active: &ActiveJob, lang: Language) {
    let p = Palette::from_ui(ui);
    ui.group(|ui| {
        ui.set_width(ui.available_width());
        let phase_text = match active.phase {
            DownloadPhase::Downloading => tr("Downloading", lang),
            DownloadPhase::Verifying => tr("Verifying SHA-256...", lang),
        };
        ui.horizontal(|ui| {
            ui.spinner();
            ui.strong(format!(
                "({}/{}) {} — {}",
                active.index, active.total_items, active.name, phase_text
            ));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.small(RichText::new(mirror_display_name(active.mirror)).color(p.text_muted));
            });
        });
        let ratio = if active.total > 0 {
            (active.downloaded as f64 / active.total as f64).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let speed_mb = active.bytes_per_sec / (1024.0 * 1024.0);
        let text = if active.phase == DownloadPhase::Verifying {
            tr("Verifying SHA-256...", lang).to_string()
        } else if active.total > 0 {
            format!(
                "{} / {} ({speed_mb:.2} MB/s)",
                format_bytes(active.downloaded),
                format_bytes(active.total)
            )
        } else {
            format!("{} ({speed_mb:.2} MB/s)", format_bytes(active.downloaded))
        };
        ui.add(egui::ProgressBar::new(ratio).text(text).animate(true));
    });
}

fn run_download_batch(
    tasks: Vec<DownloadTask>,
    cancel: CancellationToken,
    tx: Sender<DownloadEvent>,
    ctx: egui::Context,
) {
    let total_items = tasks.len();
    for (idx, task) in tasks.into_iter().enumerate() {
        if cancel.is_cancelled() {
            let _ = tx.send(DownloadEvent::BatchCancelled);
            ctx.request_repaint();
            return;
        }
        let _ = tx.send(DownloadEvent::ItemStarted {
            id: task.id.clone(),
            name: task.name.clone(),
            index: idx + 1,
            total_items,
            expected_size: task.expected_size,
            mirror: task.mirror,
        });
        ctx.request_repaint();

        let id = task.id.clone();
        let tx_prog = tx.clone();
        let ctx_prog = ctx.clone();

        let result = download_file_resumable(
            &task.url,
            &task.dest_path,
            task.expected_size,
            task.expected_sha256.as_deref(),
            task.auth_bearer.as_deref(),
            &cancel,
            move |p| {
                let _ = tx_prog.send(DownloadEvent::ItemProgress {
                    id: id.clone(),
                    phase: p.phase,
                    downloaded: p.downloaded,
                    total: p.total,
                    bytes_per_sec: p.bytes_per_sec,
                });
                ctx_prog.request_repaint();
            },
        );

        match result {
            Ok(DownloadOutcome::Completed) => {
                let _ = tx.send(DownloadEvent::ItemCompleted {
                    id: task.id,
                    name: task.name,
                    needs_model_refresh: task.needs_model_refresh,
                });
                ctx.request_repaint();
            }
            Ok(DownloadOutcome::Cancelled) => {
                let _ = tx.send(DownloadEvent::BatchCancelled);
                ctx.request_repaint();
                return;
            }
            Err(err) => {
                let _ = tx.send(DownloadEvent::ItemFailed {
                    name: task.name,
                    error: err.to_string(),
                });
                ctx.request_repaint();
                return;
            }
        }
    }
    let _ = tx.send(DownloadEvent::BatchFinished);
    ctx.request_repaint();
}
