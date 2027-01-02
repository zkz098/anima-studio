use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::UNIX_EPOCH;

use anima_core::WorkflowGraph;
use egui::{
    Color32, ColorImage, CornerRadius, CursorIcon, Key, Sense, Stroke, TextureHandle,
    TextureOptions, Ui, Vec2,
};
use foldhash::{HashMap, HashMapExt, HashSet, HashSetExt};
use image::imageops::FilterType;

use crate::i18n::{Language, tr, tr_fmt};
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
struct WorkflowMetaSummary {
    prompt: Option<String>,
    negative_prompt: Option<String>,
    model: Option<String>,
    sampler: Option<String>,
    steps: Option<i64>,
    cfg: Option<f64>,
    seed: Option<i64>,
}

pub enum GalleryAction {
    RestoreWorkflow(WorkflowGraph, String),
    SendToQualityRef(PathBuf),
    SendToQualityCand(PathBuf),
    UseAsImg2Img(PathBuf),
    OpenLightbox(String, TextureHandle),
}

struct ThumbRequest {
    path: PathBuf,
    modified_secs: u64,
    ctx: egui::Context,
}

struct ThumbResult {
    path: PathBuf,
    modified_secs: u64,
    image: Option<ColorImage>,
}

struct ThumbWorker {
    tx: Sender<ThumbRequest>,
    rx: Receiver<ThumbResult>,
}

impl ThumbWorker {
    fn spawn() -> Self {
        let (req_tx, req_rx) = mpsc::channel::<ThumbRequest>();
        let (res_tx, res_rx) = mpsc::channel::<ThumbResult>();
        let _ = std::thread::Builder::new()
            .name("gallery-thumbs".into())
            .spawn(move || {
                while let Ok(req) = req_rx.recv() {
                    let image = decode_thumb_image(&req.path);
                    let ctx = req.ctx;
                    let _ = res_tx.send(ThumbResult {
                        path: req.path,
                        modified_secs: req.modified_secs,
                        image,
                    });
                    ctx.request_repaint();
                }
            });
        Self {
            tx: req_tx,
            rx: res_rx,
        }
    }
}

pub struct GalleryPanelState {
    items: Vec<GalleryItem>,
    selected_path: Option<PathBuf>,
    thumbs: HashMap<PathBuf, (u64, TextureHandle)>,
    pending_thumbs: HashSet<PathBuf>,
    failed_thumbs: HashSet<PathBuf>,
    thumb_worker: ThumbWorker,
    preview_tex: Option<(PathBuf, u64, TextureHandle)>,
    selected_summary: Option<(PathBuf, u64, Option<WorkflowMetaSummary>)>,
    confirm_delete_path: Option<PathBuf>,
    filter_text: String,
    only_with_workflow: bool,
    dirty: bool,
    last_error: Option<String>,
}

impl Default for GalleryPanelState {
    fn default() -> Self {
        Self::new()
    }
}

impl GalleryPanelState {
    pub fn new() -> Self {
        Self {
            items: Vec::new(),
            selected_path: None,
            thumbs: HashMap::new(),
            pending_thumbs: HashSet::new(),
            failed_thumbs: HashSet::new(),
            thumb_worker: ThumbWorker::spawn(),
            preview_tex: None,
            selected_summary: None,
            confirm_delete_path: None,
            filter_text: String::new(),
            only_with_workflow: false,
            dirty: true,
            last_error: None,
        }
    }

    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    fn refresh(&mut self) {
        let next_items = scan_output_dir(Path::new("output"));
        let valid: HashMap<&Path, u64> = next_items
            .iter()
            .map(|item| (item.path.as_path(), item.modified_secs))
            .collect();

        // Incremental cache retention: keep unchanged thumbnails and previews.
        self.thumbs
            .retain(|path, (mtime, _)| valid.get(path.as_path()) == Some(mtime));
        self.pending_thumbs
            .retain(|path| valid.contains_key(path.as_path()));
        self.failed_thumbs
            .retain(|path| valid.contains_key(path.as_path()));
        if let Some((path, mtime, _)) = &self.preview_tex
            && valid.get(path.as_path()) != Some(mtime)
        {
            self.preview_tex = None;
        }
        if let Some((path, mtime, _)) = &self.selected_summary
            && valid.get(path.as_path()) != Some(mtime)
        {
            self.selected_summary = None;
        }

        self.items = next_items;
        self.last_error = None;
        if let Some(sel) = &self.selected_path
            && !self.items.iter().any(|i| &i.path == sel)
        {
            self.selected_path = None;
            self.confirm_delete_path = None;
        }
        if self.selected_path.is_none() {
            self.selected_path = self.items.first().map(|i| i.path.clone());
        }
        self.dirty = false;
    }

    fn poll_thumbs(&mut self, ctx: &egui::Context) {
        while let Ok(res) = self.thumb_worker.rx.try_recv() {
            self.pending_thumbs.remove(&res.path);
            if let Some(color_image) = res.image {
                let tex = ctx.load_texture(
                    format!("gallery-thumb-{}", res.path.display()),
                    color_image,
                    TextureOptions::LINEAR,
                );
                self.thumbs.insert(res.path, (res.modified_secs, tex));
            } else {
                self.failed_thumbs.insert(res.path);
            }
        }
    }

    fn request_or_get_thumb(
        &mut self,
        ctx: &egui::Context,
        item: &GalleryItem,
    ) -> Option<&TextureHandle> {
        if let Some((mtime, tex)) = self.thumbs.get(&item.path)
            && *mtime == item.modified_secs
        {
            return Some(tex);
        }
        if !self.pending_thumbs.contains(&item.path) && !self.failed_thumbs.contains(&item.path) {
            self.pending_thumbs.insert(item.path.clone());
            let _ = self.thumb_worker.tx.send(ThumbRequest {
                path: item.path.clone(),
                modified_secs: item.modified_secs,
                ctx: ctx.clone(),
            });
        }
        None
    }

    fn ensure_preview(&mut self, ctx: &egui::Context, item: &GalleryItem) -> Option<TextureHandle> {
        let needs_load = self
            .preview_tex
            .as_ref()
            .is_none_or(|(p, m, _)| p != &item.path || *m != item.modified_secs);
        if needs_load {
            let img = image::open(&item.path).ok()?.to_rgba8();
            let size = [img.width() as usize, img.height() as usize];
            let color_image = ColorImage::from_rgba_unmultiplied(size, img.as_raw());
            let tex = ctx.load_texture(
                format!("gallery-preview-{}", item.path.display()),
                color_image,
                TextureOptions::LINEAR,
            );
            self.preview_tex = Some((item.path.clone(), item.modified_secs, tex));
        }
        self.preview_tex.as_ref().map(|(_, _, t)| t.clone())
    }

    fn ensure_summary(&mut self, item: &GalleryItem) -> Option<&WorkflowMetaSummary> {
        let needs_load = self
            .selected_summary
            .as_ref()
            .is_none_or(|(p, m, _)| p != &item.path || *m != item.modified_secs);
        if needs_load {
            let summary = if item.has_workflow {
                workflow_io::load_workflow_from_image(&item.path)
                    .ok()
                    .map(|wf| extract_workflow_summary(&wf))
            } else {
                None
            };
            self.selected_summary = Some((item.path.clone(), item.modified_secs, summary));
        }
        self.selected_summary
            .as_ref()
            .and_then(|(_, _, s)| s.as_ref())
    }

    fn handle_keyboard_navigation(&mut self, ctx: &egui::Context, filtered: &[GalleryItem]) {
        if filtered.is_empty() || ctx.egui_wants_keyboard_input() {
            return;
        }
        let delta = ctx.input(|i| {
            if i.key_pressed(Key::ArrowRight) || i.key_pressed(Key::ArrowDown) {
                1isize
            } else if i.key_pressed(Key::ArrowLeft) || i.key_pressed(Key::ArrowUp) {
                -1isize
            } else {
                0isize
            }
        });
        if delta == 0 {
            return;
        }
        let cur_idx = self
            .selected_path
            .as_ref()
            .and_then(|sel| filtered.iter().position(|it| &it.path == sel))
            .unwrap_or(0);
        let len = filtered.len() as isize;
        let next_idx = ((cur_idx as isize + delta).rem_euclid(len)) as usize;
        self.selected_path = Some(filtered[next_idx].path.clone());
        self.confirm_delete_path = None;
    }

    pub fn ui(&mut self, ui: &mut Ui, lang: Language) -> Option<GalleryAction> {
        self.poll_thumbs(ui.ctx());
        if self.dirty {
            self.refresh();
        }
        let mut action = None;
        let mut do_refresh = false;

        ui.horizontal(|ui| {
            ui.heading(tr_fmt("Gallery ({})", lang, &[&self.items.len()]));
            if ui.button(tr("Refresh", lang)).clicked() {
                do_refresh = true;
            }
            ui.separator();
            ui.add(
                egui::TextEdit::singleline(&mut self.filter_text)
                    .desired_width(180.0)
                    .hint_text(tr("Filter filename...", lang)),
            );
            crate::ui_kit::toggle_switch(
                ui,
                &mut self.only_with_workflow,
                tr("Workflow only", lang),
            );
        });
        if let Some(err) = &self.last_error {
            ui.colored_label(Color32::from_rgb(0xef, 0x44, 0x44), err);
        }
        ui.separator();

        if do_refresh {
            self.refresh();
        }

        let needle = self.filter_text.trim().to_ascii_lowercase();
        let filtered: Vec<GalleryItem> = self
            .items
            .iter()
            .filter(|item| {
                (!self.only_with_workflow || item.has_workflow)
                    && (needle.is_empty() || item.filename.to_ascii_lowercase().contains(&needle))
            })
            .cloned()
            .collect();

        if filtered.is_empty() {
            ui.centered_and_justified(|ui| {
                ui.label(tr("No output images found", lang));
            });
            return None;
        }

        self.handle_keyboard_navigation(ui.ctx(), &filtered);

        let avail_w = ui.available_width();
        let inspector_w = (avail_w * 0.36).clamp(280.0, 460.0);
        let grid_w = (avail_w - inspector_w - 16.0).max(260.0);

        ui.horizontal_top(|ui| {
            ui.allocate_ui(Vec2::new(grid_w, ui.available_height()), |ui| {
                self.render_grid(ui, &filtered, grid_w, lang);
            });
            ui.separator();
            ui.allocate_ui(Vec2::new(inspector_w, ui.available_height()), |ui| {
                action = self.render_inspector(ui, lang);
            });
        });

        action
    }

    fn render_grid(&mut self, ui: &mut Ui, items: &[GalleryItem], grid_w: f32, lang: Language) {
        let cell_w = 152.0;
        let cols = ((grid_w / (cell_w + 8.0)).floor() as usize).max(1);
        let ctx = ui.ctx().clone();

        egui::ScrollArea::vertical()
            .id_salt("gallery-grid-scroll")
            .show(ui, |ui| {
                egui::Grid::new("gallery-grid")
                    .spacing([8.0, 8.0])
                    .show(ui, |ui| {
                        for (idx, item) in items.iter().enumerate() {
                            if self.render_grid_cell(ui, &ctx, item, cell_w, lang) {
                                self.selected_path = Some(item.path.clone());
                                self.confirm_delete_path = None;
                            }
                            if (idx + 1) % cols == 0 {
                                ui.end_row();
                            }
                        }
                    });
            });
    }

    fn render_grid_cell(
        &mut self,
        ui: &mut Ui,
        ctx: &egui::Context,
        item: &GalleryItem,
        cell_w: f32,
        lang: Language,
    ) -> bool {
        let is_sel = self.selected_path.as_ref() == Some(&item.path);
        let p = Palette::from_ui(ui);
        let cell_id = ui.make_persistent_id(("gallery-cell", &item.path));
        let stroke = if is_sel {
            Stroke::new(2.0, p.accent)
        } else {
            Stroke::new(1.0, p.border_subtle)
        };
        let fill = if is_sel {
            crate::ui_kit::lerp_color(p.surface_elevated, p.accent_muted, 0.25)
        } else {
            p.surface_elevated
        };
        let frame = egui::Frame::new()
            .fill(fill)
            .stroke(stroke)
            .corner_radius(CornerRadius::same(8))
            .inner_margin(egui::Margin::same(6));
        let is_failed = self.failed_thumbs.contains(&item.path);
        let resp = frame.show(ui, |ui| {
            ui.set_width(cell_w - 12.0);
            if let Some(tex) = self.request_or_get_thumb(ctx, item) {
                ui.add(
                    egui::Image::from_texture(tex)
                        .max_size(Vec2::new(cell_w - 16.0, 128.0))
                        .corner_radius(CornerRadius::same(5)),
                );
            } else {
                let (ph_rect, _) =
                    ui.allocate_exact_size(Vec2::new(cell_w - 16.0, 96.0), Sense::hover());
                ui.painter()
                    .rect_filled(ph_rect, CornerRadius::same(5), p.surface_recessed);
                let hint = if is_failed {
                    tr("No preview", lang)
                } else {
                    tr("Loading...", lang)
                };
                ui.painter().text(
                    ph_rect.center(),
                    egui::Align2::CENTER_CENTER,
                    hint,
                    egui::FontId::proportional(11.0),
                    p.text_muted,
                );
            }
            let short = if item.filename.len() > 20 {
                format!("{}...", &item.filename[..17])
            } else {
                item.filename.clone()
            };
            ui.small(short);
            ui.horizontal(|ui| {
                ui.small(
                    egui::RichText::new(format!("{}x{}", item.width, item.height))
                        .color(p.text_secondary),
                );
                if item.has_workflow {
                    let (br, _) = ui.allocate_exact_size(Vec2::new(24.0, 14.0), Sense::hover());
                    ui.painter()
                        .rect_filled(br, CornerRadius::same(4), p.accent_muted);
                    ui.painter().text(
                        br.center(),
                        egui::Align2::CENTER_CENTER,
                        "WF",
                        egui::FontId::monospace(9.5),
                        p.accent,
                    );
                }
            });
        });
        let hover = ui
            .ctx()
            .animate_bool_with_time(cell_id, resp.response.hovered(), 0.12);
        if !is_sel && hover > 0.01 {
            ui.painter().rect_stroke(
                resp.response.rect.expand(hover * 0.5),
                CornerRadius::same(8),
                Stroke::new(
                    1.0,
                    crate::ui_kit::lerp_color(p.border_subtle, p.border_strong, hover),
                ),
                egui::StrokeKind::Outside,
            );
        }
        resp.response.interact(Sense::click()).clicked()
    }

    fn render_inspector(&mut self, ui: &mut Ui, lang: Language) -> Option<GalleryAction> {
        let selected = self.selected_path.clone()?;
        let item = self.items.iter().find(|i| i.path == selected)?.clone();
        let ctx = ui.ctx().clone();
        let mut action = None;
        let mut delete_path: Option<PathBuf> = None;
        let preview_tex = self.ensure_preview(&ctx, &item);
        let summary = self.ensure_summary(&item).cloned();
        let p = Palette::from_ui(ui);

        egui::ScrollArea::vertical()
            .id_salt("gallery-inspector-scroll")
            .show(ui, |ui| {
                ui.strong(&item.filename);
                ui.small(format!(
                    "{}x{} · {:.1} KB",
                    item.width,
                    item.height,
                    item.size_bytes as f64 / 1024.0
                ));
                ui.add_space(6.0);
                if let Some(tex) = &preview_tex {
                    let max_w = ui.available_width().max(120.0);
                    let alpha = crate::motion::reveal_alpha(
                        &ctx,
                        egui::Id::unique("gallery-inspector-fade"),
                        crate::motion::hash_key(&item.path),
                        0.22,
                    );
                    let img_resp = ui
                        .add(
                            egui::Image::from_texture(tex)
                                .max_size(Vec2::new(max_w, 420.0))
                                .corner_radius(CornerRadius::same(6))
                                .tint(Color32::from_white_alpha((alpha * 255.0) as u8))
                                .sense(Sense::click()),
                        )
                        .on_hover_cursor(CursorIcon::ZoomIn)
                        .on_hover_text(tr("Click to zoom", lang));
                    if img_resp.clicked() {
                        action = Some(GalleryAction::OpenLightbox(
                            item.filename.clone(),
                            tex.clone(),
                        ));
                    }
                }
                ui.add_space(8.0);
                self.render_inspector_actions(
                    ui,
                    &item,
                    preview_tex.as_ref(),
                    &p,
                    lang,
                    &mut action,
                    &mut delete_path,
                );
                if let Some(meta) = &summary {
                    ui.add_space(8.0);
                    render_workflow_summary_card(ui, meta, &p, lang);
                }
            });

        if let Some(path) = delete_path {
            if let Err(err) = std::fs::remove_file(&path) {
                self.last_error = Some(err.to_string());
            } else {
                self.confirm_delete_path = None;
                self.dirty = true;
            }
        }
        action
    }

    #[allow(clippy::too_many_arguments)]
    fn render_inspector_actions(
        &mut self,
        ui: &mut Ui,
        item: &GalleryItem,
        preview_tex: Option<&TextureHandle>,
        p: &Palette,
        lang: Language,
        action: &mut Option<GalleryAction>,
        delete_path: &mut Option<PathBuf>,
    ) {
        ui.horizontal_wrapped(|ui| {
            let restore_btn = ui.add_enabled(
                item.has_workflow,
                egui::Button::new(tr("Restore Workflow", lang)),
            );
            if restore_btn.clicked() {
                match workflow_io::load_workflow_from_image(&item.path) {
                    Ok(wf) => {
                        *action = Some(GalleryAction::RestoreWorkflow(wf, item.filename.clone()));
                    }
                    Err(err) => {
                        self.last_error = Some(err.to_string());
                    }
                }
            }
            if let Some(tex) = preview_tex
                && ui.button(tr("Zoom", lang)).clicked()
            {
                *action = Some(GalleryAction::OpenLightbox(
                    item.filename.clone(),
                    tex.clone(),
                ));
            }
            if ui.button(tr("Use for Img2Img", lang)).clicked() {
                *action = Some(GalleryAction::UseAsImg2Img(item.path.clone()));
            }
            if ui.button(tr("Quality Reference", lang)).clicked() {
                *action = Some(GalleryAction::SendToQualityRef(item.path.clone()));
            }
            if ui.button(tr("Quality Candidate", lang)).clicked() {
                *action = Some(GalleryAction::SendToQualityCand(item.path.clone()));
            }
            if ui.button(tr("Reveal in Folder", lang)).clicked() {
                reveal_in_file_manager(&item.path);
            }
            let confirming = self.confirm_delete_path.as_ref() == Some(&item.path);
            if confirming {
                if ui
                    .button(egui::RichText::new(tr("Confirm", lang)).color(p.error))
                    .clicked()
                {
                    *delete_path = Some(item.path.clone());
                }
                if ui.button(tr("Cancel", lang)).clicked() {
                    self.confirm_delete_path = None;
                }
            } else if ui.button(tr("Delete", lang)).clicked() {
                self.confirm_delete_path = Some(item.path.clone());
            }
        });
    }
}

fn render_workflow_summary_card(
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

fn extract_workflow_summary(wf: &WorkflowGraph) -> WorkflowMetaSummary {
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

fn decode_thumb_image(path: &Path) -> Option<ColorImage> {
    let img = image::open(path).ok()?;
    let thumb = img.resize(220, 220, FilterType::Triangle).to_rgba8();
    let size = [thumb.width() as usize, thumb.height() as usize];
    Some(ColorImage::from_rgba_unmultiplied(size, thumb.as_raw()))
}

fn reveal_in_file_manager(path: &Path) {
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

fn scan_output_dir(dir: &Path) -> Vec<GalleryItem> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut items: Vec<GalleryItem> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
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
