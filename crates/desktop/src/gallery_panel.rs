use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};

use anima_core::WorkflowGraph;
use egui::{
    Color32, ColorImage, CornerRadius, CursorIcon, Key, Sense, Stroke, TextureHandle,
    TextureOptions, Ui, Vec2,
};
use foldhash::{HashMap, HashMapExt, HashSet, HashSetExt};

pub use crate::gallery_helpers::GalleryItem;
use crate::gallery_helpers::{
    WorkflowMetaSummary, decode_thumb_image, extract_workflow_summary, prompt_save_image_as,
    render_workflow_summary_card, reveal_in_file_manager, scan_output_dir,
};
use crate::i18n::{Language, tr, tr_fmt};
use crate::theme::Palette;
use crate::workflow_io;

pub enum GalleryAction {
    RestoreWorkflow(WorkflowGraph, String),
    SendToQualityRef(PathBuf),
    SendToQualityCand(PathBuf),
    UseAsImg2Img(PathBuf),
    OpenLightbox(String, TextureHandle),
    SavedImage(PathBuf),
}

enum GalleryItemCmd {
    Zoom(GalleryItem),
    SaveAs(PathBuf),
    RevealInFolder(PathBuf),
    RestoreWorkflow(GalleryItem),
    UseAsImg2Img(PathBuf),
    SendToQualityRef(PathBuf),
    SendToQualityCand(PathBuf),
    Delete(PathBuf),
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

    fn execute_item_cmd(
        &mut self,
        ctx: &egui::Context,
        cmd: GalleryItemCmd,
    ) -> Option<GalleryAction> {
        match cmd {
            GalleryItemCmd::Zoom(item) => self
                .ensure_preview(ctx, &item)
                .map(|tex| GalleryAction::OpenLightbox(item.filename, tex)),
            GalleryItemCmd::SaveAs(path) => match prompt_save_image_as(&path) {
                Some(Ok(dest)) => {
                    self.last_error = None;
                    self.dirty = true;
                    Some(GalleryAction::SavedImage(dest))
                }
                Some(Err(err)) => {
                    self.last_error = Some(err);
                    None
                }
                None => None,
            },
            GalleryItemCmd::RevealInFolder(path) => {
                reveal_in_file_manager(&path);
                None
            }
            GalleryItemCmd::RestoreWorkflow(item) => {
                match workflow_io::load_workflow_from_image(&item.path) {
                    Ok(wf) => Some(GalleryAction::RestoreWorkflow(wf, item.filename)),
                    Err(err) => {
                        self.last_error = Some(err.to_string());
                        None
                    }
                }
            }
            GalleryItemCmd::UseAsImg2Img(path) => Some(GalleryAction::UseAsImg2Img(path)),
            GalleryItemCmd::SendToQualityRef(path) => Some(GalleryAction::SendToQualityRef(path)),
            GalleryItemCmd::SendToQualityCand(path) => Some(GalleryAction::SendToQualityCand(path)),
            GalleryItemCmd::Delete(path) => {
                if let Err(err) = std::fs::remove_file(&path) {
                    self.last_error = Some(err.to_string());
                } else {
                    self.confirm_delete_path = None;
                    self.dirty = true;
                }
                None
            }
        }
    }

    fn render_image_context_menu(
        &mut self,
        ui: &mut Ui,
        item: &GalleryItem,
        p: &Palette,
        lang: Language,
    ) -> Option<GalleryItemCmd> {
        let mut cmd = None;
        if ui.button(tr("Zoom", lang)).clicked() {
            cmd = Some(GalleryItemCmd::Zoom(item.clone()));
            ui.close();
        }
        if ui.button(tr("Save As...", lang)).clicked() {
            cmd = Some(GalleryItemCmd::SaveAs(item.path.clone()));
            ui.close();
        }
        if ui.button(tr("Reveal in Folder", lang)).clicked() {
            cmd = Some(GalleryItemCmd::RevealInFolder(item.path.clone()));
            ui.close();
        }
        ui.separator();
        let restore_btn = ui.add_enabled(
            item.has_workflow,
            egui::Button::new(tr("Restore Workflow", lang)),
        );
        if restore_btn.clicked() {
            cmd = Some(GalleryItemCmd::RestoreWorkflow(item.clone()));
            ui.close();
        }
        if ui.button(tr("Use for Img2Img", lang)).clicked() {
            cmd = Some(GalleryItemCmd::UseAsImg2Img(item.path.clone()));
            ui.close();
        }
        if ui.button(tr("Quality Reference", lang)).clicked() {
            cmd = Some(GalleryItemCmd::SendToQualityRef(item.path.clone()));
            ui.close();
        }
        if ui.button(tr("Quality Candidate", lang)).clicked() {
            cmd = Some(GalleryItemCmd::SendToQualityCand(item.path.clone()));
            ui.close();
        }
        ui.separator();
        let confirming = self.confirm_delete_path.as_ref() == Some(&item.path);
        if confirming {
            ui.horizontal(|ui| {
                if ui
                    .button(egui::RichText::new(tr("Confirm", lang)).color(p.error))
                    .clicked()
                {
                    cmd = Some(GalleryItemCmd::Delete(item.path.clone()));
                    ui.close();
                }
                if ui.button(tr("Cancel", lang)).clicked() {
                    self.confirm_delete_path = None;
                }
            });
        } else if ui.button(tr("Delete", lang)).clicked() {
            self.confirm_delete_path = Some(item.path.clone());
        }
        cmd
    }

    pub fn ui(&mut self, ui: &mut Ui, lang: Language) -> Option<GalleryAction> {
        self.poll_thumbs(ui.ctx());
        if self.dirty {
            self.refresh();
        }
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
        let mut pending_cmd = None;

        ui.horizontal_top(|ui| {
            ui.allocate_ui(Vec2::new(grid_w, ui.available_height()), |ui| {
                if let Some(cmd) = self.render_grid(ui, &filtered, grid_w, lang) {
                    pending_cmd = Some(cmd);
                }
            });
            ui.separator();
            ui.allocate_ui(Vec2::new(inspector_w, ui.available_height()), |ui| {
                if let Some(cmd) = self.render_inspector(ui, lang) {
                    pending_cmd = Some(cmd);
                }
            });
        });

        pending_cmd.and_then(|cmd| self.execute_item_cmd(ui.ctx(), cmd))
    }

    fn render_grid(
        &mut self,
        ui: &mut Ui,
        items: &[GalleryItem],
        grid_w: f32,
        lang: Language,
    ) -> Option<GalleryItemCmd> {
        let cell_w = 152.0;
        let cols = ((grid_w / (cell_w + 8.0)).floor() as usize).max(1);
        let ctx = ui.ctx().clone();
        let mut pending_cmd = None;

        egui::ScrollArea::vertical()
            .id_salt("gallery-grid-scroll")
            .show(ui, |ui| {
                egui::Grid::new("gallery-grid")
                    .spacing([8.0, 8.0])
                    .show(ui, |ui| {
                        for (idx, item) in items.iter().enumerate() {
                            if let Some(cmd) = self.render_grid_cell(ui, &ctx, item, cell_w, lang) {
                                pending_cmd = Some(cmd);
                            }
                            if (idx + 1) % cols == 0 {
                                ui.end_row();
                            }
                        }
                    });
            });

        pending_cmd
    }

    fn render_grid_cell(
        &mut self,
        ui: &mut Ui,
        ctx: &egui::Context,
        item: &GalleryItem,
        cell_w: f32,
        lang: Language,
    ) -> Option<GalleryItemCmd> {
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
        let cell_resp = resp.response.interact(Sense::click());
        if cell_resp.clicked()
            || (cell_resp.secondary_clicked() && self.selected_path.as_ref() != Some(&item.path))
        {
            self.selected_path = Some(item.path.clone());
            self.confirm_delete_path = None;
        }
        let mut pending_cmd = None;
        cell_resp.context_menu(|ui| {
            pending_cmd = self.render_image_context_menu(ui, item, &p, lang);
        });
        pending_cmd
    }

    fn render_inspector(&mut self, ui: &mut Ui, lang: Language) -> Option<GalleryItemCmd> {
        let selected = self.selected_path.clone()?;
        let item = self.items.iter().find(|i| i.path == selected)?.clone();
        let ctx = ui.ctx().clone();
        let mut pending_cmd = None;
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
                        pending_cmd = Some(GalleryItemCmd::Zoom(item.clone()));
                    }
                    img_resp.context_menu(|ui| {
                        if let Some(cmd) = self.render_image_context_menu(ui, &item, &p, lang) {
                            pending_cmd = Some(cmd);
                        }
                    });
                }
                ui.add_space(8.0);
                if let Some(cmd) =
                    self.render_inspector_actions(ui, &item, preview_tex.is_some(), &p, lang)
                {
                    pending_cmd = Some(cmd);
                }
                if let Some(meta) = &summary {
                    ui.add_space(8.0);
                    render_workflow_summary_card(ui, meta, &p, lang);
                }
            });

        pending_cmd
    }

    fn render_inspector_actions(
        &mut self,
        ui: &mut Ui,
        item: &GalleryItem,
        has_preview: bool,
        p: &Palette,
        lang: Language,
    ) -> Option<GalleryItemCmd> {
        let mut cmd = None;
        ui.horizontal_wrapped(|ui| {
            let restore_btn = ui.add_enabled(
                item.has_workflow,
                egui::Button::new(tr("Restore Workflow", lang)),
            );
            if restore_btn.clicked() {
                cmd = Some(GalleryItemCmd::RestoreWorkflow(item.clone()));
            }
            if has_preview && ui.button(tr("Zoom", lang)).clicked() {
                cmd = Some(GalleryItemCmd::Zoom(item.clone()));
            }
            if ui.button(tr("Use for Img2Img", lang)).clicked() {
                cmd = Some(GalleryItemCmd::UseAsImg2Img(item.path.clone()));
            }
            if ui.button(tr("Quality Reference", lang)).clicked() {
                cmd = Some(GalleryItemCmd::SendToQualityRef(item.path.clone()));
            }
            if ui.button(tr("Quality Candidate", lang)).clicked() {
                cmd = Some(GalleryItemCmd::SendToQualityCand(item.path.clone()));
            }
            if ui.button(tr("Save As...", lang)).clicked() {
                cmd = Some(GalleryItemCmd::SaveAs(item.path.clone()));
            }
            if ui.button(tr("Reveal in Folder", lang)).clicked() {
                cmd = Some(GalleryItemCmd::RevealInFolder(item.path.clone()));
            }
            let confirming = self.confirm_delete_path.as_ref() == Some(&item.path);
            if confirming {
                if ui
                    .button(egui::RichText::new(tr("Confirm", lang)).color(p.error))
                    .clicked()
                {
                    cmd = Some(GalleryItemCmd::Delete(item.path.clone()));
                }
                if ui.button(tr("Cancel", lang)).clicked() {
                    self.confirm_delete_path = None;
                }
            } else if ui.button(tr("Delete", lang)).clicked() {
                self.confirm_delete_path = Some(item.path.clone());
            }
        });
        cmd
    }
}
