use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use anima_core::WorkflowGraph;
use egui::{Color32, ColorImage, CornerRadius, Stroke, TextureHandle, TextureOptions, Ui, Vec2};
use foldhash::{HashMap, HashMapExt};
use image::imageops::FilterType;

use crate::i18n::{Language, tr, tr_fmt};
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

pub enum GalleryAction {
    RestoreWorkflow(WorkflowGraph, String),
    SendToQualityRef(PathBuf),
    SendToQualityCand(PathBuf),
    UseAsImg2Img(PathBuf),
}

pub struct GalleryPanelState {
    items: Vec<GalleryItem>,
    selected_path: Option<PathBuf>,
    thumbs: HashMap<PathBuf, TextureHandle>,
    preview_tex: Option<(PathBuf, TextureHandle)>,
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
            preview_tex: None,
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
        self.items = scan_output_dir(Path::new("output"));
        self.thumbs.clear();
        self.preview_tex = None;
        self.last_error = None;
        if let Some(sel) = &self.selected_path
            && !self.items.iter().any(|i| &i.path == sel)
        {
            self.selected_path = None;
        }
        if self.selected_path.is_none() {
            self.selected_path = self.items.first().map(|i| i.path.clone());
        }
        self.dirty = false;
    }

    fn ensure_thumb(&mut self, ctx: &egui::Context, path: &Path) -> Option<&TextureHandle> {
        if !self.thumbs.contains_key(path) {
            let img = image::open(path).ok()?;
            let thumb = img.resize(220, 220, FilterType::Triangle).to_rgba8();
            let size = [thumb.width() as usize, thumb.height() as usize];
            let color_image = ColorImage::from_rgba_unmultiplied(size, thumb.as_raw());
            let tex = ctx.load_texture(
                format!("gallery-thumb-{}", path.display()),
                color_image,
                TextureOptions::LINEAR,
            );
            self.thumbs.insert(path.to_path_buf(), tex);
        }
        self.thumbs.get(path)
    }

    fn ensure_preview(&mut self, ctx: &egui::Context, path: &Path) -> Option<&TextureHandle> {
        let needs_load = self
            .preview_tex
            .as_ref()
            .is_none_or(|(p, _)| p.as_path() != path);
        if needs_load {
            let img = image::open(path).ok()?.to_rgba8();
            let size = [img.width() as usize, img.height() as usize];
            let color_image = ColorImage::from_rgba_unmultiplied(size, img.as_raw());
            let tex = ctx.load_texture(
                format!("gallery-preview-{}", path.display()),
                color_image,
                TextureOptions::LINEAR,
            );
            self.preview_tex = Some((path.to_path_buf(), tex));
        }
        self.preview_tex.as_ref().map(|(_, t)| t)
    }

    pub fn ui(&mut self, ui: &mut Ui, lang: Language) -> Option<GalleryAction> {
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
        let p = crate::theme::Palette::from_ui(ui);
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
        let resp = frame.show(ui, |ui| {
            ui.set_width(cell_w - 12.0);
            if let Some(tex) = self.ensure_thumb(ctx, &item.path) {
                ui.add(
                    egui::Image::from_texture(tex)
                        .max_size(Vec2::new(cell_w - 16.0, 128.0))
                        .corner_radius(CornerRadius::same(5)),
                );
            } else {
                ui.allocate_space(Vec2::new(cell_w - 16.0, 96.0));
                ui.small(tr("No preview", lang));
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
                    let (br, _) =
                        ui.allocate_exact_size(Vec2::new(24.0, 14.0), egui::Sense::hover());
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
        resp.response.interact(egui::Sense::click()).clicked()
    }

    fn render_inspector(&mut self, ui: &mut Ui, lang: Language) -> Option<GalleryAction> {
        let selected = self.selected_path.clone()?;
        let item = self.items.iter().find(|i| i.path == selected)?.clone();
        let ctx = ui.ctx().clone();
        let mut action = None;
        let mut delete_path: Option<PathBuf> = None;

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
                if let Some(tex) = self.ensure_preview(&ctx, &item.path) {
                    let max_w = ui.available_width().max(120.0);
                    let alpha = crate::motion::reveal_alpha(
                        &ctx,
                        egui::Id::unique("gallery-inspector-fade"),
                        crate::motion::hash_key(&item.path),
                        0.22,
                    );
                    ui.add(
                        egui::Image::from_texture(tex)
                            .max_size(Vec2::new(max_w, 420.0))
                            .corner_radius(CornerRadius::same(6))
                            .tint(Color32::from_white_alpha((alpha * 255.0) as u8)),
                    );
                }
                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    let restore_btn = ui.add_enabled(
                        item.has_workflow,
                        egui::Button::new(tr("Restore Workflow", lang)),
                    );
                    if restore_btn.clicked() {
                        match workflow_io::load_workflow_from_image(&item.path) {
                            Ok(wf) => {
                                action =
                                    Some(GalleryAction::RestoreWorkflow(wf, item.filename.clone()));
                            }
                            Err(err) => {
                                self.last_error = Some(err.to_string());
                            }
                        }
                    }
                    if ui.button(tr("Use for Img2Img", lang)).clicked() {
                        action = Some(GalleryAction::UseAsImg2Img(item.path.clone()));
                    }
                    if ui.button(tr("Quality Reference", lang)).clicked() {
                        action = Some(GalleryAction::SendToQualityRef(item.path.clone()));
                    }
                    if ui.button(tr("Quality Candidate", lang)).clicked() {
                        action = Some(GalleryAction::SendToQualityCand(item.path.clone()));
                    }
                    if ui.button(tr("Delete", lang)).clicked() {
                        delete_path = Some(item.path.clone());
                    }
                });
            });

        if let Some(path) = delete_path {
            if let Err(err) = std::fs::remove_file(&path) {
                self.last_error = Some(err.to_string());
            } else {
                self.dirty = true;
            }
        }
        action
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
