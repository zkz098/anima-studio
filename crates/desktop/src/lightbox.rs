use egui::{
    Align2, Area, Color32, Context, CornerRadius, CursorIcon, FontId, Id, Key, Order, Pos2, Rect,
    Sense, Stroke, TextureHandle, Vec2,
};
use egui_remixicon::icons;

use crate::i18n::{Language, tr};
use crate::theme::{Palette, with_alpha};

const MIN_ZOOM: f32 = 0.2;
const MAX_ZOOM: f32 = 8.0;

#[derive(Default)]
pub struct LightboxState {
    open: bool,
    title: String,
    tex: Option<TextureHandle>,
    /// `None` means fit-to-viewport; `Some(scale)` means explicit pixel scale (`1.0` = 1:1).
    zoom: Option<f32>,
    pan: Vec2,
}

impl LightboxState {
    pub fn open(&mut self, title: impl Into<String>, tex: TextureHandle) {
        self.open = true;
        self.title = title.into();
        self.tex = Some(tex);
        self.zoom = None;
        self.pan = Vec2::ZERO;
    }

    pub fn close(&mut self) {
        self.open = false;
        self.tex = None;
        self.zoom = None;
        self.pan = Vec2::ZERO;
    }

    pub fn is_open(&self) -> bool {
        self.open && self.tex.is_some()
    }

    pub fn ui(&mut self, ctx: &Context, lang: Language) {
        if !self.is_open() {
            return;
        }
        if ctx.input(|i| i.key_pressed(Key::Escape)) {
            self.close();
            return;
        }
        let Some(tex) = self.tex.clone() else {
            return;
        };
        let screen = ctx.content_rect();
        let tex_size = tex.resolution_vec2().max(Vec2::splat(1.0));
        let fit_scale = compute_fit_scale(tex_size, screen);
        let effective_scale = self.zoom.unwrap_or(fit_scale);

        let mut should_close = false;
        Area::new(Id::unique("anima-lightbox-backdrop"))
            .order(Order::Foreground)
            .fixed_pos(screen.min)
            .interactable(true)
            .show(ctx, |ui| {
                let p = Palette::from_ui(ui);
                let (bg_rect, bg_resp) =
                    ui.allocate_exact_size(screen.size(), Sense::click_and_drag());
                ui.painter().rect_filled(
                    bg_rect,
                    CornerRadius::ZERO,
                    Color32::from_black_alpha(210),
                );

                let img_size = tex_size * effective_scale;
                let img_center = bg_rect.center() + self.pan;
                let img_rect = Rect::from_center_size(img_center, img_size);

                self.handle_canvas_input(ctx, &bg_resp, bg_rect, img_rect, fit_scale);
                paint_lightbox_image(ui, &tex, img_rect, &p);

                if bg_resp.clicked()
                    && bg_resp
                        .interact_pointer_pos()
                        .is_some_and(|pos| !img_rect.contains(pos))
                {
                    should_close = true;
                }
            });

        self.render_toolbar(
            ctx,
            screen,
            tex_size,
            effective_scale,
            lang,
            &mut should_close,
        );

        if should_close {
            self.close();
        }
    }

    fn handle_canvas_input(
        &mut self,
        ctx: &Context,
        bg_resp: &egui::Response,
        bg_rect: Rect,
        img_rect: Rect,
        fit_scale: f32,
    ) {
        if bg_resp.dragged() {
            self.pan += bg_resp.drag_delta();
        }
        if bg_resp.double_clicked() {
            if self.zoom.is_some() {
                self.zoom = None;
                self.pan = Vec2::ZERO;
            } else {
                self.zoom = Some(1.0);
                self.pan = Vec2::ZERO;
            }
        }
        let scroll_y = ctx.input(|i| i.smooth_scroll_delta.y);
        if scroll_y.abs() > 0.1 && bg_resp.hovered() {
            let cur = self.zoom.unwrap_or(fit_scale);
            let factor = (1.0 + scroll_y * 0.0025).clamp(0.75, 1.35);
            let next = (cur * factor).clamp(MIN_ZOOM, MAX_ZOOM);
            if let Some(pointer) = ctx.pointer_hover_pos() {
                let before = (pointer - (bg_rect.center() + self.pan)) / cur;
                self.pan = pointer - bg_rect.center() - before * next;
            }
            self.zoom = Some(next);
        }
        if bg_resp.hovered() && img_rect.contains(ctx.pointer_hover_pos().unwrap_or(Pos2::ZERO)) {
            ctx.set_cursor_icon(if bg_resp.dragged() {
                CursorIcon::Grabbing
            } else {
                CursorIcon::Grab
            });
        }
    }

    fn render_toolbar(
        &mut self,
        ctx: &Context,
        screen: Rect,
        tex_size: Vec2,
        effective_scale: f32,
        lang: Language,
        should_close: &mut bool,
    ) {
        Area::new(Id::unique("anima-lightbox-toolbar"))
            .order(Order::Tooltip)
            .anchor(Align2::CENTER_TOP, Vec2::new(0.0, 18.0))
            .show(ctx, |ui| {
                let p = Palette::from_ui(ui);
                let frame = egui::Frame::new()
                    .fill(with_alpha(p.panel_bg, 238))
                    .stroke(Stroke::new(1.0, p.border_strong))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(egui::Margin::symmetric(12, 6));
                frame.show(ui, |ui| {
                    ui.set_max_width((screen.width() - 32.0).max(240.0));
                    ui.horizontal(|ui| {
                        ui.strong(&self.title);
                        ui.label(
                            egui::RichText::new(format!(
                                "{}x{} · {}%",
                                tex_size.x.round() as u32,
                                tex_size.y.round() as u32,
                                (effective_scale * 100.0).round() as i32,
                            ))
                            .font(FontId::monospace(11.5))
                            .color(p.text_secondary),
                        );
                        ui.separator();
                        if ui.small_button(tr("Fit", lang)).clicked() {
                            self.zoom = None;
                            self.pan = Vec2::ZERO;
                        }
                        if ui.small_button("1:1").clicked() {
                            self.zoom = Some(1.0);
                            self.pan = Vec2::ZERO;
                        }
                        if ui
                            .small_button(icons::CLOSE_LINE)
                            .on_hover_text(tr("Close", lang))
                            .clicked()
                        {
                            *should_close = true;
                        }
                    });
                });
            });
    }
}

fn compute_fit_scale(tex_size: Vec2, screen: Rect) -> f32 {
    let max_w = (screen.width() - 72.0).max(120.0);
    let max_h = (screen.height() - 120.0).max(120.0);
    (max_w / tex_size.x)
        .min(max_h / tex_size.y)
        .clamp(MIN_ZOOM, 1.0)
}

fn paint_lightbox_image(ui: &egui::Ui, tex: &TextureHandle, rect: Rect, p: &Palette) {
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(4), p.surface_recessed);
    painter.image(
        tex.id(),
        rect,
        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
        Color32::WHITE,
    );
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, p.border_strong),
        egui::StrokeKind::Outside,
    );
}
