use std::time::Duration;

use anima_weights::ModelInfo;
use egui::{
    Align2, AsIdSalt, Color32, CornerRadius, CursorIcon, FontId, Id, Key, Pos2, Rect, Response,
    Sense, Stroke, StrokeKind, TextEdit, Ui, Vec2,
};

use crate::theme::{Palette, category_accent};

const ANIM_FAST: f32 = 0.14;
const ANIM_SLIDE: f32 = 0.16;

pub fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let inv = 1.0 - t;
    let ch = |x: u8, y: u8| (f32::from(x) * inv + f32::from(y) * t).round() as u8;
    Color32::from_rgba_unmultiplied(
        ch(a.r(), b.r()),
        ch(a.g(), b.g()),
        ch(a.b(), b.b()),
        ch(a.a(), b.a()),
    )
}

pub fn with_alpha(c: Color32, alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), alpha)
}

pub fn snap_i64(val: i64, min: i64, max: i64, step: i64) -> i64 {
    let clamped = val.clamp(min, max);
    if step <= 1 {
        return clamped;
    }
    let offset = clamped - min;
    let snapped = ((offset as f64 / step as f64).round() as i64).saturating_mul(step);
    (min.saturating_add(snapped)).clamp(min, max)
}

pub fn snap_f64(val: f64, min: f64, max: f64, step: f64) -> f64 {
    let clamped = val.clamp(min, max);
    if step <= 0.0 {
        return clamped;
    }
    let offset = clamped - min;
    let snapped = (offset / step).round() * step;
    (min + snapped).clamp(min, max)
}

pub fn format_f64(val: f64, step: f64) -> String {
    if step >= 1.0 {
        format!("{val:.0}")
    } else if step >= 0.1 {
        format!("{val:.1}")
    } else if step >= 0.01 {
        format!("{val:.2}")
    } else {
        format!("{val:.3}")
    }
}

pub fn vram_pressure_color(frac: f32, p: &Palette) -> Color32 {
    if frac >= 0.88 {
        p.error
    } else if frac >= 0.70 {
        p.warning
    } else {
        p.accent
    }
}

/// Custom Painter-drawn animated toggle switch.
pub fn toggle_switch(ui: &mut Ui, value: &mut bool, label: &str) -> Response {
    let p = Palette::from_ui(ui);
    let track_size = Vec2::new(34.0, 18.0);
    let gap = 8.0;
    let font_id = FontId::proportional(13.0);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font_id, p.text_primary);
    let total_size = Vec2::new(
        track_size.x + gap + galley.size().x,
        track_size.y.max(galley.size().y + 2.0),
    );
    let (rect, mut resp) = ui.allocate_exact_size(total_size, Sense::click());
    if resp.clicked() {
        *value = !*value;
        resp.mark_changed();
    }
    resp = resp.on_hover_cursor(CursorIcon::PointingHand);

    let ctx = ui.ctx();
    let t = ctx.animate_bool_with_time(resp.id, *value, ANIM_FAST);
    let hover = ctx.animate_bool_with_time(resp.id.with("hover"), resp.hovered(), ANIM_FAST);

    let track_rect = Rect::from_min_size(
        Pos2::new(rect.left(), rect.center().y - track_size.y * 0.5),
        track_size,
    );
    let track_fill = lerp_color(
        lerp_color(p.surface_interactive, p.surface_hover, hover),
        p.accent,
        t,
    );
    let border_col = lerp_color(
        lerp_color(p.border_subtle, p.border_strong, hover),
        p.accent_hover,
        t,
    );
    let painter = ui.painter();
    let radius = CornerRadius::same((track_size.y * 0.5) as u8);
    painter.rect_filled(track_rect, radius, track_fill);
    painter.rect_stroke(
        track_rect,
        radius,
        Stroke::new(1.0, border_col),
        StrokeKind::Inside,
    );

    let thumb_r = 6.5;
    let travel = track_size.x - track_size.y;
    let thumb_x = track_rect.left() + track_size.y * 0.5 + travel * t;
    let thumb_pos = Pos2::new(thumb_x, track_rect.center().y);
    painter.circle_filled(
        thumb_pos + Vec2::new(0.0, 1.0),
        thumb_r,
        Color32::from_black_alpha(38),
    );
    painter.circle_filled(thumb_pos, thumb_r, Color32::WHITE);

    let text_pos = Pos2::new(
        track_rect.right() + gap,
        rect.center().y - galley.size().y * 0.5,
    );
    painter.galley(text_pos, galley, p.text_primary);
    resp
}

#[derive(Clone)]
struct SliderEditState {
    buf: String,
    just_opened: bool,
}

fn slider_edit_id(salt: Id) -> Id {
    salt.with("inline-edit")
}

fn render_slider_inline_edit(ui: &mut Ui, rect: Rect, edit_id: Id) -> Option<String> {
    let mut state = ui.ctx().data(|d| d.get_temp::<SliderEditState>(edit_id))?;
    let mut committed = None;
    let mut close = false;
    let resp = ui.put(
        rect,
        TextEdit::singleline(&mut state.buf)
            .font(FontId::proportional(12.5))
            .margin(Vec2::new(8.0, 3.0)),
    );
    if state.just_opened {
        resp.request_focus();
        state.just_opened = false;
    }
    let enter = ui.input(|i| i.key_pressed(Key::Enter));
    let esc = ui.input(|i| i.key_pressed(Key::Escape));
    if esc {
        close = true;
    } else if enter || resp.lost_focus() {
        committed = Some(state.buf.trim().to_string());
        close = true;
    }
    ui.ctx().data_mut(|d| {
        if close {
            d.remove::<SliderEditState>(edit_id);
        } else {
            d.insert_temp(edit_id, state);
        }
    });
    committed
}

#[allow(clippy::too_many_arguments)]
fn paint_drag_bar(
    ui: &Ui,
    id: Id,
    rect: Rect,
    frac: f32,
    label: &str,
    value_text: &str,
    hovered: bool,
    dragged: bool,
) {
    let p = Palette::from_ui(ui);
    let smooth_frac = ui
        .ctx()
        .animate_value_with_time(id.with("frac"), frac.clamp(0.0, 1.0), 0.08);
    let active = ui
        .ctx()
        .animate_bool_with_time(id.with("active"), hovered || dragged, ANIM_FAST);

    let radius = CornerRadius::same(6);
    let painter = ui.painter();
    painter.rect_filled(rect, radius, p.input_bg);

    if smooth_frac > 0.002 {
        let fill_w = (rect.width() * smooth_frac).clamp(2.0, rect.width());
        let fill_rect = Rect::from_min_size(rect.min, Vec2::new(fill_w, rect.height()));
        let clipped = painter.with_clip_rect(rect);
        let fill_color = lerp_color(p.accent_muted, with_alpha(p.accent, 92), active * 0.6);
        clipped.rect_filled(fill_rect, radius, fill_color);
        let edge_x = (fill_rect.right() - 1.0).clamp(rect.left() + 1.0, rect.right() - 1.0);
        clipped.line_segment(
            [
                Pos2::new(edge_x, rect.top() + 3.0),
                Pos2::new(edge_x, rect.bottom() - 3.0),
            ],
            Stroke::new(2.0, lerp_color(with_alpha(p.accent, 175), p.accent, active)),
        );
    }

    let border_col = if dragged {
        p.accent
    } else {
        lerp_color(p.border_subtle, p.border_strong, active)
    };
    painter.rect_stroke(
        rect,
        radius,
        Stroke::new(1.0, border_col),
        StrokeKind::Inside,
    );

    painter.text(
        Pos2::new(rect.left() + 8.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        FontId::proportional(12.0),
        p.text_secondary,
    );
    painter.text(
        Pos2::new(rect.right() - 8.0, rect.center().y),
        Align2::RIGHT_CENTER,
        value_text,
        FontId::monospace(12.0),
        p.text_primary,
    );
}

/// Unified Blender/ComfyUI-style horizontal drag-bar for integers.
#[allow(clippy::too_many_arguments)]
pub fn drag_slider_i64(
    ui: &mut Ui,
    id_salt: impl AsIdSalt,
    label: &str,
    value: &mut i64,
    min: i64,
    max: i64,
    step: i64,
    width: f32,
) -> bool {
    let salt = ui.make_persistent_id(id_salt);
    let edit_id = slider_edit_id(salt);
    let size = Vec2::new(width.max(120.0), 24.0);
    let rect = ui.allocate_space(size).1;
    let mut changed = false;

    if let Some(buf) = render_slider_inline_edit(ui, rect, edit_id) {
        if let Ok(parsed) = buf.parse::<i64>() {
            let next = snap_i64(parsed, min, max, step);
            if next != *value {
                *value = next;
                changed = true;
            }
        }
        return changed;
    }
    if ui
        .ctx()
        .data(|d| d.get_temp::<SliderEditState>(edit_id).is_some())
    {
        return false;
    }

    let resp = ui
        .interact(rect, salt, Sense::click_and_drag())
        .on_hover_cursor(CursorIcon::ResizeHorizontal);
    if resp.double_clicked() {
        ui.ctx().data_mut(|d| {
            d.insert_temp(
                edit_id,
                SliderEditState {
                    buf: value.to_string(),
                    just_opened: true,
                },
            );
        });
        return false;
    }
    if resp.dragged()
        && let Some(pos) = resp.interact_pointer_pos()
    {
        let t = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
        let raw = min as f64 + (max - min) as f64 * f64::from(t);
        let next = snap_i64(raw.round() as i64, min, max, step);
        if next != *value {
            *value = next;
            changed = true;
        }
    }

    let span = (max - min).max(1) as f32;
    let frac = (*value - min) as f32 / span;
    let value_text = value.to_string();
    paint_drag_bar(
        ui,
        salt,
        rect,
        frac,
        label,
        &value_text,
        resp.hovered(),
        resp.dragged(),
    );
    changed
}

/// Unified Blender/ComfyUI-style horizontal drag-bar for floating-point values.
#[allow(clippy::too_many_arguments)]
pub fn drag_slider_f64(
    ui: &mut Ui,
    id_salt: impl AsIdSalt,
    label: &str,
    value: &mut f64,
    min: f64,
    max: f64,
    step: f64,
    width: f32,
) -> bool {
    let salt = ui.make_persistent_id(id_salt);
    let edit_id = slider_edit_id(salt);
    let size = Vec2::new(width.max(120.0), 24.0);
    let rect = ui.allocate_space(size).1;
    let mut changed = false;

    if let Some(buf) = render_slider_inline_edit(ui, rect, edit_id) {
        if let Ok(parsed) = buf.parse::<f64>() {
            let next = snap_f64(parsed, min, max, step);
            if (next - *value).abs() > f64::EPSILON {
                *value = next;
                changed = true;
            }
        }
        return changed;
    }
    if ui
        .ctx()
        .data(|d| d.get_temp::<SliderEditState>(edit_id).is_some())
    {
        return false;
    }

    let resp = ui
        .interact(rect, salt, Sense::click_and_drag())
        .on_hover_cursor(CursorIcon::ResizeHorizontal);
    if resp.double_clicked() {
        ui.ctx().data_mut(|d| {
            d.insert_temp(
                edit_id,
                SliderEditState {
                    buf: format_f64(*value, step),
                    just_opened: true,
                },
            );
        });
        return false;
    }
    if resp.dragged()
        && let Some(pos) = resp.interact_pointer_pos()
    {
        let t = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
        let raw = min + (max - min) * f64::from(t);
        let next = snap_f64(raw, min, max, step);
        if (next - *value).abs() > f64::EPSILON {
            *value = next;
            changed = true;
        }
    }

    let span = (max - min).abs().max(1e-6);
    let frac = ((*value - min) / span) as f32;
    let value_text = format_f64(*value, step);
    paint_drag_bar(
        ui,
        salt,
        rect,
        frac,
        label,
        &value_text,
        resp.hovered(),
        resp.dragged(),
    );
    changed
}

/// Option descriptor for `segmented_tabs`.
pub struct TabItem<'a, T> {
    pub value: T,
    pub label: &'a str,
    pub dot_color: Option<Color32>,
}

/// Animated pill segmented control without status dots.
pub fn segmented_control<T: Copy + PartialEq>(
    ui: &mut Ui,
    id_salt: impl AsIdSalt,
    selected: &mut T,
    items: &[(T, &str)],
) -> bool {
    let tabs: Vec<TabItem<'_, T>> = items
        .iter()
        .map(|(value, label)| TabItem {
            value: *value,
            label,
            dot_color: None,
        })
        .collect();
    segmented_tabs(ui, id_salt, selected, &tabs)
}

/// Animated pill segmented control supporting optional status dot badges.
pub fn segmented_tabs<T: Copy + PartialEq>(
    ui: &mut Ui,
    id_salt: impl AsIdSalt,
    selected: &mut T,
    items: &[TabItem<'_, T>],
) -> bool {
    if items.is_empty() {
        return false;
    }
    let p = Palette::from_ui(ui);
    let base_id = ui.make_persistent_id(id_salt);
    let font_id = FontId::proportional(12.5);
    let pad_x = 12.0;
    let height = 26.0;
    let outer_pad = 3.0;

    let mut widths = Vec::with_capacity(items.len());
    let mut galleys = Vec::with_capacity(items.len());
    let mut inner_w = 0.0;
    for item in items {
        let g =
            ui.painter()
                .layout_no_wrap(item.label.to_string(), font_id.clone(), p.text_primary);
        let dot_extra = if item.dot_color.is_some() { 10.0 } else { 0.0 };
        let w = g.size().x + pad_x * 2.0 + dot_extra;
        inner_w += w;
        widths.push(w);
        galleys.push(g);
    }

    let container_size = Vec2::new(inner_w + outer_pad * 2.0, height + outer_pad * 2.0);
    let (container_rect, _) = ui.allocate_exact_size(container_size, Sense::hover());

    let mut item_rects = Vec::with_capacity(items.len());
    let mut cur_x = container_rect.left() + outer_pad;
    let mut active_idx = 0;
    for (idx, item) in items.iter().enumerate() {
        let r = Rect::from_min_size(
            Pos2::new(cur_x, container_rect.top() + outer_pad),
            Vec2::new(widths[idx], height),
        );
        if item.value == *selected {
            active_idx = idx;
        }
        item_rects.push(r);
        cur_x += widths[idx];
    }

    let painter = ui.painter();
    let outer_r = CornerRadius::same(8);
    painter.rect_filled(container_rect, outer_r, p.surface_recessed);
    painter.rect_stroke(
        container_rect,
        outer_r,
        Stroke::new(1.0, p.border_subtle),
        StrokeKind::Inside,
    );

    let target_rect = item_rects[active_idx];
    let anim_x = ui.ctx().animate_value_with_time(
        base_id.with("pill-x"),
        target_rect.left() - container_rect.left(),
        ANIM_SLIDE,
    );
    let anim_w =
        ui.ctx()
            .animate_value_with_time(base_id.with("pill-w"), target_rect.width(), ANIM_SLIDE);
    let pill_rect = Rect::from_min_size(
        Pos2::new(container_rect.left() + anim_x, target_rect.top()),
        Vec2::new(anim_w, height),
    );
    let pill_r = CornerRadius::same(6);
    painter.rect_filled(pill_rect, pill_r, p.surface_elevated);
    painter.rect_stroke(
        pill_rect,
        pill_r,
        Stroke::new(1.0, p.border_strong),
        StrokeKind::Inside,
    );

    let mut changed = false;
    for (idx, (item, galley)) in items.iter().zip(galleys).enumerate() {
        let r = item_rects[idx];
        let resp = ui
            .interact(r, base_id.with(idx), Sense::click())
            .on_hover_cursor(CursorIcon::PointingHand);
        if resp.clicked() && *selected != item.value {
            *selected = item.value;
            changed = true;
        }
        let is_active = idx == active_idx;
        let text_col = if is_active || resp.hovered() {
            p.text_primary
        } else {
            p.text_secondary
        };
        let dot_extra = if item.dot_color.is_some() { 5.0 } else { 0.0 };
        let text_pos = Pos2::new(
            r.center().x - galley.size().x * 0.5 - dot_extra,
            r.center().y - galley.size().y * 0.5,
        );
        ui.painter().galley(text_pos, galley, text_col);
        if let Some(dot_col) = item.dot_color {
            let dot_pos = Pos2::new(r.right() - 10.0, r.center().y);
            ui.painter().circle_filled(dot_pos, 3.5, dot_col);
        }
    }
    changed
}

/// Sleek VRAM pressure gauge with tick marks and animated fill.
pub fn vram_gauge(ui: &mut Ui, used_mb: usize, total_mb: usize) {
    let p = Palette::from_ui(ui);
    let frac = (used_mb as f32 / total_mb.max(1) as f32).clamp(0.0, 1.0);
    let id = ui.make_persistent_id("vram-gauge-fill");
    let anim_frac = ui.ctx().animate_value_with_time(id, frac, 0.22);
    let bar_color = vram_pressure_color(frac, &p);

    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(format!(
                "{:.1} / {:.1} GiB",
                used_mb as f32 / 1024.0,
                total_mb as f32 / 1024.0
            ))
            .size(11.5)
            .monospace()
            .color(p.text_secondary),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new(format!("{:.0}%", frac * 100.0))
                    .size(11.5)
                    .monospace()
                    .color(bar_color),
            );
        });
    });

    let width = ui.available_width().max(80.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 8.0), Sense::hover());
    let painter = ui.painter();
    let radius = CornerRadius::same(4);
    painter.rect_filled(rect, radius, p.input_bg);
    if anim_frac > 0.005 {
        let fill_w = (rect.width() * anim_frac).clamp(4.0, rect.width());
        let fill_rect = Rect::from_min_size(rect.min, Vec2::new(fill_w, rect.height()));
        painter.rect_filled(fill_rect, radius, bar_color);
    }
    for tick in [0.25_f32, 0.5, 0.75] {
        let x = rect.left() + rect.width() * tick;
        painter.line_segment(
            [
                Pos2::new(x, rect.top() + 1.0),
                Pos2::new(x, rect.bottom() - 1.0),
            ],
            Stroke::new(1.0, with_alpha(p.panel_bg, 140)),
        );
    }
    painter.rect_stroke(
        rect,
        radius,
        Stroke::new(1.0, p.border_subtle),
        StrokeKind::Inside,
    );
}

/// Compact progress bar with smooth interpolation and active highlight sweep.
pub fn slim_progress_bar(
    ui: &mut Ui,
    id_salt: impl AsIdSalt,
    fraction: f32,
    label: &str,
    width: f32,
) {
    let p = Palette::from_ui(ui);
    let id = ui.make_persistent_id(id_salt);
    let target = fraction.clamp(0.0, 1.0);
    let anim = ui.ctx().animate_value_with_time(id, target, 0.18);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width.max(80.0), 18.0), Sense::hover());
    let radius = CornerRadius::same(5);
    let painter = ui.painter();
    painter.rect_filled(rect, radius, p.input_bg);

    if anim > 0.003 {
        let fill_w = (rect.width() * anim).clamp(4.0, rect.width());
        let fill_rect = Rect::from_min_size(rect.min, Vec2::new(fill_w, rect.height()));
        let clipped = painter.with_clip_rect(fill_rect);
        clipped.rect_filled(fill_rect, radius, with_alpha(p.running, 210));
        if target > 0.0 && target < 1.0 {
            let time = ui.ctx().input(|i| i.time) as f32;
            let phase = (time * 0.9) % 1.4 - 0.2;
            let sweep_w = (fill_w * 0.35).max(24.0);
            let sweep_x = fill_rect.left() + phase * fill_rect.width() - sweep_w * 0.5;
            let sweep_rect = Rect::from_min_size(
                Pos2::new(sweep_x, fill_rect.top()),
                Vec2::new(sweep_w, 18.0),
            );
            clipped.rect_filled(
                sweep_rect,
                CornerRadius::ZERO,
                Color32::from_white_alpha(48),
            );
            ui.ctx().request_repaint_after(Duration::from_millis(33));
        }
    }

    painter.rect_stroke(
        rect,
        radius,
        Stroke::new(1.0, p.border_subtle),
        StrokeKind::Inside,
    );
    painter.text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        FontId::monospace(11.0),
        p.text_primary,
    );
}

/// Custom Painter-drawn primary CTA or secondary button.
pub fn accent_button(ui: &mut Ui, label: &str, enabled: bool, primary: bool) -> Response {
    let p = Palette::from_ui(ui);
    let font_id = FontId::proportional(12.5);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font_id, Color32::WHITE);
    let size = Vec2::new((galley.size().x + 24.0).max(72.0), 28.0);
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, mut resp) = ui.allocate_exact_size(size, sense);
    if enabled {
        resp = resp.on_hover_cursor(CursorIcon::PointingHand);
    }

    let hover = ui.ctx().animate_bool_with_time(
        resp.id.with("hover"),
        enabled && resp.hovered(),
        ANIM_FAST,
    );
    let (fill, border, text_col) = if !enabled {
        (p.surface_recessed, p.border_subtle, p.text_muted)
    } else if primary {
        (
            lerp_color(p.accent, p.accent_hover, hover),
            lerp_color(p.accent_hover, Color32::WHITE, hover * 0.2),
            Color32::WHITE,
        )
    } else {
        (
            lerp_color(p.surface_interactive, p.surface_hover, hover),
            lerp_color(p.border_subtle, p.border_strong, hover),
            p.text_primary,
        )
    };

    let painter = ui.painter();
    let radius = CornerRadius::same(7);
    painter.rect_filled(rect, radius, fill);
    if enabled && primary {
        painter.line_segment(
            [
                Pos2::new(rect.left() + 6.0, rect.top() + 1.0),
                Pos2::new(rect.right() - 6.0, rect.top() + 1.0),
            ],
            Stroke::new(1.0, Color32::from_white_alpha(64)),
        );
    }
    painter.rect_stroke(rect, radius, Stroke::new(1.0, border), StrokeKind::Inside);
    let text_pos = Pos2::new(
        rect.center().x - galley.size().x * 0.5,
        rect.center().y - galley.size().y * 0.5,
    );
    painter.galley(text_pos, galley, text_col);
    resp
}

/// Compact rounded status pill with pulsing dot when running.
pub fn status_pill(ui: &mut Ui, text: &str, running: bool) {
    let p = Palette::from_ui(ui);
    let max_w = 280.0;
    let galley = ui.painter().layout(
        text.to_string(),
        FontId::proportional(11.5),
        p.text_secondary,
        max_w,
    );
    let size = Vec2::new((galley.size().x + 28.0).min(max_w + 28.0), 22.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::hover());
    if galley.size().x >= max_w - 4.0 {
        resp.on_hover_text(text);
    }

    let dot_base = if running { p.running } else { p.success };
    let painter = ui.painter();
    let radius = CornerRadius::same(11);
    painter.rect_filled(rect, radius, p.surface_recessed);
    painter.rect_stroke(
        rect,
        radius,
        Stroke::new(
            1.0,
            if running {
                with_alpha(p.running, 120)
            } else {
                p.border_subtle
            },
        ),
        StrokeKind::Inside,
    );

    let dot_center = Pos2::new(rect.left() + 11.0, rect.center().y);
    if running {
        let time = ui.ctx().input(|i| i.time);
        let pulse = ((time * 4.2).sin() * 0.5 + 0.5) as f32;
        painter.circle_filled(
            dot_center,
            3.5 + pulse * 3.0,
            with_alpha(dot_base, (40.0 + pulse * 60.0) as u8),
        );
        ui.ctx().request_repaint_after(Duration::from_millis(33));
    }
    painter.circle_filled(dot_center, 3.2, dot_base);

    let text_pos = Pos2::new(rect.left() + 20.0, rect.center().y - galley.size().y * 0.5);
    painter
        .with_clip_rect(rect.shrink2(Vec2::new(6.0, 0.0)))
        .galley(text_pos, galley, p.text_secondary);
}

/// Custom Painter-drawn model info card with category accent stripe and metadata badges.
pub fn model_card(ui: &mut Ui, model: &ModelInfo) {
    let p = Palette::from_ui(ui);
    let accent = category_accent(&model.category, ui.visuals().dark_mode);
    let width = ui.available_width().max(140.0);
    let card_id = ui.make_persistent_id(("model-card", &model.category, &model.filename));
    let mut badges: Vec<String> =
        vec![format!("{:?}", model.architecture), model.dtype.to_string()];
    if let Some(anima) = &model.anima_meta {
        badges.push(format!("{}b", anima.num_blocks));
        if anima.is_quantized {
            badges.push("quant".to_string());
        }
    }

    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, 48.0), Sense::hover());
    let hover = ui
        .ctx()
        .animate_bool_with_time(card_id, resp.hovered(), ANIM_FAST);

    let painter = ui.painter();
    let radius = CornerRadius::same(7);
    let fill = lerp_color(p.surface_elevated, p.surface_hover, hover * 0.55);
    let border = lerp_color(p.border_subtle, p.border_strong, hover);
    painter.rect_filled(rect, radius, fill);
    painter.rect_stroke(rect, radius, Stroke::new(1.0, border), StrokeKind::Inside);

    let stripe = Rect::from_min_max(
        Pos2::new(rect.left() + 1.0, rect.top() + 8.0),
        Pos2::new(rect.left() + 4.0, rect.bottom() - 8.0),
    );
    painter.rect_filled(stripe, CornerRadius::same(2), accent);

    let text_clip = rect.shrink2(Vec2::new(10.0, 2.0));
    let name_pos = Pos2::new(rect.left() + 12.0, rect.top() + 8.0);
    painter.with_clip_rect(text_clip).text(
        name_pos,
        Align2::LEFT_TOP,
        &model.filename,
        FontId::proportional(12.0),
        p.text_primary,
    );

    let mut bx = rect.left() + 12.0;
    let by = rect.bottom() - 19.0;
    let badge_font = FontId::monospace(10.0);
    for badge in badges {
        let g = painter.layout_no_wrap(badge, badge_font.clone(), p.text_secondary);
        let bw = g.size().x + 8.0;
        if bx + bw > rect.right() - 8.0 {
            break;
        }
        let br = Rect::from_min_size(Pos2::new(bx, by), Vec2::new(bw, 14.0));
        painter.rect_filled(br, CornerRadius::same(4), p.surface_recessed);
        painter.galley(Pos2::new(bx + 4.0, by + 1.0), g, p.text_secondary);
        bx += bw + 4.0;
    }
    resp.on_hover_text(&model.filename);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lerp_color_endpoints_and_midpoint() {
        let a = Color32::from_rgb(0, 0, 0);
        let b = Color32::from_rgb(200, 100, 50);
        assert_eq!(lerp_color(a, b, 0.0), a);
        assert_eq!(lerp_color(a, b, 1.0), b);
        assert_eq!(lerp_color(a, b, 0.5), Color32::from_rgb(100, 50, 25));
    }

    #[test]
    fn snap_helpers_clamp_and_step() {
        assert_eq!(snap_i64(13, 0, 100, 8), 16);
        assert_eq!(snap_i64(-5, 0, 100, 8), 0);
        assert_eq!(snap_i64(120, 0, 100, 8), 100);

        let f = snap_f64(3.26, 0.0, 10.0, 0.5);
        assert!((f - 3.5).abs() < 1e-9);
        assert!((snap_f64(-1.0, 0.0, 10.0, 0.5) - 0.0).abs() < 1e-9);
        assert!((snap_f64(15.0, 0.0, 10.0, 0.5) - 10.0).abs() < 1e-9);
    }

    #[test]
    fn vram_pressure_thresholds() {
        let p = Palette::dark();
        assert_eq!(vram_pressure_color(0.4, &p), p.accent);
        assert_eq!(vram_pressure_color(0.75, &p), p.warning);
        assert_eq!(vram_pressure_color(0.92, &p), p.error);
    }
}
