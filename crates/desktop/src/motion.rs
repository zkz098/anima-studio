use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::time::Duration;

use egui::{
    Align2, Area, AsIdSalt, Color32, Context, CornerRadius, CursorIcon, FontId, Id, Order, Pos2,
    Rect, Sense, Shadow, Stroke, StrokeKind, Ui, Vec2,
};
use egui_remixicon::icons;

use crate::theme::{Palette, with_alpha};

/// Cubic ease-out curve in `[0.0, 1.0]`.
pub fn ease_out_cubic(t: f32) -> f32 {
    let x = 1.0 - t.clamp(0.0, 1.0);
    1.0 - x * x * x
}

/// Cubic ease-in-out curve in `[0.0, 1.0]`.
#[allow(dead_code)]
pub fn ease_in_out_cubic(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    if x < 0.5 {
        4.0 * x * x * x
    } else {
        1.0 - (-2.0 * x + 2.0).powi(3) * 0.5
    }
}

/// Hash any value into a stable `u64` trigger key for reveal animations.
pub fn hash_key(val: impl Hash) -> u64 {
    let mut hasher = DefaultHasher::new();
    val.hash(&mut hasher);
    hasher.finish()
}

/// Critically/under-damped 1D spring integrator.
#[derive(Debug, Clone, Copy)]
pub struct Spring1D {
    pub value: f32,
    pub velocity: f32,
}

impl Spring1D {
    pub const fn new(value: f32) -> Self {
        Self {
            value,
            velocity: 0.0,
        }
    }

    /// Advances the spring by `dt` seconds. Returns `true` if still moving.
    pub fn step(&mut self, target: f32, stiffness: f32, damping: f32, dt: f32) -> bool {
        let accel = (target - self.value) * stiffness - self.velocity * damping;
        self.velocity += accel * dt;
        self.value += self.velocity * dt;
        if (target - self.value).abs() < 0.002 && self.velocity.abs() < 0.002 {
            self.value = target;
            self.velocity = 0.0;
            false
        } else {
            true
        }
    }
}

/// Smoothly animates a scalar toward `target` using a damped spring.
/// Initializes directly at `target` on first use and repaints only while moving.
pub fn spring_value(ctx: &Context, id: Id, target: f32, stiffness: f32, damping: f32) -> f32 {
    let dt = ctx.input(|i| i.stable_dt).clamp(0.001, 0.05);
    let mut spring = ctx
        .data(|d| d.get_temp::<Spring1D>(id))
        .unwrap_or_else(|| Spring1D::new(target));
    let moving = spring.step(target, stiffness, damping, dt);
    ctx.data_mut(|d| d.insert_temp(id, spring));
    if moving {
        ctx.request_repaint();
    }
    spring.value
}

#[derive(Debug, Clone, Copy)]
struct RevealState {
    last_key: u64,
    start_time: f64,
}

/// One-shot fade-in alpha `[0.0, 1.0]` that restarts whenever `trigger_key` changes.
pub fn reveal_alpha(ctx: &Context, id: Id, trigger_key: u64, duration_secs: f32) -> f32 {
    let now = ctx.input(|i| i.time);
    let mut state = ctx
        .data(|d| d.get_temp::<RevealState>(id))
        .unwrap_or(RevealState {
            last_key: trigger_key,
            start_time: now,
        });
    if state.last_key != trigger_key {
        state.last_key = trigger_key;
        state.start_time = now;
    }
    ctx.data_mut(|d| d.insert_temp(id, state));

    let t = ((now - state.start_time) as f32 / duration_secs.max(0.01)).clamp(0.0, 1.0);
    if t < 1.0 {
        ctx.request_repaint();
    }
    ease_out_cubic(t)
}

#[derive(Debug, Clone, Copy)]
struct PulseState {
    was_active: bool,
    start_time: Option<f64>,
}

/// One-shot decaying pulse `[1.0 -> 0.0]` triggered on rising edge of `active`.
pub fn one_shot_pulse(ctx: &Context, id: Id, active: bool, duration_secs: f32) -> f32 {
    let now = ctx.input(|i| i.time);
    let mut state = ctx
        .data(|d| d.get_temp::<PulseState>(id))
        .unwrap_or(PulseState {
            was_active: active,
            start_time: None,
        });
    if !state.was_active && active {
        state.start_time = Some(now);
    } else if !active {
        state.start_time = None;
    }
    state.was_active = active;
    ctx.data_mut(|d| d.insert_temp(id, state));

    let Some(t0) = state.start_time else {
        return 0.0;
    };
    let elapsed = (now - t0) as f32;
    let dur = duration_secs.max(0.01);
    if elapsed >= dur {
        return 0.0;
    }
    ctx.request_repaint();
    1.0 - ease_out_cubic(elapsed / dur)
}

/// Collapsible container that smoothly fades in/out and stops drawing once closed.
pub fn animated_drawer(
    ui: &mut Ui,
    id_salt: impl AsIdSalt,
    open: bool,
    add_contents: impl FnOnce(&mut Ui),
) {
    let id = ui.make_persistent_id(id_salt);
    let raw = ui.ctx().animate_bool_with_time(id, open, 0.18);
    let t = ease_out_cubic(raw);
    if t <= 0.01 {
        return;
    }
    ui.scope(|ui| {
        ui.multiply_opacity(t);
        add_contents(ui);
    });
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToastKind {
    Info,
    Success,
    Warning,
    Error,
}

impl ToastKind {
    fn color(self, p: &Palette) -> Color32 {
        match self {
            ToastKind::Info => p.accent,
            ToastKind::Success => p.success,
            ToastKind::Warning => p.warning,
            ToastKind::Error => p.error,
        }
    }

    fn icon(self) -> &'static str {
        match self {
            ToastKind::Info => icons::INFORMATION_LINE,
            ToastKind::Success => icons::CHECK_LINE,
            ToastKind::Warning => icons::ALERT_LINE,
            ToastKind::Error => icons::CLOSE_CIRCLE_LINE,
        }
    }

    fn duration_secs(self) -> f64 {
        match self {
            ToastKind::Error => 5.0,
            ToastKind::Info | ToastKind::Success | ToastKind::Warning => 3.2,
        }
    }
}

#[derive(Debug, Clone)]
struct ToastEntry {
    id: u64,
    kind: ToastKind,
    message: String,
    created_at: Option<f64>,
    duration: f64,
}

const MAX_TOASTS: usize = 3;

#[derive(Default)]
pub struct ToastManager {
    entries: Vec<ToastEntry>,
    next_id: u64,
}

impl ToastManager {
    pub fn push(&mut self, kind: ToastKind, message: impl Into<String>) {
        self.push_at(kind, message, None);
    }

    fn push_at(&mut self, kind: ToastKind, message: impl Into<String>, created_at: Option<f64>) {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        self.entries.push(ToastEntry {
            id,
            kind,
            message: message.into(),
            created_at,
            duration: kind.duration_secs(),
        });
        while self.entries.len() > MAX_TOASTS {
            self.entries.remove(0);
        }
    }

    fn prune_expired(&mut self, now: f64) {
        for entry in &mut self.entries {
            if entry.created_at.is_none() {
                entry.created_at = Some(now);
            }
        }
        self.entries
            .retain(|e| now < e.created_at.unwrap_or(now) + e.duration);
    }

    /// Renders active toasts stacked bottom-right. Requests repaints only while visible.
    pub fn render(&mut self, ctx: &Context) {
        if self.entries.is_empty() {
            return;
        }
        let now = ctx.input(|i| i.time);
        self.prune_expired(now);
        if self.entries.is_empty() {
            return;
        }

        let content = ctx.content_rect();
        let dark_mode = ctx.theme() == egui::Theme::Dark;
        let p = Palette::for_mode(dark_mode);
        let mut dismissed: Vec<u64> = Vec::new();

        Area::new(Id::unique("anima-toast-layer"))
            .order(Order::Foreground)
            .interactable(true)
            .fixed_pos(Pos2::new(
                (content.right() - 336.0).max(content.left() + 12.0),
                (content.bottom() - 220.0).max(content.top() + 12.0),
            ))
            .show(ctx, |ui| {
                let anchor_x = content.right() - 16.0;
                let mut bottom_y = content.bottom() - 16.0;
                for entry in self.entries.iter().rev() {
                    let t0 = entry.created_at.unwrap_or(now);
                    let elapsed = (now - t0).max(0.0) as f32;
                    let dur = entry.duration as f32;
                    let rect = paint_toast_card(ui, &p, entry, elapsed, dur, anchor_x, bottom_y);
                    let resp = ui
                        .interact(rect, Id::unique(("toast-item", entry.id)), Sense::click())
                        .on_hover_cursor(CursorIcon::PointingHand);
                    if resp.clicked() {
                        dismissed.push(entry.id);
                    }
                    bottom_y -= rect.height() + 8.0;
                }
            });

        if !dismissed.is_empty() {
            self.entries.retain(|e| !dismissed.contains(&e.id));
        }
        if !self.entries.is_empty() {
            ctx.request_repaint_after(Duration::from_millis(33));
        }
    }
}

fn paint_toast_card(
    ui: &Ui,
    p: &Palette,
    entry: &ToastEntry,
    elapsed: f32,
    duration: f32,
    anchor_right: f32,
    anchor_bottom: f32,
) -> Rect {
    let enter = ease_out_cubic((elapsed / 0.22).clamp(0.0, 1.0));
    let exit_start = (duration - 0.25).max(0.0);
    let exit = if elapsed > exit_start {
        ease_out_cubic(((elapsed - exit_start) / 0.25).clamp(0.0, 1.0))
    } else {
        0.0
    };
    let alpha = (enter * (1.0 - exit)).clamp(0.0, 1.0);
    let slide_x = (1.0 - enter) * 26.0 + exit * 30.0;

    let max_text_w = 264.0;
    let galley = ui.painter().layout(
        entry.message.clone(),
        FontId::proportional(12.5),
        with_alpha(p.text_primary, (255.0 * alpha) as u8),
        max_text_w,
    );
    let w = (galley.size().x + 42.0).clamp(160.0, 320.0);
    let h = (galley.size().y + 20.0).max(38.0);
    let rect = Rect::from_min_size(
        Pos2::new(anchor_right - w + slide_x, anchor_bottom - h),
        Vec2::new(w, h),
    );

    let painter = ui.painter();
    let radius = CornerRadius::same(9);
    let accent = entry.kind.color(p);
    let shadow = Shadow {
        offset: [0, 6],
        blur: 18,
        spread: 0,
        color: Color32::from_black_alpha((72.0 * alpha) as u8),
    };
    painter.add(shadow.as_shape(rect, radius));
    painter.rect_filled(
        rect,
        radius,
        with_alpha(p.surface_elevated, (245.0 * alpha) as u8),
    );
    painter.rect_stroke(
        rect,
        radius,
        Stroke::new(1.0, with_alpha(p.border_strong, (210.0 * alpha) as u8)),
        StrokeKind::Inside,
    );

    let stripe = Rect::from_min_max(
        Pos2::new(rect.left() + 1.0, rect.top() + 8.0),
        Pos2::new(rect.left() + 4.0, rect.bottom() - 8.0),
    );
    painter.rect_filled(
        stripe,
        CornerRadius::same(2),
        with_alpha(accent, (255.0 * alpha) as u8),
    );
    painter.text(
        Pos2::new(rect.left() + 15.0, rect.center().y),
        Align2::CENTER_CENTER,
        entry.kind.icon(),
        FontId::proportional(13.5),
        with_alpha(accent, (255.0 * alpha) as u8),
    );
    painter.galley(
        Pos2::new(rect.left() + 28.0, rect.center().y - galley.size().y * 0.5),
        galley,
        with_alpha(p.text_primary, (255.0 * alpha) as u8),
    );

    let remain = (1.0 - elapsed / duration.max(0.01)).clamp(0.0, 1.0);
    if remain > 0.01 {
        let bar_w = (rect.width() - 16.0) * remain;
        let bar = Rect::from_min_size(
            Pos2::new(rect.left() + 8.0, rect.bottom() - 3.0),
            Vec2::new(bar_w, 2.0),
        );
        painter.rect_filled(
            bar,
            CornerRadius::same(1),
            with_alpha(accent, (180.0 * alpha) as u8),
        );
    }

    rect
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn easing_curves_bounds_and_monotonicity() {
        assert!((ease_out_cubic(0.0) - 0.0).abs() < 1e-6);
        assert!((ease_out_cubic(1.0) - 1.0).abs() < 1e-6);
        assert!(ease_out_cubic(0.5) > 0.5);
        assert!(ease_out_cubic(0.2) < ease_out_cubic(0.8));

        assert!((ease_in_out_cubic(0.0) - 0.0).abs() < 1e-6);
        assert!((ease_in_out_cubic(0.5) - 0.5).abs() < 1e-6);
        assert!((ease_in_out_cubic(1.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn spring_converges_and_settles() {
        let mut s = Spring1D::new(0.0);
        let mut settled = false;
        for _ in 0..300 {
            if !s.step(100.0, 320.0, 28.0, 1.0 / 60.0) {
                settled = true;
                break;
            }
        }
        assert!(settled);
        assert!((s.value - 100.0).abs() < 1e-3);
        assert!(s.velocity.abs() < 1e-3);
    }

    #[test]
    fn toast_manager_caps_and_expires() {
        let mut mgr = ToastManager::default();
        mgr.push_at(ToastKind::Info, "1", Some(0.0));
        mgr.push_at(ToastKind::Success, "2", Some(0.5));
        mgr.push_at(ToastKind::Warning, "3", Some(1.0));
        mgr.push_at(ToastKind::Error, "4", Some(1.5));
        assert_eq!(mgr.entries.len(), MAX_TOASTS);
        assert_eq!(mgr.entries[0].message, "2");

        mgr.prune_expired(4.0);
        assert_eq!(mgr.entries.len(), 2);
        assert_eq!(mgr.entries[0].message, "3");
        assert_eq!(mgr.entries[1].message, "4");

        mgr.prune_expired(7.0);
        assert!(mgr.entries.is_empty());
    }
}
