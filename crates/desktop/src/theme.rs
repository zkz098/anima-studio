use egui::style::{Selection, WidgetVisuals, Widgets};
use egui::{
    Color32, Context, CornerRadius, FontId, Frame, Margin, Shadow, Stroke, Style, TextStyle, Theme,
    Ui, Vec2,
};
use egui_snarl::ui::{NodeLayout, PinPlacement, SnarlStyle};

use crate::settings::ThemeSetting;

/// Semantic color tokens for both dark and light modes.
#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub canvas_bg: Color32,
    pub canvas_grid: Color32,
    pub panel_bg: Color32,
    pub surface_recessed: Color32,
    pub surface_elevated: Color32,
    pub surface_interactive: Color32,
    pub surface_hover: Color32,
    pub input_bg: Color32,
    pub border_subtle: Color32,
    pub border_strong: Color32,
    pub text_primary: Color32,
    pub text_secondary: Color32,
    pub text_muted: Color32,
    pub accent: Color32,
    pub accent_hover: Color32,
    pub accent_muted: Color32,
    pub running: Color32,
    pub success: Color32,
    pub warning: Color32,
    pub error: Color32,
    pub shadow_color: Color32,
}

impl Palette {
    pub const fn dark() -> Self {
        Self {
            canvas_bg: Color32::from_rgb(0x0c, 0x10, 0x18),
            canvas_grid: Color32::from_rgb(0x18, 0x20, 0x30),
            panel_bg: Color32::from_rgb(0x11, 0x16, 0x22),
            surface_recessed: Color32::from_rgb(0x0d, 0x12, 0x1c),
            surface_elevated: Color32::from_rgb(0x19, 0x20, 0x2f),
            surface_interactive: Color32::from_rgb(0x22, 0x2b, 0x3d),
            surface_hover: Color32::from_rgb(0x2b, 0x36, 0x4c),
            input_bg: Color32::from_rgb(0x0f, 0x15, 0x20),
            border_subtle: Color32::from_rgb(0x29, 0x34, 0x49),
            border_strong: Color32::from_rgb(0x3f, 0x4f, 0x6b),
            text_primary: Color32::from_rgb(0xe8, 0xee, 0xf7),
            text_secondary: Color32::from_rgb(0xa3, 0xb1, 0xc6),
            text_muted: Color32::from_rgb(0x6d, 0x7c, 0x94),
            accent: Color32::from_rgb(0x4f, 0x8c, 0xff),
            accent_hover: Color32::from_rgb(0x6a, 0xa0, 0xff),
            accent_muted: Color32::from_rgba_premultiplied(0x18, 0x2c, 0x52, 0x90),
            running: Color32::from_rgb(0x3b, 0x82, 0xf6),
            success: Color32::from_rgb(0x10, 0xb9, 0x81),
            warning: Color32::from_rgb(0xf5, 0x9e, 0x0b),
            error: Color32::from_rgb(0xef, 0x44, 0x44),
            shadow_color: Color32::from_black_alpha(96),
        }
    }

    pub const fn light() -> Self {
        Self {
            canvas_bg: Color32::from_rgb(0xef, 0xf3, 0xf8),
            canvas_grid: Color32::from_rgb(0xdd, 0xe4, 0xee),
            panel_bg: Color32::from_rgb(0xf7, 0xf9, 0xfc),
            surface_recessed: Color32::from_rgb(0xe7, 0xec, 0xf4),
            surface_elevated: Color32::from_rgb(0xff, 0xff, 0xff),
            surface_interactive: Color32::from_rgb(0xe9, 0xee, 0xf5),
            surface_hover: Color32::from_rgb(0xdd, 0xe5, 0xf0),
            input_bg: Color32::from_rgb(0xf2, 0xf5, 0xf9),
            border_subtle: Color32::from_rgb(0xd0, 0xd9, 0xe6),
            border_strong: Color32::from_rgb(0xa8, 0xb6, 0xca),
            text_primary: Color32::from_rgb(0x13, 0x1b, 0x2b),
            text_secondary: Color32::from_rgb(0x47, 0x55, 0x69),
            text_muted: Color32::from_rgb(0x75, 0x84, 0x99),
            accent: Color32::from_rgb(0x25, 0x63, 0xeb),
            accent_hover: Color32::from_rgb(0x3b, 0x76, 0xf0),
            accent_muted: Color32::from_rgba_premultiplied(0x20, 0x52, 0xc8, 0x38),
            running: Color32::from_rgb(0x25, 0x63, 0xeb),
            success: Color32::from_rgb(0x05, 0x96, 0x69),
            warning: Color32::from_rgb(0xd9, 0x77, 0x06),
            error: Color32::from_rgb(0xdc, 0x26, 0x26),
            shadow_color: Color32::from_black_alpha(28),
        }
    }

    pub const fn for_mode(dark_mode: bool) -> Self {
        if dark_mode {
            Self::dark()
        } else {
            Self::light()
        }
    }

    pub fn from_ui(ui: &Ui) -> Self {
        Self::for_mode(ui.visuals().dark_mode)
    }
}

pub fn with_alpha(c: Color32, alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), alpha)
}

/// Returns a consistent accent hue for a node/model category name.
pub fn category_accent(category: &str, dark_mode: bool) -> Color32 {
    const RULES: &[(&[&str], Color32, Color32)] = &[
        (
            &["model", "diffusion", "loader"],
            Color32::from_rgb(0x60, 0xa5, 0xfa),
            Color32::from_rgb(0x25, 0x63, 0xeb),
        ),
        (
            &["text", "clip", "cond"],
            Color32::from_rgb(0xf5, 0x9e, 0x0b),
            Color32::from_rgb(0xd9, 0x77, 0x06),
        ),
        (
            &["vae", "latent", "sampl"],
            Color32::from_rgb(0xa7, 0x8b, 0xfa),
            Color32::from_rgb(0x7c, 0x3a, 0xed),
        ),
        (
            &["image", "output", "preview"],
            Color32::from_rgb(0x34, 0xd3, 0x99),
            Color32::from_rgb(0x05, 0x96, 0x69),
        ),
        (
            &["lora"],
            Color32::from_rgb(0xec, 0x48, 0x99),
            Color32::from_rgb(0xdb, 0x27, 0x77),
        ),
    ];

    let cat = category.to_ascii_lowercase();
    for (keywords, dark, light) in RULES {
        if keywords.iter().any(|kw| cat.contains(kw)) {
            return if dark_mode { *dark } else { *light };
        }
    }
    if dark_mode {
        Color32::from_rgb(0x94, 0xa3, 0xb8)
    } else {
        Color32::from_rgb(0x64, 0x74, 0x8b)
    }
}

pub fn install_theme(ctx: &Context) {
    ctx.style_mut_of(Theme::Dark, |style| {
        apply_palette_to_style(style, &Palette::dark(), true);
    });
    ctx.style_mut_of(Theme::Light, |style| {
        apply_palette_to_style(style, &Palette::light(), false);
    });
}

pub fn apply_theme_preference(ctx: &Context, setting: ThemeSetting) {
    ctx.set_theme(setting.to_preference());
}

fn apply_palette_to_style(style: &mut Style, p: &Palette, dark_mode: bool) {
    style.animation_time = 0.14;
    style.spacing.item_spacing = Vec2::new(8.0, 6.0);
    style.spacing.button_padding = Vec2::new(10.0, 5.0);
    style.spacing.interact_size.y = 26.0;
    style.spacing.window_margin = Margin::same(12);
    style.spacing.combo_height = 240.0;
    style.text_styles = [
        (TextStyle::Heading, FontId::proportional(17.5)),
        (TextStyle::Body, FontId::proportional(13.0)),
        (TextStyle::Button, FontId::proportional(12.5)),
        (TextStyle::Small, FontId::proportional(11.0)),
        (TextStyle::Monospace, FontId::monospace(12.0)),
    ]
    .into();

    let radius = CornerRadius::same(6);
    let visuals = &mut style.visuals;
    visuals.dark_mode = dark_mode;
    visuals.panel_fill = p.panel_bg;
    visuals.window_fill = p.surface_elevated;
    visuals.extreme_bg_color = p.input_bg;
    visuals.faint_bg_color = p.surface_recessed;
    visuals.override_text_color = None;
    visuals.warn_fg_color = p.warning;
    visuals.error_fg_color = p.error;
    visuals.hyperlink_color = p.accent;
    visuals.window_corner_radius = CornerRadius::same(10);
    visuals.menu_corner_radius = CornerRadius::same(8);
    visuals.window_stroke = Stroke::new(1.0, p.border_subtle);
    visuals.window_shadow = Shadow {
        offset: [0, 8],
        blur: 24,
        spread: 0,
        color: p.shadow_color,
    };
    visuals.popup_shadow = Shadow {
        offset: [0, 6],
        blur: 18,
        spread: 0,
        color: p.shadow_color,
    };
    visuals.selection = Selection {
        bg_fill: p.accent_muted,
        stroke: Stroke::new(1.0, p.accent),
    };
    visuals.widgets = build_widgets(p, radius);
}

fn build_widgets(p: &Palette, radius: CornerRadius) -> Widgets {
    Widgets {
        noninteractive: WidgetVisuals {
            bg_fill: p.panel_bg,
            weak_bg_fill: p.surface_recessed,
            bg_stroke: Stroke::new(1.0, p.border_subtle),
            corner_radius: radius,
            fg_stroke: Stroke::new(1.0, p.text_primary),
            expansion: 0.0,
        },
        inactive: WidgetVisuals {
            bg_fill: p.surface_interactive,
            weak_bg_fill: p.surface_interactive,
            bg_stroke: Stroke::new(1.0, p.border_subtle),
            corner_radius: radius,
            fg_stroke: Stroke::new(1.0, p.text_primary),
            expansion: 0.0,
        },
        hovered: WidgetVisuals {
            bg_fill: p.surface_hover,
            weak_bg_fill: p.surface_hover,
            bg_stroke: Stroke::new(1.0, p.border_strong),
            corner_radius: radius,
            fg_stroke: Stroke::new(1.0, p.text_primary),
            expansion: 0.5,
        },
        active: WidgetVisuals {
            bg_fill: p.accent_muted,
            weak_bg_fill: p.accent_muted,
            bg_stroke: Stroke::new(1.0, p.accent),
            corner_radius: radius,
            fg_stroke: Stroke::new(1.5, p.text_primary),
            expansion: 0.5,
        },
        open: WidgetVisuals {
            bg_fill: p.surface_hover,
            weak_bg_fill: p.surface_hover,
            bg_stroke: Stroke::new(1.0, p.accent),
            corner_radius: radius,
            fg_stroke: Stroke::new(1.0, p.text_primary),
            expansion: 0.0,
        },
    }
}

pub fn build_snarl_style(dark_mode: bool) -> SnarlStyle {
    let p = Palette::for_mode(dark_mode);
    let node_shadow = Shadow {
        offset: [0, 6],
        blur: if dark_mode { 18 } else { 14 },
        spread: 0,
        color: Color32::from_black_alpha(if dark_mode { 84 } else { 28 }),
    };

    SnarlStyle {
        node_layout: Some(NodeLayout::coil()),
        pin_placement: Some(PinPlacement::Edge),
        pin_size: Some(7.5),
        node_frame: Some(Frame {
            inner_margin: Margin::symmetric(12, 10),
            outer_margin: Margin::ZERO,
            corner_radius: CornerRadius::same(10),
            fill: p.surface_elevated,
            stroke: Stroke::new(1.0, p.border_subtle),
            shadow: node_shadow,
        }),
        bg_frame: Some(Frame {
            inner_margin: Margin::ZERO,
            outer_margin: Margin::ZERO,
            corner_radius: CornerRadius::ZERO,
            fill: p.canvas_bg,
            stroke: Stroke::NONE,
            shadow: Shadow::NONE,
        }),
        bg_pattern_stroke: Some(Stroke::new(1.0, p.canvas_grid)),
        ..SnarlStyle::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn luma(color: Color32) -> f32 {
        0.2126 * f32::from(color.r())
            + 0.7152 * f32::from(color.g())
            + 0.0722 * f32::from(color.b())
    }

    #[test]
    fn dark_and_light_palettes_have_strong_contrast() {
        let dark = Palette::dark();
        assert!(luma(dark.text_primary) - luma(dark.canvas_bg) > 160.0);
        assert!(luma(dark.surface_elevated) > luma(dark.canvas_bg));

        let light = Palette::light();
        assert!(luma(light.canvas_bg) - luma(light.text_primary) > 160.0);
        assert!(luma(light.surface_elevated) >= luma(light.canvas_bg));
    }

    #[test]
    fn build_snarl_style_respects_color_mode() {
        let light = build_snarl_style(false);
        let light_node = light.node_frame.expect("light node_frame");
        let light_bg = light.bg_frame.expect("light bg_frame");
        let light_grid = light.bg_pattern_stroke.expect("light grid");
        assert!(luma(light_node.fill) > 220.0);
        assert!(luma(light_bg.fill) > 220.0);
        assert!(luma(light_grid.color) > 180.0);

        let dark = build_snarl_style(true);
        let dark_node = dark.node_frame.expect("dark node_frame");
        let dark_bg = dark.bg_frame.expect("dark bg_frame");
        let dark_grid = dark.bg_pattern_stroke.expect("dark grid");
        assert!(luma(dark_node.fill) < 80.0);
        assert!(luma(dark_bg.fill) < 60.0);
        assert!(luma(dark_grid.color) < 80.0);
    }
}
