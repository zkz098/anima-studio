use std::collections::BTreeMap;
use std::path::PathBuf;

use anima_core::VramStrategy;
use anima_weights::ModelInfo;
use egui::{Color32, CornerRadius, Frame, Margin, Stroke};
use egui_snarl::ui::{NodeLayout, PinPlacement, SnarlStyle};

use crate::i18n::{Language, tr};
use crate::worker::DesktopBackend;

pub(crate) fn render_recent_workflows_combo(
    ui: &mut egui::Ui,
    saved_workflows: &[PathBuf],
    workflow_path_input: &mut String,
    lang: Language,
) -> Option<PathBuf> {
    if saved_workflows.is_empty() {
        return None;
    }
    let mut picked = None;
    egui::ComboBox::from_id_salt("saved-wf-combo")
        .width(180.0)
        .selected_text(tr("Recent Workflows", lang))
        .show_ui(ui, |ui| {
            for p in saved_workflows {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or_default();
                if ui.selectable_label(false, name).clicked() {
                    *workflow_path_input = p.to_string_lossy().to_string();
                    picked = Some(p.clone());
                }
            }
        });
    picked
}

pub(crate) fn render_hardware_section(
    ui: &mut egui::Ui,
    backend: &DesktopBackend,
    cached_vram_mb: Option<(usize, usize)>,
    lang: Language,
) -> bool {
    ui.strong(tr("Hardware & Memory", lang));
    let mut strategy = backend.vram_strategy();
    ui.horizontal(|ui| {
        ui.label(tr("VRAM:", lang));
        ui.selectable_value(&mut strategy, VramStrategy::HighVram, "High");
        ui.selectable_value(&mut strategy, VramStrategy::NormalVram, "Norm");
        ui.selectable_value(&mut strategy, VramStrategy::LowVram, "Low");
    });
    if strategy != backend.vram_strategy() {
        backend.set_vram_strategy(strategy);
    }
    if let Some((used_mb, total_mb)) = cached_vram_mb {
        let frac = (used_mb as f32 / total_mb.max(1) as f32).clamp(0.0, 1.0);
        ui.add(egui::ProgressBar::new(frac).text(format!(
            "{:.1} / {:.1} GiB",
            used_mb as f32 / 1024.0,
            total_mb as f32 / 1024.0
        )));
    }
    ui.button(tr("Unload VRAM", lang)).clicked()
}

pub(crate) fn category_display_name(category: &str, lang: Language) -> &str {
    match category {
        "diffusion_models" => tr("Diffusion Models", lang),
        "text_encoders" => tr("Text Encoders", lang),
        "vae" => tr("VAE", lang),
        "loras" => tr("LoRAs", lang),
        other => other,
    }
}

pub(crate) fn ordered_model_categories(models: &[ModelInfo]) -> Vec<(&str, Vec<&ModelInfo>)> {
    const KNOWN: [&str; 4] = ["diffusion_models", "text_encoders", "vae", "loras"];
    let mut grouped: BTreeMap<&str, Vec<&ModelInfo>> = BTreeMap::new();
    for cat in KNOWN {
        grouped.insert(cat, Vec::new());
    }
    for model in models {
        grouped
            .entry(model.category.as_str())
            .or_default()
            .push(model);
    }

    let mut ordered = Vec::with_capacity(grouped.len());
    for cat in KNOWN {
        if let Some(items) = grouped.remove(cat) {
            ordered.push((cat, items));
        }
    }
    for (cat, items) in grouped {
        ordered.push((cat, items));
    }
    ordered
}

pub(crate) fn render_model_card(ui: &mut egui::Ui, model: &ModelInfo) {
    ui.group(|ui| {
        ui.strong(&model.filename);
        let mut meta = format!("{:?} · {}", model.architecture, model.dtype);
        if let Some(anima) = &model.anima_meta {
            meta.push_str(&format!(" · {}b", anima.num_blocks));
            if anima.is_quantized {
                meta.push_str(" · quant");
            }
        }
        ui.small(meta);
    });
}

pub(crate) fn build_snarl_style(dark_mode: bool) -> SnarlStyle {
    let (node_fill, node_stroke, bg_fill, bg_pattern_stroke) = if dark_mode {
        (
            Color32::from_rgb(0x1f, 0x24, 0x30),
            Color32::from_rgb(0x33, 0x41, 0x55),
            Color32::from_rgb(0x0f, 0x17, 0x2a),
            Color32::from_rgb(0x1e, 0x29, 0x3b),
        )
    } else {
        (
            Color32::from_rgb(0xff, 0xff, 0xff),
            Color32::from_rgb(0xcb, 0xd5, 0xe1),
            Color32::from_rgb(0xf1, 0xf5, 0xf9),
            Color32::from_rgb(0xe2, 0xe8, 0xf0),
        )
    };

    SnarlStyle {
        node_layout: Some(NodeLayout::coil()),
        pin_placement: Some(PinPlacement::Edge),
        pin_size: Some(7.0),
        node_frame: Some(Frame {
            inner_margin: Margin::symmetric(12, 8),
            outer_margin: Margin::ZERO,
            corner_radius: CornerRadius::same(8),
            fill: node_fill,
            stroke: Stroke::new(1.0, node_stroke),
            shadow: egui::Shadow::NONE,
        }),
        bg_frame: Some(Frame {
            inner_margin: Margin::ZERO,
            outer_margin: Margin::ZERO,
            corner_radius: CornerRadius::ZERO,
            fill: bg_fill,
            stroke: Stroke::NONE,
            shadow: egui::Shadow::NONE,
        }),
        bg_pattern_stroke: Some(Stroke::new(1.0, bg_pattern_stroke)),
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
    fn build_snarl_style_light_mode_uses_light_palette() {
        let style = build_snarl_style(false);
        let node_frame = style.node_frame.expect("node_frame set");
        let bg_frame = style.bg_frame.expect("bg_frame set");
        let pattern_stroke = style.bg_pattern_stroke.expect("bg_pattern_stroke set");

        assert!(luma(node_frame.fill) > 220.0);
        assert!(luma(bg_frame.fill) > 220.0);
        assert!(luma(pattern_stroke.color) > 180.0);
    }

    #[test]
    fn build_snarl_style_dark_mode_uses_dark_palette() {
        let style = build_snarl_style(true);
        let node_frame = style.node_frame.expect("node_frame set");
        let bg_frame = style.bg_frame.expect("bg_frame set");
        let pattern_stroke = style.bg_pattern_stroke.expect("bg_pattern_stroke set");

        assert!(luma(node_frame.fill) < 80.0);
        assert!(luma(bg_frame.fill) < 60.0);
        assert!(luma(pattern_stroke.color) < 80.0);
    }
}
