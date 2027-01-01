use std::collections::BTreeMap;
use std::path::PathBuf;

use anima_core::VramStrategy;
use anima_weights::ModelInfo;
use egui_snarl::ui::SnarlStyle;

use crate::i18n::{Language, tr};
use crate::theme;
use crate::ui_kit;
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
        ui_kit::segmented_control(
            ui,
            "sidebar-vram-strategy",
            &mut strategy,
            &[
                (VramStrategy::HighVram, "High"),
                (VramStrategy::NormalVram, "Norm"),
                (VramStrategy::LowVram, "Low"),
            ],
        );
    });
    if strategy != backend.vram_strategy() {
        backend.set_vram_strategy(strategy);
    }
    if let Some((used_mb, total_mb)) = cached_vram_mb {
        ui_kit::vram_gauge(ui, used_mb, total_mb);
    }
    ui.add_space(2.0);
    ui_kit::accent_button(ui, tr("Unload VRAM", lang), true, false).clicked()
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
    ui_kit::model_card(ui, model);
}

pub(crate) fn build_snarl_style(dark_mode: bool) -> SnarlStyle {
    theme::build_snarl_style(dark_mode)
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::Color32;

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
