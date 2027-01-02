use std::collections::BTreeMap;
use std::path::PathBuf;

use anima_core::{MAX_VRAM_BUDGET_PERCENT, MIN_VRAM_BUDGET_PERCENT, NodeSchema, VramStrategy};
use anima_weights::ModelInfo;
use egui_remixicon::icons;
use egui_snarl::Snarl;
use egui_snarl::ui::SnarlStyle;
use uuid::Uuid;

use crate::graph::{UiNode, new_node_from_schema};
use crate::i18n::{Language, tr, tr_fmt};
use crate::settings::ThemeSetting;
use crate::theme;
use crate::ui_kit;
use crate::worker::DesktopBackend;

pub(crate) fn theme_icon(setting: ThemeSetting) -> &'static str {
    match setting {
        ThemeSetting::System => icons::COMPUTER_LINE,
        ThemeSetting::Dark => icons::MOON_LINE,
        ThemeSetting::Light => icons::SUN_LINE,
    }
}

pub(crate) fn icon_pill_button(
    ui: &mut egui::Ui,
    icon: &str,
    text: Option<&str>,
    tooltip: &str,
) -> egui::Response {
    let p = theme::Palette::from_ui(ui);
    let label = match text {
        Some(t) => format!("{icon} {t}"),
        None => icon.to_string(),
    };
    let galley =
        ui.painter()
            .layout_no_wrap(label, egui::FontId::proportional(12.0), p.text_secondary);
    let size = egui::Vec2::new((galley.size().x + 16.0).max(28.0), 26.0);
    let (rect, mut resp) = ui.allocate_exact_size(size, egui::Sense::click());
    resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    if !tooltip.is_empty() {
        resp = resp.on_hover_text(tooltip);
    }
    let hover = ui
        .ctx()
        .animate_bool_with_time(resp.id.with("ih"), resp.hovered(), 0.12);
    let fill = ui_kit::lerp_color(p.surface_recessed, p.surface_hover, hover);
    let border = ui_kit::lerp_color(p.border_subtle, p.border_strong, hover);
    let painter = ui.painter();
    let r = egui::CornerRadius::same(6);
    painter.rect_filled(rect, r, fill);
    painter.rect_stroke(
        rect,
        r,
        egui::Stroke::new(1.0, border),
        egui::StrokeKind::Inside,
    );
    let pos = egui::Pos2::new(
        rect.center().x - galley.size().x * 0.5,
        rect.center().y - galley.size().y * 0.5,
    );
    painter.galley(
        pos,
        galley,
        ui_kit::lerp_color(p.text_secondary, p.text_primary, hover),
    );
    resp
}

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

pub(crate) struct WorkflowIoBarResult {
    pub do_save: bool,
    pub load_path: Option<PathBuf>,
    pub close_bar: bool,
}

pub(crate) fn render_workflow_io_contents(
    ui: &mut egui::Ui,
    workflow_path_input: &mut String,
    saved_workflows: &[PathBuf],
    lang: Language,
) -> WorkflowIoBarResult {
    let mut out = WorkflowIoBarResult {
        do_save: false,
        load_path: None,
        close_bar: false,
    };
    ui.group(|ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(tr("Workflow File:", lang));
            ui.add(egui::TextEdit::singleline(workflow_path_input).desired_width(280.0));
            if ui.button(tr("Browse...", lang)).clicked()
                && let Some(p) = crate::file_dialog::pick_file(
                    workflow_path_input,
                    "Workflow / Image",
                    &["toml", "json", "png", "webp"],
                )
            {
                *workflow_path_input = p;
            }
            if ui.button(tr("Save File", lang)).clicked() {
                out.do_save = true;
            }
            if ui.button(tr("Load File", lang)).clicked() {
                out.load_path = Some(PathBuf::from(workflow_path_input.trim()));
            }
            if let Some(p) =
                render_recent_workflows_combo(ui, saved_workflows, workflow_path_input, lang)
            {
                out.load_path = Some(p);
            }
            if ui.small_button("×").clicked() {
                out.close_bar = true;
            }
        });
    });
    out
}

pub(crate) fn render_hardware_section(
    ui: &mut egui::Ui,
    backend: &DesktopBackend,
    cached_vram_mb: Option<(usize, usize)>,
    lang: Language,
) -> bool {
    let hw_title = tr("Hardware & Memory", lang);
    ui.strong(format!("{} {hw_title}", icons::CPU_LINE));
    let mut strategy = backend.vram_strategy();
    ui.horizontal(|ui| {
        ui.label(tr("VRAM:", lang));
        ui_kit::segmented_control(
            ui,
            "sidebar-vram-strategy",
            &mut strategy,
            &[
                (VramStrategy::AutoBudget, "Auto"),
                (VramStrategy::HighVram, "High"),
                (VramStrategy::NormalVram, "Norm"),
                (VramStrategy::LowVram, "Low"),
            ],
        );
    });
    if strategy != backend.vram_strategy() {
        backend.set_vram_strategy(strategy);
    }
    if strategy == VramStrategy::AutoBudget {
        let mut budget = backend.vram_budget_percent();
        ui.horizontal(|ui| {
            ui.label(tr("Budget:", lang));
            if ui
                .add(
                    egui::Slider::new(
                        &mut budget,
                        MIN_VRAM_BUDGET_PERCENT..=MAX_VRAM_BUDGET_PERCENT,
                    )
                    .suffix("%"),
                )
                .changed()
            {
                backend.set_vram_budget_percent(budget);
            }
        });
    }
    if let Some((used_mb, total_mb)) = cached_vram_mb {
        ui_kit::vram_gauge(ui, used_mb, total_mb);
    }
    ui.add_space(2.0);
    let unload_text = tr("Unload VRAM", lang);
    let unload_label = format!("{} {unload_text}", icons::DELETE_BIN_LINE);
    ui_kit::accent_button(ui, &unload_label, true, false).clicked()
}

pub(crate) fn category_display_name(category: &str, lang: Language) -> &str {
    match category {
        "diffusion_models" => tr("Diffusion Models", lang),
        "text_encoders" => tr("Text Encoders", lang),
        "vae" => tr("VAE", lang),
        "loras" => tr("LoRAs", lang),
        "upscale_models" => tr("Upscale Models", lang),
        other => other,
    }
}

pub(crate) fn ordered_model_categories(models: &[ModelInfo]) -> Vec<(&str, Vec<&ModelInfo>)> {
    const KNOWN: [&str; 5] = [
        "diffusion_models",
        "text_encoders",
        "vae",
        "loras",
        "upscale_models",
    ];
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

pub(crate) struct SidebarResult {
    pub do_refresh: bool,
    pub do_unload: bool,
    pub open_models_tab: bool,
}

pub(crate) fn render_sidebar_panel(
    ui: &mut egui::Ui,
    backend: &DesktopBackend,
    cached_vram_mb: Option<(usize, usize)>,
    lang: Language,
) -> SidebarResult {
    let mut res = SidebarResult {
        do_refresh: false,
        do_unload: false,
        open_models_tab: false,
    };
    let models = backend.models();
    let categories = ordered_model_categories(models);
    egui::Panel::left("sidebar")
        .default_size(260.0)
        .resizable(true)
        .show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.heading(tr_fmt("Models ({})", lang, &[&models.len()]));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button(tr("Refresh", lang)).clicked() {
                            res.do_refresh = true;
                        }
                        if ui.small_button(tr("Download", lang)).clicked() {
                            res.open_models_tab = true;
                        }
                    });
                });
                ui.add_space(4.0);
                for (cat, items) in categories {
                    let header = format!("{} ({})", category_display_name(cat, lang), items.len());
                    egui::CollapsingHeader::new(header)
                        .id_salt(cat)
                        .default_open(!items.is_empty())
                        .show(ui, |ui| {
                            if items.is_empty() {
                                ui.small(tr("No models found", lang));
                            } else {
                                for model in items {
                                    render_model_card(ui, model);
                                }
                            }
                        });
                }
                ui.add_space(8.0);
                ui.separator();
                res.do_unload = render_hardware_section(ui, backend, cached_vram_mb, lang);
                ui.add_space(6.0);
                ui.separator();
                ui.small(tr("Tip: right-click canvas to add nodes", lang));
                ui.small(tr("Tip: drop TOML/JSON/PNG onto window", lang));
            });
        });
    res
}

pub(crate) fn topbar_tab_labels(lang: Language) -> [String; 7] {
    let wf = tr("Workflow", lang);
    let gal = tr("Gallery", lang);
    let qnt = tr("Quantize", lang);
    let tc = tr("TeaCache", lang);
    let qual = tr("Quality", lang);
    let models = tr("Models", lang);
    let set = tr("Settings", lang);
    [
        format!("{} {wf}", icons::FLOW_CHART),
        format!("{} {gal}", icons::IMAGE_2_LINE),
        format!("{} {qnt}", icons::EQUALIZER_LINE),
        format!("{} {tc}", icons::SPEED_UP_LINE),
        format!("{} {qual}", icons::SPARKLING_2_LINE),
        format!("{} {models}", icons::DOWNLOAD_CLOUD_2_LINE),
        format!("{} {set}", icons::SETTINGS_3_LINE),
    ]
}

pub(crate) fn apply_seed_policy_to_snarl(snarl: &mut Snarl<UiNode>, randomize: bool) {
    for (_id, node) in snarl.nodes_ids_data_mut() {
        if node.value.node_type != "anima.KSampler" {
            continue;
        }
        let next_seed = if randomize {
            i64::from(Uuid::new_v4().as_fields().0)
        } else {
            node.value
                .params
                .get("seed")
                .and_then(|v| v.as_i64())
                .unwrap_or(42)
                .wrapping_add(1)
        };
        node.value
            .params
            .insert("seed".into(), serde_json::json!(next_seed));
    }
}

pub(crate) fn set_or_spawn_load_image_node(
    snarl: &mut Snarl<UiNode>,
    schema_map: &foldhash::HashMap<String, NodeSchema>,
    next_node_seq: &mut u64,
    path: &std::path::Path,
    spawn_pos: egui::Pos2,
) {
    let path_str = path.to_string_lossy().to_string();
    let mut updated = false;
    for (_id, node) in snarl.nodes_ids_data_mut() {
        if node.value.node_type == "anima.LoadImage" {
            node.value
                .params
                .insert("image_path".into(), serde_json::json!(path_str.clone()));
            updated = true;
            break;
        }
    }
    if !updated && let Some(schema) = schema_map.get("anima.LoadImage") {
        let id = format!("load_image_{}", *next_node_seq);
        *next_node_seq += 1;
        let mut node = new_node_from_schema(schema, id);
        node.params
            .insert("image_path".into(), serde_json::json!(path_str));
        snarl.insert_node(spawn_pos, node);
    }
}

pub(crate) fn decode_preview_texture(
    ctx: &egui::Context,
    node_id: &str,
    data_url: &str,
) -> Option<(crate::quality_panel::PreviewRgb, egui::TextureHandle)> {
    let color_image = crate::widgets::decode_data_url_to_color_image(data_url)?;
    let [w, h] = color_image.resolution();
    let mut rgb = Vec::with_capacity(w * h * 3);
    for px in color_image.pixels() {
        rgb.extend_from_slice(&[px.r(), px.g(), px.b()]);
    }
    let preview_rgb = (format!("preview_{node_id}"), std::sync::Arc::new(rgb), w, h);
    let tex = ctx.load_texture(
        format!("preview-{node_id}"),
        color_image,
        egui::TextureOptions::LINEAR,
    );
    Some((preview_rgb, tex))
}

pub(crate) fn rgb_to_preview_texture(
    ctx: &egui::Context,
    node_id: &str,
    width: usize,
    height: usize,
    rgb: std::sync::Arc<Vec<u8>>,
) -> Option<(crate::quality_panel::PreviewRgb, egui::TextureHandle)> {
    let expected = width.checked_mul(height)?.checked_mul(3)?;
    if expected == 0 || rgb.len() != expected {
        return None;
    }
    let color_image = egui::ColorImage::from_rgb([width, height], &rgb);
    let preview_rgb = (format!("preview_{node_id}"), rgb, width, height);
    let tex = ctx.load_texture(
        format!("preview-{node_id}"),
        color_image,
        egui::TextureOptions::LINEAR,
    );
    Some((preview_rgb, tex))
}

pub(crate) fn apply_preview_event(
    ctx: &egui::Context,
    event: anima_core::ServerEvent,
    latest_preview_rgb: &mut Option<crate::quality_panel::PreviewRgb>,
    previews: &mut foldhash::HashMap<String, egui::TextureHandle>,
) {
    match event {
        anima_core::ServerEvent::ImagePreview {
            node_id, data_url, ..
        } => {
            if let Some((rgb, tex)) = decode_preview_texture(ctx, &node_id, &data_url) {
                *latest_preview_rgb = Some(rgb);
                previews.insert(node_id, tex);
            }
        }
        anima_core::ServerEvent::ImagePreviewRaw {
            node_id,
            width,
            height,
            rgb,
            ..
        } => {
            if let Some((preview_rgb, tex)) =
                rgb_to_preview_texture(ctx, &node_id, width, height, rgb)
            {
                *latest_preview_rgb = Some(preview_rgb);
                previews.insert(node_id, tex);
            }
        }
        _ => {}
    }
}

pub(crate) fn build_snarl_style(dark_mode: bool) -> SnarlStyle {
    theme::build_snarl_style(dark_mode)
}

pub(crate) fn paint_button_dot(ui: &egui::Ui, rect: egui::Rect, color: egui::Color32) {
    let center = egui::Pos2::new(rect.right() - 4.0, rect.top() + 4.0);
    ui.painter().circle_filled(center, 3.0, color);
}

pub(crate) fn render_drop_overlay(ctx: &egui::Context, lang: Language) {
    let hovered_count = ctx.input(|i| i.raw.hovered_files.len());
    if hovered_count == 0 {
        return;
    }
    let screen = ctx.content_rect();
    let p = theme::Palette::for_mode(ctx.theme() == egui::Theme::Dark);
    egui::Area::new(egui::Id::unique("anima-drop-overlay"))
        .order(egui::Order::Foreground)
        .fixed_pos(screen.min)
        .interactable(false)
        .show(ctx, |ui| {
            let painter = ui.painter();
            painter.rect_filled(
                screen,
                egui::CornerRadius::ZERO,
                egui::Color32::from_black_alpha(135),
            );
            let card_rect =
                egui::Rect::from_center_size(screen.center(), egui::Vec2::new(400.0, 124.0));
            painter.rect_filled(card_rect, egui::CornerRadius::same(12), p.surface_elevated);
            painter.rect_stroke(
                card_rect,
                egui::CornerRadius::same(12),
                egui::Stroke::new(2.0, p.accent),
                egui::StrokeKind::Inside,
            );
            painter.text(
                card_rect.center() - egui::Vec2::new(0.0, 14.0),
                egui::Align2::CENTER_CENTER,
                icons::FOLDER_OPEN_LINE,
                egui::FontId::proportional(24.0),
                p.accent,
            );
            painter.text(
                card_rect.center() + egui::Vec2::new(0.0, 16.0),
                egui::Align2::CENTER_CENTER,
                tr("Drop workflow or image to load", lang),
                egui::FontId::proportional(14.0),
                p.text_primary,
            );
        });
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
