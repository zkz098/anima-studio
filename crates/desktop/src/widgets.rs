use anima_core::{PortSchema, WidgetConfig};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use egui::{ColorImage, Ui};
use serde_json::json;

use crate::graph::UiNode;
use crate::i18n::{Language, tr};

const WIDGET_WIDTH: f32 = 210.0;

pub fn render_widget(ui: &mut Ui, node: &mut UiNode, port: &PortSchema, lang: Language) {
    let Some(widget) = &port.widget else {
        return;
    };
    let name = port.name.as_str();
    match widget {
        WidgetConfig::Combo { options, default } => {
            render_combo(ui, node, name, options, default);
        }
        WidgetConfig::MultilineText {
            default,
            placeholder,
        } => {
            render_multiline(ui, node, name, default, placeholder.as_deref());
        }
        WidgetConfig::Text {
            default,
            placeholder,
        } => {
            render_text(ui, node, name, default, placeholder.as_deref(), lang);
        }
        WidgetConfig::IntSlider {
            min,
            max,
            step,
            default,
        } => {
            render_int_slider(ui, node, name, *min, *max, *step, *default);
        }
        WidgetConfig::FloatSlider {
            min,
            max,
            step,
            default,
        } => {
            render_float_slider(ui, node, name, *min, *max, *step, *default);
        }
        WidgetConfig::Seed { default } => {
            render_seed(ui, node, name, *default, lang);
        }
        WidgetConfig::Toggle { default } => {
            render_toggle(ui, node, name, *default);
        }
    }
}

fn render_combo(ui: &mut Ui, node: &mut UiNode, name: &str, options: &[String], default: &str) {
    let mut current = node
        .params
        .get(name)
        .and_then(serde_json::Value::as_str)
        .unwrap_or(default)
        .to_string();
    let salt = format!("{}:{name}", node.id);

    ui.vertical(|ui| {
        ui.label(name);
        let mut changed = false;
        egui::ComboBox::from_id_salt(salt)
            .width(WIDGET_WIDTH)
            .selected_text(current.clone())
            .show_ui(ui, |ui| {
                if options.is_empty() {
                    if ui
                        .selectable_value(&mut current, default.to_string(), default)
                        .changed()
                    {
                        changed = true;
                    }
                } else {
                    for opt in options {
                        if ui
                            .selectable_value(&mut current, opt.clone(), opt)
                            .changed()
                        {
                            changed = true;
                        }
                    }
                }
            });
        if changed {
            node.params.insert(name.to_string(), json!(current));
        }
    });
}

fn render_multiline(
    ui: &mut Ui,
    node: &mut UiNode,
    name: &str,
    default: &str,
    placeholder: Option<&str>,
) {
    let mut text = node
        .params
        .get(name)
        .and_then(serde_json::Value::as_str)
        .unwrap_or(default)
        .to_string();

    ui.vertical(|ui| {
        ui.label(name);
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.add_space(4.0);
            let mut edit = egui::TextEdit::multiline(&mut text)
                .desired_rows(3)
                .desired_width(WIDGET_WIDTH);
            if let Some(hint) = placeholder {
                edit = edit.hint_text(hint);
            }
            changed = ui.add(edit).changed();
        });
        if changed {
            node.params.insert(name.to_string(), json!(text));
        }
    });
}

fn render_text(
    ui: &mut Ui,
    node: &mut UiNode,
    name: &str,
    default: &str,
    placeholder: Option<&str>,
    lang: Language,
) {
    let mut text = node
        .params
        .get(name)
        .and_then(serde_json::Value::as_str)
        .unwrap_or(default)
        .to_string();

    ui.vertical(|ui| {
        ui.label(name);
        let mut changed = false;
        let is_image_path = name == "image_path";
        let width = if is_image_path {
            WIDGET_WIDTH - 58.0
        } else {
            WIDGET_WIDTH
        };
        ui.horizontal(|ui| {
            ui.add_space(4.0);
            let mut edit = egui::TextEdit::singleline(&mut text).desired_width(width);
            if let Some(hint) = placeholder {
                edit = edit.hint_text(hint);
            }
            changed = ui.add(edit).changed();
            if is_image_path
                && ui.small_button(tr("Browse...", lang)).clicked()
                && let Some(p) =
                    crate::file_dialog::pick_file(&text, "Images", &["png", "webp", "jpg", "jpeg"])
            {
                text = p;
                changed = true;
            }
        });
        if changed {
            node.params.insert(name.to_string(), json!(text));
        }
    });
}

fn render_int_slider(
    ui: &mut Ui,
    node: &mut UiNode,
    name: &str,
    min: i64,
    max: i64,
    step: i64,
    default: i64,
) {
    let mut val = node
        .params
        .get(name)
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(default);

    ui.vertical(|ui| {
        ui.label(name);
        let mut slider = egui::Slider::new(&mut val, min..=max);
        if step > 0 {
            slider = slider.step_by(step as f64);
        }
        if ui.add(slider).changed() {
            node.params.insert(name.to_string(), json!(val));
        }
    });
}

fn render_float_slider(
    ui: &mut Ui,
    node: &mut UiNode,
    name: &str,
    min: f64,
    max: f64,
    step: f64,
    default: f64,
) {
    let mut val = node
        .params
        .get(name)
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(default);

    ui.vertical(|ui| {
        ui.label(name);
        let mut slider = egui::Slider::new(&mut val, min..=max);
        if step > 0.0 {
            slider = slider.step_by(step);
        }
        if ui.add(slider).changed() {
            node.params.insert(name.to_string(), json!(val));
        }
    });
}

fn render_seed(ui: &mut Ui, node: &mut UiNode, name: &str, default: i64, lang: Language) {
    let mut val = node
        .params
        .get(name)
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(default);

    ui.horizontal(|ui| {
        ui.label(name);
        let mut changed = ui
            .add(egui::DragValue::new(&mut val).range(0..=i64::MAX))
            .changed();
        if ui.small_button(tr("Rand", lang)).clicked() {
            let bytes = uuid::Uuid::new_v4();
            let raw = u64::from_le_bytes([
                bytes.as_bytes()[0],
                bytes.as_bytes()[1],
                bytes.as_bytes()[2],
                bytes.as_bytes()[3],
                bytes.as_bytes()[4],
                bytes.as_bytes()[5],
                bytes.as_bytes()[6],
                bytes.as_bytes()[7],
            ]);
            val = (raw & (i64::MAX as u64)) as i64;
            changed = true;
        }
        if changed {
            node.params.insert(name.to_string(), json!(val));
        }
    });
}

fn render_toggle(ui: &mut Ui, node: &mut UiNode, name: &str, default: bool) {
    let mut val = node
        .params
        .get(name)
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(default);

    if ui.checkbox(&mut val, name).changed() {
        node.params.insert(name.to_string(), json!(val));
    }
}

pub fn decode_data_url_to_color_image(data_url: &str) -> Option<ColorImage> {
    let (_header, payload) = data_url.split_once(',')?;
    let bytes = STANDARD.decode(payload.trim()).ok()?;
    let dyn_img = image::load_from_memory(&bytes).ok()?;
    let rgba = dyn_img.into_rgba8();
    let size = [rgba.width() as usize, rgba.height() as usize];
    Some(ColorImage::from_rgba_unmultiplied(size, rgba.as_raw()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageFormat, Rgba, RgbaImage};
    use std::io::Cursor;

    #[test]
    fn decode_data_url_roundtrip_png() {
        let mut img = RgbaImage::new(2, 2);
        img.put_pixel(0, 0, Rgba([255, 0, 0, 255]));
        img.put_pixel(1, 0, Rgba([0, 255, 0, 255]));
        img.put_pixel(0, 1, Rgba([0, 0, 255, 255]));
        img.put_pixel(1, 1, Rgba([128, 128, 128, 255]));

        let mut buf = Vec::new();
        img.write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)
            .expect("encode png");
        let data_url = format!("data:image/png;base64,{}", STANDARD.encode(&buf));

        let color_img = decode_data_url_to_color_image(&data_url).expect("decode data url");
        assert_eq!(color_img.resolution(), [2, 2]);
        assert_eq!(
            color_img.pixels()[0],
            egui::Color32::from_rgba_unmultiplied(255, 0, 0, 255)
        );
        assert_eq!(
            color_img.pixels()[1],
            egui::Color32::from_rgba_unmultiplied(0, 255, 0, 255)
        );
        assert_eq!(
            color_img.pixels()[2],
            egui::Color32::from_rgba_unmultiplied(0, 0, 255, 255)
        );
        assert_eq!(
            color_img.pixels()[3],
            egui::Color32::from_rgba_unmultiplied(128, 128, 128, 255)
        );
    }

    #[test]
    fn decode_invalid_data_url_returns_none() {
        assert!(decode_data_url_to_color_image("not-a-data-url").is_none());
        assert!(decode_data_url_to_color_image("data:image/png;base64,%%%").is_none());
    }
}
