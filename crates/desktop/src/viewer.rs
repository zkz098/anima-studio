use std::collections::HashMap;

use anima_core::NodeSchema;
use egui::{Color32, CursorIcon, Pos2, Rect, Sense, Stroke, TextureHandle, Ui, Vec2};
use egui_snarl::ui::{PinInfo, SnarlViewer};
use egui_snarl::{InPin, NodeId, OutPin, Snarl};

use crate::graph::{NodeProgress, NodeRunState, UiNode, new_node_from_schema, port_color};
use crate::i18n::{Language, tr};
use crate::widgets;

const RESIZE_GRIP_SIZE: f32 = 14.0;
const RESIZE_EDGE_INNER: f32 = 4.0;
const RESIZE_EDGE_OUTER: f32 = 3.0;

pub struct AnimaSnarlViewer<'a> {
    pub schemas: &'a HashMap<String, NodeSchema>,
    pub schema_list: &'a [NodeSchema],
    pub run_states: &'a HashMap<String, NodeRunState>,
    pub progress: &'a HashMap<String, NodeProgress>,
    pub previews: &'a HashMap<String, TextureHandle>,
    pub node_sizes: &'a mut HashMap<String, Vec2>,
    pub output_max_y: HashMap<NodeId, f32>,
    pub next_node_seq: &'a mut u64,
    pub lang: Language,
}

impl AnimaSnarlViewer<'_> {
    fn state_stroke(&self, node_id: &str, default: Stroke) -> Stroke {
        match self.run_states.get(node_id).copied().unwrap_or_default() {
            NodeRunState::Idle => default,
            NodeRunState::Running => Stroke::new(2.0, Color32::from_rgb(0x3b, 0x82, 0xf6)),
            NodeRunState::Cached => Stroke::new(1.8, Color32::from_rgb(0xf5, 0x9e, 0x0b)),
            NodeRunState::Done => Stroke::new(1.8, Color32::from_rgb(0x10, 0xb9, 0x81)),
            NodeRunState::Error => Stroke::new(2.0, Color32::from_rgb(0xef, 0x44, 0x44)),
        }
    }

    fn node_target_width(&self, node_id: &str) -> Option<f32> {
        self.node_sizes
            .get(node_id)
            .map(|v| v.x.clamp(widgets::MIN_NODE_WIDTH, widgets::MAX_NODE_WIDTH))
    }

    fn node_extra_height(&self, node_id: &str) -> f32 {
        self.node_sizes.get(node_id).map_or(0.0, |v| {
            v.y.clamp(widgets::MIN_EXTRA_HEIGHT, widgets::MAX_EXTRA_HEIGHT)
        })
    }

    fn update_node_size(&mut self, node_id: &str, rect: Rect, delta: Vec2) {
        let cur = self
            .node_sizes
            .get(node_id)
            .copied()
            .unwrap_or_else(|| Vec2::new(rect.width().max(widgets::DEFAULT_WIDGET_WIDTH), 0.0));
        let next = widgets::clamp_node_size(cur + delta);
        self.node_sizes.insert(node_id.to_string(), next);
    }

    fn handle_resize_zone(
        &mut self,
        ui: &mut Ui,
        node_id: &str,
        rect: Rect,
        zone: Rect,
        salt: &str,
        horizontal: bool,
    ) {
        if zone.width() <= 1.0 || zone.height() <= 1.0 {
            return;
        }
        let (cursor, axis) = if horizontal {
            (CursorIcon::ResizeHorizontal, Vec2::X)
        } else {
            (CursorIcon::ResizeVertical, Vec2::Y)
        };
        let resp = ui
            .interact(zone, ui.scope_id().with((node_id, salt)), Sense::drag())
            .on_hover_cursor(cursor);
        if resp.dragged() {
            self.update_node_size(node_id, rect, resp.drag_delta() * axis);
        }
    }

    fn paint_corner_grip(ui: &Ui, rect: Rect, active: bool) {
        let color = if active {
            Color32::from_rgb(0x60, 0xa5, 0xfa)
        } else if ui.visuals().dark_mode {
            Color32::from_rgba_unmultiplied(0x94, 0xa3, 0xb8, 0x90)
        } else {
            Color32::from_rgba_unmultiplied(0x47, 0x55, 0x69, 0x80)
        };
        let stroke = Stroke::new(1.2, color);
        let br = rect.right_bottom();
        let painter = ui.painter();
        painter.line_segment(
            [br + Vec2::new(-10.0, -3.0), br + Vec2::new(-3.0, -10.0)],
            stroke,
        );
        painter.line_segment(
            [br + Vec2::new(-6.0, -3.0), br + Vec2::new(-3.0, -6.0)],
            stroke,
        );
    }
}

impl SnarlViewer<UiNode> for AnimaSnarlViewer<'_> {
    fn title(&mut self, node: &UiNode) -> String {
        if let Some(title) = &node.title {
            return title.clone();
        }
        self.schemas
            .get(&node.node_type)
            .map(|s| s.display_name.clone())
            .unwrap_or_else(|| node.node_type.clone())
    }

    fn node_frame(
        &mut self,
        mut default: egui::Frame,
        node: NodeId,
        _inputs: &[InPin],
        _outputs: &[OutPin],
        snarl: &Snarl<UiNode>,
    ) -> egui::Frame {
        if let Some(ui_node) = snarl.get_node(node) {
            default.stroke = self.state_stroke(&ui_node.id, default.stroke);
        }
        default
    }

    fn show_header(
        &mut self,
        node: NodeId,
        _inputs: &[InPin],
        _outputs: &[OutPin],
        ui: &mut Ui,
        snarl: &mut Snarl<UiNode>,
    ) {
        let (title, node_id) = snarl
            .get_node(node)
            .map(|n| (self.title(n), n.id.clone()))
            .unwrap_or_default();
        let target_w = self.node_target_width(&node_id);
        ui.horizontal(|ui| {
            // Avoid right_to_left inside egui-snarl's header: it expands against max_rect and
            // feeds back into node_state width each frame, causing runaway infinite width.
            if let Some(w) = target_w {
                ui.set_min_width(w);
            }
            ui.strong(title);
            ui.add_space(6.0);
            if ui.small_button("×").clicked() {
                snarl.remove_node(node);
            }
        });
    }

    fn inputs(&mut self, node: &UiNode) -> usize {
        self.schemas
            .get(&node.node_type)
            .map(|s| s.inputs.len())
            .unwrap_or(0)
    }

    fn show_input(
        &mut self,
        pin: &InPin,
        ui: &mut Ui,
        snarl: &mut Snarl<UiNode>,
    ) -> impl egui_snarl::ui::SnarlPin + 'static {
        let Some(node) = snarl.get_node_mut(pin.id.node) else {
            return PinInfo::circle();
        };
        let Some(port) = self
            .schemas
            .get(&node.node_type)
            .and_then(|s| s.inputs.get(pin.id.input))
        else {
            return PinInfo::circle();
        };

        let color = port_color(port.port_type, ui.visuals().dark_mode);
        let widget_width = self
            .node_sizes
            .get(&node.id)
            .map_or(widgets::DEFAULT_WIDGET_WIDTH, |v| {
                v.x.clamp(widgets::MIN_NODE_WIDTH, widgets::MAX_NODE_WIDTH)
            });
        let extra_height = self.node_sizes.get(&node.id).map_or(0.0, |v| {
            v.y.clamp(widgets::MIN_EXTRA_HEIGHT, widgets::MAX_EXTRA_HEIGHT)
        });
        if pin.remotes.is_empty() && port.widget.is_some() {
            widgets::render_widget(ui, node, port, widget_width, extra_height, self.lang);
        } else {
            ui.label(&port.name);
        }
        PinInfo::circle().with_fill(color)
    }

    fn outputs(&mut self, node: &UiNode) -> usize {
        self.schemas
            .get(&node.node_type)
            .map(|s| s.outputs.len())
            .unwrap_or(0)
    }

    fn show_output(
        &mut self,
        pin: &OutPin,
        ui: &mut Ui,
        snarl: &mut Snarl<UiNode>,
    ) -> impl egui_snarl::ui::SnarlPin + 'static {
        let Some(node) = snarl.get_node(pin.id.node) else {
            return PinInfo::circle();
        };
        let Some(port) = self
            .schemas
            .get(&node.node_type)
            .and_then(|s| s.outputs.get(pin.id.output))
        else {
            return PinInfo::circle();
        };

        ui.label(&port.name);
        let max_y = ui.min_rect().bottom();
        self.output_max_y
            .entry(pin.id.node)
            .and_modify(|y| *y = y.max(max_y))
            .or_insert(max_y);
        PinInfo::circle().with_fill(port_color(port.port_type, ui.visuals().dark_mode))
    }

    fn has_footer(&mut self, node: &UiNode) -> bool {
        let has_progress = self.progress.get(&node.id).is_some_and(|p| {
            p.total > 0 && self.run_states.get(&node.id) == Some(&NodeRunState::Running)
        });
        let has_preview = self.previews.contains_key(&node.id);
        let is_preview_node = self
            .schemas
            .get(&node.node_type)
            .and_then(|s| s.custom_ui.as_deref())
            == Some("image_preview");
        has_progress || has_preview || is_preview_node
    }

    fn show_footer(
        &mut self,
        node: NodeId,
        _inputs: &[InPin],
        _outputs: &[OutPin],
        ui: &mut Ui,
        snarl: &mut Snarl<UiNode>,
    ) {
        let Some(ui_node) = snarl.get_node(node) else {
            return;
        };
        let node_id = ui_node.id.as_str();
        let state = self.run_states.get(node_id).copied().unwrap_or_default();
        let footer_w = self
            .node_target_width(node_id)
            .unwrap_or(240.0)
            .clamp(widgets::MIN_NODE_WIDTH, widgets::MAX_NODE_WIDTH);
        let extra_h = self.node_extra_height(node_id);

        if state == NodeRunState::Running
            && let Some(prog) = self.progress.get(node_id)
            && prog.total > 0
        {
            let frac = (prog.step as f32 / prog.total as f32).clamp(0.0, 1.0);
            let label = format!("{}/{} ({:.2} it/s)", prog.step, prog.total, prog.it_per_sec);
            ui.add(
                egui::ProgressBar::new(frac)
                    .desired_width(footer_w)
                    .text(label),
            );
        }

        if let Some(tex) = self.previews.get(node_id) {
            let mut img = egui::Image::from_texture(tex).max_width(footer_w);
            if extra_h > 0.0 {
                img = img.max_height(240.0 + extra_h);
            }
            ui.add(img);
        } else if self
            .schemas
            .get(&ui_node.node_type)
            .and_then(|s| s.custom_ui.as_deref())
            == Some("image_preview")
        {
            ui.label(tr("Run workflow to preview", self.lang));
        }
    }

    fn final_node_rect(
        &mut self,
        node: NodeId,
        rect: Rect,
        ui: &mut Ui,
        snarl: &mut Snarl<UiNode>,
    ) {
        let Some(node_id) = snarl.get_node(node).map(|n| n.id.clone()) else {
            return;
        };

        let corner = Rect::from_min_max(
            rect.right_bottom() - Vec2::splat(RESIZE_GRIP_SIZE),
            rect.right_bottom(),
        );
        let corner_resp = ui
            .interact(
                corner,
                ui.scope_id().with((&node_id, "resize-corner")),
                Sense::click_and_drag(),
            )
            .on_hover_cursor(CursorIcon::ResizeNwSe);
        if corner_resp.double_clicked() {
            self.node_sizes.remove(&node_id);
        } else if corner_resp.dragged() {
            self.update_node_size(&node_id, rect, corner_resp.drag_delta());
        }
        Self::paint_corner_grip(ui, rect, corner_resp.hovered() || corner_resp.dragged());

        let right_min_x = rect.right() - RESIZE_EDGE_INNER;
        let right_max_x = rect.right() + RESIZE_EDGE_OUTER;
        let body_bottom = rect.bottom() - RESIZE_GRIP_SIZE;
        if let Some(&out_y) = self.output_max_y.get(&node) {
            let hdr_top = rect.top() + 4.0;
            let hdr_bot = (rect.top() + 26.0).min(body_bottom);
            self.handle_resize_zone(
                ui,
                &node_id,
                rect,
                Rect::from_min_max(
                    Pos2::new(right_min_x, hdr_top),
                    Pos2::new(right_max_x, hdr_bot),
                ),
                "resize-right-hdr",
                true,
            );
            let low_top = (out_y + 10.0).max(rect.top() + 8.0);
            self.handle_resize_zone(
                ui,
                &node_id,
                rect,
                Rect::from_min_max(
                    Pos2::new(right_min_x, low_top),
                    Pos2::new(right_max_x, body_bottom),
                ),
                "resize-right-low",
                true,
            );
        } else {
            self.handle_resize_zone(
                ui,
                &node_id,
                rect,
                Rect::from_min_max(
                    Pos2::new(right_min_x, rect.top() + 8.0),
                    Pos2::new(right_max_x, body_bottom),
                ),
                "resize-right",
                true,
            );
        }

        let bottom_zone = Rect::from_min_max(
            Pos2::new(rect.left() + 8.0, rect.bottom() - RESIZE_EDGE_INNER),
            Pos2::new(
                rect.right() - RESIZE_GRIP_SIZE,
                rect.bottom() + RESIZE_EDGE_OUTER,
            ),
        );
        self.handle_resize_zone(ui, &node_id, rect, bottom_zone, "resize-bottom", false);
    }

    fn connect(&mut self, from: &OutPin, to: &InPin, snarl: &mut Snarl<UiNode>) {
        if from.id.node == to.id.node {
            return;
        }
        let Some(src_node) = snarl.get_node(from.id.node) else {
            return;
        };
        let Some(dst_node) = snarl.get_node(to.id.node) else {
            return;
        };
        let Some(src_type) = self
            .schemas
            .get(&src_node.node_type)
            .and_then(|s| s.outputs.get(from.id.output))
            .map(|p| p.port_type)
        else {
            return;
        };
        let Some(dst_type) = self
            .schemas
            .get(&dst_node.node_type)
            .and_then(|s| s.inputs.get(to.id.input))
            .map(|p| p.port_type)
        else {
            return;
        };

        if src_type != dst_type {
            return;
        }
        snarl.drop_inputs(to.id);
        snarl.connect(from.id, to.id);
    }

    fn has_graph_menu(&mut self, _pos: Pos2, _snarl: &mut Snarl<UiNode>) -> bool {
        !self.schema_list.is_empty()
    }

    fn show_graph_menu(&mut self, pos: Pos2, ui: &mut Ui, snarl: &mut Snarl<UiNode>) {
        ui.label(tr("Add node", self.lang));
        ui.separator();
        for schema in self.schema_list {
            let label = format!("{} ({})", schema.display_name, schema.category);
            if ui.button(label).clicked() {
                let id = format!("n_{}", *self.next_node_seq);
                *self.next_node_seq += 1;
                snarl.insert_node(pos, new_node_from_schema(schema, id));
                ui.close();
            }
        }
    }

    fn has_node_menu(&mut self, _node: &UiNode) -> bool {
        true
    }

    fn show_node_menu(
        &mut self,
        node: NodeId,
        _inputs: &[InPin],
        _outputs: &[OutPin],
        ui: &mut Ui,
        snarl: &mut Snarl<UiNode>,
    ) {
        if ui.button(tr("Delete Node", self.lang)).clicked() {
            snarl.remove_node(node);
            ui.close();
        }
    }
}
