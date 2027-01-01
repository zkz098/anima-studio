use std::collections::HashMap;

use anima_core::NodeSchema;
use egui::{Color32, Pos2, Stroke, TextureHandle, Ui};
use egui_snarl::ui::{PinInfo, SnarlViewer};
use egui_snarl::{InPin, NodeId, OutPin, Snarl};

use crate::graph::{NodeProgress, NodeRunState, UiNode, new_node_from_schema, port_color};
use crate::i18n::{Language, tr};
use crate::widgets;

pub struct AnimaSnarlViewer<'a> {
    pub schemas: &'a HashMap<String, NodeSchema>,
    pub schema_list: &'a [NodeSchema],
    pub run_states: &'a HashMap<String, NodeRunState>,
    pub progress: &'a HashMap<String, NodeProgress>,
    pub previews: &'a HashMap<String, TextureHandle>,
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
        let title = snarl
            .get_node(node)
            .map(|n| self.title(n))
            .unwrap_or_default();
        ui.horizontal(|ui| {
            ui.strong(title);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("×").clicked() {
                    snarl.remove_node(node);
                }
            });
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
        if pin.remotes.is_empty() && port.widget.is_some() {
            widgets::render_widget(ui, node, port, self.lang);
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

        if state == NodeRunState::Running
            && let Some(prog) = self.progress.get(node_id)
            && prog.total > 0
        {
            let frac = (prog.step as f32 / prog.total as f32).clamp(0.0, 1.0);
            let label = format!("{}/{} ({:.2} it/s)", prog.step, prog.total, prog.it_per_sec);
            ui.add(egui::ProgressBar::new(frac).text(label));
        }

        if let Some(tex) = self.previews.get(node_id) {
            ui.add(egui::Image::from_texture(tex).max_width(240.0));
        } else if self
            .schemas
            .get(&ui_node.node_type)
            .and_then(|s| s.custom_ui.as_deref())
            == Some("image_preview")
        {
            ui.label(tr("Run workflow to preview", self.lang));
        }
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
