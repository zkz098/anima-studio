use std::time::Duration;

use anima_core::{NodeMode, NodeSchema, WorkflowGroup};
use egui::emath::TSTransform;
use egui::{
    Color32, CornerRadius, CursorIcon, Painter, Pos2, Rect, Sense, Stroke, StrokeKind, Style,
    TextureHandle, Ui, Vec2,
};
use egui_snarl::ui::{BackgroundPattern, PinInfo, SnarlStyle, SnarlViewer};
use egui_snarl::{InPin, NodeId, OutPin, Snarl};
use foldhash::HashMap;

use crate::annotations::{self, ViewerAction};
use crate::graph::{NodeProgress, NodeRunState, UiNode, new_node_from_schema, port_color};
use crate::i18n::{Language, tr};
use crate::motion;
use crate::theme::{Palette, category_accent};
use crate::ui_kit;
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
    pub rendered_node_sizes: &'a mut HashMap<String, Vec2>,
    pub output_max_y: HashMap<NodeId, f32>,
    pub next_node_seq: &'a mut u64,
    pub groups: &'a mut Vec<WorkflowGroup>,
    pub to_global: TSTransform,
    pub pending_transform: &'a mut Option<TSTransform>,
    pub pending_action: Option<ViewerAction>,
    pub connect_error: Option<String>,
    pub dark_mode: bool,
    pub lang: Language,
}

impl AnimaSnarlViewer<'_> {
    fn state_stroke(&self, node_id: &str, default: Stroke) -> Stroke {
        match self.run_states.get(node_id).copied().unwrap_or_default() {
            NodeRunState::Idle => default,
            NodeRunState::Running => Stroke::new(2.0, Color32::from_rgb(0x3b, 0x82, 0xf6)),
            NodeRunState::Cached => Stroke::new(1.8, Color32::from_rgb(0xf5, 0x9e, 0x0b)),
            NodeRunState::Skipped(NodeMode::Bypass) => {
                Stroke::new(1.8, Color32::from_rgb(0xa8, 0x55, 0xf7))
            }
            NodeRunState::Skipped(_) => Stroke::new(1.5, Color32::from_rgb(0x64, 0x74, 0x8b)),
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
        let p = Palette::from_ui(ui);
        let color = if active {
            p.accent
        } else {
            ui_kit::with_alpha(p.text_muted, 145)
        };
        let stroke = Stroke::new(1.3, color);
        let br = rect.right_bottom();
        let painter = ui.painter();
        painter.line_segment(
            [br + Vec2::new(-10.0, -3.5), br + Vec2::new(-3.5, -10.0)],
            stroke,
        );
        painter.line_segment(
            [br + Vec2::new(-6.0, -3.5), br + Vec2::new(-3.5, -6.0)],
            stroke,
        );
    }

    fn paint_node_chrome(&self, ui: &Ui, rect: Rect, node_id: &str, category: &str) {
        let p = Palette::from_ui(ui);
        let painter = ui.painter();
        let stripe_col = category_accent(category, ui.visuals().dark_mode);
        let stripe = Rect::from_min_max(
            Pos2::new(rect.left() + 10.0, rect.top() + 0.5),
            Pos2::new(rect.right() - 10.0, rect.top() + 3.0),
        );
        painter.rect_filled(stripe, CornerRadius::same(2), stripe_col);

        let node_state = self.run_states.get(node_id).copied();
        if node_state == Some(NodeRunState::Running) {
            let time = ui.ctx().input(|i| i.time);
            let pulse = ((time * 4.0).sin() * 0.5 + 0.5) as f32;
            let glow_r = CornerRadius::same(12);
            painter.rect_stroke(
                rect.expand(2.0 + pulse * 1.5),
                glow_r,
                Stroke::new(
                    2.0,
                    ui_kit::with_alpha(p.running, (70.0 + pulse * 70.0) as u8),
                ),
                StrokeKind::Outside,
            );
            painter.rect_stroke(
                rect.expand(5.0 + pulse * 3.0),
                CornerRadius::same(14),
                Stroke::new(
                    3.0,
                    ui_kit::with_alpha(p.running, (22.0 + pulse * 30.0) as u8),
                ),
                StrokeKind::Outside,
            );
            ui.ctx().request_repaint_after(Duration::from_millis(33));
        }
        let done_pulse = motion::one_shot_pulse(
            ui.ctx(),
            egui::Id::unique(("node-done-pulse", node_id)),
            node_state == Some(NodeRunState::Done),
            0.45,
        );
        if done_pulse > 0.01 {
            let expand = 1.0 + (1.0 - done_pulse) * 8.0;
            painter.rect_stroke(
                rect.expand(expand),
                CornerRadius::same(12),
                Stroke::new(
                    2.0,
                    ui_kit::with_alpha(p.success, (done_pulse * 160.0) as u8),
                ),
                StrokeKind::Outside,
            );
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

    fn current_transform(&mut self, to_global: &mut TSTransform, _snarl: &mut Snarl<UiNode>) {
        if let Some(target) = self.pending_transform.take() {
            *to_global = target;
        }
        self.to_global = *to_global;
    }

    fn draw_background(
        &mut self,
        background: Option<&BackgroundPattern>,
        viewport: &Rect,
        snarl_style: &SnarlStyle,
        style: &Style,
        painter: &Painter,
        _snarl: &Snarl<UiNode>,
    ) {
        if let Some(background) = background {
            background.draw(viewport, snarl_style, style, painter);
        }
        annotations::paint_groups_background(
            self.groups,
            self.to_global,
            viewport,
            style.visuals.dark_mode,
            painter,
        );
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
            if ui_node.node_type == "anima.Note" {
                default.fill = if self.dark_mode {
                    Color32::from_rgb(0x3a, 0x33, 0x1e)
                } else {
                    Color32::from_rgb(0xfe, 0xf9, 0xc3)
                };
                default.stroke = Stroke::new(1.5, Color32::from_rgb(0xd9, 0x77, 0x06));
            } else {
                match ui_node.mode {
                    NodeMode::Active => {
                        default.stroke = self.state_stroke(&ui_node.id, default.stroke);
                    }
                    NodeMode::Bypass => {
                        default.stroke = Stroke::new(1.8, Color32::from_rgb(0xa8, 0x55, 0xf7));
                        default.fill = default.fill.gamma_multiply(0.84);
                    }
                    NodeMode::Mute => {
                        default.stroke = Stroke::new(1.5, Color32::from_rgb(0x64, 0x74, 0x8b));
                        default.fill = default.fill.gamma_multiply(0.68);
                    }
                }
            }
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
        let (title, node_id, mode) = snarl
            .get_node(node)
            .map(|n| (self.title(n), n.id.clone(), n.mode))
            .unwrap_or_else(|| (String::new(), String::new(), NodeMode::Active));
        let target_w = self.node_target_width(&node_id);
        let state = self.run_states.get(&node_id).copied().unwrap_or_default();
        let p = Palette::from_ui(ui);
        ui.horizontal(|ui| {
            // Avoid right_to_left inside egui-snarl's header: it expands against max_rect and
            // feeds back into node_state width each frame, causing runaway infinite width.
            if let Some(w) = target_w {
                ui.set_min_width(w);
            }
            let dot_color = match state {
                NodeRunState::Idle => None,
                NodeRunState::Running => Some(p.running),
                NodeRunState::Cached => Some(p.warning),
                NodeRunState::Skipped(NodeMode::Bypass) => {
                    Some(Color32::from_rgb(0xa8, 0x55, 0xf7))
                }
                NodeRunState::Skipped(_) => Some(Color32::from_rgb(0x64, 0x74, 0x8b)),
                NodeRunState::Done => Some(p.success),
                NodeRunState::Error => Some(p.error),
            };
            if let Some(col) = dot_color {
                let (dr, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                ui.painter().circle_filled(dr.center(), 3.5, col);
            }
            ui.strong(title);
            if mode != NodeMode::Active {
                let (badge_text, badge_col) = match mode {
                    NodeMode::Bypass => ("BYPASS", Color32::from_rgb(0xa8, 0x55, 0xf7)),
                    NodeMode::Mute => ("MUTE", Color32::from_rgb(0x64, 0x74, 0x8b)),
                    NodeMode::Active => unreachable!(),
                };
                egui::Frame::new()
                    .fill(ui_kit::with_alpha(badge_col, 48))
                    .stroke(Stroke::new(1.0, badge_col))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(egui::Margin::symmetric(4, 1))
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(badge_text)
                                .size(9.5)
                                .strong()
                                .color(badge_col),
                        );
                    });
            }
            ui.add_space(6.0);
            let (xr, xresp) = ui.allocate_exact_size(Vec2::splat(18.0), Sense::click());
            let xresp = xresp.on_hover_cursor(CursorIcon::PointingHand);
            let xhover =
                ui.ctx()
                    .animate_bool_with_time(xresp.id.with("xh"), xresp.hovered(), 0.12);
            if xhover > 0.01 {
                ui.painter().rect_filled(
                    xr,
                    CornerRadius::same(4),
                    ui_kit::with_alpha(p.error, (xhover * 44.0) as u8),
                );
            }
            ui.painter().text(
                xr.center(),
                egui::Align2::CENTER_CENTER,
                egui_remixicon::icons::CLOSE_LINE,
                egui::FontId::proportional(13.0),
                ui_kit::lerp_color(p.text_muted, p.error, xhover),
            );
            if xresp.clicked() {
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

        let is_note = node.node_type == "anima.Note";
        match node.mode {
            NodeMode::Bypass => ui.multiply_opacity(0.75),
            NodeMode::Mute => ui.multiply_opacity(0.55),
            NodeMode::Active => {}
        }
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
        if is_note {
            PinInfo::circle()
                .with_fill(Color32::TRANSPARENT)
                .with_stroke(Stroke::NONE)
        } else {
            PinInfo::circle().with_fill(color)
        }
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
            ui_kit::slim_progress_bar(ui, (node_id, "progress"), frac, &label, footer_w);
        }

        if let Some(tex) = self.previews.get(node_id) {
            let p = Palette::from_ui(ui);
            let alpha = motion::reveal_alpha(
                ui.ctx(),
                egui::Id::unique(("node-preview-fade", node_id)),
                motion::hash_key(tex.id()),
                0.25,
            );
            let mut img = egui::Image::from_texture(tex)
                .max_width(footer_w)
                .corner_radius(CornerRadius::same(6))
                .tint(Color32::from_white_alpha((alpha * 255.0) as u8))
                .sense(Sense::click());
            if extra_h > 0.0 {
                img = img.max_height(240.0 + extra_h);
            }
            let resp = ui
                .add(img)
                .on_hover_cursor(CursorIcon::ZoomIn)
                .on_hover_text(tr("Click to zoom", self.lang));
            ui.painter().rect_stroke(
                resp.rect,
                CornerRadius::same(6),
                Stroke::new(1.0, p.border_subtle),
                StrokeKind::Inside,
            );
            if resp.clicked() {
                let title = self.title(ui_node);
                self.pending_action = Some(ViewerAction::OpenPreviewLightbox(title, tex.clone()));
            }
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
        let Some((node_id, node_type)) = snarl
            .get_node(node)
            .map(|n| (n.id.clone(), n.node_type.clone()))
        else {
            return;
        };
        if rect.width() >= 24.0 && rect.height() >= 24.0 {
            self.rendered_node_sizes
                .insert(node_id.clone(), rect.size());
        }
        let category = self
            .schemas
            .get(&node_type)
            .map(|s| s.category.as_str())
            .unwrap_or_default();
        self.paint_node_chrome(ui, rect, &node_id, category);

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
            self.connect_error = Some(tr("Cannot connect a node to itself", self.lang).to_string());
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
            let src_lbl = format!("{src_type:?}");
            let dst_lbl = format!("{dst_type:?}");
            self.connect_error = Some(crate::i18n::tr_fmt(
                "Incompatible port types: {} -> {}",
                self.lang,
                &[&src_lbl, &dst_lbl],
            ));
            return;
        }
        snarl.drop_inputs(to.id);
        snarl.connect(from.id, to.id);
    }

    fn has_graph_menu(&mut self, _pos: Pos2, _snarl: &mut Snarl<UiNode>) -> bool {
        !self.schema_list.is_empty()
    }

    fn show_graph_menu(&mut self, pos: Pos2, ui: &mut Ui, snarl: &mut Snarl<UiNode>) {
        if ui.button(tr("Auto Layout", self.lang)).clicked() {
            self.pending_action = Some(ViewerAction::AutoLayout);
            ui.close();
            return;
        }
        if ui.button(tr("Fit View", self.lang)).clicked() {
            self.pending_action = Some(ViewerAction::FitView);
            ui.close();
            return;
        }
        ui.separator();
        if ui.button(tr("Add Group", self.lang)).clicked() {
            let group = annotations::new_group_at(
                pos,
                self.next_node_seq,
                tr("Group", self.lang).to_string(),
            );
            self.groups.push(group);
            ui.close();
            return;
        }
        if ui.button(tr("Group Selected", self.lang)).clicked() {
            self.pending_action = Some(ViewerAction::GroupSelected);
            ui.close();
            return;
        }
        if let Some(note_schema) = self.schemas.get("anima.Note")
            && ui.button(tr("Add Note", self.lang)).clicked()
        {
            let id = format!("n_{}", *self.next_node_seq);
            *self.next_node_seq += 1;
            snarl.insert_node(pos, new_node_from_schema(note_schema, id));
            ui.close();
            return;
        }
        ui.separator();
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
        let cur_mode = snarl
            .get_node(node)
            .map(|n| n.mode)
            .unwrap_or(NodeMode::Active);
        if ui
            .selectable_label(cur_mode == NodeMode::Active, tr("Active", self.lang))
            .clicked()
        {
            if let Some(n) = snarl.get_node_mut(node) {
                n.mode = NodeMode::Active;
            }
            ui.close();
        }
        if ui
            .selectable_label(
                cur_mode == NodeMode::Bypass,
                tr("Bypass (Ctrl+B)", self.lang),
            )
            .clicked()
        {
            if let Some(n) = snarl.get_node_mut(node) {
                n.mode = if n.mode == NodeMode::Bypass {
                    NodeMode::Active
                } else {
                    NodeMode::Bypass
                };
            }
            ui.close();
        }
        if ui
            .selectable_label(cur_mode == NodeMode::Mute, tr("Mute (Ctrl+M)", self.lang))
            .clicked()
        {
            if let Some(n) = snarl.get_node_mut(node) {
                n.mode = if n.mode == NodeMode::Mute {
                    NodeMode::Active
                } else {
                    NodeMode::Mute
                };
            }
            ui.close();
        }
        ui.separator();
        if ui.button(tr("Duplicate (Ctrl+D)", self.lang)).clicked() {
            self.pending_action = Some(ViewerAction::DuplicateNode(node));
            ui.close();
        }
        if ui.button(tr("Copy (Ctrl+C)", self.lang)).clicked() {
            self.pending_action = Some(ViewerAction::CopyNode(node));
            ui.close();
        }
        ui.separator();
        if ui.button(tr("Delete Node", self.lang)).clicked() {
            snarl.remove_node(node);
            ui.close();
        }
    }
}
