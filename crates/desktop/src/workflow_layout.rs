use std::collections::VecDeque;

use anima_core::{NodeSchema, WidgetConfig, WorkflowGroup};
use egui::emath::TSTransform;
use egui::{
    Area, Color32, CornerRadius, CursorIcon, FontId, Frame, Id, Margin, Order, Painter, Pos2, Rect,
    Sense, Shadow, Stroke, StrokeKind, Ui, Vec2,
};
use egui_remixicon::icons;
use egui_snarl::{NodeId, Snarl};
use foldhash::{HashMap, HashMapExt};

use crate::graph::{NodeRunState, UiNode};
use crate::i18n::{Language, tr};
use crate::theme::{Palette, category_accent, with_alpha};
use crate::widgets;

const LAYOUT_START_X: f32 = 40.0;
const LAYOUT_START_Y: f32 = 40.0;
const LAYOUT_COL_GAP: f32 = 100.0;
const LAYOUT_ROW_GAP: f32 = 48.0;
const FIT_PADDING: f32 = 48.0;
const FIT_MIN_SCALE: f32 = 0.35;
const FIT_MAX_SCALE: f32 = 1.10;
const MINIMAP_MARGIN: f32 = 14.0;
const MINIMAP_BODY_WIDTH: f32 = 208.0;
const MINIMAP_BODY_HEIGHT: f32 = 120.0;

#[derive(Debug, Default)]
pub struct MinimapState {
    pub collapsed: bool,
}

#[derive(Debug, Clone, Copy)]
pub enum MinimapAction {
    None,
    PanToTransform(TSTransform),
    FitView,
    AutoLayout,
}

/// Returns the best-known graph-space size of `node`, preferring its last rendered size
/// and falling back to a schema-aware estimate before the first layout pass.
pub fn estimate_node_size(
    node: &UiNode,
    schemas: &HashMap<String, NodeSchema>,
    rendered_sizes: &HashMap<String, Vec2>,
    user_sizes: &HashMap<String, Vec2>,
) -> Vec2 {
    if let Some(&size) = rendered_sizes.get(&node.id)
        && size.x >= 24.0
        && size.y >= 24.0
    {
        return size;
    }
    let user_w = user_sizes
        .get(&node.id)
        .map(|v| v.x.clamp(widgets::MIN_NODE_WIDTH, widgets::MAX_NODE_WIDTH));
    let extra_h = user_sizes.get(&node.id).map_or(0.0, |v| {
        v.y.clamp(widgets::MIN_EXTRA_HEIGHT, widgets::MAX_EXTRA_HEIGHT)
    });
    let width = user_w.map_or(272.0, |w| (w + 36.0).clamp(220.0, 996.0));
    let Some(schema) = schemas.get(&node.node_type) else {
        return Vec2::new(width, 130.0 + extra_h);
    };
    let mut height = 48.0 + (schema.outputs.len() as f32) * 24.0;
    for input in &schema.inputs {
        height += match input.widget.as_ref() {
            Some(WidgetConfig::MultilineText { .. }) => 96.0,
            Some(_) => 30.0,
            None => 24.0,
        };
    }
    if schema.custom_ui.as_deref() == Some("image_preview") {
        height += 180.0;
    }
    Vec2::new(width, height.max(96.0) + extra_h)
}

/// Computes the combined graph-space bounding box of all nodes and workflow groups.
pub fn compute_graph_bounds(
    snarl: &Snarl<UiNode>,
    groups: &[WorkflowGroup],
    schemas: &HashMap<String, NodeSchema>,
    rendered_sizes: &HashMap<String, Vec2>,
    user_sizes: &HashMap<String, Vec2>,
) -> Option<Rect> {
    let mut bounds: Option<Rect> = None;
    for (_id, pos, node) in snarl.nodes_pos_ids() {
        let size = estimate_node_size(node, schemas, rendered_sizes, user_sizes);
        let rect = Rect::from_min_size(pos, size);
        bounds = Some(bounds.map_or(rect, |b| b.union(rect)));
    }
    for group in groups {
        let rect = Rect::from_min_size(
            Pos2::new(group.x as f32, group.y as f32),
            Vec2::new(group.width as f32, group.height as f32),
        );
        bounds = Some(bounds.map_or(rect, |b| b.union(rect)));
    }
    bounds
}

/// Computes a `TSTransform` that centers `bounds` inside `canvas_rect` with comfortable padding.
pub fn compute_fit_transform(bounds: Rect, canvas_rect: Rect) -> TSTransform {
    let avail = (canvas_rect.size() - Vec2::splat(FIT_PADDING * 2.0)).max(Vec2::splat(64.0));
    let scale_x = avail.x / bounds.width().max(1.0);
    let scale_y = avail.y / bounds.height().max(1.0);
    let scaling = scale_x.min(scale_y).clamp(FIT_MIN_SCALE, FIT_MAX_SCALE);
    let translation = canvas_rect.center().to_vec2() - bounds.center().to_vec2() * scaling;
    TSTransform::new(translation, scaling)
}

/// Computes a `TSTransform` that pans `target_graph_pos` to the center of `canvas_rect`.
pub fn compute_pan_transform(
    target_graph_pos: Pos2,
    canvas_rect: Rect,
    scaling: f32,
) -> TSTransform {
    let s = scaling.clamp(0.15, 2.5);
    let translation = canvas_rect.center().to_vec2() - target_graph_pos.to_vec2() * s;
    TSTransform::new(translation, s)
}

/// Finds a non-overlapping graph position near the current viewport center for newly spawned nodes.
pub fn find_open_node_pos(
    snarl: &Snarl<UiNode>,
    to_global: TSTransform,
    canvas_rect: Rect,
) -> Pos2 {
    let mut candidate = if canvas_rect.width() > 32.0 && canvas_rect.height() > 32.0 {
        to_global.inverse().mul_pos(canvas_rect.center()) - Vec2::new(130.0, 60.0)
    } else {
        Pos2::new(220.0, 220.0)
    };
    let existing: Vec<Pos2> = snarl.nodes_pos_ids().map(|(_, pos, _)| pos).collect();
    for _ in 0..24 {
        let collides = existing
            .iter()
            .any(|p| (p.x - candidate.x).abs() < 48.0 && (p.y - candidate.y).abs() < 36.0);
        if !collides {
            break;
        }
        candidate += Vec2::new(36.0, 36.0);
    }
    candidate
}

fn build_dag_adjacency(
    snarl: &Snarl<UiNode>,
    idx_map: &HashMap<NodeId, usize>,
    count: usize,
) -> (Vec<Vec<usize>>, Vec<Vec<usize>>, Vec<usize>) {
    let mut out_edges: Vec<Vec<usize>> = vec![Vec::new(); count];
    let mut in_edges: Vec<Vec<usize>> = vec![Vec::new(); count];
    let mut in_degree: Vec<usize> = vec![0; count];

    for (out_pin, in_pin) in snarl.wires() {
        let (Some(&u), Some(&v)) = (idx_map.get(&out_pin.node), idx_map.get(&in_pin.node)) else {
            continue;
        };
        if u == v || out_edges[u].contains(&v) {
            continue;
        }
        out_edges[u].push(v);
        in_edges[v].push(u);
        in_degree[v] += 1;
    }
    (out_edges, in_edges, in_degree)
}

fn assign_topological_layers(out_edges: &[Vec<usize>], in_degree: &mut [usize]) -> Vec<usize> {
    let count = in_degree.len();
    let mut queue: VecDeque<usize> = (0..count).filter(|&i| in_degree[i] == 0).collect();
    let mut layer: Vec<usize> = vec![0; count];
    let mut visited = 0usize;

    while let Some(u) = queue.pop_front() {
        visited += 1;
        let next_layer = layer[u] + 1;
        for &v in &out_edges[u] {
            layer[v] = layer[v].max(next_layer);
            in_degree[v] -= 1;
            if in_degree[v] == 0 {
                queue.push_back(v);
            }
        }
    }

    if visited < count {
        let fallback_layer = layer.iter().copied().max().unwrap_or(0) + 1;
        for (i, deg) in in_degree.iter().enumerate() {
            if *deg > 0 {
                layer[i] = fallback_layer;
            }
        }
    }
    layer
}

fn predecessor_barycenter(
    idx: usize,
    col_idx: usize,
    nodes: &[(NodeId, Pos2, Vec2)],
    in_edges: &[Vec<usize>],
    layer: &[usize],
    row_rank: &[f32],
) -> f32 {
    let mut sum = 0.0_f32;
    let mut n = 0usize;
    for &p in &in_edges[idx] {
        if layer[p] < col_idx {
            sum += row_rank[p];
            n += 1;
        }
    }
    if n == 0 {
        nodes[idx].1.y
    } else {
        sum / n as f32
    }
}

fn order_columns_by_barycenter(
    nodes: &[(NodeId, Pos2, Vec2)],
    in_edges: &[Vec<usize>],
    layer: &[usize],
) -> Vec<Vec<usize>> {
    let max_layer = layer.iter().copied().max().unwrap_or(0);
    let mut columns: Vec<Vec<usize>> = vec![Vec::new(); max_layer + 1];
    for (i, &col) in layer.iter().enumerate() {
        columns[col].push(i);
    }

    let mut row_rank: Vec<f32> = vec![0.0; nodes.len()];
    for (col_idx, col_nodes) in columns.iter_mut().enumerate() {
        if col_idx == 0 {
            col_nodes.sort_by(|&a, &b| {
                nodes[a]
                    .1
                    .y
                    .total_cmp(&nodes[b].1.y)
                    .then_with(|| nodes[a].1.x.total_cmp(&nodes[b].1.x))
            });
        } else {
            col_nodes.sort_by(|&a, &b| {
                let ba = predecessor_barycenter(a, col_idx, nodes, in_edges, layer, &row_rank);
                let bb = predecessor_barycenter(b, col_idx, nodes, in_edges, layer, &row_rank);
                ba.total_cmp(&bb)
                    .then_with(|| nodes[a].1.y.total_cmp(&nodes[b].1.y))
            });
        }
        for (rank, &idx) in col_nodes.iter().enumerate() {
            row_rank[idx] = rank as f32;
        }
    }
    columns
}

fn apply_column_positions(
    snarl: &mut Snarl<UiNode>,
    nodes: &[(NodeId, Pos2, Vec2)],
    columns: &[Vec<usize>],
) {
    let col_widths: Vec<f32> = columns
        .iter()
        .map(|col| {
            col.iter()
                .map(|&i| nodes[i].2.x)
                .fold(0.0_f32, f32::max)
                .max(240.0)
        })
        .collect();
    let col_heights: Vec<f32> = columns
        .iter()
        .map(|col| {
            let sum_h: f32 = col.iter().map(|&i| nodes[i].2.y).sum();
            sum_h + (col.len().saturating_sub(1) as f32) * LAYOUT_ROW_GAP
        })
        .collect();
    let max_col_height = col_heights.iter().copied().fold(0.0_f32, f32::max);

    let mut cur_x = LAYOUT_START_X;
    for (col_idx, col_nodes) in columns.iter().enumerate() {
        let mut cur_y = LAYOUT_START_Y + (max_col_height - col_heights[col_idx]) * 0.5;
        for &node_idx in col_nodes {
            let (node_id, _, size) = nodes[node_idx];
            if let Some(info) = snarl.get_node_info_mut(node_id) {
                info.pos = Pos2::new(cur_x.round(), cur_y.round());
            }
            cur_y += size.y + LAYOUT_ROW_GAP;
        }
        if !col_nodes.is_empty() {
            cur_x += col_widths[col_idx] + LAYOUT_COL_GAP;
        }
    }
}

/// Automatically lays out all nodes in `snarl` using topological layering (longest path)
/// and predecessor-barycenter vertical ordering to prevent overlap and reduce wire crossings.
pub fn auto_layout_snarl(
    snarl: &mut Snarl<UiNode>,
    schemas: &HashMap<String, NodeSchema>,
    rendered_sizes: &HashMap<String, Vec2>,
    user_sizes: &HashMap<String, Vec2>,
) -> usize {
    let nodes: Vec<(NodeId, Pos2, Vec2)> = snarl
        .nodes_pos_ids()
        .map(|(id, pos, node)| {
            let size = estimate_node_size(node, schemas, rendered_sizes, user_sizes);
            (id, pos, size)
        })
        .collect();
    let count = nodes.len();
    if count == 0 {
        return 0;
    }

    let mut idx_map: HashMap<NodeId, usize> = HashMap::with_capacity(count);
    for (idx, (id, _, _)) in nodes.iter().enumerate() {
        idx_map.insert(*id, idx);
    }

    let (out_edges, in_edges, mut in_degree) = build_dag_adjacency(snarl, &idx_map, count);
    let layer = assign_topological_layers(&out_edges, &mut in_degree);
    let columns = order_columns_by_barycenter(&nodes, &in_edges, &layer);
    apply_column_positions(snarl, &nodes, &columns);
    count
}

struct MinimapProjection {
    world_min: Pos2,
    origin: Pos2,
    scale: f32,
}

impl MinimapProjection {
    fn new(world: Rect, inner: Rect) -> Self {
        let scale =
            (inner.width() / world.width().max(1.0)).min(inner.height() / world.height().max(1.0));
        let world_size_px = world.size() * scale;
        let origin = inner.min + (inner.size() - world_size_px) * 0.5;
        Self {
            world_min: world.min,
            origin,
            scale,
        }
    }

    fn to_map(&self, pt: Pos2) -> Pos2 {
        Pos2::new(
            self.origin.x + (pt.x - self.world_min.x) * self.scale,
            self.origin.y + (pt.y - self.world_min.y) * self.scale,
        )
    }

    fn rect_to_map(&self, r: Rect) -> Rect {
        Rect::from_min_max(self.to_map(r.min), self.to_map(r.max))
    }

    fn to_graph(&self, map_pt: Pos2) -> Pos2 {
        let inv = 1.0 / self.scale.max(1e-5);
        Pos2::new(
            self.world_min.x + (map_pt.x - self.origin.x) * inv,
            self.world_min.y + (map_pt.y - self.origin.y) * inv,
        )
    }
}

fn render_minimap_header(
    ui: &mut Ui,
    scaling: f32,
    state: &mut MinimapState,
    p: &Palette,
    lang: Language,
) -> MinimapAction {
    let mut action = MinimapAction::None;
    ui.horizontal(|ui| {
        let zoom_pct = (scaling * 100.0).round() as i32;
        ui.label(
            egui::RichText::new(format!("{} {zoom_pct}%", icons::MAP_2_LINE))
                .size(11.0)
                .color(p.text_secondary),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            let toggle_icon = if state.collapsed {
                icons::ARROW_UP_S_LINE
            } else {
                icons::ARROW_DOWN_S_LINE
            };
            if ui
                .small_button(toggle_icon)
                .on_hover_text(tr("Minimap", lang))
                .clicked()
            {
                state.collapsed = !state.collapsed;
            }
            if ui
                .small_button(icons::FOCUS_3_LINE)
                .on_hover_text(tr("Fit View", lang))
                .clicked()
            {
                action = MinimapAction::FitView;
            }
            if ui
                .small_button(icons::LAYOUT_MASONRY_LINE)
                .on_hover_text(tr("Auto Layout", lang))
                .clicked()
            {
                action = MinimapAction::AutoLayout;
            }
        });
    });
    action
}

#[allow(clippy::too_many_arguments)]
fn paint_minimap_scene(
    painter: &Painter,
    proj: &MinimapProjection,
    snarl: &Snarl<UiNode>,
    groups: &[WorkflowGroup],
    schemas: &HashMap<String, NodeSchema>,
    run_states: &HashMap<String, NodeRunState>,
    rendered_sizes: &HashMap<String, Vec2>,
    user_sizes: &HashMap<String, Vec2>,
    p: &Palette,
    dark_mode: bool,
) {
    for group in groups {
        let gr = Rect::from_min_size(
            Pos2::new(group.x as f32, group.y as f32),
            Vec2::new(group.width as f32, group.height as f32),
        );
        let [r, g, b] = group.color;
        painter.rect_filled(
            proj.rect_to_map(gr),
            CornerRadius::same(2),
            Color32::from_rgba_unmultiplied(r, g, b, 42),
        );
    }

    let mut node_rects: HashMap<NodeId, Rect> = HashMap::new();
    for (id, pos, node) in snarl.nodes_pos_ids() {
        let size = estimate_node_size(node, schemas, rendered_sizes, user_sizes);
        node_rects.insert(id, Rect::from_min_size(pos, size));
    }

    let wire_stroke = Stroke::new(1.0, with_alpha(p.text_muted, 115));
    for (out_pin, in_pin) in snarl.wires() {
        if let (Some(src), Some(dst)) =
            (node_rects.get(&out_pin.node), node_rects.get(&in_pin.node))
        {
            let a = proj.to_map(Pos2::new(src.right(), src.center().y));
            let b = proj.to_map(Pos2::new(dst.left(), dst.center().y));
            painter.line_segment([a, b], wire_stroke);
        }
    }

    for (id, _pos, node) in snarl.nodes_pos_ids() {
        let Some(&nr) = node_rects.get(&id) else {
            continue;
        };
        let mapped = proj.rect_to_map(nr);
        let vis = Rect::from_min_size(mapped.min, mapped.size().max(Vec2::new(4.0, 3.0)));
        let cat = schemas
            .get(&node.node_type)
            .map(|s| s.category.as_str())
            .unwrap_or_default();
        let fill = match run_states.get(&node.id).copied() {
            Some(NodeRunState::Running) => p.running,
            Some(NodeRunState::Error) => p.error,
            _ => with_alpha(category_accent(cat, dark_mode), 215),
        };
        painter.rect_filled(vis, CornerRadius::same(2), fill);
    }
}

#[allow(clippy::too_many_arguments)]
fn render_minimap_body(
    ui: &mut Ui,
    canvas_rect: Rect,
    snarl: &Snarl<UiNode>,
    groups: &[WorkflowGroup],
    schemas: &HashMap<String, NodeSchema>,
    run_states: &HashMap<String, NodeRunState>,
    rendered_sizes: &HashMap<String, Vec2>,
    user_sizes: &HashMap<String, Vec2>,
    to_global: TSTransform,
    p: &Palette,
    dark_mode: bool,
    lang: Language,
) -> MinimapAction {
    let (map_rect, resp) = ui.allocate_exact_size(
        Vec2::new(MINIMAP_BODY_WIDTH, MINIMAP_BODY_HEIGHT),
        Sense::click_and_drag(),
    );
    let resp = resp.on_hover_cursor(CursorIcon::PointingHand);
    let painter = ui.painter_at(map_rect);
    painter.rect_filled(
        map_rect,
        CornerRadius::same(6),
        with_alpha(p.canvas_bg, if dark_mode { 220 } else { 235 }),
    );
    painter.rect_stroke(
        map_rect,
        CornerRadius::same(6),
        Stroke::new(1.0, with_alpha(p.border_subtle, 160)),
        StrokeKind::Inside,
    );

    let viewport_graph = to_global.inverse().mul_rect(canvas_rect);
    let graph_bounds = compute_graph_bounds(snarl, groups, schemas, rendered_sizes, user_sizes);
    let raw_world = graph_bounds.map_or(viewport_graph, |b| b.union(viewport_graph));
    let world = raw_world.expand2((raw_world.size() * 0.12).max(Vec2::splat(80.0)));
    let proj = MinimapProjection::new(world, map_rect.shrink(6.0));

    paint_minimap_scene(
        &painter,
        &proj,
        snarl,
        groups,
        schemas,
        run_states,
        rendered_sizes,
        user_sizes,
        p,
        dark_mode,
    );

    let vp_map = proj.rect_to_map(viewport_graph).intersect(map_rect);
    if vp_map.is_positive() {
        painter.rect_filled(
            vp_map,
            CornerRadius::same(2),
            with_alpha(p.accent, if dark_mode { 28 } else { 22 }),
        );
        painter.rect_stroke(
            vp_map,
            CornerRadius::same(2),
            Stroke::new(1.4, p.accent),
            StrokeKind::Inside,
        );
    }
    if graph_bounds.is_none() {
        painter.text(
            map_rect.center(),
            egui::Align2::CENTER_CENTER,
            tr("Empty", lang),
            FontId::proportional(11.0),
            p.text_muted,
        );
    }

    if (resp.clicked() || resp.dragged())
        && let Some(pointer) = resp.interact_pointer_pos()
    {
        return MinimapAction::PanToTransform(compute_pan_transform(
            proj.to_graph(pointer),
            canvas_rect,
            to_global.scaling,
        ));
    }
    MinimapAction::None
}

#[allow(clippy::too_many_arguments)]
pub fn render_minimap(
    ui: &mut Ui,
    canvas_rect: Rect,
    snarl: &Snarl<UiNode>,
    groups: &[WorkflowGroup],
    schemas: &HashMap<String, NodeSchema>,
    run_states: &HashMap<String, NodeRunState>,
    rendered_sizes: &HashMap<String, Vec2>,
    user_sizes: &HashMap<String, Vec2>,
    to_global: TSTransform,
    state: &mut MinimapState,
    lang: Language,
) -> MinimapAction {
    if canvas_rect.width() < 260.0 || canvas_rect.height() < 180.0 {
        return MinimapAction::None;
    }

    let p = Palette::from_ui(ui);
    let dark_mode = ui.visuals().dark_mode;
    let card_width = if state.collapsed {
        166.0
    } else {
        MINIMAP_BODY_WIDTH + 16.0
    };
    let card_height = if state.collapsed {
        32.0
    } else {
        MINIMAP_BODY_HEIGHT + 44.0
    };
    let anchor = Pos2::new(
        canvas_rect.right() - card_width - MINIMAP_MARGIN,
        canvas_rect.bottom() - card_height - MINIMAP_MARGIN,
    );

    let mut action = MinimapAction::None;
    Area::new(Id::unique("workflow-minimap-overlay"))
        .order(Order::Foreground)
        .fixed_pos(anchor)
        .interactable(true)
        .show(ui.ctx(), |ui| {
            Frame::new()
                .fill(with_alpha(
                    p.surface_elevated,
                    if dark_mode { 232 } else { 240 },
                ))
                .stroke(Stroke::new(1.0, p.border_subtle))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::symmetric(8, 6))
                .shadow(Shadow {
                    offset: [0, 4],
                    blur: 14,
                    spread: 0,
                    color: Color32::from_black_alpha(if dark_mode { 88 } else { 28 }),
                })
                .show(ui, |ui| {
                    ui.set_width(card_width - 16.0);
                    action = render_minimap_header(ui, to_global.scaling, state, &p, lang);
                    if !state.collapsed {
                        ui.add_space(4.0);
                        let body_action = render_minimap_body(
                            ui,
                            canvas_rect,
                            snarl,
                            groups,
                            schemas,
                            run_states,
                            rendered_sizes,
                            user_sizes,
                            to_global,
                            &p,
                            dark_mode,
                            lang,
                        );
                        if !matches!(body_action, MinimapAction::None) {
                            action = body_action;
                        }
                    }
                });
        });
    action
}

#[cfg(test)]
mod tests {
    use super::*;
    use anima_core::NodeMode;
    use egui_snarl::{InPinId, OutPinId};

    fn dummy_node(id: &str) -> UiNode {
        UiNode {
            id: id.to_string(),
            node_type: "test.Node".to_string(),
            title: None,
            params: std::collections::HashMap::new(),
            mode: NodeMode::Active,
        }
    }

    #[test]
    fn auto_layout_separates_overlapping_nodes_by_topology() {
        let mut snarl = Snarl::new();
        let a = snarl.insert_node(Pos2::ZERO, dummy_node("a"));
        let b = snarl.insert_node(Pos2::ZERO, dummy_node("b"));
        let c = snarl.insert_node(Pos2::ZERO, dummy_node("c"));
        let d = snarl.insert_node(Pos2::ZERO, dummy_node("d"));
        snarl.connect(
            OutPinId { node: a, output: 0 },
            InPinId { node: c, input: 0 },
        );
        snarl.connect(
            OutPinId { node: b, output: 0 },
            InPinId { node: c, input: 1 },
        );
        snarl.connect(
            OutPinId { node: c, output: 0 },
            InPinId { node: d, input: 0 },
        );

        let schemas = HashMap::new();
        let rendered = HashMap::new();
        let user_sizes = HashMap::new();
        let laid_out = auto_layout_snarl(&mut snarl, &schemas, &rendered, &user_sizes);
        assert_eq!(laid_out, 4);

        let pa = snarl.get_node_info(a).unwrap().pos;
        let pb = snarl.get_node_info(b).unwrap().pos;
        let pc = snarl.get_node_info(c).unwrap().pos;
        let pd = snarl.get_node_info(d).unwrap().pos;

        assert!((pa.x - pb.x).abs() < 1e-3);
        assert!(pc.x > pa.x + 250.0);
        assert!(pd.x > pc.x + 250.0);
        assert!((pa.y - pb.y).abs() >= 130.0);
    }

    #[test]
    fn compute_fit_transform_centers_graph_in_canvas() {
        let bounds = Rect::from_min_max(Pos2::new(40.0, 20.0), Pos2::new(1640.0, 720.0));
        let canvas = Rect::from_min_size(Pos2::new(100.0, 50.0), Vec2::new(1200.0, 700.0));
        let tf = compute_fit_transform(bounds, canvas);
        let mapped_center = tf.mul_pos(bounds.center());
        assert!((mapped_center.x - canvas.center().x).abs() < 1e-2);
        assert!((mapped_center.y - canvas.center().y).abs() < 1e-2);
        assert!(tf.scaling >= FIT_MIN_SCALE && tf.scaling <= FIT_MAX_SCALE);
    }

    #[test]
    fn find_open_node_pos_avoids_existing_stack() {
        let mut snarl = Snarl::new();
        let canvas = Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 600.0));
        let first = find_open_node_pos(&snarl, TSTransform::IDENTITY, canvas);
        snarl.insert_node(first, dummy_node("n1"));
        let second = find_open_node_pos(&snarl, TSTransform::IDENTITY, canvas);
        assert!((second.x - first.x).abs() >= 30.0 || (second.y - first.y).abs() >= 30.0);
    }
}
