use anima_core::{NodeMode, NodeSchema, WorkflowGroup};
use egui::emath::TSTransform;
use egui::{
    Align2, Color32, Context, CornerRadius, CursorIcon, FontId, Key, Modifiers, Painter, Pos2,
    Rect, Sense, Stroke, StrokeKind, Ui, Vec2,
};
use egui_snarl::ui::get_selected_nodes;
use egui_snarl::{NodeId, Snarl};
use foldhash::HashMap;

use crate::graph::{UiNode, workflow_to_snarl};
use crate::history::{HistoryStack, NodeClipboard, duplicate_nodes};
use crate::i18n::{Language, tr, tr_fmt};

#[derive(Clone)]
pub enum ViewerAction {
    CopyNode(NodeId),
    DuplicateNode(NodeId),
    GroupSelected,
    AutoLayout,
    FitView,
    OpenPreviewLightbox(String, egui::TextureHandle),
}

pub const GROUP_COLOR_PRESETS: [[u8; 3]; 6] = [
    [0x4f, 0x6d, 0x9a], // Slate Blue
    [0x2d, 0x8a, 0x68], // Emerald
    [0xb0, 0x7d, 0x2b], // Amber
    [0x7c, 0x5c, 0xb8], // Violet
    [0xb5, 0x4b, 0x63], // Rose
    [0x2f, 0x85, 0x9a], // Cyan
];

const GROUP_HEADER_HEIGHT: f32 = 28.0;
const GROUP_MIN_WIDTH: f32 = 160.0;
const GROUP_MIN_HEIGHT: f32 = 100.0;
const GROUP_RESIZE_HANDLE: f32 = 16.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlobalShortcut {
    RunWorkflow,
    SaveWorkflow,
    ToggleSidebar,
}

const GLOBAL_SHORTCUT_BINDINGS: [(Modifiers, Key, GlobalShortcut); 3] = [
    (Modifiers::COMMAND, Key::Enter, GlobalShortcut::RunWorkflow),
    (Modifiers::COMMAND, Key::S, GlobalShortcut::SaveWorkflow),
    (
        Modifiers::COMMAND,
        Key::Backslash,
        GlobalShortcut::ToggleSidebar,
    ),
];

pub fn poll_global_shortcut(ctx: &Context) -> Option<GlobalShortcut> {
    ctx.input_mut(|i| {
        for (mods, key, action) in GLOBAL_SHORTCUT_BINDINGS {
            if i.modifiers == mods && i.consume_key(mods, key) {
                return Some(action);
            }
        }
        None
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShortcutAction {
    Undo,
    Redo,
    Copy,
    Paste,
    Duplicate,
    ToggleBypass,
    ToggleMute,
    GroupSelected,
    DeleteSelected,
    AutoLayout,
    FitView,
}

const SHORTCUT_BINDINGS: [(Modifiers, Key, ShortcutAction); 14] = [
    (
        Modifiers::COMMAND.plus(Modifiers::SHIFT),
        Key::Z,
        ShortcutAction::Redo,
    ),
    (
        Modifiers::COMMAND.plus(Modifiers::SHIFT),
        Key::L,
        ShortcutAction::AutoLayout,
    ),
    (Modifiers::COMMAND, Key::Z, ShortcutAction::Undo),
    (Modifiers::COMMAND, Key::Y, ShortcutAction::Redo),
    (Modifiers::COMMAND, Key::C, ShortcutAction::Copy),
    (Modifiers::COMMAND, Key::V, ShortcutAction::Paste),
    (Modifiers::COMMAND, Key::D, ShortcutAction::Duplicate),
    (Modifiers::COMMAND, Key::B, ShortcutAction::ToggleBypass),
    (Modifiers::COMMAND, Key::M, ShortcutAction::ToggleMute),
    (Modifiers::COMMAND, Key::G, ShortcutAction::GroupSelected),
    (Modifiers::COMMAND, Key::Num0, ShortcutAction::FitView),
    (Modifiers::NONE, Key::F, ShortcutAction::FitView),
    (Modifiers::NONE, Key::Delete, ShortcutAction::DeleteSelected),
    (
        Modifiers::NONE,
        Key::Backspace,
        ShortcutAction::DeleteSelected,
    ),
];

pub fn poll_workflow_shortcut(ctx: &Context) -> Option<ShortcutAction> {
    if ctx.egui_wants_keyboard_input() {
        return None;
    }
    ctx.input_mut(|i| {
        for (mods, key, action) in SHORTCUT_BINDINGS {
            if i.modifiers == mods && i.consume_key(mods, key) {
                return Some(action);
            }
        }
        None
    })
}

pub struct EditorActionCtx<'a> {
    pub snarl: &'a mut Snarl<UiNode>,
    pub groups: &'a mut Vec<WorkflowGroup>,
    pub history: &'a mut HistoryStack,
    pub clipboard: &'a mut NodeClipboard,
    pub schema_map: &'a HashMap<String, NodeSchema>,
    pub next_node_seq: &'a mut u64,
    pub status_text: &'a mut String,
    pub lang: Language,
}

pub fn apply_undo(ctx: &mut EditorActionCtx<'_>) {
    if let Some(wf) = ctx.history.undo() {
        *ctx.snarl = workflow_to_snarl(&wf, ctx.schema_map);
        *ctx.groups = wf.groups;
        *ctx.status_text = tr("Undone", ctx.lang).to_string();
    }
}

pub fn apply_redo(ctx: &mut EditorActionCtx<'_>) {
    if let Some(wf) = ctx.history.redo() {
        *ctx.snarl = workflow_to_snarl(&wf, ctx.schema_map);
        *ctx.groups = wf.groups;
        *ctx.status_text = tr("Redone", ctx.lang).to_string();
    }
}

pub fn execute_shortcut(egui_ctx: &Context, action: ShortcutAction, ed: &mut EditorActionCtx<'_>) {
    let selected = get_selected_nodes(egui::Id::unique("anima-snarl"), egui_ctx);
    match action {
        ShortcutAction::Undo => apply_undo(ed),
        ShortcutAction::Redo => apply_redo(ed),
        ShortcutAction::Copy => {
            let n = ed.clipboard.copy_nodes(ed.snarl, &selected);
            if n > 0 {
                *ed.status_text = tr_fmt("Copied {} node(s)", ed.lang, &[&n]);
            }
        }
        ShortcutAction::Paste => {
            let pasted = ed.clipboard.paste_into(ed.snarl, ed.next_node_seq);
            if !pasted.is_empty() {
                *ed.status_text = tr_fmt("Pasted {} node(s)", ed.lang, &[&pasted.len()]);
            }
        }
        ShortcutAction::Duplicate => {
            let dup = duplicate_nodes(ed.snarl, &selected, ed.next_node_seq);
            if !dup.is_empty() {
                *ed.status_text = tr_fmt("Duplicated {} node(s)", ed.lang, &[&dup.len()]);
            }
        }
        ShortcutAction::ToggleBypass => {
            toggle_nodes_mode(ed.snarl, &selected, NodeMode::Bypass);
        }
        ShortcutAction::ToggleMute => {
            toggle_nodes_mode(ed.snarl, &selected, NodeMode::Mute);
        }
        ShortcutAction::GroupSelected => {
            if let Some(group) = create_group_around_nodes(
                ed.snarl,
                &selected,
                ed.next_node_seq,
                tr("Group", ed.lang).to_string(),
            ) {
                ed.groups.push(group);
            }
        }
        ShortcutAction::DeleteSelected => {
            for id in selected {
                ed.snarl.remove_node(id);
            }
        }
        ShortcutAction::AutoLayout | ShortcutAction::FitView => {}
    }
}

pub fn execute_viewer_action(
    egui_ctx: &Context,
    action: ViewerAction,
    ed: &mut EditorActionCtx<'_>,
) {
    match action {
        ViewerAction::CopyNode(id) => {
            let n = ed.clipboard.copy_nodes(ed.snarl, &[id]);
            if n > 0 {
                *ed.status_text = tr_fmt("Copied {} node(s)", ed.lang, &[&n]);
            }
        }
        ViewerAction::DuplicateNode(id) => {
            duplicate_nodes(ed.snarl, &[id], ed.next_node_seq);
        }
        ViewerAction::GroupSelected => {
            execute_shortcut(egui_ctx, ShortcutAction::GroupSelected, ed);
        }
        ViewerAction::AutoLayout
        | ViewerAction::FitView
        | ViewerAction::OpenPreviewLightbox(_, _) => {}
    }
}

pub fn new_group_at(pos: Pos2, next_seq: &mut u64, title: String) -> WorkflowGroup {
    let id = format!("g_{}", *next_seq);
    *next_seq += 1;
    WorkflowGroup {
        id,
        title,
        x: f64::from(pos.x),
        y: f64::from(pos.y),
        width: 380.0,
        height: 260.0,
        color: GROUP_COLOR_PRESETS[0],
    }
}

pub fn create_group_around_nodes(
    snarl: &Snarl<UiNode>,
    selected: &[NodeId],
    next_seq: &mut u64,
    title: String,
) -> Option<WorkflowGroup> {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut found = false;

    for &node_id in selected {
        if let Some(info) = snarl.get_node_info(node_id) {
            found = true;
            min_x = min_x.min(info.pos.x);
            min_y = min_y.min(info.pos.y);
            max_x = max_x.max(info.pos.x + 260.0);
            max_y = max_y.max(info.pos.y + 180.0);
        }
    }
    if !found {
        return None;
    }

    let id = format!("g_{}", *next_seq);
    *next_seq += 1;
    let pad_x = 28.0;
    let pad_top = 48.0;
    let pad_bottom = 28.0;
    Some(WorkflowGroup {
        id,
        title,
        x: f64::from(min_x - pad_x),
        y: f64::from(min_y - pad_top),
        width: f64::from((max_x - min_x + pad_x * 2.0).max(GROUP_MIN_WIDTH)),
        height: f64::from((max_y - min_y + pad_top + pad_bottom).max(GROUP_MIN_HEIGHT)),
        color: GROUP_COLOR_PRESETS[0],
    })
}

fn group_graph_rect(g: &WorkflowGroup) -> Rect {
    Rect::from_min_size(
        Pos2::new(g.x as f32, g.y as f32),
        Vec2::new(g.width as f32, g.height as f32),
    )
}

/// Paint all visual workflow groups behind nodes/wires inside `SnarlViewer::draw_background`.
pub fn paint_groups_background(
    groups: &[WorkflowGroup],
    to_global: TSTransform,
    viewport: &Rect,
    dark_mode: bool,
    painter: &Painter,
) {
    let scale = to_global.scaling.max(0.1);
    for group in groups {
        let screen_rect = to_global.mul_rect(group_graph_rect(group));
        if !screen_rect.intersects(*viewport) {
            continue;
        }
        paint_single_group(group, screen_rect, scale, dark_mode, painter);
    }
}

fn paint_single_group(
    group: &WorkflowGroup,
    screen_rect: Rect,
    scale: f32,
    dark_mode: bool,
    painter: &Painter,
) {
    let [r, g, b] = group.color;
    let fill_alpha = if dark_mode { 36 } else { 28 };
    let hdr_alpha = if dark_mode { 84 } else { 64 };
    let border_alpha = if dark_mode { 165 } else { 150 };

    let rounding = CornerRadius::same((10.0 * scale).clamp(4.0, 14.0) as u8);
    painter.rect_filled(
        screen_rect,
        rounding,
        Color32::from_rgba_unmultiplied(r, g, b, fill_alpha),
    );

    let hdr_h = (GROUP_HEADER_HEIGHT * scale).min(screen_rect.height());
    let hdr_rect = Rect::from_min_size(screen_rect.min, Vec2::new(screen_rect.width(), hdr_h));
    let hdr_rounding = CornerRadius {
        nw: rounding.nw,
        ne: rounding.ne,
        sw: 0,
        se: 0,
    };
    painter.rect_filled(
        hdr_rect,
        hdr_rounding,
        Color32::from_rgba_unmultiplied(r, g, b, hdr_alpha),
    );
    painter.rect_stroke(
        screen_rect,
        rounding,
        Stroke::new(
            (1.5 * scale).clamp(1.0, 2.5),
            Color32::from_rgba_unmultiplied(r, g, b, border_alpha),
        ),
        StrokeKind::Inside,
    );

    let font_size = (13.0 * scale).clamp(8.0, 22.0);
    let text_col = if dark_mode {
        Color32::from_rgb(0xf1, 0xf5, 0xf9)
    } else {
        Color32::from_rgb(0x1e, 0x29, 0x3b)
    };
    painter.text(
        Pos2::new(hdr_rect.left() + 10.0 * scale, hdr_rect.center().y),
        Align2::LEFT_CENTER,
        &group.title,
        FontId::proportional(font_size),
        text_col,
    );

    let br = screen_rect.right_bottom();
    let grip_col = Color32::from_rgba_unmultiplied(r, g, b, 190);
    let stroke = Stroke::new((1.3 * scale).clamp(1.0, 2.0), grip_col);
    painter.line_segment(
        [
            br + Vec2::new(-10.0 * scale, -3.5 * scale),
            br + Vec2::new(-3.5 * scale, -10.0 * scale),
        ],
        stroke,
    );
    painter.line_segment(
        [
            br + Vec2::new(-6.0 * scale, -3.5 * scale),
            br + Vec2::new(-3.5 * scale, -6.0 * scale),
        ],
        stroke,
    );
}

/// Handle dragging group headers (moving contained nodes together), resizing corners,
/// and right-click context menus (rename, color picker, delete).
pub fn interact_groups_overlay(
    ui: &mut Ui,
    groups: &mut Vec<WorkflowGroup>,
    snarl: &mut Snarl<UiNode>,
    to_global: TSTransform,
    viewport: Rect,
    lang: Language,
) {
    let scale = to_global.scaling.max(0.1);
    let mut delete_idx: Option<usize> = None;

    for (idx, group) in groups.iter_mut().enumerate() {
        let graph_rect = group_graph_rect(group);
        let screen_rect = to_global.mul_rect(graph_rect);
        if !screen_rect.intersects(viewport) {
            continue;
        }
        if interact_group_header(
            ui,
            group,
            graph_rect,
            screen_rect,
            scale,
            viewport,
            snarl,
            lang,
        ) {
            delete_idx = Some(idx);
        }
        interact_group_resize(ui, group, screen_rect, scale, viewport);
    }

    if let Some(idx) = delete_idx {
        groups.remove(idx);
    }
}

#[allow(clippy::too_many_arguments)]
fn interact_group_header(
    ui: &mut Ui,
    group: &mut WorkflowGroup,
    graph_rect: Rect,
    screen_rect: Rect,
    scale: f32,
    viewport: Rect,
    snarl: &mut Snarl<UiNode>,
    lang: Language,
) -> bool {
    let hdr_h = (GROUP_HEADER_HEIGHT * scale).min(screen_rect.height());
    let hdr_rect = Rect::from_min_size(screen_rect.min, Vec2::new(screen_rect.width(), hdr_h))
        .intersect(viewport);
    if hdr_rect.width() <= 2.0 || hdr_rect.height() <= 2.0 {
        return false;
    }
    let hdr_resp = ui
        .interact(
            hdr_rect,
            ui.make_persistent_id(("wf-group-hdr", &group.id)),
            Sense::click_and_drag(),
        )
        .on_hover_cursor(CursorIcon::Grab);

    if hdr_resp.dragged() {
        let delta_graph = hdr_resp.drag_delta() / scale;
        if delta_graph != Vec2::ZERO {
            move_nodes_inside_rect(snarl, graph_rect, delta_graph);
            group.x += f64::from(delta_graph.x);
            group.y += f64::from(delta_graph.y);
        }
    }

    let mut delete_requested = false;
    hdr_resp.context_menu(|ui| {
        delete_requested = render_group_context_menu(ui, group, lang);
    });
    delete_requested
}

fn render_group_context_menu(ui: &mut Ui, group: &mut WorkflowGroup, lang: Language) -> bool {
    ui.label(tr("Group Title", lang));
    ui.add(egui::TextEdit::singleline(&mut group.title).desired_width(170.0));
    ui.add_space(4.0);
    ui.label(tr("Color", lang));
    ui.horizontal(|ui| {
        for preset in GROUP_COLOR_PRESETS {
            let col = Color32::from_rgb(preset[0], preset[1], preset[2]);
            let (r, resp) = ui.allocate_exact_size(Vec2::splat(18.0), Sense::click());
            ui.painter().circle_filled(r.center(), 7.5, col);
            if group.color == preset {
                ui.painter()
                    .circle_stroke(r.center(), 8.5, Stroke::new(1.5, Color32::WHITE));
            }
            if resp.clicked() {
                group.color = preset;
            }
        }
    });
    ui.separator();
    if ui.button(tr("Delete Group", lang)).clicked() {
        ui.close();
        return true;
    }
    false
}

fn interact_group_resize(
    ui: &mut Ui,
    group: &mut WorkflowGroup,
    screen_rect: Rect,
    scale: f32,
    viewport: Rect,
) {
    let grip_sz = (GROUP_RESIZE_HANDLE * scale).clamp(10.0, 22.0);
    let resize_rect = Rect::from_min_max(
        screen_rect.right_bottom() - Vec2::splat(grip_sz),
        screen_rect.right_bottom(),
    )
    .intersect(viewport);
    if resize_rect.width() <= 2.0 || resize_rect.height() <= 2.0 {
        return;
    }
    let resize_resp = ui
        .interact(
            resize_rect,
            ui.make_persistent_id(("wf-group-resize", &group.id)),
            Sense::drag(),
        )
        .on_hover_cursor(CursorIcon::ResizeNwSe);
    if resize_resp.dragged() {
        let delta_graph = resize_resp.drag_delta() / scale;
        group.width = (group.width + f64::from(delta_graph.x)).max(f64::from(GROUP_MIN_WIDTH));
        group.height = (group.height + f64::from(delta_graph.y)).max(f64::from(GROUP_MIN_HEIGHT));
    }
}

fn move_nodes_inside_rect(snarl: &mut Snarl<UiNode>, rect: Rect, delta: Vec2) {
    let ids: Vec<NodeId> = snarl
        .nodes_pos_ids()
        .filter(|(_, pos, _)| rect.contains(*pos))
        .map(|(id, _, _)| id)
        .collect();
    for id in ids {
        if let Some(info) = snarl.get_node_info_mut(id) {
            info.pos += delta;
        }
    }
}

/// Toggle `target_mode` (`Bypass` or `Mute`) across all `selected` nodes.
pub fn toggle_nodes_mode(snarl: &mut Snarl<UiNode>, selected: &[NodeId], target: NodeMode) -> bool {
    if selected.is_empty() {
        return false;
    }
    let all_in_target = selected
        .iter()
        .all(|&id| snarl.get_node(id).is_some_and(|n| n.mode == target));
    let next = if all_in_target {
        NodeMode::Active
    } else {
        target
    };
    let mut changed = false;
    for &id in selected {
        if let Some(node) = snarl.get_node_mut(id)
            && node.mode != next
        {
            node.mode = next;
            changed = true;
        }
    }
    changed
}
