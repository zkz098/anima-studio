use std::collections::{HashMap, HashSet};

use anima_core::WorkflowGraph;
use egui::{Pos2, Vec2};
use egui_snarl::{InPinId, NodeId, OutPinId, Snarl};

use crate::graph::UiNode;

const MAX_HISTORY_ENTRIES: usize = 64;
const PASTE_OFFSET_STEP: f32 = 36.0;

#[derive(Debug, Clone)]
pub struct HistoryStack {
    entries: Vec<WorkflowGraph>,
    cursor: usize,
}

impl HistoryStack {
    pub fn new(initial: WorkflowGraph) -> Self {
        Self {
            entries: vec![initial],
            cursor: 0,
        }
    }

    pub fn reset(&mut self, initial: WorkflowGraph) {
        self.entries.clear();
        self.entries.push(initial);
        self.cursor = 0;
    }

    pub fn can_undo(&self) -> bool {
        self.cursor > 0
    }

    pub fn can_redo(&self) -> bool {
        self.cursor + 1 < self.entries.len()
    }

    pub fn current(&self) -> Option<&WorkflowGraph> {
        self.entries.get(self.cursor)
    }

    /// Record `snapshot` if it differs from the current cursor state.
    pub fn push_if_changed(&mut self, snapshot: WorkflowGraph) -> bool {
        if self.entries.get(self.cursor) == Some(&snapshot) {
            return false;
        }
        self.entries.truncate(self.cursor + 1);
        self.entries.push(snapshot);
        if self.entries.len() > MAX_HISTORY_ENTRIES {
            let overflow = self.entries.len() - MAX_HISTORY_ENTRIES;
            self.entries.drain(0..overflow);
        }
        self.cursor = self.entries.len().saturating_sub(1);
        true
    }

    pub fn undo(&mut self) -> Option<WorkflowGraph> {
        if !self.can_undo() {
            return None;
        }
        self.cursor -= 1;
        self.entries.get(self.cursor).cloned()
    }

    pub fn redo(&mut self) -> Option<WorkflowGraph> {
        if !self.can_redo() {
            return None;
        }
        self.cursor += 1;
        self.entries.get(self.cursor).cloned()
    }
}

#[derive(Debug, Clone, Default)]
pub struct NodeClipboard {
    nodes: Vec<(Pos2, UiNode)>,
    /// Internal edges as `(from_idx, out_pin, to_idx, in_pin)`.
    edges: Vec<(usize, usize, usize, usize)>,
    paste_count: u32,
}

impl NodeClipboard {
    /// Copy `selected` nodes and all internal wires between them from `snarl`.
    pub fn copy_nodes(&mut self, snarl: &Snarl<UiNode>, selected: &[NodeId]) -> usize {
        if selected.is_empty() {
            return 0;
        }
        let mut nodes = Vec::new();
        let mut id_to_idx: HashMap<NodeId, usize> = HashMap::new();
        for &node_id in selected {
            if let Some(info) = snarl.get_node_info(node_id) {
                let idx = nodes.len();
                nodes.push((info.pos, info.value.clone()));
                id_to_idx.insert(node_id, idx);
            }
        }
        if nodes.is_empty() {
            return 0;
        }
        let mut edges = Vec::new();
        for (out_pin, in_pin) in snarl.wires() {
            if let (Some(&from_idx), Some(&to_idx)) =
                (id_to_idx.get(&out_pin.node), id_to_idx.get(&in_pin.node))
            {
                edges.push((from_idx, out_pin.output, to_idx, in_pin.input));
            }
        }
        self.nodes = nodes;
        self.edges = edges;
        self.paste_count = 0;
        self.nodes.len()
    }

    /// Paste clipboard contents into `snarl` with fresh IDs and staggered offset.
    pub fn paste_into(&mut self, snarl: &mut Snarl<UiNode>, next_seq: &mut u64) -> Vec<NodeId> {
        if self.nodes.is_empty() {
            return Vec::new();
        }
        self.paste_count = self.paste_count.saturating_add(1);
        let offset = Vec2::splat(PASTE_OFFSET_STEP * self.paste_count as f32);
        let mut existing_ids: HashSet<String> = snarl
            .nodes_pos_ids()
            .map(|(_, _, n)| n.id.clone())
            .collect();

        let mut new_ids = Vec::with_capacity(self.nodes.len());
        for (pos, node) in &self.nodes {
            let mut cloned = node.clone();
            cloned.id = alloc_unique_node_id(next_seq, &mut existing_ids);
            let snarl_id = snarl.insert_node(*pos + offset, cloned);
            new_ids.push(snarl_id);
        }
        for &(from_idx, out_pin, to_idx, in_pin) in &self.edges {
            if let (Some(&src), Some(&dst)) = (new_ids.get(from_idx), new_ids.get(to_idx)) {
                snarl.connect(
                    OutPinId {
                        node: src,
                        output: out_pin,
                    },
                    InPinId {
                        node: dst,
                        input: in_pin,
                    },
                );
            }
        }
        new_ids
    }
}

/// Duplicate `selected` nodes in-place without disturbing the user's clipboard.
pub fn duplicate_nodes(
    snarl: &mut Snarl<UiNode>,
    selected: &[NodeId],
    next_seq: &mut u64,
) -> Vec<NodeId> {
    let mut tmp = NodeClipboard::default();
    if tmp.copy_nodes(snarl, selected) == 0 {
        return Vec::new();
    }
    tmp.paste_into(snarl, next_seq)
}

pub fn alloc_unique_node_id(next_seq: &mut u64, existing: &mut HashSet<String>) -> String {
    loop {
        let candidate = format!("n_{}", *next_seq);
        *next_seq += 1;
        if existing.insert(candidate.clone()) {
            return candidate;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anima_core::{NodeInstance, NodeMode};

    fn wf_with_count(n: usize) -> WorkflowGraph {
        WorkflowGraph {
            nodes: (0..n)
                .map(|i| NodeInstance {
                    id: format!("n_{i}"),
                    node_type: "anima.Note".into(),
                    title: None,
                    x: i as f64 * 10.0,
                    y: 0.0,
                    params: HashMap::new(),
                    mode: NodeMode::Active,
                })
                .collect(),
            edges: vec![],
            groups: vec![],
        }
    }

    #[test]
    fn history_stack_undo_redo_and_branch_truncation() {
        let mut h = HistoryStack::new(wf_with_count(1));
        assert!(!h.can_undo());
        assert!(!h.can_redo());

        // Identical snapshot is ignored.
        assert!(!h.push_if_changed(wf_with_count(1)));
        assert!(h.push_if_changed(wf_with_count(2)));
        assert!(h.push_if_changed(wf_with_count(3)));
        assert!(h.can_undo());

        let u1 = h.undo().unwrap();
        assert_eq!(u1.nodes.len(), 2);
        assert!(h.can_redo());

        // Pushing a new branch drops the redo tail.
        assert!(h.push_if_changed(wf_with_count(4)));
        assert!(!h.can_redo());
        let u2 = h.undo().unwrap();
        assert_eq!(u2.nodes.len(), 2);
        let r1 = h.redo().unwrap();
        assert_eq!(r1.nodes.len(), 4);
    }

    #[test]
    fn history_stack_respects_max_capacity() {
        let mut h = HistoryStack::new(wf_with_count(0));
        for i in 1..=(MAX_HISTORY_ENTRIES + 10) {
            assert!(h.push_if_changed(wf_with_count(i)));
        }
        let mut steps = 0;
        while h.undo().is_some() {
            steps += 1;
        }
        assert_eq!(steps, MAX_HISTORY_ENTRIES - 1);
    }

    #[test]
    fn clipboard_copy_paste_remaps_ids_and_preserves_internal_edges() {
        let mut snarl = Snarl::new();
        let a = snarl.insert_node(
            Pos2::new(10.0, 20.0),
            UiNode {
                id: "n_1".into(),
                node_type: "anima.LoadVAE".into(),
                title: None,
                params: HashMap::new(),
                mode: NodeMode::Bypass,
            },
        );
        let b = snarl.insert_node(
            Pos2::new(200.0, 20.0),
            UiNode {
                id: "n_2".into(),
                node_type: "anima.VAEDecode".into(),
                title: None,
                params: HashMap::new(),
                mode: NodeMode::Active,
            },
        );
        snarl.connect(
            OutPinId { node: a, output: 0 },
            InPinId { node: b, input: 1 },
        );

        let mut clip = NodeClipboard::default();
        assert_eq!(clip.copy_nodes(&snarl, &[a, b]), 2);
        let mut seq = 1u64;
        let pasted = clip.paste_into(&mut snarl, &mut seq);
        assert_eq!(pasted.len(), 2);

        let p0 = snarl.get_node(pasted[0]).unwrap();
        let p1 = snarl.get_node(pasted[1]).unwrap();
        assert_ne!(p0.id, "n_1");
        assert_ne!(p1.id, "n_2");
        assert_eq!(p0.mode, NodeMode::Bypass);

        let wires: Vec<_> = snarl.wires().collect();
        assert_eq!(wires.len(), 2);
        assert!(wires.contains(&(
            OutPinId {
                node: pasted[0],
                output: 0
            },
            InPinId {
                node: pasted[1],
                input: 1
            }
        )));
    }
}
