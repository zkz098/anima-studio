use std::path::PathBuf;

use anima_core::NodeSchema;
use egui::{
    Align2, Area, Color32, Context, CornerRadius, CursorIcon, FontId, Id, Key, Order, Pos2,
    ScrollArea, Sense, Shadow, Stroke, TextEdit, Ui, Vec2,
};
use egui_remixicon::icons;

use crate::i18n::{Language, tr};
use crate::motion;
use crate::theme::{Palette, with_alpha};
use crate::workflow_store::WorkflowMeta;

#[derive(Debug, Clone)]
pub enum PaletteCommand {
    SwitchTab(u8),
    AddNode(String),
    RunWorkflow,
    CancelWorkflow,
    SaveWorkflow,
    ToggleSidebar,
    ToggleWorkflowIo,
    AutoLayout,
    FitView,
    ResetWorkflow,
    UnloadVram,
    RefreshModels,
    CycleTheme,
    OpenWorkflow(PathBuf),
    OpenLibraryWorkflow(String),
}

struct Entry {
    icon: &'static str,
    label: String,
    category: &'static str,
    shortcut: &'static str,
    cmd: PaletteCommand,
}

/// Case-insensitive subsequence fuzzy scorer with prefix & word-boundary bonuses.
pub fn fuzzy_score(query: &str, text: &str) -> Option<i32> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return Some(0);
    }
    let t = text.to_ascii_lowercase();
    if t.starts_with(&q) {
        return Some(200 - t.len() as i32);
    }
    if let Some(pos) = t.find(&q) {
        return Some(120 - pos as i32);
    }

    let mut score = 0i32;
    let mut t_chars = t.char_indices().peekable();
    let mut prev_idx: Option<usize> = None;
    for qc in q.chars() {
        let mut matched = false;
        for (idx, tc) in t_chars.by_ref() {
            if tc == qc {
                matched = true;
                if prev_idx.is_some_and(|p| idx == p + 1) {
                    score += 8;
                }
                if idx == 0
                    || t.as_bytes()
                        .get(idx.saturating_sub(1))
                        .is_some_and(|b| matches!(b, b' ' | b'_' | b'-' | b'/' | b'.'))
                {
                    score += 6;
                }
                prev_idx = Some(idx);
                score += 2;
                break;
            }
        }
        if !matched {
            return None;
        }
    }
    Some(score)
}

#[derive(Default)]
pub struct CommandPaletteState {
    open: bool,
    query: String,
    selected_idx: usize,
    just_opened: bool,
}

impl CommandPaletteState {
    pub fn toggle(&mut self) {
        if self.open {
            self.open = false;
        } else {
            self.open = true;
            self.query.clear();
            self.selected_idx = 0;
            self.just_opened = true;
        }
    }

    pub fn handle_shortcut(&mut self, ctx: &Context) {
        let (toggle_hit, esc_hit) = ctx.input(|i| {
            (
                i.modifiers.command && i.key_pressed(Key::K),
                i.key_pressed(Key::Escape),
            )
        });
        if toggle_hit {
            self.toggle();
        } else if esc_hit && self.open {
            self.open = false;
        }
    }

    fn build_entries(
        schemas: &[NodeSchema],
        saved_workflows: &[PathBuf],
        library_workflows: &[WorkflowMeta],
        is_running: bool,
        lang: Language,
    ) -> Vec<Entry> {
        let cat_action = tr("Action", lang);
        let cat_system = tr("System", lang);
        let cat_view = tr("View", lang);
        let cycle_theme_lbl = tr("Cycle Theme (System / Dark / Light)", lang);
        let save_wf_lbl = tr("Save Workflow", lang);
        let save_load_lbl = tr("Save / Load", lang);
        let toggle_sidebar_lbl = tr("Toggle Sidebar", lang);
        let mut items = vec![
            Entry {
                icon: if is_running {
                    icons::STOP_FILL
                } else {
                    icons::PLAY_FILL
                },
                label: if is_running {
                    tr("Cancel", lang).to_string()
                } else {
                    tr("Run Workflow", lang).to_string()
                },
                category: cat_action,
                shortcut: if is_running { "" } else { "Ctrl+Enter" },
                cmd: if is_running {
                    PaletteCommand::CancelWorkflow
                } else {
                    PaletteCommand::RunWorkflow
                },
            },
            Entry {
                icon: icons::SAVE_3_LINE,
                label: save_wf_lbl.to_string(),
                category: cat_action,
                shortcut: "Ctrl+S",
                cmd: PaletteCommand::SaveWorkflow,
            },
            Entry {
                icon: icons::FOLDER_OPEN_LINE,
                label: save_load_lbl.to_string(),
                category: cat_action,
                shortcut: "",
                cmd: PaletteCommand::ToggleWorkflowIo,
            },
            Entry {
                icon: icons::LAYOUT_MASONRY_LINE,
                label: tr("Auto Layout", lang).to_string(),
                category: cat_view,
                shortcut: "Ctrl+Shift+L",
                cmd: PaletteCommand::AutoLayout,
            },
            Entry {
                icon: icons::FOCUS_3_LINE,
                label: tr("Fit View", lang).to_string(),
                category: cat_view,
                shortcut: "F",
                cmd: PaletteCommand::FitView,
            },
            Entry {
                icon: icons::FLOW_CHART,
                label: toggle_sidebar_lbl.to_string(),
                category: cat_view,
                shortcut: "Ctrl+\\",
                cmd: PaletteCommand::ToggleSidebar,
            },
            Entry {
                icon: icons::RESTART_LINE,
                label: tr("Reset", lang).to_string(),
                category: cat_action,
                shortcut: "",
                cmd: PaletteCommand::ResetWorkflow,
            },
            Entry {
                icon: icons::DELETE_BIN_LINE,
                label: tr("Unload VRAM", lang).to_string(),
                category: cat_system,
                shortcut: "",
                cmd: PaletteCommand::UnloadVram,
            },
            Entry {
                icon: icons::REFRESH_LINE,
                label: tr("Refresh", lang).to_string(),
                category: cat_system,
                shortcut: "",
                cmd: PaletteCommand::RefreshModels,
            },
            Entry {
                icon: icons::MOON_LINE,
                label: cycle_theme_lbl.to_string(),
                category: cat_view,
                shortcut: "",
                cmd: PaletteCommand::CycleTheme,
            },
        ];

        for (idx, (icon, label)) in [
            (icons::FLOW_CHART, tr("Workflow", lang)),
            (icons::IMAGE_2_LINE, tr("Gallery", lang)),
            (icons::EQUALIZER_LINE, tr("Quantize", lang)),
            (icons::SPEED_UP_LINE, tr("TeaCache", lang)),
            (icons::SPARKLING_2_LINE, tr("Quality", lang)),
            (icons::DOWNLOAD_CLOUD_2_LINE, tr("Models", lang)),
            (icons::SETTINGS_3_LINE, tr("Settings", lang)),
        ]
        .into_iter()
        .enumerate()
        {
            items.push(Entry {
                icon,
                label: label.to_string(),
                category: tr("Tab", lang),
                shortcut: "",
                cmd: PaletteCommand::SwitchTab(idx as u8),
            });
        }

        for schema in schemas {
            items.push(Entry {
                icon: icons::ADD_LINE,
                label: format!("{} ({})", schema.display_name, schema.category),
                category: tr("Node", lang),
                shortcut: "",
                cmd: PaletteCommand::AddNode(schema.id.clone()),
            });
        }

        for meta in library_workflows {
            items.push(Entry {
                icon: if meta.pinned {
                    icons::STAR_FILL
                } else {
                    icons::FLOW_CHART
                },
                label: meta.name.clone(),
                category: tr("Library", lang),
                shortcut: "",
                cmd: PaletteCommand::OpenLibraryWorkflow(meta.id.clone()),
            });
        }

        for wf in saved_workflows {
            if let Some(name) = wf.file_name().and_then(|n| n.to_str()) {
                items.push(Entry {
                    icon: icons::FOLDER_OPEN_LINE,
                    label: name.to_string(),
                    category: tr("File", lang),
                    shortcut: "",
                    cmd: PaletteCommand::OpenWorkflow(wf.clone()),
                });
            }
        }
        items
    }

    fn handle_list_keys(&mut self, ctx: &Context, len: usize) -> bool {
        if !self.open || len == 0 {
            return false;
        }
        let (down, up, enter) = ctx.input(|i| {
            (
                i.key_pressed(Key::ArrowDown),
                i.key_pressed(Key::ArrowUp),
                i.key_pressed(Key::Enter),
            )
        });
        if down {
            self.selected_idx = (self.selected_idx + 1) % len;
        }
        if up {
            self.selected_idx = (self.selected_idx + len - 1) % len;
        }
        enter
    }

    fn render_search_row(&mut self, ui: &mut Ui, p: &Palette, modal_w: f32, lang: Language) {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(icons::SEARCH_LINE).color(p.text_muted));
            let resp = ui.add(
                TextEdit::singleline(&mut self.query)
                    .desired_width(modal_w - 92.0)
                    .frame(egui::Frame::NONE)
                    .font(FontId::proportional(14.0))
                    .hint_text(tr("Type a command or node...", lang)),
            );
            if self.just_opened {
                resp.request_focus();
                self.just_opened = false;
            }
            if resp.changed() {
                self.selected_idx = 0;
            }
            let (er, _) = ui.allocate_exact_size(Vec2::new(34.0, 20.0), Sense::hover());
            ui.painter()
                .rect_filled(er, CornerRadius::same(4), p.surface_recessed);
            ui.painter().text(
                er.center(),
                Align2::CENTER_CENTER,
                "ESC",
                FontId::monospace(10.0),
                p.text_muted,
            );
        });
    }

    fn render_result_row(&mut self, ui: &mut Ui, p: &Palette, idx: usize, entry: &Entry) -> bool {
        let is_sel = idx == self.selected_idx;
        let (row_r, row_resp) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), 30.0), Sense::click());
        let row_resp = row_resp.on_hover_cursor(CursorIcon::PointingHand);
        if row_resp.hovered() {
            self.selected_idx = idx;
        }
        let painter = ui.painter();
        if is_sel || row_resp.hovered() {
            painter.rect_filled(
                row_r,
                CornerRadius::same(6),
                with_alpha(p.accent, if is_sel { 52 } else { 28 }),
            );
        }
        painter.text(
            Pos2::new(row_r.left() + 10.0, row_r.center().y),
            Align2::LEFT_CENTER,
            entry.icon,
            FontId::proportional(13.5),
            if is_sel { p.accent } else { p.text_secondary },
        );
        painter.text(
            Pos2::new(row_r.left() + 34.0, row_r.center().y),
            Align2::LEFT_CENTER,
            &entry.label,
            FontId::proportional(13.0),
            p.text_primary,
        );
        let badge = if entry.shortcut.is_empty() {
            entry.category
        } else {
            entry.shortcut
        };
        painter.text(
            Pos2::new(row_r.right() - 10.0, row_r.center().y),
            Align2::RIGHT_CENTER,
            badge,
            FontId::monospace(10.5),
            p.text_muted,
        );
        row_resp.clicked()
    }

    fn render_results(
        &mut self,
        ui: &mut Ui,
        p: &Palette,
        filtered: &[(i32, Entry)],
        lang: Language,
    ) -> Option<PaletteCommand> {
        let mut clicked_cmd = None;
        ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
            for (idx, (_, entry)) in filtered.iter().take(40).enumerate() {
                if self.render_result_row(ui, p, idx, entry) {
                    clicked_cmd = Some(entry.cmd.clone());
                }
            }
            if filtered.is_empty() {
                ui.centered_and_justified(|ui| {
                    ui.label(
                        egui::RichText::new(tr("No matching commands", lang)).color(p.text_muted),
                    );
                });
            }
        });
        clicked_cmd
    }

    pub fn ui(
        &mut self,
        ctx: &Context,
        schemas: &[NodeSchema],
        saved_workflows: &[PathBuf],
        library_workflows: &[WorkflowMeta],
        is_running: bool,
        lang: Language,
    ) -> Option<PaletteCommand> {
        let anim = ctx.animate_bool_with_time(Id::unique("cmd-palette-open"), self.open, 0.16);
        let t = motion::ease_out_cubic(anim);
        if t <= 0.01 {
            return None;
        }

        let p = Palette::for_mode(ctx.theme() == egui::Theme::Dark);
        let content = ctx.content_rect();
        let all = Self::build_entries(
            schemas,
            saved_workflows,
            library_workflows,
            is_running,
            lang,
        );
        let mut filtered: Vec<(i32, Entry)> = all
            .into_iter()
            .filter_map(|e| fuzzy_score(&self.query, &e.label).map(|s| (s, e)))
            .collect();
        filtered.sort_by_key(|a| std::cmp::Reverse(a.0));
        self.selected_idx = if filtered.is_empty() {
            0
        } else {
            self.selected_idx.min(filtered.len() - 1)
        };

        let mut picked = self
            .handle_list_keys(ctx, filtered.len())
            .then(|| filtered[self.selected_idx].1.cmd.clone());
        if picked.is_some() {
            self.open = false;
        }

        Area::new(Id::unique("cmd-palette-backdrop"))
            .order(Order::Foreground)
            .fixed_pos(content.min)
            .show(ctx, |ui| {
                let (_, bg_resp) = ui.allocate_exact_size(content.size(), Sense::click());
                ui.painter().rect_filled(
                    content,
                    CornerRadius::ZERO,
                    Color32::from_black_alpha((120.0 * t) as u8),
                );
                if bg_resp.clicked() {
                    self.open = false;
                }
            });

        let modal_w = 520.0_f32.min((content.width() - 32.0).max(280.0));
        let modal_pos = Pos2::new(
            content.center().x - modal_w * 0.5,
            content.top() + 84.0 - (1.0 - t) * 14.0,
        );
        Area::new(Id::unique("cmd-palette-modal"))
            .order(Order::Foreground)
            .fixed_pos(modal_pos)
            .show(ctx, |ui| {
                ui.multiply_opacity(t);
                let frame = egui::Frame::new()
                    .fill(p.surface_elevated)
                    .corner_radius(CornerRadius::same(12))
                    .stroke(Stroke::new(1.0, p.border_strong))
                    .shadow(Shadow {
                        offset: [0, 12],
                        blur: 32,
                        spread: 0,
                        color: Color32::from_black_alpha(120),
                    })
                    .inner_margin(egui::Margin::same(10));
                frame.show(ui, |ui| {
                    ui.set_width(modal_w - 20.0);
                    self.render_search_row(ui, &p, modal_w, lang);
                    ui.separator();
                    if let Some(cmd) = self.render_results(ui, &p, &filtered, lang) {
                        picked = Some(cmd);
                        self.open = false;
                    }
                });
            });
        picked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuzzy_score_ranks_prefix_higher_and_rejects_mismatch() {
        assert_eq!(fuzzy_score("", "KSampler"), Some(0));
        let prefix = fuzzy_score("ks", "KSampler").expect("prefix match");
        let subseq = fuzzy_score("ks", "Load Checkpoint").unwrap_or(-999);
        assert!(prefix > subseq);
        assert!(fuzzy_score("zzz", "KSampler").is_none());
        assert!(fuzzy_score("ksm", "KSampler").is_some());
    }
}
