use std::path::Path;

use egui::Ui;

use crate::i18n::{Language, tr, tr_fmt};
use crate::settings::{
    AppSettings, AttnBackendSetting, LanguageSetting, ModelMirrorSetting, ThemeSetting,
    VramStrategySetting, settings_file_path,
};
use crate::updater::UpdaterPanelState;
use anima_core::{MAX_VRAM_BUDGET_PERCENT, MIN_VRAM_BUDGET_PERCENT};

#[derive(Debug, Default)]
pub struct SettingsAction {
    pub language_changed: bool,
    pub theme_changed: bool,
    pub models_dir_changed: bool,
    pub runtime_changed: bool,
    pub clear_cache: bool,
    pub reset_defaults: bool,
    pub save: bool,
}

impl SettingsAction {
    fn mark_runtime_save(&mut self) {
        self.runtime_changed = true;
        self.save = true;
    }
}

pub struct SettingsPanelState {
    models_dir_input: String,
    tokenizer_dir_input: String,
    hf_token_input: String,
    notice: Option<String>,
    error: Option<String>,
}

impl SettingsPanelState {
    pub fn new(settings: &AppSettings) -> Self {
        Self {
            models_dir_input: settings.paths.models_dir.clone(),
            tokenizer_dir_input: settings.paths.tokenizer_dir.clone(),
            hf_token_input: settings.downloads.hf_token.clone(),
            notice: None,
            error: None,
        }
    }

    pub fn sync_inputs(&mut self, settings: &AppSettings) {
        self.models_dir_input = settings.paths.models_dir.clone();
        self.tokenizer_dir_input = settings.paths.tokenizer_dir.clone();
        self.hf_token_input = settings.downloads.hf_token.clone();
    }

    pub fn set_notice(&mut self, msg: String) {
        self.notice = Some(msg);
        self.error = None;
    }

    pub fn set_error(&mut self, msg: String) {
        self.error = Some(msg);
        self.notice = None;
    }

    pub fn ui(
        &mut self,
        ui: &mut Ui,
        settings: &mut AppSettings,
        updater: &mut UpdaterPanelState,
        effective_models_dir: &Path,
        model_count: usize,
        lang: Language,
    ) -> SettingsAction {
        let ctx = ui.ctx().clone();
        let mut action = SettingsAction::default();
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading(tr("Settings", lang));
            if let Some(err) = &self.error {
                ui.colored_label(egui::Color32::from_rgb(220, 90, 90), err);
            } else if let Some(msg) = &self.notice {
                ui.colored_label(egui::Color32::from_rgb(80, 190, 120), msg);
            }
            ui.add_space(6.0);
            self.render_general_section(ui, settings, lang, &mut action);
            ui.add_space(8.0);
            self.render_paths_section(
                ui,
                settings,
                effective_models_dir,
                model_count,
                lang,
                &mut action,
            );
            ui.add_space(8.0);
            self.render_performance_section(ui, settings, lang, &mut action);
            ui.add_space(8.0);
            self.render_downloads_section(ui, settings, lang, &mut action);
            ui.add_space(8.0);
            ui.group(|ui| {
                ui.set_width(ui.available_width());
                ui.strong(tr("Software Updates", lang));
                ui.add_space(4.0);
                updater.ui_inline(ui, &ctx, lang);
            });
        });
        action
    }

    fn render_general_section(
        &mut self,
        ui: &mut Ui,
        settings: &mut AppSettings,
        lang: Language,
        action: &mut SettingsAction,
    ) {
        ui.group(|ui| {
            ui.set_width(ui.available_width());
            ui.strong(tr("General", lang));
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(tr("Language:", lang));
                let prev = settings.general.language;
                crate::ui_kit::segmented_control(
                    ui,
                    "settings-language",
                    &mut settings.general.language,
                    &[
                        (LanguageSetting::Auto, tr("Auto (System)", lang)),
                        (LanguageSetting::ZhCn, "中文"),
                        (LanguageSetting::EnUs, "English"),
                    ],
                );
                if settings.general.language != prev {
                    action.language_changed = true;
                    action.save = true;
                }
            });
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(tr("Theme:", lang));
                let prev = settings.general.theme;
                crate::ui_kit::segmented_control(
                    ui,
                    "settings-theme",
                    &mut settings.general.theme,
                    &[
                        (ThemeSetting::System, tr("Auto (System)", lang)),
                        (ThemeSetting::Dark, tr("Dark", lang)),
                        (ThemeSetting::Light, tr("Light", lang)),
                    ],
                );
                if settings.general.theme != prev {
                    action.theme_changed = true;
                    action.save = true;
                }
            });
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(tr("Config File:", lang));
                ui.monospace(settings_file_path().display().to_string());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button(tr("Reset to Defaults", lang)).clicked() {
                        action.reset_defaults = true;
                    }
                });
            });
        });
    }

    fn render_paths_section(
        &mut self,
        ui: &mut Ui,
        settings: &mut AppSettings,
        effective_models_dir: &Path,
        model_count: usize,
        lang: Language,
        action: &mut SettingsAction,
    ) {
        ui.group(|ui| {
            ui.set_width(ui.available_width());
            ui.strong(tr("Storage & Paths", lang));
            ui.add_space(2.0);
            ui.small(tr(
                "Leave empty to use environment variable or platform default.",
                lang,
            ));
            ui.add_space(4.0);

            ui.label(tr("Models Folder (ANIMA_MODELS_DIR):", lang));
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut self.models_dir_input).desired_width(420.0));
                if ui.button(tr("Browse...", lang)).clicked()
                    && let Some(dir) = crate::file_dialog::pick_folder(&self.models_dir_input)
                {
                    self.models_dir_input = dir.clone();
                    settings.paths.models_dir = dir;
                    action.models_dir_changed = true;
                    action.save = true;
                }
                if ui.button(tr("Apply & Rescan", lang)).clicked() {
                    settings.paths.models_dir = self.models_dir_input.trim().to_string();
                    action.models_dir_changed = true;
                    action.save = true;
                }
                if ui.button(tr("Use Default", lang)).clicked() {
                    self.models_dir_input.clear();
                    settings.paths.models_dir.clear();
                    action.models_dir_changed = true;
                    action.save = true;
                }
            });
            ui.small(tr_fmt(
                "Effective path: {} ({} models)",
                lang,
                &[&effective_models_dir.display(), &model_count],
            ));

            ui.add_space(6.0);
            ui.label(tr("Tokenizer Folder (ANIMA_TOKENIZER_DIR):", lang));
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.tokenizer_dir_input).desired_width(420.0),
                );
                if ui.button(tr("Browse...", lang)).clicked()
                    && let Some(dir) = crate::file_dialog::pick_folder(&self.tokenizer_dir_input)
                {
                    self.tokenizer_dir_input = dir.clone();
                    settings.paths.tokenizer_dir = dir;
                    action.mark_runtime_save();
                }
                if ui.button(tr("Apply", lang)).clicked() {
                    settings.paths.tokenizer_dir = self.tokenizer_dir_input.trim().to_string();
                    action.mark_runtime_save();
                }
                if ui.button(tr("Use Default", lang)).clicked() {
                    self.tokenizer_dir_input.clear();
                    settings.paths.tokenizer_dir.clear();
                    action.mark_runtime_save();
                }
            });
        });
    }

    fn render_performance_section(
        &mut self,
        ui: &mut Ui,
        settings: &mut AppSettings,
        lang: Language,
        action: &mut SettingsAction,
    ) {
        ui.group(|ui| {
            ui.set_width(ui.available_width());
            ui.strong(tr("Performance & Runtime", lang));
            ui.add_space(4.0);

            ui.horizontal(|ui| {
                ui.label(tr("VRAM Strategy (ANIMA_VRAM_STRATEGY):", lang));
                let prev = settings.performance.vram_strategy;
                crate::ui_kit::segmented_control(
                    ui,
                    "settings-vram-strategy",
                    &mut settings.performance.vram_strategy,
                    &[
                        (VramStrategySetting::Auto, tr("Auto (Budget)", lang)),
                        (VramStrategySetting::High, "High"),
                        (VramStrategySetting::Normal, "Norm"),
                        (VramStrategySetting::Low, "Low"),
                    ],
                );
                if settings.performance.vram_strategy != prev {
                    action.mark_runtime_save();
                }
            });

            ui.horizontal(|ui| {
                ui.label(tr("Max VRAM Budget (ANIMA_VRAM_BUDGET_PERCENT):", lang));
                let enabled = settings.performance.vram_strategy == VramStrategySetting::Auto;
                let prev = settings.performance.vram_budget_percent;
                ui.add_enabled(
                    enabled,
                    egui::Slider::new(
                        &mut settings.performance.vram_budget_percent,
                        MIN_VRAM_BUDGET_PERCENT..=MAX_VRAM_BUDGET_PERCENT,
                    )
                    .suffix("%"),
                );
                if settings.performance.vram_budget_percent != prev {
                    action.mark_runtime_save();
                }
            });

            ui.horizontal(|ui| {
                ui.label(tr("Cache Capacity (ANIMA_CACHE_MAX_ENTRIES):", lang));
                let prev = settings.performance.cache_max_entries;
                ui.add(
                    egui::DragValue::new(&mut settings.performance.cache_max_entries)
                        .range(1..=1024),
                );
                if settings.performance.cache_max_entries != prev {
                    action.mark_runtime_save();
                }
                if ui.button(tr("Clear Cache", lang)).clicked() {
                    action.clear_cache = true;
                }
            });

            ui.horizontal(|ui| {
                ui.label(tr("Attention Backend (ANIMA_ATTN):", lang));
                let prev = settings.performance.attn_backend;
                render_attn_backend_combo(ui, &mut settings.performance.attn_backend, lang);
                if settings.performance.attn_backend != prev {
                    action.mark_runtime_save();
                }
            });

            render_kernel_toggles(ui, settings, lang, action);
        });
    }

    fn render_downloads_section(
        &mut self,
        ui: &mut Ui,
        settings: &mut AppSettings,
        lang: Language,
        action: &mut SettingsAction,
    ) {
        ui.group(|ui| {
            ui.set_width(ui.available_width());
            ui.strong(tr("Model Downloads", lang));
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(tr("Download Mirror:", lang));
                let prev = settings.downloads.mirror;
                crate::ui_kit::segmented_control(
                    ui,
                    "settings-download-mirror",
                    &mut settings.downloads.mirror,
                    &[
                        (ModelMirrorSetting::HuggingFace, "HuggingFace"),
                        (ModelMirrorSetting::HfMirror, "HF-Mirror"),
                        (ModelMirrorSetting::ModelScope, "ModelScope"),
                    ],
                );
                if settings.downloads.mirror != prev {
                    action.save = true;
                }
            });
            ui.add_space(4.0);
            ui.label(tr("HuggingFace Token (optional):", lang));
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.hf_token_input)
                        .password(true)
                        .desired_width(360.0),
                );
                if ui.button(tr("Apply", lang)).clicked() {
                    settings.downloads.hf_token = self.hf_token_input.trim().to_string();
                    action.save = true;
                }
                if ui.button(tr("Clear", lang)).clicked() {
                    self.hf_token_input.clear();
                    settings.downloads.hf_token.clear();
                    action.save = true;
                }
            });
            ui.small(tr(
                "Only sent to huggingface.co and hf-mirror.com; never sent to ModelScope.",
                lang,
            ));
        });
    }
}

fn render_attn_backend_combo(ui: &mut Ui, selected: &mut AttnBackendSetting, lang: Language) {
    let label = |val: AttnBackendSetting| match val {
        AttnBackendSetting::Auto => tr("Auto (Env)", lang),
        AttnBackendSetting::Sage => "Sage",
        AttnBackendSetting::Fa2 => "FA2",
        AttnBackendSetting::CutileAot => "CutileAOT",
        AttnBackendSetting::Wmma => "WMMA",
        AttnBackendSetting::Sdpa => "SDPA",
    };
    egui::ComboBox::from_id_salt("settings-attn-backend")
        .selected_text(label(*selected))
        .show_ui(ui, |ui| {
            for candidate in [
                AttnBackendSetting::Auto,
                AttnBackendSetting::Sage,
                AttnBackendSetting::Fa2,
                AttnBackendSetting::CutileAot,
                AttnBackendSetting::Wmma,
                AttnBackendSetting::Sdpa,
            ] {
                ui.selectable_value(selected, candidate, label(candidate));
            }
        });
}

fn render_kernel_toggles(
    ui: &mut Ui,
    settings: &mut AppSettings,
    lang: Language,
    action: &mut SettingsAction,
) {
    let p = &mut settings.performance;
    let changed = crate::ui_kit::toggle_switch(
        ui,
        &mut p.vae_flash_attn,
        tr("VAE Flash Attention (ANIMA_NO_VAE_FLASH_ATTN)", lang),
    )
    .changed()
        | crate::ui_kit::toggle_switch(
            ui,
            &mut p.nvfp4_fused_qkv,
            tr("NVFP4 Fused QKV (ANIMA_NO_NVFP4_FUSED_QKV)", lang),
        )
        .changed()
        | crate::ui_kit::toggle_switch(
            ui,
            &mut p.sage_qkv_rope,
            tr("Sage QKV + RoPE (ANIMA_NO_SAGE_QKV_ROPE)", lang),
        )
        .changed()
        | crate::ui_kit::toggle_switch(
            ui,
            &mut p.fbcache_cond_graph,
            tr("FBCache Conditional Graph (ANIMA_FBCACHE_COND_GRAPH)", lang),
        )
        .changed();
    if changed {
        action.mark_runtime_save();
    }
}
