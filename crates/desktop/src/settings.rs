use std::fs;
use std::path::PathBuf;

use anima_core::{
    DEFAULT_VRAM_BUDGET_PERCENT, MAX_VRAM_BUDGET_PERCENT, MIN_VRAM_BUDGET_PERCENT, VramStrategy,
};
use anima_cuda_ops::AttnBackend;
use anima_models::anima::{
    set_fbcache_cond_graph_override, set_nvfp4_fused_qkv_override, set_sage_qkv_rope_override,
    set_tokenizer_dir_override, set_vae_flash_attn_override,
};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::i18n::Language;

pub const DEFAULT_CACHE_MAX_ENTRIES: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LanguageSetting {
    #[default]
    Auto,
    ZhCn,
    EnUs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThemeSetting {
    #[default]
    System,
    Dark,
    Light,
}

impl ThemeSetting {
    pub fn to_preference(self) -> egui::ThemePreference {
        match self {
            ThemeSetting::System => egui::ThemePreference::System,
            ThemeSetting::Dark => egui::ThemePreference::Dark,
            ThemeSetting::Light => egui::ThemePreference::Light,
        }
    }

    pub const fn cycle(self) -> Self {
        match self {
            ThemeSetting::System => ThemeSetting::Dark,
            ThemeSetting::Dark => ThemeSetting::Light,
            ThemeSetting::Light => ThemeSetting::System,
        }
    }
}

impl LanguageSetting {
    pub fn resolve(self) -> Language {
        match self {
            LanguageSetting::Auto => Language::from_env(),
            LanguageSetting::ZhCn => Language::ZhCn,
            LanguageSetting::EnUs => Language::EnUs,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VramStrategySetting {
    #[default]
    Auto,
    High,
    Normal,
    Low,
}

impl VramStrategySetting {
    pub const fn to_strategy(self) -> Option<VramStrategy> {
        match self {
            VramStrategySetting::Auto => None,
            VramStrategySetting::High => Some(VramStrategy::HighVram),
            VramStrategySetting::Normal => Some(VramStrategy::NormalVram),
            VramStrategySetting::Low => Some(VramStrategy::LowVram),
        }
    }

    pub const fn from_strategy(strategy: VramStrategy) -> Self {
        match strategy {
            VramStrategy::AutoBudget => VramStrategySetting::Auto,
            VramStrategy::HighVram => VramStrategySetting::High,
            VramStrategy::NormalVram => VramStrategySetting::Normal,
            VramStrategy::LowVram => VramStrategySetting::Low,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttnBackendSetting {
    #[default]
    Auto,
    Sage,
    Fa2,
    CutileAot,
    Wmma,
    Sdpa,
}

impl AttnBackendSetting {
    pub const fn to_backend(self) -> Option<AttnBackend> {
        match self {
            AttnBackendSetting::Auto => None,
            AttnBackendSetting::Sage => Some(AttnBackend::Sage),
            AttnBackendSetting::Fa2 => Some(AttnBackend::Fa2),
            AttnBackendSetting::CutileAot => Some(AttnBackend::CutileAot),
            AttnBackendSetting::Wmma => Some(AttnBackend::Wmma),
            AttnBackendSetting::Sdpa => Some(AttnBackend::Sdpa),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct GeneralSettings {
    pub language: LanguageSetting,
    pub theme: ThemeSetting,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PathSettings {
    /// Empty string uses `ANIMA_MODELS_DIR` or platform default.
    pub models_dir: String,
    /// Empty string uses `ANIMA_TOKENIZER_DIR` or automatic resolution.
    pub tokenizer_dir: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PerformanceSettings {
    pub vram_strategy: VramStrategySetting,
    pub vram_budget_percent: u8,
    pub cache_max_entries: usize,
    pub attn_backend: AttnBackendSetting,
    pub vae_flash_attn: bool,
    pub nvfp4_fused_qkv: bool,
    pub sage_qkv_rope: bool,
    pub fbcache_cond_graph: bool,
}

impl Default for PerformanceSettings {
    fn default() -> Self {
        Self {
            vram_strategy: VramStrategySetting::Auto,
            vram_budget_percent: DEFAULT_VRAM_BUDGET_PERCENT,
            cache_max_entries: DEFAULT_CACHE_MAX_ENTRIES,
            attn_backend: AttnBackendSetting::Auto,
            vae_flash_attn: true,
            nvfp4_fused_qkv: true,
            sage_qkv_rope: true,
            fbcache_cond_graph: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelMirrorSetting {
    #[default]
    HuggingFace,
    HfMirror,
    ModelScope,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DownloadSettings {
    pub mirror: ModelMirrorSetting,
    /// Optional HuggingFace access token (only sent to huggingface.co / hf-mirror.com).
    pub hf_token: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    pub general: GeneralSettings,
    pub paths: PathSettings,
    pub performance: PerformanceSettings,
    pub downloads: DownloadSettings,
}

pub fn settings_file_path() -> PathBuf {
    anima_weights::platform_data_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("settings.toml")
}

impl AppSettings {
    pub fn load_or_default() -> Self {
        let path = settings_file_path();
        match fs::read_to_string(&path) {
            Ok(content) => match toml::from_str::<Self>(&content) {
                Ok(mut settings) => {
                    settings.performance.cache_max_entries =
                        settings.performance.cache_max_entries.max(1);
                    settings.performance.vram_budget_percent = settings
                        .performance
                        .vram_budget_percent
                        .clamp(MIN_VRAM_BUDGET_PERCENT, MAX_VRAM_BUDGET_PERCENT);
                    settings
                }
                Err(err) => {
                    tracing::warn!(
                        path = %path.display(),
                        error = %err,
                        "failed to parse settings.toml; using defaults"
                    );
                    Self::default()
                }
            },
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Self::default(),
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "failed to read settings.toml; using defaults"
                );
                Self::default()
            }
        }
    }

    pub fn save(&self) -> Result<()> {
        let path = settings_file_path();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create settings directory {}", parent.display())
            })?;
        }
        let encoded =
            toml::to_string_pretty(self).context("failed to serialize settings to TOML")?;
        let tmp_path = path.with_extension("toml.tmp");
        fs::write(&tmp_path, encoded)
            .with_context(|| format!("failed to write temporary file {}", tmp_path.display()))?;
        fs::rename(&tmp_path, &path).with_context(|| {
            format!(
                "failed to replace settings file {} from {}",
                path.display(),
                tmp_path.display()
            )
        })?;
        Ok(())
    }

    pub fn resolved_models_dir(&self) -> PathBuf {
        let trimmed = self.paths.models_dir.trim();
        if !trimmed.is_empty() {
            PathBuf::from(trimmed)
        } else {
            anima_weights::default_models_dir()
        }
    }

    pub fn resolved_language(&self) -> Language {
        self.general.language.resolve()
    }

    pub fn resolved_vram_strategy(&self) -> VramStrategy {
        match self.performance.vram_strategy.to_strategy() {
            Some(strategy) => strategy,
            None => match std::env::var("ANIMA_VRAM_STRATEGY")
                .unwrap_or_default()
                .to_ascii_lowercase()
                .as_str()
            {
                "high" | "highvram" => VramStrategy::HighVram,
                "normal" | "normalvram" => VramStrategy::NormalVram,
                "low" | "lowvram" => VramStrategy::LowVram,
                _ => VramStrategy::AutoBudget,
            },
        }
    }

    pub fn apply_runtime_overrides(&self) {
        let tok_dir = {
            let trimmed = self.paths.tokenizer_dir.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(PathBuf::from(trimmed))
            }
        };
        set_tokenizer_dir_override(tok_dir);
        anima_cuda_ops::set_attn_backend_override(self.performance.attn_backend.to_backend());
        set_vae_flash_attn_override(Some(self.performance.vae_flash_attn));
        set_nvfp4_fused_qkv_override(Some(self.performance.nvfp4_fused_qkv));
        set_sage_qkv_rope_override(Some(self.performance.sage_qkv_rope));
        set_fbcache_cond_graph_override(Some(self.performance.fbcache_cond_graph));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anima_models::anima::{
        tokenizer_dir_override, use_fbcache_cond_graph, use_nvfp4_fused_qkv, use_sage_qkv_rope,
        use_vae_flash_attn,
    };

    fn clear_global_overrides() {
        set_tokenizer_dir_override(None);
        anima_cuda_ops::set_attn_backend_override(None);
        set_vae_flash_attn_override(None);
        set_nvfp4_fused_qkv_override(None);
        set_sage_qkv_rope_override(None);
        set_fbcache_cond_graph_override(None);
    }

    #[test]
    fn toml_round_trip_preserves_all_fields() {
        let settings = AppSettings {
            general: GeneralSettings {
                language: LanguageSetting::ZhCn,
                theme: ThemeSetting::Dark,
            },
            paths: PathSettings {
                models_dir: "/data/models".to_string(),
                tokenizer_dir: "/data/tokenizers".to_string(),
            },
            performance: PerformanceSettings {
                vram_strategy: VramStrategySetting::Low,
                vram_budget_percent: 80,
                cache_max_entries: 128,
                attn_backend: AttnBackendSetting::Fa2,
                vae_flash_attn: false,
                nvfp4_fused_qkv: false,
                sage_qkv_rope: true,
                fbcache_cond_graph: true,
            },
            downloads: DownloadSettings {
                mirror: ModelMirrorSetting::ModelScope,
                hf_token: "hf_example_token".to_string(),
            },
        };
        let encoded = toml::to_string_pretty(&settings).expect("serialize settings");
        let decoded: AppSettings = toml::from_str(&encoded).expect("deserialize settings");
        assert_eq!(decoded, settings);
    }

    #[test]
    fn downloads_section_defaults_when_absent() {
        let raw = r#"
[paths]
models_dir = "/tmp/models"
"#;
        let decoded: AppSettings = toml::from_str(raw).expect("parse without downloads");
        assert_eq!(decoded.downloads.mirror, ModelMirrorSetting::HuggingFace);
        assert_eq!(decoded.downloads.hf_token, "");
    }

    #[test]
    fn partial_toml_fills_defaults() {
        let raw = r#"
[paths]
models_dir = "D:\\Models"
"#;
        let decoded: AppSettings = toml::from_str(raw).expect("parse partial toml");
        assert_eq!(decoded.paths.models_dir, "D:\\Models");
        assert_eq!(decoded.paths.tokenizer_dir, "");
        assert_eq!(decoded.general.language, LanguageSetting::Auto);
        assert_eq!(decoded.general.theme, ThemeSetting::System);
        assert_eq!(
            decoded.performance.cache_max_entries,
            DEFAULT_CACHE_MAX_ENTRIES
        );
        assert_eq!(
            decoded.performance.vram_budget_percent,
            DEFAULT_VRAM_BUDGET_PERCENT
        );
        assert!(decoded.performance.vae_flash_attn);
        assert!(!decoded.performance.fbcache_cond_graph);
    }

    #[test]
    fn theme_setting_roundtrip_and_cycle() {
        let mut settings = AppSettings::default();
        settings.general.theme = ThemeSetting::Dark;
        let encoded = toml::to_string_pretty(&settings).expect("serialize theme");
        let decoded: AppSettings = toml::from_str(&encoded).expect("deserialize theme");
        assert_eq!(decoded.general.theme, ThemeSetting::Dark);
        assert_eq!(ThemeSetting::System.cycle(), ThemeSetting::Dark);
        assert_eq!(ThemeSetting::Dark.cycle(), ThemeSetting::Light);
        assert_eq!(ThemeSetting::Light.cycle(), ThemeSetting::System);
    }

    #[test]
    fn resolved_models_dir_prefers_configured_path() {
        let mut settings = AppSettings::default();
        assert_eq!(
            settings.resolved_models_dir(),
            anima_weights::default_models_dir()
        );
        settings.paths.models_dir = "  /custom/models  ".to_string();
        assert_eq!(
            settings.resolved_models_dir(),
            PathBuf::from("/custom/models")
        );
    }

    #[test]
    fn apply_runtime_overrides_updates_and_resets_cleanly() {
        let mut settings = AppSettings::default();
        settings.paths.tokenizer_dir = "/custom/tok".to_string();
        settings.performance.attn_backend = AttnBackendSetting::Sdpa;
        settings.performance.vae_flash_attn = false;
        settings.performance.nvfp4_fused_qkv = false;
        settings.performance.sage_qkv_rope = false;
        settings.performance.fbcache_cond_graph = true;

        settings.apply_runtime_overrides();

        let tok = tokenizer_dir_override();
        let attn = anima_cuda_ops::selected_attn_backend();
        let vae_fa = use_vae_flash_attn();
        let nvfp4_qkv = use_nvfp4_fused_qkv();
        let sage_rope = use_sage_qkv_rope();
        let fbcache = use_fbcache_cond_graph();

        clear_global_overrides();

        assert_eq!(tok, Some(PathBuf::from("/custom/tok")));
        assert_eq!(attn, AttnBackend::Sdpa);
        assert!(!vae_fa);
        assert!(!nvfp4_qkv);
        assert!(!sage_rope);
        assert!(fbcache);
    }
}
