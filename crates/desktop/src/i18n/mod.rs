mod catalog;
mod tr;

pub use tr::{tr, tr_fmt};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Language {
    ZhCn,
    #[default]
    EnUs,
}

impl Language {
    pub const fn catalog_index(self) -> usize {
        match self {
            Language::ZhCn => 0,
            Language::EnUs => 1,
        }
    }

    pub const fn toggle(self) -> Self {
        match self {
            Language::ZhCn => Language::EnUs,
            Language::EnUs => Language::ZhCn,
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Language::ZhCn => "中文",
            Language::EnUs => "EN",
        }
    }

    pub fn from_env() -> Self {
        for var in ["LC_ALL", "LC_MESSAGES", "LANG"] {
            if let Ok(val) = std::env::var(var)
                && !val.trim().is_empty()
            {
                return if val.to_ascii_lowercase().starts_with("zh") {
                    Language::ZhCn
                } else {
                    Language::EnUs
                };
            }
        }
        Language::EnUs
    }
}
