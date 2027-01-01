use std::fmt::{self, Write as _};

use super::Language;
use super::catalog::CATALOG;

/// Translate `msgid` (the English source string) into `lang`.
///
/// The English `msgid` doubles as the fallback if a key is missing.
pub fn tr(msgid: &'static str, lang: Language) -> &'static str {
    match CATALOG.binary_search_by(|entry| entry.msgid.cmp(msgid)) {
        Ok(index) => CATALOG[index].translations[lang.catalog_index()],
        Err(_) => msgid,
    }
}

/// Translate and fill positional `{}` placeholders in `msgid`.
pub fn tr_fmt(msgid: &'static str, lang: Language, args: &[&dyn fmt::Display]) -> String {
    let template = tr(msgid, lang);
    let mut out = String::with_capacity(template.len() + 16);
    let mut rest = template;
    for arg in args {
        let Some(index) = rest.find("{}") else {
            break;
        };
        out.push_str(&rest[..index]);
        let _ = write!(out, "{arg}");
        rest = &rest[index + 2..];
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_columns_follow_language_order() {
        assert_eq!(tr("Run Workflow", Language::ZhCn), "运行工作流");
        assert_eq!(tr("Run Workflow", Language::EnUs), "Run Workflow");
    }

    #[test]
    fn tr_fmt_substitutes_positionally() {
        let msg = tr_fmt("Done in {} ms", Language::ZhCn, &[&42]);
        assert_eq!(msg, "完成，耗时 42 ms");
        let msg_en = tr_fmt("Done in {} ms", Language::EnUs, &[&42]);
        assert_eq!(msg_en, "Done in 42 ms");
    }

    #[test]
    fn missing_key_falls_back_to_msgid() {
        const ABSENT: &str = "a message that is not in any catalog";
        assert_eq!(tr(ABSENT, Language::ZhCn), ABSENT);
    }

    #[test]
    fn catalog_is_strictly_sorted_by_msgid() {
        for pair in CATALOG.windows(2) {
            assert!(
                pair[0].msgid < pair[1].msgid,
                "CATALOG not strictly sorted: {:?} >= {:?}",
                pair[0].msgid,
                pair[1].msgid
            );
        }
    }
}
