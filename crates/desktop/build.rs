use std::path::{Path, PathBuf};

fn resolve_font_path(manifest_dir: &Path) -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("ANIMA_MISANS_FONT") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let path = PathBuf::from(trimmed);
            if path.is_file() {
                return Some(path);
            }
            println!(
                "cargo:warning=ANIMA_MISANS_FONT does not point to a file: {}",
                path.display()
            );
        }
    }

    let woff2 = manifest_dir.join("assets/fonts/MiSansVF.woff2");
    if woff2.is_file() {
        return Some(woff2);
    }

    let ttf = manifest_dir.join("assets/fonts/MiSansVF.ttf");
    if ttf.is_file() {
        return Some(ttf);
    }

    None
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(misans_font_woff2)");
    println!("cargo::rustc-check-cfg=cfg(misans_font_ttf)");
    println!("cargo:rerun-if-env-changed=ANIMA_MISANS_FONT");
    println!("cargo:rerun-if-changed=assets/fonts/MiSansVF.woff2");
    println!("cargo:rerun-if-changed=assets/fonts/MiSansVF.ttf");

    let Ok(manifest_dir) = std::env::var("CARGO_MANIFEST_DIR") else {
        return;
    };
    let manifest_path = PathBuf::from(manifest_dir);
    let Some(font_path) = resolve_font_path(&manifest_path) else {
        return;
    };

    let canonical = std::fs::canonicalize(&font_path).unwrap_or(font_path);
    println!("cargo:rerun-if-changed={}", canonical.display());

    let is_woff2 = canonical
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("woff2"));

    if is_woff2 {
        println!("cargo:rustc-cfg=misans_font_woff2");
    } else {
        println!("cargo:rustc-cfg=misans_font_ttf");
    }
    println!(
        "cargo:rustc-env=ANIMA_MISANS_EMBED_PATH={}",
        canonical.display()
    );
}
