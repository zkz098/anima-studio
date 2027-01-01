use std::path::PathBuf;

/// Return the platform-local data directory for Anima Studio (`anima-studio`).
pub fn platform_data_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("LOCALAPPDATA")
            .filter(|v| !v.is_empty())
            .map(|v| PathBuf::from(v).join("anima-studio"))
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(xdg).join("anima-studio"));
        }
        std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(|v| PathBuf::from(v).join(".local/share/anima-studio"))
    }
}

/// Resolve the default models directory without relying on any external UI installation.
///
/// Search order:
/// 1. `ANIMA_MODELS_DIR` environment variable (when set and non-empty)
/// 2. `./models` (if it exists)
/// 3. `<exe_dir>/models` (if it exists)
/// 4. Platform data directory (`<data_dir>/models`)
/// 5. Fallback `./models`
pub fn default_models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("ANIMA_MODELS_DIR") {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    let cwd_models = PathBuf::from("models");
    if cwd_models.exists() {
        return cwd_models;
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        let exe_models = exe_dir.join("models");
        if exe_models.exists() {
            return exe_models;
        }
    }
    if let Some(data_dir) = platform_data_dir() {
        return data_dir.join("models");
    }
    cwd_models
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_models_dir_is_comfyui_free() {
        let dir = default_models_dir();
        let lower = dir.to_string_lossy().to_ascii_lowercase();
        if std::env::var("ANIMA_MODELS_DIR").is_err() {
            assert!(!lower.contains("comfyui"), "unexpected path: {lower}");
        }
    }
}
