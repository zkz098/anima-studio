use std::path::{Path, PathBuf};

fn starting_dir(current: &str) -> Option<PathBuf> {
    let trimmed = current.trim();
    if trimmed.is_empty() {
        return None;
    }
    let path = Path::new(trimmed);
    if path.is_dir() {
        return Some(path.to_path_buf());
    }
    path.parent()
        .filter(|p| !p.as_os_str().is_empty() && p.is_dir())
        .map(Path::to_path_buf)
}

fn path_to_string(path: PathBuf) -> String {
    path.to_string_lossy().into_owned()
}

pub fn pick_folder(current: &str) -> Option<String> {
    let mut dialog = rfd::FileDialog::new();
    if let Some(dir) = starting_dir(current) {
        dialog = dialog.set_directory(dir);
    }
    dialog.pick_folder().map(path_to_string)
}

pub fn pick_file(current: &str, filter_name: &str, extensions: &[&str]) -> Option<String> {
    let mut dialog = rfd::FileDialog::new();
    if let Some(dir) = starting_dir(current) {
        dialog = dialog.set_directory(dir);
    }
    if !extensions.is_empty() {
        dialog = dialog.add_filter(filter_name, extensions);
    }
    dialog.pick_file().map(path_to_string)
}

pub fn save_file(current: &str, filter_name: &str, extensions: &[&str]) -> Option<String> {
    let mut dialog = rfd::FileDialog::new();
    let trimmed = current.trim();
    if let Some(dir) = starting_dir(trimmed) {
        dialog = dialog.set_directory(dir);
    }
    if !trimmed.is_empty()
        && let Some(name) = Path::new(trimmed).file_name().and_then(|n| n.to_str())
    {
        dialog = dialog.set_file_name(name);
    }
    if !extensions.is_empty() {
        dialog = dialog.add_filter(filter_name, extensions);
    }
    dialog.save_file().map(path_to_string)
}
