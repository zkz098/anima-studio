use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn launcher_log_path() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("LOCALAPPDATA").map(|d| {
            PathBuf::from(d)
                .join("anima-studio")
                .join("logs")
                .join("launcher.log")
        })
    }
    #[cfg(not(target_os = "windows"))]
    {
        let base = std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local").join("share"))
            })?;
        Some(base.join("anima-studio").join("logs").join("launcher.log"))
    }
}

pub fn append_log(message: &str) {
    let Some(path) = launcher_log_path() else {
        return;
    };
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&path) {
        let _ = writeln!(file, "[{ts}] {message}");
    }
}

#[cfg(target_os = "windows")]
pub fn ensure_progress_console() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn AllocConsole() -> i32;
        fn SetConsoleTitleW(lpConsoleTitle: *const u16) -> i32;
    }

    // SAFETY: AllocConsole takes no pointers; if the process already has a console it returns 0
    // harmlessly. SetConsoleTitleW receives a valid NUL-terminated UTF-16 slice.
    unsafe {
        if AllocConsole() != 0 {
            let title: Vec<u16> = "Anima Studio - CUDA Runtime Setup"
                .encode_utf16()
                .chain(std::iter::once(0))
                .collect();
            let _ = SetConsoleTitleW(title.as_ptr());
        }
    }
}

#[cfg(not(target_os = "windows"))]
pub fn ensure_progress_console() {}

#[cfg(target_os = "windows")]
pub fn show_fatal_error(title: &str, body: &str) {
    append_log(&format!("ERROR {title}: {body}"));
    eprintln!("{title}: {body}");

    const MB_ICONERROR: u32 = 0x0000_0010;
    const MB_OK: u32 = 0x0000_0000;

    #[link(name = "user32")]
    unsafe extern "system" {
        fn MessageBoxW(
            hwnd: *mut core::ffi::c_void,
            lpText: *const u16,
            lpCaption: *const u16,
            uType: u32,
        ) -> i32;
    }

    let wide_body: Vec<u16> = body.encode_utf16().chain(std::iter::once(0)).collect();
    let wide_title: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();

    // SAFETY: MessageBoxW is called with valid NUL-terminated UTF-16 strings and null owner window.
    unsafe {
        let _ = MessageBoxW(
            std::ptr::null_mut(),
            wide_body.as_ptr(),
            wide_title.as_ptr(),
            MB_OK | MB_ICONERROR,
        );
    }
}

#[cfg(not(target_os = "windows"))]
pub fn show_fatal_error(title: &str, body: &str) {
    append_log(&format!("ERROR {title}: {body}"));
    eprintln!("{title}: {body}");
}
