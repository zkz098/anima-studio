#![cfg_attr(
    all(target_os = "windows", not(debug_assertions)),
    windows_subsystem = "windows"
)]

mod platform;
mod runtime;

use std::path::PathBuf;
use std::process::{Command, ExitCode};

use anyhow::{Context, Result};
use runtime::{
    DllResolution, build_child_path, cuda_env_candidate_dirs, download_and_extract_runtime,
    find_existing_dll_dir, load_manifest, runtime_cache_dir,
};

fn desktop_binary_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "anima-desktop.exe"
    } else {
        "anima-desktop"
    }
}

fn format_mb(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
}

fn resolve_runtime_prepend_dir(exe_dir: &std::path::Path) -> Result<Option<PathBuf>> {
    let Some(manifest) = load_manifest(exe_dir)? else {
        return Ok(None);
    };
    let cache_dir = runtime_cache_dir(&manifest.cuda_version)?;
    let env_dirs = cuda_env_candidate_dirs(&manifest.cuda_version);
    let path_dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).collect())
        .unwrap_or_default();

    match find_existing_dll_dir(&manifest, exe_dir, &cache_dir, &env_dirs, &path_dirs) {
        DllResolution::AlreadyOnPath => Ok(None),
        DllResolution::PrependDir(dir) => {
            platform::append_log(&format!("Using CUDA runtime from {}", dir.display()));
            Ok(Some(dir))
        }
        DllResolution::Missing => {
            platform::ensure_progress_console();
            platform::append_log(&format!(
                "CUDA {} runtime missing; downloading from {}",
                manifest.cuda_version, manifest.download_url
            ));
            println!(
                "Anima Studio: CUDA {} runtime libraries not found locally.",
                manifest.cuda_version
            );
            println!("Downloading runtime package: {}", manifest.archive_name);
            let dir = download_and_extract_runtime(&manifest, &cache_dir, |done, total| {
                if let Some(t) = total
                    && t > 0
                {
                    let pct = (done as f64 / t as f64 * 100.0).min(100.0);
                    eprint!("\r  {} / {} ({pct:.1}%)", format_mb(done), format_mb(t));
                } else {
                    eprint!("\r  {} downloaded", format_mb(done));
                }
            })?;
            eprintln!("\nCUDA runtime installed to {}", dir.display());
            platform::append_log(&format!("Installed CUDA runtime to {}", dir.display()));
            Ok(Some(dir))
        }
    }
}

fn run() -> Result<()> {
    let exe_path = std::env::current_exe().context("failed to determine launcher path")?;
    let exe_dir = exe_path
        .parent()
        .context("launcher executable has no parent directory")?;
    let desktop_exe = exe_dir.join(desktop_binary_name());
    if !desktop_exe.is_file() {
        anyhow::bail!("missing desktop executable: {}", desktop_exe.display());
    }

    let prepend_dir = resolve_runtime_prepend_dir(exe_dir)?;
    let mut cmd = Command::new(&desktop_exe);
    cmd.args(std::env::args_os().skip(1));
    if let Some(dir) = prepend_dir.as_deref() {
        let new_path = build_child_path(Some(dir), std::env::var_os("PATH").as_deref())?;
        cmd.env("PATH", new_path);
    }

    cmd.spawn()
        .with_context(|| format!("failed to launch {}", desktop_exe.display()))?;
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            platform::show_fatal_error("Anima Studio Launch Error", &format!("{err:#}"));
            ExitCode::FAILURE
        }
    }
}
