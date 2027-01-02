#![cfg_attr(
    all(target_os = "windows", not(debug_assertions)),
    windows_subsystem = "windows"
)]

mod platform;
mod runtime;

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::{Command, ExitCode};

use anyhow::{Context, Result, bail};
use runtime::{
    DEFAULT_ZSTD_LEVEL, DllResolution, build_child_path, cuda_env_candidate_dirs,
    download_and_extract_runtime, extract_dlls_from_tar_zst, find_existing_dll_dir, load_manifest,
    pack_dlls_to_tar_zst, runtime_cache_dir,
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

fn try_run_helper_cli(args: &[OsString]) -> Option<Result<()>> {
    let cmd = args.first()?.to_str()?;
    match cmd {
        "--pack-runtime" => Some((|| {
            if args.len() < 3 || args.len() > 4 {
                bail!("usage: --pack-runtime <src_dir> <out_tar_zst> [zstd_level]");
            }
            let src_dir = PathBuf::from(&args[1]);
            let out_path = PathBuf::from(&args[2]);
            let level = if let Some(raw) = args.get(3) {
                raw.to_str()
                    .context("zstd level must be valid UTF-8")?
                    .parse::<i32>()
                    .context("invalid zstd compression level")?
            } else {
                DEFAULT_ZSTD_LEVEL
            };
            let count = pack_dlls_to_tar_zst(&src_dir, &out_path, level)?;
            println!(
                "Packed {count} DLL(s) into {} (zstd level {level})",
                out_path.display()
            );
            Ok(())
        })()),
        "--extract-runtime" => Some((|| {
            if args.len() < 3 || args.len() > 4 {
                bail!(
                    "usage: --extract-runtime <archive_tar_zst> <dest_dir> [required_dlls_semicolon]"
                );
            }
            let archive_path = PathBuf::from(&args[1]);
            let dest_dir = PathBuf::from(&args[2]);
            let required: Vec<String> = args
                .get(3)
                .and_then(|s| s.to_str())
                .map(|raw| {
                    raw.split(';')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            extract_dlls_from_tar_zst(&archive_path, &dest_dir, &required)
        })()),
        _ => None,
    }
}

fn run_launcher(args: &[OsString]) -> Result<()> {
    let exe_path = std::env::current_exe().context("failed to determine launcher path")?;
    let exe_dir = exe_path
        .parent()
        .context("launcher executable has no parent directory")?;
    let desktop_exe = exe_dir.join(desktop_binary_name());
    if !desktop_exe.is_file() {
        bail!("missing desktop executable: {}", desktop_exe.display());
    }

    let prepend_dir = resolve_runtime_prepend_dir(exe_dir)?;
    let mut cmd = Command::new(&desktop_exe);
    cmd.args(args);
    if let Some(dir) = prepend_dir.as_deref() {
        let new_path = build_child_path(Some(dir), std::env::var_os("PATH").as_deref())?;
        cmd.env("PATH", new_path);
    }

    cmd.spawn()
        .with_context(|| format!("failed to launch {}", desktop_exe.display()))?;
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    if let Some(res) = try_run_helper_cli(&args) {
        return match res {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                let msg = format!("{err:#}");
                eprintln!("{msg}");
                platform::append_log(&format!("HELPER CLI ERROR: {msg}"));
                ExitCode::FAILURE
            }
        };
    }
    match run_launcher(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            platform::show_fatal_error("Anima Studio Launch Error", &format!("{err:#}"));
            ExitCode::FAILURE
        }
    }
}
