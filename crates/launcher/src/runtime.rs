use std::collections::HashSet;
use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const MANIFEST_FILENAME: &str = "cuda-runtime.json";
pub const ALLOWED_DOWNLOAD_PREFIX: &str =
    "https://github.com/zkz098/anima-studio/releases/download/";
pub const MAX_RUNTIME_ARCHIVE_BYTES: u64 = 2 * 1024 * 1024 * 1024;
pub const DEFAULT_ZSTD_LEVEL: i32 = 9;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(20);
const HEADER_TIMEOUT: Duration = Duration::from_secs(60);
const READ_TIMEOUT: Duration = Duration::from_secs(60);
const COPY_BUF_SIZE: usize = 64 * 1024;
const PROGRESS_INTERVAL: Duration = Duration::from_millis(150);

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct CudaRuntimeManifest {
    pub cuda_version: String,
    pub archive_name: String,
    pub download_url: String,
    pub sha256: String,
    pub required_dlls: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DllResolution {
    AlreadyOnPath,
    PrependDir(PathBuf),
    Missing,
}

pub fn load_manifest(exe_dir: &Path) -> Result<Option<CudaRuntimeManifest>> {
    let path = exe_dir.join(MANIFEST_FILENAME);
    if !path.is_file() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&path)
        .with_context(|| format!("failed to read runtime manifest {}", path.display()))?;
    let trimmed = raw.trim_start_matches('\u{feff}');
    let manifest: CudaRuntimeManifest = serde_json::from_str(trimmed)
        .with_context(|| format!("failed to parse runtime manifest {}", path.display()))?;
    Ok(Some(manifest))
}

pub fn runtime_cache_dir(cuda_version: &str) -> Result<PathBuf> {
    if cuda_version.trim().is_empty()
        || cuda_version.contains('/')
        || cuda_version.contains('\\')
        || cuda_version.contains("..")
    {
        bail!("invalid cuda_version in runtime manifest: `{cuda_version}`");
    }
    #[cfg(target_os = "windows")]
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .context("LOCALAPPDATA environment variable is not set")?;
    #[cfg(not(target_os = "windows"))]
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local").join("share")))
        .context("neither XDG_DATA_HOME nor HOME is set")?;

    Ok(base
        .join("anima-studio")
        .join("cuda-runtime")
        .join(cuda_version))
}

#[cfg(any(target_os = "windows", test))]
pub fn major_minor(cuda_version: &str) -> Option<String> {
    let mut parts = cuda_version.trim().split('.');
    let major = parts.next()?;
    let minor = parts.next()?;
    if major.is_empty()
        || minor.is_empty()
        || !major.chars().all(|c| c.is_ascii_digit())
        || !minor.chars().all(|c| c.is_ascii_digit())
    {
        return None;
    }
    Some(format!("{major}.{minor}"))
}

pub fn cuda_env_candidate_dirs(cuda_version: &str) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    for var in ["CUDA_PATH", "CUDA_HOME"] {
        if let Some(root) = std::env::var_os(var) {
            let root = PathBuf::from(root);
            dirs.push(root.join("bin"));
            dirs.push(root.join("bin").join("x64"));
        }
    }
    #[cfg(target_os = "windows")]
    if let Some(mm) = major_minor(cuda_version) {
        let std_root = PathBuf::from(format!(
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v{mm}"
        ));
        dirs.push(std_root.join("bin"));
        dirs.push(std_root.join("bin").join("x64"));
    }
    #[cfg(not(target_os = "windows"))]
    let _ = cuda_version;
    dirs
}

fn dir_filenames_lower(dir: &Path) -> HashSet<String> {
    let mut set = HashSet::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return set;
    };
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_file() && !file_type.is_symlink() {
            continue;
        }
        if let Some(name) = entry.file_name().to_str() {
            set.insert(name.to_ascii_lowercase());
        }
    }
    set
}

pub fn dir_has_all_dlls(dir: &Path, required: &[String]) -> bool {
    if required.is_empty() || !dir.is_dir() {
        return false;
    }
    let present = dir_filenames_lower(dir);
    required
        .iter()
        .all(|dll| present.contains(&dll.to_ascii_lowercase()))
}

pub fn paths_cover_all_dlls(dirs: &[PathBuf], required: &[String]) -> bool {
    if required.is_empty() {
        return true;
    }
    let mut missing: HashSet<String> = required.iter().map(|d| d.to_ascii_lowercase()).collect();
    for dir in dirs {
        if !dir.is_dir() {
            continue;
        }
        for name in dir_filenames_lower(dir) {
            missing.remove(&name);
        }
        if missing.is_empty() {
            return true;
        }
    }
    missing.is_empty()
}

pub fn find_existing_dll_dir(
    manifest: &CudaRuntimeManifest,
    exe_dir: &Path,
    cache_dir: &Path,
    cuda_env_dirs: &[PathBuf],
    path_dirs: &[PathBuf],
) -> DllResolution {
    if manifest.required_dlls.is_empty() {
        return DllResolution::AlreadyOnPath;
    }
    if dir_has_all_dlls(exe_dir, &manifest.required_dlls) {
        return DllResolution::AlreadyOnPath;
    }
    if dir_has_all_dlls(cache_dir, &manifest.required_dlls) {
        return DllResolution::PrependDir(cache_dir.to_path_buf());
    }
    for dir in cuda_env_dirs {
        if dir_has_all_dlls(dir, &manifest.required_dlls) {
            return DllResolution::PrependDir(dir.clone());
        }
    }
    if paths_cover_all_dlls(path_dirs, &manifest.required_dlls) {
        return DllResolution::AlreadyOnPath;
    }
    DllResolution::Missing
}

pub fn validate_download_url(url: &str) -> Result<()> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        bail!("CUDA runtime download_url is empty");
    }
    if !trimmed.starts_with(ALLOWED_DOWNLOAD_PREFIX) {
        bail!("refusing untrusted CUDA runtime download URL: `{trimmed}`");
    }
    Ok(())
}

pub fn validate_sha256_hex(hex: &str) -> Result<()> {
    let trimmed = hex.trim();
    if trimmed.len() != 64 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("invalid SHA-256 hex digest in runtime manifest: `{trimmed}`");
    }
    Ok(())
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn verify_file_sha256(path: &Path, expected_hex: &str) -> Result<()> {
    validate_sha256_hex(expected_hex)?;
    let mut file = File::open(path)
        .with_context(|| format!("failed to open {} for SHA-256 check", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; COPY_BUF_SIZE];
    loop {
        let n = file
            .read(&mut buf)
            .context("failed reading downloaded archive")?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual = encode_hex_lower(&hasher.finalize());
    let expected = expected_hex.trim().to_ascii_lowercase();
    if actual != expected {
        bail!("CUDA runtime archive SHA-256 mismatch: expected {expected}, got {actual}");
    }
    Ok(())
}

fn safe_dll_basename(entry_name: &str) -> Option<String> {
    if entry_name.contains("..") {
        return None;
    }
    let normalized = entry_name.replace('\\', "/");
    let base = normalized.rsplit('/').next()?;
    if base.is_empty() {
        return None;
    }
    let is_dll = Path::new(base)
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("dll"));
    if is_dll { Some(base.to_string()) } else { None }
}

pub fn pack_dlls_to_tar_zst(src_dir: &Path, out_path: &Path, level: i32) -> Result<usize> {
    if !src_dir.is_dir() {
        bail!("source directory does not exist: {}", src_dir.display());
    }
    let mut dll_entries: Vec<(String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(src_dir)
        .with_context(|| format!("failed to read source directory {}", src_dir.display()))?
    {
        let entry = entry.context("failed reading directory entry")?;
        let file_type = entry.file_type().context("failed reading entry metadata")?;
        if !file_type.is_file() {
            continue;
        }
        let Some(name_str) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if let Some(safe_name) = safe_dll_basename(&name_str) {
            dll_entries.push((safe_name, entry.path()));
        }
    }
    dll_entries.sort_by_key(|a| a.0.to_ascii_lowercase());
    if dll_entries.is_empty() {
        bail!("no .dll files found in {}", src_dir.display());
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }

    let out_file = File::create(out_path)
        .with_context(|| format!("failed to create archive {}", out_path.display()))?;
    let mut encoder = zstd::stream::write::Encoder::new(BufWriter::new(out_file), level)
        .with_context(|| format!("failed to initialize zstd encoder (level {level})"))?;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().min(u32::MAX as usize) as u32)
        .unwrap_or(1);
    if threads > 1 {
        let _ = encoder.multithread(threads);
    }

    let mut builder = tar::Builder::new(encoder);
    for (name, path) in &dll_entries {
        builder
            .append_path_with_name(path, name)
            .with_context(|| format!("failed adding {name} to tar archive"))?;
    }
    let encoder = builder
        .into_inner()
        .context("failed finalizing tar archive")?;
    let mut writer = encoder
        .finish()
        .context("failed finalizing zstd compression stream")?;
    writer.flush().context("failed flushing archive output")?;
    Ok(dll_entries.len())
}

pub fn extract_dlls_from_tar_zst(
    archive_path: &Path,
    dest_dir: &Path,
    required_dlls: &[String],
) -> Result<()> {
    fs::create_dir_all(dest_dir)
        .with_context(|| format!("failed to create directory {}", dest_dir.display()))?;
    let file = File::open(archive_path)
        .with_context(|| format!("failed to open runtime archive {}", archive_path.display()))?;
    let decoder = zstd::stream::read::Decoder::new(BufReader::new(file))
        .with_context(|| format!("invalid zstd stream in {}", archive_path.display()))?;
    let mut archive = tar::Archive::new(decoder);

    for entry_res in archive
        .entries()
        .with_context(|| format!("invalid tar archive {}", archive_path.display()))?
    {
        let mut entry = entry_res.context("failed reading tar entry")?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let Ok(entry_path) = entry.path() else {
            continue;
        };
        let entry_name = entry_path.to_string_lossy();
        let Some(filename) = safe_dll_basename(&entry_name) else {
            continue;
        };
        let out_path = dest_dir.join(&filename);
        let mut out_file = File::create(&out_path)
            .with_context(|| format!("failed creating {}", out_path.display()))?;
        io::copy(&mut entry, &mut out_file)
            .with_context(|| format!("failed extracting {filename}"))?;
        out_file.flush()?;
    }

    if !required_dlls.is_empty() && !dir_has_all_dlls(dest_dir, required_dlls) {
        let present = dir_filenames_lower(dest_dir);
        let missing: Vec<&str> = required_dlls
            .iter()
            .filter(|d| !present.contains(&d.to_ascii_lowercase()))
            .map(String::as_str)
            .collect();
        bail!(
            "extracted CUDA runtime archive is missing required DLL(s): {}",
            missing.join(", ")
        );
    }
    Ok(())
}

fn build_http_agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .https_only(true)
        .timeout_connect(Some(CONNECT_TIMEOUT))
        .timeout_recv_response(Some(HEADER_TIMEOUT))
        .timeout_per_read(Some(READ_TIMEOUT))
        .timeout_global(None)
        .build()
        .new_agent()
}

fn download_to_file(
    url: &str,
    dest_path: &Path,
    mut on_progress: impl FnMut(u64, Option<u64>),
) -> Result<()> {
    let agent = build_http_agent();
    let mut resp = agent
        .get(url)
        .call()
        .with_context(|| format!("failed to download CUDA runtime from {url}"))?;
    let total = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok());
    if let Some(t) = total
        && t > MAX_RUNTIME_ARCHIVE_BYTES
    {
        bail!("CUDA runtime archive exceeds maximum allowed size ({t} bytes)");
    }

    let mut reader = resp.body_mut().as_reader();
    let mut file = File::create(dest_path)
        .with_context(|| format!("failed creating temp file {}", dest_path.display()))?;
    let mut buf = vec![0u8; COPY_BUF_SIZE];
    let mut downloaded = 0u64;
    let mut last_report = Instant::now();

    loop {
        let n = reader.read(&mut buf).context("failed reading HTTP body")?;
        if n == 0 {
            break;
        }
        downloaded = downloaded.saturating_add(n as u64);
        if downloaded > MAX_RUNTIME_ARCHIVE_BYTES {
            bail!("CUDA runtime archive download exceeded maximum allowed size");
        }
        file.write_all(&buf[..n])
            .context("failed writing archive chunk")?;
        if last_report.elapsed() >= PROGRESS_INTERVAL || total.is_some_and(|t| downloaded >= t) {
            on_progress(downloaded, total);
            last_report = Instant::now();
        }
    }
    file.flush()?;
    on_progress(downloaded, total);
    Ok(())
}

pub fn download_and_extract_runtime(
    manifest: &CudaRuntimeManifest,
    cache_dir: &Path,
    on_progress: impl FnMut(u64, Option<u64>),
) -> Result<PathBuf> {
    validate_download_url(&manifest.download_url)?;
    validate_sha256_hex(&manifest.sha256)?;

    let parent = cache_dir
        .parent()
        .context("runtime cache directory has no parent")?;
    fs::create_dir_all(parent)
        .with_context(|| format!("failed creating cache parent {}", parent.display()))?;

    let temp_archive = parent.join(format!("{}.tar.zst.part", manifest.cuda_version));
    let staging_dir = parent.join(format!("{}.staging", manifest.cuda_version));
    let _ = fs::remove_file(&temp_archive);
    let _ = fs::remove_dir_all(&staging_dir);

    let outcome = (|| -> Result<()> {
        download_to_file(&manifest.download_url, &temp_archive, on_progress)?;
        verify_file_sha256(&temp_archive, &manifest.sha256)?;
        extract_dlls_from_tar_zst(&temp_archive, &staging_dir, &manifest.required_dlls)?;
        if cache_dir.exists() {
            fs::remove_dir_all(cache_dir)
                .with_context(|| format!("failed clearing old runtime {}", cache_dir.display()))?;
        }
        fs::rename(&staging_dir, cache_dir).with_context(|| {
            format!(
                "failed moving staged runtime {} -> {}",
                staging_dir.display(),
                cache_dir.display()
            )
        })?;
        Ok(())
    })();

    let _ = fs::remove_file(&temp_archive);
    if outcome.is_err() {
        let _ = fs::remove_dir_all(&staging_dir);
    }
    outcome?;
    Ok(cache_dir.to_path_buf())
}

pub fn build_child_path(
    prepend_dir: Option<&Path>,
    current_path: Option<&OsStr>,
) -> Result<OsString> {
    let mut paths = Vec::new();
    if let Some(dir) = prepend_dir {
        paths.push(dir.to_path_buf());
    }
    if let Some(current) = current_path {
        paths.extend(std::env::split_paths(current));
    }
    std::env::join_paths(paths).context("failed to join PATH entries")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "anima-launcher-test-{label}-{}-{nanos}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn sha256_bytes(bytes: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(bytes);
        encode_hex_lower(&h.finalize())
    }

    fn sample_manifest() -> CudaRuntimeManifest {
        CudaRuntimeManifest {
            cuda_version: "13.5.1".to_string(),
            archive_name: "AnimaStudio-cuda-runtime-13.5.1-windows-x86_64.tar.zst".to_string(),
            download_url: "https://github.com/zkz098/anima-studio/releases/download/v0.1.0/AnimaStudio-cuda-runtime-13.5.1-windows-x86_64.tar.zst".to_string(),
            sha256: "a".repeat(64),
            required_dlls: vec![
                "cudart64_13.dll".to_string(),
                "cublasLt64_13.dll".to_string(),
            ],
        }
    }

    #[test]
    fn load_manifest_handles_missing_and_bom() {
        let dir = temp_dir("manifest");
        assert!(load_manifest(&dir).expect("missing is ok").is_none());

        let m = sample_manifest();
        let json = format!("\u{feff}{}", serde_json::to_string(&m).expect("serialize"));
        fs::write(dir.join(MANIFEST_FILENAME), json).expect("write manifest");
        assert_eq!(load_manifest(&dir).expect("parse"), Some(m));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn url_and_sha256_validation() {
        let m = sample_manifest();
        assert!(validate_download_url(&m.download_url).is_ok());
        assert!(validate_download_url("").is_err());
        assert!(validate_download_url("https://example.com/runtime.zip").is_err());
        assert!(
            validate_download_url(
                "http://github.com/zkz098/anima-studio/releases/download/v1/a.zip"
            )
            .is_err()
        );

        assert!(validate_sha256_hex(&m.sha256).is_ok());
        assert!(validate_sha256_hex("deadbeef").is_err());
        assert!(validate_sha256_hex(&"z".repeat(64)).is_err());
    }

    #[test]
    fn verify_file_sha256_matches_and_rejects_mismatch() {
        let dir = temp_dir("sha256");
        let file = dir.join("blob.bin");
        let data = b"anima-cuda-runtime";
        fs::write(&file, data).expect("write blob");
        let good = sha256_bytes(data);
        assert!(verify_file_sha256(&file, &good).is_ok());
        assert!(verify_file_sha256(&file, &good.to_ascii_uppercase()).is_ok());
        assert!(verify_file_sha256(&file, &"0".repeat(64)).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn major_minor_parses_semver_prefix() {
        assert_eq!(major_minor("13.5.1"), Some("13.5".to_string()));
        assert_eq!(major_minor("13.5"), Some("13.5".to_string()));
        assert_eq!(major_minor("invalid"), None);
        assert_eq!(major_minor("13."), None);
    }

    #[test]
    fn find_existing_dll_dir_respects_priority_and_detects_missing() {
        let root = temp_dir("resolve");
        let exe_dir = root.join("exe");
        let cache_dir = root.join("cache");
        let env_dir = root.join("env");
        let p1 = root.join("p1");
        let p2 = root.join("p2");
        for d in [&exe_dir, &cache_dir, &env_dir, &p1, &p2] {
            fs::create_dir_all(d).expect("mkdir");
        }
        let m = sample_manifest();

        assert_eq!(
            find_existing_dll_dir(
                &m,
                &exe_dir,
                &cache_dir,
                std::slice::from_ref(&env_dir),
                &[p1.clone(), p2.clone()]
            ),
            DllResolution::Missing
        );

        // Split across PATH dirs should still satisfy AlreadyOnPath
        fs::write(p1.join("cudart64_13.dll"), b"1").expect("write");
        fs::write(p2.join("CUBLASLT64_13.DLL"), b"2").expect("write");
        assert_eq!(
            find_existing_dll_dir(
                &m,
                &exe_dir,
                &cache_dir,
                std::slice::from_ref(&env_dir),
                &[p1.clone(), p2.clone()]
            ),
            DllResolution::AlreadyOnPath
        );

        // Env dir takes precedence over PATH
        fs::write(env_dir.join("cudart64_13.dll"), b"1").expect("write");
        fs::write(env_dir.join("cublasLt64_13.dll"), b"2").expect("write");
        assert_eq!(
            find_existing_dll_dir(
                &m,
                &exe_dir,
                &cache_dir,
                std::slice::from_ref(&env_dir),
                &[p1.clone(), p2.clone()]
            ),
            DllResolution::PrependDir(env_dir.clone())
        );

        // Cache dir takes precedence over env dir
        fs::write(cache_dir.join("cudart64_13.dll"), b"1").expect("write");
        fs::write(cache_dir.join("cublasLt64_13.dll"), b"2").expect("write");
        assert_eq!(
            find_existing_dll_dir(
                &m,
                &exe_dir,
                &cache_dir,
                std::slice::from_ref(&env_dir),
                &[p1.clone(), p2.clone()]
            ),
            DllResolution::PrependDir(cache_dir.clone())
        );

        // Exe dir takes highest precedence
        fs::write(exe_dir.join("cudart64_13.dll"), b"1").expect("write");
        fs::write(exe_dir.join("cublasLt64_13.dll"), b"2").expect("write");
        assert_eq!(
            find_existing_dll_dir(&m, &exe_dir, &cache_dir, &[env_dir], &[p1, p2]),
            DllResolution::AlreadyOnPath
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn safe_dll_basename_rejects_traversal_and_non_dlls() {
        assert_eq!(
            safe_dll_basename("bin/cudart64_13.dll"),
            Some("cudart64_13.dll".to_string())
        );
        assert_eq!(
            safe_dll_basename(r"bin\cublasLt64_13.DLL"),
            Some("cublasLt64_13.DLL".to_string())
        );
        assert_eq!(safe_dll_basename("../evil.dll"), None);
        assert_eq!(safe_dll_basename(r"foo\..\evil.dll"), None);
        assert_eq!(safe_dll_basename("README.txt"), None);
        assert_eq!(safe_dll_basename("dir/"), None);
    }

    #[test]
    fn pack_and_extract_dlls_tar_zst_roundtrip() {
        let root = temp_dir("tar_zst_roundtrip");
        let src = root.join("src");
        let archive_path = root.join("rt.tar.zst");
        let dest = root.join("dest");
        fs::create_dir_all(&src).expect("mkdir src");

        fs::write(src.join("cudart64_13.dll"), b"cudart-payload").expect("write");
        fs::write(src.join("cublasLt64_13.dll"), b"cublaslt-payload").expect("write");
        fs::write(src.join("README.txt"), b"ignored").expect("write");

        let count = pack_dlls_to_tar_zst(&src, &archive_path, DEFAULT_ZSTD_LEVEL).expect("pack");
        assert_eq!(count, 2);
        assert!(archive_path.is_file());

        let required = vec![
            "cudart64_13.dll".to_string(),
            "cublasLt64_13.dll".to_string(),
        ];
        extract_dlls_from_tar_zst(&archive_path, &dest, &required).expect("extract");
        assert_eq!(
            fs::read(dest.join("cudart64_13.dll")).expect("read"),
            b"cudart-payload"
        );
        assert_eq!(
            fs::read(dest.join("cublasLt64_13.dll")).expect("read"),
            b"cublaslt-payload"
        );
        assert!(!dest.join("README.txt").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn extract_dlls_from_tar_zst_filters_safely_and_checks_required() {
        let root = temp_dir("tar_zst");
        let archive_path = root.join("rt.tar.zst");
        let dest_ok = root.join("out_ok");
        let dest_bad = root.join("out_bad");

        {
            let f = File::create(&archive_path).expect("create tar.zst");
            let enc = zstd::stream::write::Encoder::new(f, 3).expect("encoder");
            let mut builder = tar::Builder::new(enc);
            let append_bytes = |b: &mut tar::Builder<_>, path: &str, data: &[u8]| {
                let mut header = tar::Header::new_gnu();
                header.set_size(data.len() as u64);
                header.set_mode(0o644);
                header.set_cksum();
                b.append_data(&mut header, path, data).expect("append");
            };
            append_bytes(&mut builder, "bin/cudart64_13.dll", b"rt");
            append_bytes(&mut builder, "bin/cublasLt64_13.dll", b"blas");
            append_bytes(&mut builder, "README.txt", b"ignored");
            let enc = builder.into_inner().expect("into_inner");
            enc.finish().expect("finish");
        }

        let required = vec![
            "cudart64_13.dll".to_string(),
            "cublasLt64_13.dll".to_string(),
        ];
        extract_dlls_from_tar_zst(&archive_path, &dest_ok, &required).expect("extract ok");
        assert!(dest_ok.join("cudart64_13.dll").is_file());
        assert!(dest_ok.join("cublasLt64_13.dll").is_file());
        assert!(!dest_ok.join("README.txt").exists());

        let missing_req = vec!["missing64_13.dll".to_string()];
        assert!(extract_dlls_from_tar_zst(&archive_path, &dest_bad, &missing_req).is_err());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn build_child_path_prepends_dir() {
        let p = Path::new("/tmp/anima-rt");
        let joined = build_child_path(Some(p), Some(OsStr::new("/usr/bin"))).expect("join");
        let parts: Vec<PathBuf> = std::env::split_paths(&joined).collect();
        assert_eq!(parts[0], p);
        assert_eq!(parts[1], Path::new("/usr/bin"));
    }
}
