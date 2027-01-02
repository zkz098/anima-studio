use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anima_weights::ModelInfo;
use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};
use tokio_util::sync::CancellationToken;

use crate::settings::ModelMirrorSetting;

const CHUNK_SIZE: usize = 64 * 1024;
const PROGRESS_INTERVAL: Duration = Duration::from_millis(120);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(20);
const HEADER_TIMEOUT: Duration = Duration::from_secs(30);
const READ_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetKind {
    Tokenizer,
    TextEncoder,
    Vae,
    DiffusionModel,
}

#[derive(Debug, Clone, Copy)]
pub struct CatalogEntry {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub kind: AssetKind,
    pub required: bool,
    pub recommended: bool,
    pub local_rel_path: &'static str,
    pub hf_repo: &'static str,
    pub hf_path: &'static str,
    pub ms_repo: &'static str,
    pub ms_path: &'static str,
    pub size_bytes: u64,
    pub sha256: &'static str,
}

pub const CATALOG: &[CatalogEntry] = &[
    CatalogEntry {
        id: "qwen3_tokenizer",
        name: "Qwen3 Tokenizer",
        description: "Tokenizer for Qwen3-0.6B prompt encoding (qwen25_tokenizer/tokenizer.json).",
        kind: AssetKind::Tokenizer,
        required: true,
        recommended: true,
        local_rel_path: "qwen25_tokenizer/tokenizer.json",
        hf_repo: "Qwen/Qwen3-0.6B",
        hf_path: "tokenizer.json",
        ms_repo: "Qwen/Qwen3-0.6B",
        ms_path: "tokenizer.json",
        size_bytes: 11_422_654,
        sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    },
    CatalogEntry {
        id: "t5_tokenizer",
        name: "T5 Tokenizer",
        description: "Tokenizer for T5XXL emphasis encoding (t5_tokenizer/tokenizer.json).",
        kind: AssetKind::Tokenizer,
        required: true,
        recommended: true,
        local_rel_path: "t5_tokenizer/tokenizer.json",
        hf_repo: "google-t5/t5-base",
        hf_path: "tokenizer.json",
        ms_repo: "AI-ModelScope/t5-base",
        ms_path: "tokenizer.json",
        size_bytes: 1_389_353,
        sha256: "d2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066",
    },
    CatalogEntry {
        id: "qwen3_06b_te",
        name: "Qwen3-0.6B Text Encoder",
        description: "Official Anima text encoder (qwen_3_06b_base.safetensors).",
        kind: AssetKind::TextEncoder,
        required: true,
        recommended: true,
        local_rel_path: "text_encoders/qwen_3_06b_base.safetensors",
        hf_repo: "circlestone-labs/Anima",
        hf_path: "split_files/text_encoders/qwen_3_06b_base.safetensors",
        ms_repo: "circlestone-labs/Anima",
        ms_path: "split_files/text_encoders/qwen_3_06b_base.safetensors",
        size_bytes: 1_192_135_096,
        sha256: "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba",
    },
    CatalogEntry {
        id: "qwen_image_vae",
        name: "Qwen-Image VAE",
        description: "Official Anima VAE decoder/encoder (qwen_image_vae.safetensors).",
        kind: AssetKind::Vae,
        required: true,
        recommended: true,
        local_rel_path: "vae/qwen_image_vae.safetensors",
        hf_repo: "circlestone-labs/Anima",
        hf_path: "split_files/vae/qwen_image_vae.safetensors",
        ms_repo: "circlestone-labs/Anima",
        ms_path: "split_files/vae/qwen_image_vae.safetensors",
        size_bytes: 253_806_246,
        sha256: "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f",
    },
    CatalogEntry {
        id: "anima_aesthetic_v1_1",
        name: "Anima Aesthetic v1.1",
        description: "Recommended official Anima DiT checkpoint for anime illustrations.",
        kind: AssetKind::DiffusionModel,
        required: false,
        recommended: true,
        local_rel_path: "diffusion_models/anima-aesthetic-v1.1.safetensors",
        hf_repo: "circlestone-labs/Anima",
        hf_path: "split_files/diffusion_models/anima-aesthetic-v1.1.safetensors",
        ms_repo: "circlestone-labs/Anima",
        ms_path: "split_files/diffusion_models/anima-aesthetic-v1.1.safetensors",
        size_bytes: 4_182_230_656,
        sha256: "3c1868387a3a1ff504bbb87c33678321965ead381fcf87afbd0264daa600c082",
    },
    CatalogEntry {
        id: "anima_turbo_v1_2b",
        name: "Anima Turbo v1.2b",
        description: "Fast distilled official Anima DiT checkpoint.",
        kind: AssetKind::DiffusionModel,
        required: false,
        recommended: false,
        local_rel_path: "diffusion_models/anima-turbo-v1.2b.safetensors",
        hf_repo: "circlestone-labs/Anima",
        hf_path: "split_files/diffusion_models/anima-turbo-v1.2b.safetensors",
        ms_repo: "circlestone-labs/Anima",
        ms_path: "split_files/diffusion_models/anima-turbo-v1.2b.safetensors",
        size_bytes: 4_182_230_656,
        sha256: "15e47432107d9786008f9f0e0825b84db65f5b1a83f9cb6bdae08bd612abc25e",
    },
    CatalogEntry {
        id: "anima_base_v1_0",
        name: "Anima Base v1.0",
        description: "Official Anima base DiT checkpoint.",
        kind: AssetKind::DiffusionModel,
        required: false,
        recommended: false,
        local_rel_path: "diffusion_models/anima-base-v1.0.safetensors",
        hf_repo: "circlestone-labs/Anima",
        hf_path: "split_files/diffusion_models/anima-base-v1.0.safetensors",
        ms_repo: "circlestone-labs/Anima",
        ms_path: "split_files/diffusion_models/anima-base-v1.0.safetensors",
        size_bytes: 4_182_218_328,
        sha256: "bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e",
    },
    CatalogEntry {
        id: "moss_image_sft_int8_convrot",
        name: "MOSS-Image SFT (INT8 ConvRot)",
        description: "OpenMOSS 5B single-stream DiT (SFT, INT8+ConvRot) for bilingual text rendering and layout control.",
        kind: AssetKind::DiffusionModel,
        required: false,
        recommended: false,
        local_rel_path: "diffusion_models/moss_image_sft_int8_convrot.safetensors",
        hf_repo: "Comfy-Org/MOSS-Image",
        hf_path: "diffusion_models/moss_image_sft_int8_convrot.safetensors",
        ms_repo: "Comfy-Org/MOSS-Image",
        ms_path: "diffusion_models/moss_image_sft_int8_convrot.safetensors",
        size_bytes: 5_413_698_958,
        sha256: "b4d1475bc7eeffd7b809e82ea13a1fba1fb85c4e18365af3813722faa5c0fe4f",
    },
    CatalogEntry {
        id: "moss_image_base_int8_convrot",
        name: "MOSS-Image Base (INT8 ConvRot)",
        description: "OpenMOSS 5B base DiT (INT8+ConvRot) for fine-tuning and experimentation.",
        kind: AssetKind::DiffusionModel,
        required: false,
        recommended: false,
        local_rel_path: "diffusion_models/moss_image_base_int8_convrot.safetensors",
        hf_repo: "Comfy-Org/MOSS-Image",
        hf_path: "diffusion_models/moss_image_base_int8_convrot.safetensors",
        ms_repo: "Comfy-Org/MOSS-Image",
        ms_path: "diffusion_models/moss_image_base_int8_convrot.safetensors",
        size_bytes: 5_413_698_958,
        sha256: "f601c1e1161915fb3fea003da0c1782e374dd960fbb3978bc0e4e3fa1f2d8e6f",
    },
    CatalogEntry {
        id: "flux2_vae_small",
        name: "FLUX.2 VAE (Small)",
        description: "128ch patchified FLUX.2 VAE decoder/encoder required by MOSS-Image.",
        kind: AssetKind::Vae,
        required: false,
        recommended: false,
        local_rel_path: "vae/flux2-vae_small.safetensors",
        hf_repo: "Comfy-Org/MOSS-Image",
        hf_path: "vae/flux2-vae_small.safetensors",
        ms_repo: "Comfy-Org/MOSS-Image",
        ms_path: "vae/flux2-vae_small.safetensors",
        size_bytes: 249_521_340,
        sha256: "d8d52ba036475f5fb07c8b435e176d3d97ebfa82f0d1a1c317f9cc1e25bd013b",
    },
    CatalogEntry {
        id: "qwen35_9b_int8_convrot",
        name: "Qwen3.5-9B (INT8 ConvRot)",
        description: "Hybrid Gated-DeltaNet + Gated-Attention text encoder for MOSS-Image.",
        kind: AssetKind::TextEncoder,
        required: false,
        recommended: false,
        local_rel_path: "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
        hf_repo: "Comfy-Org/MOSS-Image",
        hf_path: "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
        ms_repo: "Comfy-Org/MOSS-Image",
        ms_path: "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
        size_bytes: 9_748_121_532,
        sha256: "32e3787472f708fa5f83624acbf5ef23f7fc89c439e05065ea57cfe5a97f025a",
    },
];

pub const fn mirror_display_name(mirror: ModelMirrorSetting) -> &'static str {
    match mirror {
        ModelMirrorSetting::HuggingFace => "HuggingFace",
        ModelMirrorSetting::HfMirror => "HF-Mirror",
        ModelMirrorSetting::ModelScope => "ModelScope",
    }
}

pub fn find_entry(id: &str) -> Option<&'static CatalogEntry> {
    CATALOG.iter().find(|e| e.id == id)
}

impl CatalogEntry {
    pub fn url_for(&self, mirror: ModelMirrorSetting) -> String {
        match mirror {
            ModelMirrorSetting::HuggingFace => {
                format!(
                    "https://huggingface.co/{}/resolve/main/{}",
                    self.hf_repo, self.hf_path
                )
            }
            ModelMirrorSetting::HfMirror => {
                format!(
                    "https://hf-mirror.com/{}/resolve/main/{}",
                    self.hf_repo, self.hf_path
                )
            }
            ModelMirrorSetting::ModelScope => {
                format!(
                    "https://modelscope.cn/models/{}/resolve/master/{}",
                    self.ms_repo, self.ms_path
                )
            }
        }
    }

    pub fn auth_bearer_for<'a>(
        &self,
        mirror: ModelMirrorSetting,
        hf_token: &'a str,
    ) -> Option<&'a str> {
        let trimmed = hf_token.trim();
        if trimmed.is_empty() || mirror == ModelMirrorSetting::ModelScope {
            None
        } else {
            Some(trimmed)
        }
    }

    pub fn dest_path(&self, models_dir: &Path, tokenizer_dir: &Path) -> PathBuf {
        match self.kind {
            AssetKind::Tokenizer => tokenizer_dir.join(self.local_rel_path),
            AssetKind::TextEncoder | AssetKind::Vae | AssetKind::DiffusionModel => {
                models_dir.join(self.local_rel_path)
            }
        }
    }

    pub fn local_status(&self, models_dir: &Path, tokenizer_dir: &Path) -> LocalAssetStatus {
        if self.kind == AssetKind::Tokenizer && is_tokenizer_installed(self.id, tokenizer_dir) {
            return LocalAssetStatus::Installed;
        }
        let dest = self.dest_path(models_dir, tokenizer_dir);
        if dest.metadata().is_ok_and(|m| m.is_file() && m.len() > 0) {
            return LocalAssetStatus::Installed;
        }
        let part = part_path_for(&dest);
        if let Ok(meta) = part.metadata()
            && meta.is_file()
            && meta.len() > 0
        {
            return LocalAssetStatus::Partial(meta.len());
        }
        LocalAssetStatus::Missing
    }
}

pub fn part_path_for(dest_path: &Path) -> PathBuf {
    let mut os = dest_path.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

fn is_non_empty_file(path: &Path) -> bool {
    path.metadata().is_ok_and(|m| m.is_file() && m.len() > 0)
}

fn is_tokenizer_installed(id: &str, tokenizer_dir: &Path) -> bool {
    match id {
        "qwen3_tokenizer" => {
            is_non_empty_file(&tokenizer_dir.join("qwen25_tokenizer/tokenizer.json"))
                || is_non_empty_file(&tokenizer_dir.join("qwen/tokenizer.json"))
                || (is_non_empty_file(&tokenizer_dir.join("qwen25_tokenizer/vocab.json"))
                    && is_non_empty_file(&tokenizer_dir.join("qwen25_tokenizer/merges.txt")))
        }
        "t5_tokenizer" => {
            is_non_empty_file(&tokenizer_dir.join("t5_tokenizer/tokenizer.json"))
                || is_non_empty_file(&tokenizer_dir.join("t5/tokenizer.json"))
        }
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalAssetStatus {
    Installed,
    Partial(u64),
    Missing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissingSummary {
    pub missing_tokenizers: bool,
    pub missing_text_encoder: bool,
    pub missing_vae: bool,
    pub missing_dit: bool,
}

impl MissingSummary {
    pub fn any_missing(&self) -> bool {
        self.missing_tokenizers || self.missing_text_encoder || self.missing_vae || self.missing_dit
    }
}

pub fn missing_summary(
    models_dir: &Path,
    tokenizer_dir: &Path,
    models: &[ModelInfo],
) -> MissingSummary {
    let missing_tokenizers = CATALOG.iter().any(|e| {
        e.required
            && e.kind == AssetKind::Tokenizer
            && e.local_status(models_dir, tokenizer_dir) != LocalAssetStatus::Installed
    });
    let missing_text_encoder = CATALOG.iter().any(|e| {
        e.required
            && e.kind == AssetKind::TextEncoder
            && e.local_status(models_dir, tokenizer_dir) != LocalAssetStatus::Installed
    });
    let missing_vae = CATALOG.iter().any(|e| {
        e.required
            && e.kind == AssetKind::Vae
            && e.local_status(models_dir, tokenizer_dir) != LocalAssetStatus::Installed
    });
    let missing_dit = !models.iter().any(|m| m.category == "diffusion_models");
    MissingSummary {
        missing_tokenizers,
        missing_text_encoder,
        missing_vae,
        missing_dit,
    }
}

pub fn missing_tokenizer_ids(models_dir: &Path, tokenizer_dir: &Path) -> Vec<&'static str> {
    CATALOG
        .iter()
        .filter(|e| {
            e.kind == AssetKind::Tokenizer
                && e.local_status(models_dir, tokenizer_dir) != LocalAssetStatus::Installed
        })
        .map(|e| e.id)
        .collect()
}

pub fn missing_starter_pack_ids(
    models_dir: &Path,
    tokenizer_dir: &Path,
    models: &[ModelInfo],
) -> Vec<&'static str> {
    let has_dit = models.iter().any(|m| m.category == "diffusion_models");
    CATALOG
        .iter()
        .filter(|e| {
            if !e.recommended {
                return false;
            }
            if e.kind == AssetKind::DiffusionModel && has_dit {
                return false;
            }
            e.local_status(models_dir, tokenizer_dir) != LocalAssetStatus::Installed
        })
        .map(|e| e.id)
        .collect()
}

pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadPhase {
    Downloading,
    Verifying,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadOutcome {
    Completed,
    Cancelled,
}

pub struct DownloadProgress {
    pub phase: DownloadPhase,
    pub downloaded: u64,
    pub total: u64,
    pub bytes_per_sec: f64,
}

pub fn download_file_resumable<F>(
    url: &str,
    dest_path: &Path,
    expected_size: u64,
    expected_sha256: Option<&str>,
    auth_bearer: Option<&str>,
    cancel: &CancellationToken,
    on_progress: F,
) -> Result<DownloadOutcome>
where
    F: FnMut(DownloadProgress),
{
    download_file_resumable_impl(
        url,
        dest_path,
        expected_size,
        expected_sha256,
        auth_bearer,
        true,
        cancel,
        on_progress,
    )
}

#[allow(clippy::too_many_arguments)]
fn download_file_resumable_impl<F>(
    url: &str,
    dest_path: &Path,
    expected_size: u64,
    expected_sha256: Option<&str>,
    auth_bearer: Option<&str>,
    https_only: bool,
    cancel: &CancellationToken,
    mut on_progress: F,
) -> Result<DownloadOutcome>
where
    F: FnMut(DownloadProgress),
{
    if let Some(parent) = dest_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }

    let part_path = part_path_for(dest_path);
    let existing = prepare_part_file(&part_path, expected_size)?;

    if expected_size == 0 || existing < expected_size {
        let agent = build_http_agent(https_only);
        let outcome = fetch_into_part(
            &agent,
            url,
            &part_path,
            existing,
            expected_size,
            auth_bearer,
            cancel,
            &mut on_progress,
        )?;
        if outcome == DownloadOutcome::Cancelled {
            return Ok(DownloadOutcome::Cancelled);
        }
    }

    if let Some(sha) = expected_sha256 {
        on_progress(DownloadProgress {
            phase: DownloadPhase::Verifying,
            downloaded: expected_size,
            total: expected_size,
            bytes_per_sec: 0.0,
        });
        if !verify_sha256_file(&part_path, sha, cancel)? {
            return Ok(DownloadOutcome::Cancelled);
        }
    } else {
        validate_unverified_part(&part_path, dest_path)?;
    }

    promote_part_file(&part_path, dest_path)?;
    Ok(DownloadOutcome::Completed)
}

fn validate_unverified_part(part_path: &Path, dest_path: &Path) -> Result<()> {
    let len = part_path.metadata().map(|m| m.len()).unwrap_or(0);
    if len == 0 {
        let _ = fs::remove_file(part_path);
        bail!("downloaded file is empty: {}", dest_path.display());
    }
    let is_safetensors = dest_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"));
    if is_safetensors && let Err(err) = anima_weights::inspect_safetensors(part_path, "custom") {
        let _ = fs::remove_file(part_path);
        bail!(
            "downloaded file is not a valid safetensors archive ({}): {err}",
            dest_path.display()
        );
    }
    Ok(())
}

fn build_http_agent(https_only: bool) -> ureq::Agent {
    ureq::Agent::config_builder()
        .https_only(https_only)
        .http_status_as_error(false)
        .timeout_connect(Some(CONNECT_TIMEOUT))
        .timeout_recv_response(Some(HEADER_TIMEOUT))
        .timeout_per_read(Some(READ_TIMEOUT))
        .timeout_global(None)
        .build()
        .new_agent()
}

fn prepare_part_file(part_path: &Path, expected_size: u64) -> Result<u64> {
    let len = match part_path.metadata() {
        Ok(m) if m.is_file() => m.len(),
        _ => 0,
    };
    if expected_size > 0 && len > expected_size {
        let file = OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(part_path)
            .with_context(|| format!("failed to truncate oversized {}", part_path.display()))?;
        drop(file);
        return Ok(0);
    }
    Ok(len)
}

#[allow(clippy::too_many_arguments)]
fn fetch_into_part<F>(
    agent: &ureq::Agent,
    url: &str,
    part_path: &Path,
    mut existing: u64,
    expected_size: u64,
    auth_bearer: Option<&str>,
    cancel: &CancellationToken,
    on_progress: &mut F,
) -> Result<DownloadOutcome>
where
    F: FnMut(DownloadProgress),
{
    let mut allow_retry_416 = true;
    loop {
        if cancel.is_cancelled() {
            return Ok(DownloadOutcome::Cancelled);
        }
        let mut req = agent.get(url).header(
            "User-Agent",
            concat!("anima-studio/", env!("CARGO_PKG_VERSION")),
        );
        if let Some(tok) = auth_bearer {
            req = req.header("Authorization", format!("Bearer {tok}"));
        }
        if existing > 0 {
            req = req.header("Range", format!("bytes={existing}-"));
        }

        let mut resp = req
            .call()
            .with_context(|| format!("HTTP request failed for {url}"))?;
        let status = resp.status().as_u16();

        if status == 416 && existing > 0 && allow_retry_416 {
            allow_retry_416 = false;
            existing = 0;
            let _ = fs::remove_file(part_path);
            continue;
        }
        if status != 200 && status != 206 {
            bail!("HTTP {status} while downloading {url}");
        }

        let (mut file, start_offset) = open_part_for_status(part_path, status, existing)?;
        let total = if expected_size > 0 {
            expected_size
        } else {
            resp.body()
                .content_length()
                .map(|cl| start_offset.saturating_add(cl))
                .unwrap_or(0)
        };

        return stream_response_body(
            &mut resp,
            &mut file,
            start_offset,
            total,
            cancel,
            on_progress,
        );
    }
}

fn open_part_for_status(part_path: &Path, status: u16, existing: u64) -> Result<(File, u64)> {
    if status == 206 && existing > 0 {
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(part_path)
            .with_context(|| format!("failed to open {} for resume", part_path.display()))?;
        Ok((file, existing))
    } else {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(part_path)
            .with_context(|| format!("failed to create {}", part_path.display()))?;
        Ok((file, 0))
    }
}

fn stream_response_body<F>(
    resp: &mut ureq::http::Response<ureq::Body>,
    file: &mut File,
    start_offset: u64,
    total: u64,
    cancel: &CancellationToken,
    on_progress: &mut F,
) -> Result<DownloadOutcome>
where
    F: FnMut(DownloadProgress),
{
    let mut reader = resp.body_mut().as_reader();
    let mut buf = vec![0u8; CHUNK_SIZE];
    let mut downloaded = start_offset;
    let started_at = Instant::now();
    let mut last_report = Instant::now();

    loop {
        if cancel.is_cancelled() {
            let _ = file.flush();
            return Ok(DownloadOutcome::Cancelled);
        }
        let n = reader.read(&mut buf).context("failed reading HTTP body")?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .context("failed writing download chunk")?;
        downloaded = downloaded.saturating_add(n as u64);

        let done = total > 0 && downloaded >= total;
        if done || last_report.elapsed() >= PROGRESS_INTERVAL {
            let elapsed = started_at.elapsed().as_secs_f64().max(0.001);
            let session_bytes = downloaded.saturating_sub(start_offset) as f64;
            on_progress(DownloadProgress {
                phase: DownloadPhase::Downloading,
                downloaded,
                total,
                bytes_per_sec: session_bytes / elapsed,
            });
            last_report = Instant::now();
        }
    }

    file.flush().context("failed flushing partial download")?;
    Ok(DownloadOutcome::Completed)
}

fn verify_sha256_file(
    part_path: &Path,
    expected_sha256: &str,
    cancel: &CancellationToken,
) -> Result<bool> {
    let mut file = File::open(part_path)
        .with_context(|| format!("failed to open {} for checksum", part_path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; CHUNK_SIZE];
    loop {
        if cancel.is_cancelled() {
            return Ok(false);
        }
        let n = file
            .read(&mut buf)
            .context("failed reading file for SHA-256")?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let actual_hex = bytes_to_hex(&digest);
    if !actual_hex.eq_ignore_ascii_case(expected_sha256) {
        let _ = fs::remove_file(part_path);
        bail!(
            "SHA-256 mismatch for {}: expected {expected_sha256}, got {actual_hex}",
            part_path.display()
        );
    }
    Ok(true)
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn promote_part_file(part_path: &Path, dest_path: &Path) -> Result<()> {
    if dest_path.exists() {
        let _ = fs::remove_file(dest_path);
    }
    fs::rename(part_path, dest_path).with_context(|| {
        format!(
            "failed to move {} to {}",
            part_path.display(),
            dest_path.display()
        )
    })?;
    Ok(())
}

#[cfg(test)]
#[path = "model_hub_tests.rs"]
mod tests;
