use std::path::{Path, PathBuf};

use anyhow::{Result, bail};

use crate::settings::ModelMirrorSetting;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CustomModelCategory {
    #[default]
    Loras,
    DiffusionModels,
    TextEncoders,
    Vae,
    UpscaleModels,
}

impl CustomModelCategory {
    pub const fn subdir(self) -> &'static str {
        match self {
            Self::Loras => "loras",
            Self::DiffusionModels => "diffusion_models",
            Self::TextEncoders => "text_encoders",
            Self::Vae => "vae",
            Self::UpscaleModels => "upscale_models",
        }
    }

    pub const fn all() -> &'static [Self] {
        &[
            Self::Loras,
            Self::DiffusionModels,
            Self::TextEncoders,
            Self::Vae,
            Self::UpscaleModels,
        ]
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedCustomDownload {
    pub url: String,
    pub filename: String,
    pub category: CustomModelCategory,
    pub dest_path: PathBuf,
    pub sha256: Option<String>,
    pub send_hf_auth: bool,
}

pub fn resolve_custom_download(
    raw_input: &str,
    category: CustomModelCategory,
    filename_override: &str,
    sha256_input: &str,
    mirror: ModelMirrorSetting,
    models_dir: &Path,
) -> Result<ResolvedCustomDownload> {
    let trimmed = raw_input.trim();
    if trimmed.is_empty() {
        bail!("URL or repo:path is required");
    }

    let url = resolve_source_url(trimmed, mirror)?;
    let filename = resolve_filename(&url, filename_override)?;
    let sha256 = parse_optional_sha256(sha256_input)?;
    let send_hf_auth = is_hf_host(&url);
    let dest_path = models_dir.join(category.subdir()).join(&filename);

    Ok(ResolvedCustomDownload {
        url,
        filename,
        category,
        dest_path,
        sha256,
        send_hf_auth,
    })
}

fn is_hf_host(url: &str) -> bool {
    url.starts_with("https://huggingface.co/") || url.starts_with("https://hf-mirror.com/")
}

fn resolve_source_url(input: &str, mirror: ModelMirrorSetting) -> Result<String> {
    if input.starts_with("https://") {
        return Ok(normalize_direct_https_url(input, mirror));
    }
    if input.starts_with("http://") {
        bail!("Only HTTPS URLs are allowed");
    }
    if input.contains("://") {
        bail!("Unsupported URL scheme; use https:// or owner/repo:path");
    }
    if let Some((repo, rel_path)) = input.split_once(':') {
        return build_shorthand_url(repo, rel_path, mirror);
    }
    bail!("Enter an https:// URL or owner/repo:path/to/file")
}

fn build_shorthand_url(repo: &str, rel_path: &str, mirror: ModelMirrorSetting) -> Result<String> {
    let repo = repo.trim();
    let rel_path = rel_path.trim();
    validate_repo_id(repo)?;
    validate_repo_rel_path(rel_path)?;

    let url = match mirror {
        ModelMirrorSetting::HuggingFace => {
            format!("https://huggingface.co/{repo}/resolve/main/{rel_path}")
        }
        ModelMirrorSetting::HfMirror => {
            format!("https://hf-mirror.com/{repo}/resolve/main/{rel_path}")
        }
        ModelMirrorSetting::ModelScope => {
            format!("https://modelscope.cn/models/{repo}/resolve/master/{rel_path}")
        }
    };
    Ok(url)
}

fn validate_repo_id(repo: &str) -> Result<()> {
    let mut parts = repo.split('/');
    let owner = parts.next().unwrap_or_default();
    let name = parts.next().unwrap_or_default();
    let extra = parts.next();
    if owner.is_empty() || name.is_empty() || extra.is_some() {
        bail!("Repository must be in owner/name format");
    }
    for seg in [owner, name] {
        if seg == "." || seg == ".." || seg.chars().any(char::is_whitespace) {
            bail!("Invalid repository name");
        }
    }
    Ok(())
}

fn validate_repo_rel_path(rel_path: &str) -> Result<()> {
    if rel_path.is_empty() || rel_path.starts_with('/') || rel_path.contains('\\') {
        bail!("Invalid file path inside repository");
    }
    for seg in rel_path.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            bail!("Invalid segment in repository file path");
        }
    }
    Ok(())
}

fn normalize_direct_https_url(raw: &str, mirror: ModelMirrorSetting) -> String {
    if let Some(rest) = raw.strip_prefix("https://huggingface.co/") {
        let normalized = rest.replace("/blob/", "/resolve/");
        let host = if mirror == ModelMirrorSetting::HfMirror {
            "hf-mirror.com"
        } else {
            "huggingface.co"
        };
        return format!("https://{host}/{normalized}");
    }
    if let Some(rest) = raw.strip_prefix("https://hf-mirror.com/") {
        let normalized = rest.replace("/blob/", "/resolve/");
        let host = if mirror == ModelMirrorSetting::HuggingFace {
            "huggingface.co"
        } else {
            "hf-mirror.com"
        };
        return format!("https://{host}/{normalized}");
    }
    if let Some(rest) = raw.strip_prefix("https://modelscope.cn/") {
        let normalized = rest.replace("/file/view/", "/resolve/");
        return format!("https://modelscope.cn/{normalized}");
    }
    raw.to_string()
}

fn resolve_filename(url: &str, filename_override: &str) -> Result<String> {
    let override_trimmed = filename_override.trim();
    let candidate = if !override_trimmed.is_empty() {
        override_trimmed
    } else {
        let without_frag = url.split('#').next().unwrap_or(url);
        let without_query = without_frag.split('?').next().unwrap_or(without_frag);
        without_query.rsplit('/').next().unwrap_or_default()
    };
    validate_filename(candidate)?;
    Ok(candidate.to_string())
}

fn validate_filename(name: &str) -> Result<()> {
    if name.is_empty() || name == "." || name == ".." {
        bail!("Could not determine a valid filename; specify Filename override");
    }
    if name.contains('/') || name.contains('\\') || name.contains('\0') || name.contains("..") {
        bail!("Filename must not contain path separators or '..'");
    }
    Ok(())
}

fn parse_optional_sha256(raw: &str) -> Result<Option<String>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.len() != 64 || !trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
        bail!("SHA-256 must be exactly 64 hexadecimal characters");
    }
    Ok(Some(trimmed.to_ascii_lowercase()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shorthand_resolves_across_all_three_mirrors() {
        let models = Path::new("/models");

        let hf = resolve_custom_download(
            "owner/repo:sub/model.safetensors",
            CustomModelCategory::Loras,
            "",
            "",
            ModelMirrorSetting::HuggingFace,
            models,
        )
        .expect("hf shorthand");
        assert_eq!(
            hf.url,
            "https://huggingface.co/owner/repo/resolve/main/sub/model.safetensors"
        );
        assert_eq!(hf.filename, "model.safetensors");
        assert_eq!(
            hf.dest_path,
            PathBuf::from("/models/loras/model.safetensors")
        );
        assert!(hf.send_hf_auth);

        let hfm = resolve_custom_download(
            "owner/repo:sub/model.safetensors",
            CustomModelCategory::DiffusionModels,
            "",
            "",
            ModelMirrorSetting::HfMirror,
            models,
        )
        .expect("hf-mirror shorthand");
        assert_eq!(
            hfm.url,
            "https://hf-mirror.com/owner/repo/resolve/main/sub/model.safetensors"
        );
        assert!(hfm.send_hf_auth);

        let ms = resolve_custom_download(
            "owner/repo:sub/model.safetensors",
            CustomModelCategory::Vae,
            "",
            "",
            ModelMirrorSetting::ModelScope,
            models,
        )
        .expect("modelscope shorthand");
        assert_eq!(
            ms.url,
            "https://modelscope.cn/models/owner/repo/resolve/master/sub/model.safetensors"
        );
        assert!(!ms.send_hf_auth);
    }

    #[test]
    fn normalizes_hf_blob_and_rewrites_mirror() {
        let models = Path::new("/models");
        let r = resolve_custom_download(
            "https://huggingface.co/circlestone-labs/Anima/blob/main/split_files/vae/qwen_image_vae.safetensors?download=true",
            CustomModelCategory::Vae,
            "",
            "",
            ModelMirrorSetting::HfMirror,
            models,
        )
        .expect("hf blob -> hf-mirror resolve");
        assert_eq!(
            r.url,
            "https://hf-mirror.com/circlestone-labs/Anima/resolve/main/split_files/vae/qwen_image_vae.safetensors?download=true"
        );
        assert_eq!(r.filename, "qwen_image_vae.safetensors");
        assert!(r.send_hf_auth);

        let back = resolve_custom_download(
            "https://hf-mirror.com/owner/repo/blob/main/lora.safetensors",
            CustomModelCategory::Loras,
            "",
            "",
            ModelMirrorSetting::HuggingFace,
            models,
        )
        .expect("hf-mirror -> hf");
        assert_eq!(
            back.url,
            "https://huggingface.co/owner/repo/resolve/main/lora.safetensors"
        );
        assert!(back.send_hf_auth);
    }

    #[test]
    fn normalizes_modelscope_file_view_and_disables_hf_auth() {
        let models = Path::new("/models");
        let r = resolve_custom_download(
            "https://modelscope.cn/models/owner/repo/file/view/master/lora.safetensors",
            CustomModelCategory::Loras,
            "",
            "",
            ModelMirrorSetting::ModelScope,
            models,
        )
        .expect("modelscope normalize");
        assert_eq!(
            r.url,
            "https://modelscope.cn/models/owner/repo/resolve/master/lora.safetensors"
        );
        assert!(!r.send_hf_auth);

        let third_party = resolve_custom_download(
            "https://example.com/files/upscaler.pth?v=1",
            CustomModelCategory::UpscaleModels,
            "",
            "",
            ModelMirrorSetting::HuggingFace,
            models,
        )
        .expect("third party https");
        assert!(!third_party.send_hf_auth);
        assert_eq!(third_party.filename, "upscaler.pth");
    }

    #[test]
    fn filename_override_and_sha256_validation() {
        let models = Path::new("/models");
        let valid_sha = "A".repeat(64);
        let r = resolve_custom_download(
            "https://example.com/download?id=42",
            CustomModelCategory::Loras,
            "my_lora.safetensors",
            &valid_sha,
            ModelMirrorSetting::HuggingFace,
            models,
        )
        .expect("override valid");
        assert_eq!(r.filename, "my_lora.safetensors");
        assert_eq!(r.sha256, Some("a".repeat(64)));

        assert!(
            resolve_custom_download(
                "https://example.com/a.safetensors",
                CustomModelCategory::Loras,
                "",
                "not-a-sha",
                ModelMirrorSetting::HuggingFace,
                models,
            )
            .is_err()
        );
    }

    #[test]
    fn rejects_insecure_and_path_traversal_inputs() {
        let models = Path::new("/models");
        for bad_url in [
            "",
            "http://example.com/a.safetensors",
            "ftp://example.com/a.safetensors",
            "owner/repo:../evil.safetensors",
            "onlyone:file.safetensors",
            "a/b/c:file.safetensors",
        ] {
            assert!(
                resolve_custom_download(
                    bad_url,
                    CustomModelCategory::Loras,
                    "",
                    "",
                    ModelMirrorSetting::HuggingFace,
                    models,
                )
                .is_err(),
                "expected error for {bad_url:?}"
            );
        }

        for bad_name in ["../evil.safetensors", "sub/file.safetensors", "a\\b", ".."] {
            assert!(
                resolve_custom_download(
                    "https://example.com/file.safetensors",
                    CustomModelCategory::Loras,
                    bad_name,
                    "",
                    ModelMirrorSetting::HuggingFace,
                    models,
                )
                .is_err(),
                "expected error for filename {bad_name:?}"
            );
        }
    }
}
