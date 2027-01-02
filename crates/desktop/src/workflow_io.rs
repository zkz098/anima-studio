use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use anima_core::{WorkflowGraph, extract_workflow_from_image_bytes};
use anyhow::{Context, Result, bail};
use serde_json::Value;

pub enum DroppedAction {
    LoadWorkflow(WorkflowGraph, String),
    LoadImagePath(PathBuf),
}

/// Recursively strips `Value::Null` entries because TOML does not support null values.
fn strip_json_nulls(value: &Value) -> Option<Value> {
    match value {
        Value::Null => None,
        Value::Array(items) => {
            let cleaned: Vec<Value> = items.iter().filter_map(strip_json_nulls).collect();
            Some(Value::Array(cleaned))
        }
        Value::Object(map) => {
            let mut cleaned = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                if let Some(cv) = strip_json_nulls(v) {
                    cleaned.insert(k.clone(), cv);
                }
            }
            Some(Value::Object(cleaned))
        }
        other => Some(other.clone()),
    }
}

fn sanitize_workflow_for_toml(workflow: &WorkflowGraph) -> WorkflowGraph {
    let mut cleaned = workflow.clone();
    for node in &mut cleaned.nodes {
        node.params = node
            .params
            .iter()
            .filter_map(|(k, v)| strip_json_nulls(v).map(|cv| (k.clone(), cv)))
            .collect();
    }
    cleaned
}

pub fn serialize_workflow_toml(workflow: &WorkflowGraph) -> Result<String> {
    let sanitized = sanitize_workflow_for_toml(workflow);
    toml::to_string_pretty(&sanitized).context("failed to serialize workflow to TOML")
}

pub fn deserialize_workflow_toml(raw: &str) -> Result<WorkflowGraph> {
    toml::from_str(raw).context("failed to parse workflow TOML")
}

pub fn save_workflow_toml(path: &Path, workflow: &WorkflowGraph) -> Result<()> {
    write_workflow_text(path, &serialize_workflow_toml(workflow)?)
}

pub fn save_workflow_json(path: &Path, workflow: &WorkflowGraph) -> Result<()> {
    let json = serde_json::to_string_pretty(workflow).context("failed to serialize workflow")?;
    write_workflow_text(path, &json)
}

fn write_workflow_text(path: &Path, text: &str) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    std::fs::write(path, text)
        .with_context(|| format!("failed to write workflow to {}", path.display()))?;
    Ok(())
}

/// Saves a workflow choosing format by file extension (`.json` -> JSON, otherwise TOML).
pub fn save_workflow_file(path: &Path, workflow: &WorkflowGraph) -> Result<()> {
    let is_json = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    if is_json {
        save_workflow_json(path, workflow)
    } else {
        save_workflow_toml(path, workflow)
    }
}

pub fn load_workflow_json(path: &Path) -> Result<WorkflowGraph> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read workflow {}", path.display()))?;
    let wf: WorkflowGraph = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse workflow JSON in {}", path.display()))?;
    Ok(wf)
}

pub fn load_workflow_toml(path: &Path) -> Result<WorkflowGraph> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read workflow {}", path.display()))?;
    deserialize_workflow_toml(&raw)
        .with_context(|| format!("failed to parse workflow TOML in {}", path.display()))
}

/// Loads a workflow from either `.toml` or `.json` (with content-based fallback).
pub fn load_workflow_file(path: &Path) -> Result<WorkflowGraph> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    match ext.as_str() {
        "toml" => load_workflow_toml(path),
        "json" => load_workflow_json(path),
        _ => {
            let raw = std::fs::read_to_string(path)
                .with_context(|| format!("failed to read workflow {}", path.display()))?;
            if raw.trim_start().starts_with('{') {
                serde_json::from_str(&raw)
                    .with_context(|| format!("failed to parse workflow JSON in {}", path.display()))
            } else {
                deserialize_workflow_toml(&raw)
                    .with_context(|| format!("failed to parse workflow TOML in {}", path.display()))
            }
        }
    }
}

pub fn load_workflow_from_image(path: &Path) -> Result<WorkflowGraph> {
    let bytes =
        std::fs::read(path).with_context(|| format!("failed to read image {}", path.display()))?;
    let raw = extract_workflow_from_image_bytes(&bytes).ok_or_else(|| {
        anyhow::anyhow!("image does not contain embedded Anima workflow metadata")
    })?;
    if raw.trim_start().starts_with('{') {
        serde_json::from_str(&raw)
            .with_context(|| format!("invalid embedded workflow JSON in {}", path.display()))
    } else {
        deserialize_workflow_toml(&raw)
            .with_context(|| format!("invalid embedded workflow TOML in {}", path.display()))
    }
}

#[cfg(test)]
pub fn load_workflow_from_png(path: &Path) -> Result<WorkflowGraph> {
    load_workflow_from_image(path)
}

pub fn has_embedded_workflow(path: &Path) -> bool {
    let supports_meta = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("png") || e.eq_ignore_ascii_case("webp"));
    if !supports_meta {
        return false;
    }
    std::fs::read(path)
        .ok()
        .and_then(|bytes| extract_workflow_from_image_bytes(&bytes))
        .is_some()
}

pub fn list_saved_workflows(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut items: Vec<(u64, PathBuf)> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let is_workflow = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("toml") || e.eq_ignore_ascii_case("json"));
            if !is_workflow || !path.is_file() {
                return None;
            }
            let modified = entry
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            Some((modified, path))
        })
        .collect();
    items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    items.into_iter().map(|(_, p)| p).collect()
}

pub fn inspect_dropped_file(path: &Path) -> Result<DroppedAction> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let label = path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_string)
        .unwrap_or_else(|| path.display().to_string());
    match ext.as_str() {
        "toml" => Ok(DroppedAction::LoadWorkflow(
            load_workflow_toml(path)?,
            label,
        )),
        "json" => Ok(DroppedAction::LoadWorkflow(
            load_workflow_json(path)?,
            label,
        )),
        "png" | "webp" => match load_workflow_from_image(path) {
            Ok(wf) => Ok(DroppedAction::LoadWorkflow(wf, label)),
            Err(_) => Ok(DroppedAction::LoadImagePath(path.to_path_buf())),
        },
        "jpg" | "jpeg" => Ok(DroppedAction::LoadImagePath(path.to_path_buf())),
        other => bail!("unsupported dropped file type: .{other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anima_core::{
        NodeInstance, NodeMode, WORKFLOW_PNG_KEY, embed_png_text_chunk, embed_webp_text_chunk,
    };
    use image::{ImageFormat, RgbImage};
    use std::collections::HashMap;
    use std::io::Cursor;

    #[test]
    fn workflow_toml_strips_nulls_and_roundtrips() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("anima_wf_toml_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let mut params = HashMap::new();
        params.insert("prompt".into(), Value::String("line1\nline2".into()));
        params.insert("steps".into(), Value::from(20));
        params.insert("cfg".into(), Value::from(4.5));
        params.insert("nullable".into(), Value::Null);
        let wf = WorkflowGraph {
            nodes: vec![NodeInstance {
                id: "n1".into(),
                node_type: "anima.EmptyLatentImage".into(),
                title: Some("Main".into()),
                x: 12.5,
                y: -4.0,
                params,
                mode: NodeMode::Active,
            }],
            edges: vec![],
            groups: vec![],
        };

        let toml_path = dir.join("wf.toml");
        save_workflow_file(&toml_path, &wf)?;
        let loaded = load_workflow_file(&toml_path)?;
        assert_eq!(loaded.nodes.len(), 1);
        assert_eq!(loaded.nodes[0].id, "n1");
        assert_eq!(
            loaded.nodes[0].params.get("prompt"),
            Some(&Value::String("line1\nline2".into()))
        );
        assert!(!loaded.nodes[0].params.contains_key("nullable"));
        assert!(matches!(
            inspect_dropped_file(&toml_path)?,
            DroppedAction::LoadWorkflow(_, _)
        ));

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn workflow_json_and_png_roundtrip() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("anima_wf_io_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let wf = WorkflowGraph {
            nodes: vec![NodeInstance {
                id: "n1".into(),
                node_type: "anima.EmptyLatentImage".into(),
                title: None,
                x: 0.0,
                y: 0.0,
                params: HashMap::new(),
                mode: NodeMode::Active,
            }],
            edges: vec![],
            groups: vec![],
        };

        let json_path = dir.join("wf.json");
        save_workflow_json(&json_path, &wf)?;
        let loaded = load_workflow_json(&json_path)?;
        assert_eq!(loaded.nodes.len(), 1);
        assert_eq!(loaded.nodes[0].id, "n1");
        assert!(matches!(
            inspect_dropped_file(&json_path)?,
            DroppedAction::LoadWorkflow(_, _)
        ));

        let rgb = RgbImage::new(2, 2);
        let mut raw_png = Cursor::new(Vec::new());
        rgb.write_to(&mut raw_png, ImageFormat::Png)?;
        let wf_json = serde_json::to_string(&wf)?;
        let tagged = embed_png_text_chunk(&raw_png.into_inner(), WORKFLOW_PNG_KEY, &wf_json)?;
        let png_path = dir.join("out.png");
        std::fs::write(&png_path, tagged)?;

        assert!(has_embedded_workflow(&png_path));
        let loaded_png = load_workflow_from_png(&png_path)?;
        assert_eq!(loaded_png.nodes[0].node_type, "anima.EmptyLatentImage");
        assert!(matches!(
            inspect_dropped_file(&png_path)?,
            DroppedAction::LoadWorkflow(_, _)
        ));

        let plain_png = dir.join("plain.png");
        rgb.save(&plain_png)?;
        assert!(!has_embedded_workflow(&plain_png));
        assert!(matches!(
            inspect_dropped_file(&plain_png)?,
            DroppedAction::LoadImagePath(_)
        ));

        let mut raw_webp = Cursor::new(Vec::new());
        rgb.write_to(&mut raw_webp, ImageFormat::WebP)?;
        let tagged_webp =
            embed_webp_text_chunk(&raw_webp.into_inner(), WORKFLOW_PNG_KEY, &wf_json)?;
        let webp_path = dir.join("out.webp");
        std::fs::write(&webp_path, tagged_webp)?;
        assert!(has_embedded_workflow(&webp_path));
        let loaded_webp = load_workflow_from_image(&webp_path)?;
        assert_eq!(loaded_webp.nodes[0].node_type, "anima.EmptyLatentImage");
        assert!(matches!(
            inspect_dropped_file(&webp_path)?,
            DroppedAction::LoadWorkflow(_, _)
        ));

        let plain_webp = dir.join("plain.webp");
        rgb.save(&plain_webp)?;
        assert!(!has_embedded_workflow(&plain_webp));
        assert!(matches!(
            inspect_dropped_file(&plain_webp)?,
            DroppedAction::LoadImagePath(_)
        ));

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
