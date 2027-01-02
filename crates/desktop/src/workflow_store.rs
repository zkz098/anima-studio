use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anima_core::WorkflowGraph;
use anyhow::{Context, Result, bail};
use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::workflow_io::{
    deserialize_workflow_toml, list_saved_workflows, load_workflow_file, serialize_workflow_toml,
};

const WORKFLOW_META: TableDefinition<&str, &str> = TableDefinition::new("workflow_meta");
const WORKFLOW_BODY: TableDefinition<&str, &str> = TableDefinition::new("workflow_body");
const SESSION_STATE: TableDefinition<&str, &str> = TableDefinition::new("session_state");
const AUTOSAVE_KEY: &str = "autosave_workflow";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkflowMeta {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub pinned: bool,
    pub node_count: usize,
    pub created_at: u64,
    pub updated_at: u64,
}

pub struct WorkflowStore {
    db: Database,
    path: PathBuf,
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn default_workflow_db_path() -> PathBuf {
    anima_weights::platform_data_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("workflows.redb")
}

pub fn normalize_tags(raw: &str) -> Vec<String> {
    let mut tags = Vec::new();
    for part in raw.split([',', '，', ';']) {
        let trimmed = part.trim();
        if !trimmed.is_empty()
            && !tags
                .iter()
                .any(|t: &String| t.eq_ignore_ascii_case(trimmed))
        {
            tags.push(trimmed.to_string());
        }
    }
    tags
}

impl WorkflowStore {
    pub fn open_default() -> Result<Self> {
        Self::open_at(&default_workflow_db_path())
    }

    pub fn open_at(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed to create workflow database directory {}",
                    parent.display()
                )
            })?;
        }
        let db = Database::create(path)
            .with_context(|| format!("failed to open workflow database {}", path.display()))?;
        let write_txn = db
            .begin_write()
            .context("failed to start init transaction")?;
        {
            let _ = write_txn.open_table(WORKFLOW_META)?;
            let _ = write_txn.open_table(WORKFLOW_BODY)?;
            let _ = write_txn.open_table(SESSION_STATE)?;
        }
        write_txn
            .commit()
            .context("failed to commit init transaction")?;
        Ok(Self {
            db,
            path: path.to_path_buf(),
        })
    }

    pub fn db_path(&self) -> &Path {
        &self.path
    }

    pub fn list_meta(&self) -> Result<Vec<WorkflowMeta>> {
        let read_txn = self
            .db
            .begin_read()
            .context("failed to begin read transaction")?;
        let table = read_txn
            .open_table(WORKFLOW_META)
            .context("failed to open workflow_meta table")?;
        let mut items = Vec::new();
        for entry in table.iter().context("failed to iterate workflow_meta")? {
            let (_, val) = entry.context("failed to read workflow_meta entry")?;
            match serde_json::from_str::<WorkflowMeta>(val.value()) {
                Ok(meta) => items.push(meta),
                Err(err) => tracing::warn!(error = %err, "skipping malformed workflow_meta row"),
            }
        }
        items.sort_by(|a, b| {
            b.pinned
                .cmp(&a.pinned)
                .then_with(|| b.updated_at.cmp(&a.updated_at))
                .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
        });
        Ok(items)
    }

    pub fn get_workflow(&self, id: &str) -> Result<(WorkflowMeta, WorkflowGraph)> {
        let read_txn = self
            .db
            .begin_read()
            .context("failed to begin read transaction")?;
        let meta_table = read_txn
            .open_table(WORKFLOW_META)
            .context("failed to open workflow_meta table")?;
        let body_table = read_txn
            .open_table(WORKFLOW_BODY)
            .context("failed to open workflow_body table")?;
        let meta_raw = meta_table
            .get(id)?
            .ok_or_else(|| anyhow::anyhow!("workflow not found: {id}"))?;
        let body_raw = body_table
            .get(id)?
            .ok_or_else(|| anyhow::anyhow!("workflow body not found: {id}"))?;
        let meta: WorkflowMeta = serde_json::from_str(meta_raw.value())
            .with_context(|| format!("failed to parse workflow metadata for {id}"))?;
        let raw_text = body_raw.value();
        let workflow = if raw_text.trim_start().starts_with('{') {
            serde_json::from_str(raw_text)
                .with_context(|| format!("failed to parse workflow JSON for {id}"))?
        } else {
            deserialize_workflow_toml(raw_text)
                .with_context(|| format!("failed to parse workflow TOML for {id}"))?
        };
        Ok((meta, workflow))
    }

    pub fn save_new(
        &self,
        name: &str,
        description: &str,
        tags: Vec<String>,
        workflow: &WorkflowGraph,
    ) -> Result<WorkflowMeta> {
        let clean_name = name.trim();
        if clean_name.is_empty() {
            bail!("workflow name cannot be empty");
        }
        let now = now_unix_secs();
        let meta = WorkflowMeta {
            id: Uuid::new_v4().to_string(),
            name: clean_name.to_string(),
            description: description.trim().to_string(),
            tags,
            pinned: false,
            node_count: workflow.nodes.len(),
            created_at: now,
            updated_at: now,
        };
        let body_toml = serialize_workflow_toml(workflow)?;
        let meta_json = serde_json::to_string(&meta).context("failed to encode workflow meta")?;
        let write_txn = self
            .db
            .begin_write()
            .context("failed to start write transaction")?;
        {
            let mut meta_table = write_txn.open_table(WORKFLOW_META)?;
            let mut body_table = write_txn.open_table(WORKFLOW_BODY)?;
            meta_table.insert(meta.id.as_str(), meta_json.as_str())?;
            body_table.insert(meta.id.as_str(), body_toml.as_str())?;
        }
        write_txn
            .commit()
            .context("failed to commit workflow save")?;
        Ok(meta)
    }

    pub fn update_workflow(
        &self,
        id: &str,
        name: &str,
        description: &str,
        tags: Vec<String>,
        workflow: &WorkflowGraph,
    ) -> Result<WorkflowMeta> {
        let clean_name = name.trim();
        if clean_name.is_empty() {
            bail!("workflow name cannot be empty");
        }
        let body_toml = serialize_workflow_toml(workflow)?;
        let write_txn = self
            .db
            .begin_write()
            .context("failed to start write transaction")?;
        let updated = {
            let mut meta_table = write_txn.open_table(WORKFLOW_META)?;
            let mut body_table = write_txn.open_table(WORKFLOW_BODY)?;
            let existing = meta_table
                .get(id)?
                .map(|v| serde_json::from_str::<WorkflowMeta>(v.value()))
                .transpose()?
                .ok_or_else(|| anyhow::anyhow!("workflow not found: {id}"))?;
            let meta = WorkflowMeta {
                id: existing.id,
                name: clean_name.to_string(),
                description: description.trim().to_string(),
                tags,
                pinned: existing.pinned,
                node_count: workflow.nodes.len(),
                created_at: existing.created_at,
                updated_at: now_unix_secs(),
            };
            let meta_json = serde_json::to_string(&meta)?;
            meta_table.insert(id, meta_json.as_str())?;
            body_table.insert(id, body_toml.as_str())?;
            meta
        };
        write_txn
            .commit()
            .context("failed to commit workflow update")?;
        Ok(updated)
    }

    pub fn toggle_pin(&self, id: &str) -> Result<WorkflowMeta> {
        let write_txn = self
            .db
            .begin_write()
            .context("failed to start write transaction")?;
        let updated = {
            let mut meta_table = write_txn.open_table(WORKFLOW_META)?;
            let mut meta = meta_table
                .get(id)?
                .map(|v| serde_json::from_str::<WorkflowMeta>(v.value()))
                .transpose()?
                .ok_or_else(|| anyhow::anyhow!("workflow not found: {id}"))?;
            meta.pinned = !meta.pinned;
            let meta_json = serde_json::to_string(&meta)?;
            meta_table.insert(id, meta_json.as_str())?;
            meta
        };
        write_txn.commit().context("failed to commit pin toggle")?;
        Ok(updated)
    }

    pub fn duplicate(&self, id: &str) -> Result<WorkflowMeta> {
        let (meta, workflow) = self.get_workflow(id)?;
        let copy_name = format!("{} (Copy)", meta.name);
        self.save_new(&copy_name, &meta.description, meta.tags, &workflow)
    }

    pub fn delete(&self, id: &str) -> Result<bool> {
        let write_txn = self
            .db
            .begin_write()
            .context("failed to start write transaction")?;
        let removed = {
            let mut meta_table = write_txn.open_table(WORKFLOW_META)?;
            let mut body_table = write_txn.open_table(WORKFLOW_BODY)?;
            let m = meta_table.remove(id)?.is_some();
            let _ = body_table.remove(id)?;
            m
        };
        write_txn
            .commit()
            .context("failed to commit workflow delete")?;
        Ok(removed)
    }

    /// Imports `.toml` and `.json` files from `dir` that do not match an existing workflow name.
    pub fn import_directory(&self, dir: &Path) -> Result<usize> {
        let existing_names: Vec<String> = self
            .list_meta()?
            .into_iter()
            .map(|m| m.name.to_lowercase())
            .collect();
        let files = list_saved_workflows(dir);
        let mut imported = 0usize;
        for path in files {
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let clean = stem.trim();
            if clean.is_empty() || existing_names.iter().any(|n| n == &clean.to_lowercase()) {
                continue;
            }
            if let Ok(wf) = load_workflow_file(&path) {
                self.save_new(clean, "", vec!["imported".to_string()], &wf)?;
                imported += 1;
            }
        }
        Ok(imported)
    }

    pub fn save_autosave(&self, workflow: &WorkflowGraph) -> Result<()> {
        let body_toml = serialize_workflow_toml(workflow)?;
        let write_txn = self
            .db
            .begin_write()
            .context("failed to start autosave write transaction")?;
        {
            let mut table = write_txn.open_table(SESSION_STATE)?;
            table.insert(AUTOSAVE_KEY, body_toml.as_str())?;
        }
        write_txn
            .commit()
            .context("failed to commit autosave snapshot")?;
        Ok(())
    }

    pub fn load_autosave(&self) -> Result<Option<WorkflowGraph>> {
        let read_txn = self
            .db
            .begin_read()
            .context("failed to begin autosave read transaction")?;
        let table = read_txn
            .open_table(SESSION_STATE)
            .context("failed to open session_state table")?;
        let Some(raw) = table.get(AUTOSAVE_KEY)? else {
            return Ok(None);
        };
        let text = raw.value();
        let workflow = if text.trim_start().starts_with('{') {
            serde_json::from_str(text).context("failed to parse autosave JSON")?
        } else {
            deserialize_workflow_toml(text).context("failed to parse autosave TOML")?
        };
        Ok(Some(workflow))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anima_core::{NodeInstance, NodeMode};
    use std::collections::HashMap;

    fn sample_workflow(label: &str) -> WorkflowGraph {
        let mut params = HashMap::new();
        params.insert("prompt".into(), serde_json::Value::String(label.into()));
        WorkflowGraph {
            nodes: vec![NodeInstance {
                id: "n1".into(),
                node_type: "anima.TextEncode".into(),
                title: Some(label.into()),
                x: 10.0,
                y: 20.0,
                params,
                mode: NodeMode::Active,
            }],
            edges: vec![],
            groups: vec![],
        }
    }

    #[test]
    fn workflow_store_crud_pin_and_import() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("anima_wf_db_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir)?;
        let db_path = dir.join("workflows.redb");
        let store = WorkflowStore::open_at(&db_path)?;

        let a = store.save_new(
            "Workflow A",
            "Portrait preset",
            normalize_tags("portrait, anime, Portrait"),
            &sample_workflow("A"),
        )?;
        assert_eq!(a.tags, vec!["portrait", "anime"]);
        assert_eq!(a.node_count, 1);

        let b = store.save_new("Workflow B", "", vec![], &sample_workflow("B"))?;
        store.toggle_pin(&a.id)?;
        let listed = store.list_meta()?;
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].id, a.id);
        assert!(listed[0].pinned);

        let (loaded_meta, loaded_wf) = store.get_workflow(&b.id)?;
        assert_eq!(loaded_meta.name, "Workflow B");
        assert_eq!(loaded_wf.nodes.len(), 1);

        let updated = store.update_workflow(
            &b.id,
            "Workflow B2",
            "updated",
            vec!["fast".into()],
            &sample_workflow("B2"),
        )?;
        assert_eq!(updated.name, "Workflow B2");

        let copy = store.duplicate(&a.id)?;
        assert_eq!(copy.name, "Workflow A (Copy)");
        assert!(store.delete(&copy.id)?);
        assert_eq!(store.list_meta()?.len(), 2);

        let import_dir = dir.join("import_src");
        std::fs::create_dir_all(&import_dir)?;
        crate::workflow_io::save_workflow_toml(
            &import_dir.join("from_disk.toml"),
            &sample_workflow("disk"),
        )?;
        assert_eq!(store.import_directory(&import_dir)?, 1);
        assert_eq!(store.import_directory(&import_dir)?, 0);

        assert!(store.load_autosave()?.is_none());
        store.save_autosave(&sample_workflow("autosaved"))?;
        let restored = store.load_autosave()?.expect("autosave present");
        assert_eq!(restored.nodes.len(), 1);
        assert_eq!(restored.nodes[0].title.as_deref(), Some("autosaved"));

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
