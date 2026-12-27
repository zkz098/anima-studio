use std::any::Any;
use std::path::{Path, PathBuf};

use anima_core::ModelHandle;

/// A single lazy adapter patch (LoRA / DoRA / LoHa) stacked onto a base model.
#[derive(Debug, Clone)]
pub struct LoraPatch {
    pub path: PathBuf,
    pub strength_model: f32,
    pub strength_clip: f32,
    pub timestep_range: Option<(f32, f32)>,
}

/// ComfyUI `ModelPatcher`-style handle that preserves immutable base weights and
/// stores a lazy stack of weight patches.
#[derive(Debug, Clone)]
pub struct ModelPatcher {
    pub architecture: String,
    pub base_path: PathBuf,
    pub patches: Vec<LoraPatch>,
}

impl ModelPatcher {
    pub fn new(architecture: impl Into<String>, base_path: impl AsRef<Path>) -> Self {
        Self {
            architecture: architecture.into(),
            base_path: base_path.as_ref().to_path_buf(),
            patches: Vec::new(),
        }
    }

    pub fn with_patch(&self, patch: LoraPatch) -> Self {
        let mut cloned = self.clone();
        cloned.patches.push(patch);
        cloned
    }

    pub fn patch_count(&self) -> usize {
        self.patches.len()
    }
}

impl ModelHandle for ModelPatcher {
    fn architecture_name(&self) -> &str {
        &self.architecture
    }

    fn source_path(&self) -> Option<&str> {
        self.base_path.to_str()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
