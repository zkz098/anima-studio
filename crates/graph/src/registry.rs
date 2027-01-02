use std::collections::HashMap;
use std::sync::Arc;

use anima_core::{NodeSchema, ServerEvent, Value};
use anyhow::Result;
use foldhash::HashMap as FastMap;
use tokio_util::sync::CancellationToken;

/// Context provided to each node during execution.
pub struct ExecutionContext<'a> {
    pub job_id: &'a str,
    pub node_id: &'a str,
    pub workflow_json: Option<&'a str>,
    pub cancel: &'a CancellationToken,
    pub emit: &'a (dyn Fn(ServerEvent) + Send + Sync),
}

impl<'a> ExecutionContext<'a> {
    pub fn emit_event(&self, event: ServerEvent) {
        (self.emit)(event);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }
}

/// Execution contract for a DAG node type.
pub trait NodeExecutor: Send + Sync {
    fn schema(&self) -> NodeSchema;

    /// Whether outputs from this node may be reused from `ExecutionCache`.
    /// Side-effect nodes (e.g. `PreviewImage`) should override this to return `false`.
    fn is_cacheable(&self) -> bool {
        true
    }

    /// Whether this node performs pure CPU/IO work and can safely execute concurrently
    /// with other parallel-safe nodes in the same topological wave without contending on GPU streams.
    fn is_parallel_safe(&self) -> bool {
        false
    }

    fn execute(
        &self,
        ctx: &ExecutionContext<'_>,
        inputs: &HashMap<String, Value>,
        params: &HashMap<String, serde_json::Value>,
    ) -> Result<HashMap<String, Value>>;
}

/// Registry holding all available node schemas and executors.
#[derive(Clone, Default)]
pub struct NodeRegistry {
    executors: FastMap<String, Arc<dyn NodeExecutor>>,
    order: Vec<String>,
}

impl NodeRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register<E: NodeExecutor + 'static>(&mut self, executor: E) {
        let schema = executor.schema();
        let id = schema.id.clone();
        if !self.executors.contains_key(&id) {
            self.order.push(id.clone());
        }
        self.executors.insert(id, Arc::new(executor));
    }

    pub fn contains(&self, node_type: &str) -> bool {
        self.executors.contains_key(node_type)
    }

    pub fn get(&self, node_type: &str) -> Option<Arc<dyn NodeExecutor>> {
        self.executors.get(node_type).cloned()
    }

    pub fn schemas(&self) -> Vec<NodeSchema> {
        self.order
            .iter()
            .filter_map(|id| self.executors.get(id).map(|e| e.schema()))
            .collect()
    }
}
