use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

use anima_core::{
    EdgeBinding, NodeInstance, NodeMode, NodeSchema, ServerEvent, Value, WorkflowGraph,
};
use anyhow::{Context, Result, bail};
use foldhash::{HashMap as FastMap, HashMapExt as _, HashSet as FastSet};
use petgraph::algo::toposort;
use petgraph::stable_graph::{NodeIndex, StableDiGraph};
use petgraph::visit::EdgeRef;
use tokio_util::sync::CancellationToken;

use crate::cache::{CacheKey, ExecutionCache};
use crate::registry::{ExecutionContext, NodeRegistry};

/// Summary returned after executing a workflow graph.
#[derive(Debug, Clone)]
pub struct ExecutionReport {
    pub job_id: String,
    pub executed_nodes: usize,
    pub cached_nodes: usize,
    pub skipped_nodes: usize,
    pub elapsed_ms: u64,
}

/// DAG executor powered by `petgraph::stable_graph::StableDiGraph`.
pub struct DagExecutor {
    registry: NodeRegistry,
    cache: ExecutionCache,
}

impl DagExecutor {
    pub fn new(registry: NodeRegistry) -> Self {
        Self {
            registry,
            cache: ExecutionCache::new(),
        }
    }

    pub fn registry(&self) -> &NodeRegistry {
        &self.registry
    }

    pub fn cache(&self) -> &ExecutionCache {
        &self.cache
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    pub fn set_cache_max_entries(&mut self, max_entries: usize) {
        self.cache.set_max_entries(max_entries);
    }

    pub fn set_cache_max_bytes(&mut self, max_bytes: usize) {
        self.cache.set_max_bytes(max_bytes);
    }

    /// Group a topologically sorted DAG into dependency waves where every node
    /// in a wave has all of its predecessors in strictly earlier waves.
    fn build_waves(
        graph: &StableDiGraph<NodeInstance, EdgeBinding>,
        order: &[NodeIndex],
    ) -> Vec<Vec<NodeIndex>> {
        let mut depth: FastMap<NodeIndex, usize> = FastMap::with_capacity(order.len());
        let mut max_depth = 0usize;
        for &idx in order {
            let d = graph
                .edges_directed(idx, petgraph::Direction::Incoming)
                .filter_map(|e| depth.get(&e.source()).copied())
                .max()
                .map_or(0, |p| p + 1);
            depth.insert(idx, d);
            max_depth = max_depth.max(d);
        }
        let mut waves = vec![Vec::new(); if order.is_empty() { 0 } else { max_depth + 1 }];
        for &idx in order {
            waves[depth[&idx]].push(idx);
        }
        waves
    }

    /// Build a validated `StableDiGraph` and return topological execution order.
    pub fn compile_order(
        &self,
        workflow: &WorkflowGraph,
    ) -> Result<(StableDiGraph<NodeInstance, EdgeBinding>, Vec<NodeIndex>)> {
        let mut graph = StableDiGraph::new();
        let mut id_to_idx: FastMap<&str, NodeIndex> = FastMap::with_capacity(workflow.nodes.len());

        for node in &workflow.nodes {
            if !self.registry.contains(&node.node_type) {
                bail!(
                    "unknown node type `{}` (node id `{}`)",
                    node.node_type,
                    node.id
                );
            }
            if id_to_idx.contains_key(node.id.as_str()) {
                bail!("duplicate node id `{}`", node.id);
            }
            let idx = graph.add_node(node.clone());
            id_to_idx.insert(node.id.as_str(), idx);
        }

        for edge in &workflow.edges {
            let from = *id_to_idx.get(edge.from_node.as_str()).with_context(|| {
                format!(
                    "edge `{}` references missing from_node `{}`",
                    edge.id, edge.from_node
                )
            })?;
            let to = *id_to_idx.get(edge.to_node.as_str()).with_context(|| {
                format!(
                    "edge `{}` references missing to_node `{}`",
                    edge.id, edge.to_node
                )
            })?;
            graph.add_edge(from, to, edge.clone());
        }

        let order = toposort(&graph, None).map_err(|cycle| {
            let node_id = &graph[cycle.node_id()].id;
            anyhow::anyhow!("workflow contains a cycle involving node `{node_id}`")
        })?;

        Ok((graph, order))
    }

    /// Execute `workflow` in topological waves with incremental BLAKE3 caching,
    /// concurrent execution of independent CPU/IO nodes, and cooperative cancellation.
    pub fn execute(
        &mut self,
        job_id: &str,
        workflow: &WorkflowGraph,
        cancel: &CancellationToken,
        emit: &(dyn Fn(ServerEvent) + Send + Sync),
    ) -> Result<ExecutionReport> {
        let start = Instant::now();
        let (graph, order) = self.compile_order(workflow)?;
        let waves = Self::build_waves(&graph, &order);
        let workflow_json = serde_json::to_string(workflow).ok();

        let mut state = RunState::default();
        for wave in waves {
            if cancel.is_cancelled() {
                emit(ServerEvent::WorkflowCancelled {
                    job_id: job_id.to_string(),
                });
                return Ok(state.into_report(job_id, start));
            }
            let pending = self.collect_wave_pending(job_id, &graph, &wave, &mut state, emit);
            if pending.is_empty() {
                continue;
            }
            let (parallel_batch, serial_batch): (Vec<_>, Vec<_>) =
                pending.into_iter().partition(|p| p.parallel_safe);

            if parallel_batch.len() >= 2 {
                self.run_parallel_wave(
                    job_id,
                    &graph,
                    workflow_json.as_deref(),
                    parallel_batch,
                    cancel,
                    emit,
                    &mut state,
                )?;
            } else if !self.run_serial_batch(
                job_id,
                &graph,
                workflow_json.as_deref(),
                parallel_batch,
                cancel,
                emit,
                &mut state,
            )? {
                return Ok(state.into_report(job_id, start));
            }

            if !self.run_serial_batch(
                job_id,
                &graph,
                workflow_json.as_deref(),
                serial_batch,
                cancel,
                emit,
                &mut state,
            )? {
                return Ok(state.into_report(job_id, start));
            }
        }

        let report = state.into_report(job_id, start);
        emit(ServerEvent::WorkflowFinished {
            job_id: job_id.to_string(),
            elapsed_ms: report.elapsed_ms,
        });
        Ok(report)
    }

    fn has_muted_required_input(
        graph: &StableDiGraph<NodeInstance, EdgeBinding>,
        idx: NodeIndex,
        schema: &NodeSchema,
        muted: &FastSet<NodeIndex>,
    ) -> bool {
        graph
            .edges_directed(idx, petgraph::Direction::Incoming)
            .any(|edge| {
                if !muted.contains(&edge.source()) {
                    return false;
                }
                let to_port = &edge.weight().to_port;
                schema
                    .inputs
                    .iter()
                    .find(|p| p.name == *to_port)
                    .is_none_or(|p| !p.optional)
            })
    }

    fn resolve_bypass_outputs(
        schema: &NodeSchema,
        inputs: &HashMap<String, Value>,
    ) -> HashMap<String, Value> {
        let mut outputs = HashMap::new();
        for out_port in &schema.outputs {
            let exact = schema.inputs.iter().find(|in_port| {
                in_port.name == out_port.name
                    && in_port.port_type == out_port.port_type
                    && inputs.contains_key(&in_port.name)
            });
            let matched = exact.or_else(|| {
                schema.inputs.iter().find(|in_port| {
                    in_port.port_type == out_port.port_type && inputs.contains_key(&in_port.name)
                })
            });
            if let Some(in_port) = matched
                && let Some(val) = inputs.get(&in_port.name)
            {
                outputs.insert(out_port.name.clone(), val.clone());
            }
        }
        outputs
    }

    fn collect_wave_pending(
        &mut self,
        job_id: &str,
        graph: &StableDiGraph<NodeInstance, EdgeBinding>,
        wave: &[NodeIndex],
        state: &mut RunState,
        emit: &(dyn Fn(ServerEvent) + Send + Sync),
    ) -> Vec<PendingNode> {
        let mut pending = Vec::with_capacity(wave.len());
        for &idx in wave {
            let node = &graph[idx];
            if node.node_type == "anima.Note" {
                continue;
            }
            let executor = self
                .registry
                .get(&node.node_type)
                .expect("validated during compile_order");
            let schema = executor.schema();

            if node.mode == NodeMode::Mute
                || Self::has_muted_required_input(graph, idx, &schema, &state.muted_nodes)
            {
                state.muted_nodes.insert(idx);
                state.skipped_nodes += 1;
                emit(ServerEvent::NodeSkipped {
                    job_id: job_id.to_string(),
                    node_id: node.id.clone(),
                    mode: NodeMode::Mute,
                });
                continue;
            }

            let (inputs, upstream_keys) = Self::gather_node_inputs(graph, idx, state);
            if node.mode == NodeMode::Bypass {
                let bypass_outputs = Self::resolve_bypass_outputs(&schema, &inputs);
                let bypass_key = CacheKey::compute("__bypass__", &HashMap::new(), &upstream_keys);
                state.runtime_outputs.insert(idx, bypass_outputs);
                state.node_cache_keys.insert(idx, bypass_key);
                state.skipped_nodes += 1;
                emit(ServerEvent::NodeSkipped {
                    job_id: job_id.to_string(),
                    node_id: node.id.clone(),
                    mode: NodeMode::Bypass,
                });
                continue;
            }

            let cacheable = executor.is_cacheable();
            let parallel_safe = executor.is_parallel_safe();
            let cache_key = CacheKey::compute(&node.node_type, &node.params, &upstream_keys);

            if cacheable && let Some(cached) = self.cache.get(&cache_key) {
                state.runtime_outputs.insert(idx, cached.clone());
                state.node_cache_keys.insert(idx, cache_key);
                state.cached_nodes += 1;
                emit(ServerEvent::NodeCached {
                    job_id: job_id.to_string(),
                    node_id: node.id.clone(),
                });
                continue;
            }
            pending.push(PendingNode {
                idx,
                cache_key,
                cacheable,
                parallel_safe,
                inputs,
                executor,
            });
        }
        pending
    }

    fn gather_node_inputs(
        graph: &StableDiGraph<NodeInstance, EdgeBinding>,
        idx: NodeIndex,
        state: &RunState,
    ) -> (HashMap<String, Value>, BTreeMap<String, CacheKey>) {
        let mut inputs = HashMap::new();
        let mut upstream_keys = BTreeMap::new();
        for edge_ref in graph.edges_directed(idx, petgraph::Direction::Incoming) {
            let src_idx = edge_ref.source();
            let binding = edge_ref.weight();
            if let Some(src_out) = state.runtime_outputs.get(&src_idx)
                && let Some(val) = src_out.get(&binding.from_port)
            {
                inputs.insert(binding.to_port.clone(), val.clone());
            }
            if let Some(src_key) = state.node_cache_keys.get(&src_idx) {
                upstream_keys.insert(
                    format!(
                        "{}:{}->{}",
                        binding.from_node, binding.from_port, binding.to_port
                    ),
                    src_key.clone(),
                );
            }
        }
        (inputs, upstream_keys)
    }

    fn execute_single_node(
        job_id: &str,
        node: &NodeInstance,
        workflow_json: Option<&str>,
        item: &PendingNode,
        cancel: &CancellationToken,
        emit: &(dyn Fn(ServerEvent) + Send + Sync),
        parallel_tag: bool,
    ) -> Result<(HashMap<String, Value>, u64)> {
        emit(ServerEvent::NodeStarted {
            job_id: job_id.to_string(),
            node_id: node.id.clone(),
            node_type: node.node_type.clone(),
        });
        let node_start = Instant::now();
        let ctx = ExecutionContext {
            job_id,
            node_id: &node.id,
            workflow_json,
            cancel,
            emit,
        };
        let suffix = if parallel_tag { " [parallel]" } else { "" };
        anima_core::diag::stage(format!(
            "dag: node {} ({}) start{suffix}",
            node.id, node.node_type
        ));
        let res = item.executor.execute(&ctx, &item.inputs, &node.params);
        let elapsed = node_start.elapsed().as_millis() as u64;
        match res {
            Ok(out) => {
                anima_core::diag::stage(format!("dag: node {} ({}) done", node.id, node.node_type));
                Ok((out, elapsed))
            }
            Err(err) => {
                anima_core::diag::stage(format!(
                    "dag: node {} ({}) error",
                    node.id, node.node_type
                ));
                emit(ServerEvent::Error {
                    job_id: Some(job_id.to_string()),
                    node_id: Some(node.id.clone()),
                    message: err.to_string(),
                });
                Err(err)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_node_result(
        &mut self,
        job_id: &str,
        node: &NodeInstance,
        item: PendingNode,
        outputs: HashMap<String, Value>,
        elapsed_ms: u64,
        emit: &(dyn Fn(ServerEvent) + Send + Sync),
        state: &mut RunState,
    ) {
        emit(ServerEvent::NodeFinished {
            job_id: job_id.to_string(),
            node_id: node.id.clone(),
            elapsed_ms,
        });
        if item.cacheable {
            self.cache.insert(item.cache_key.clone(), outputs.clone());
        }
        state.runtime_outputs.insert(item.idx, outputs);
        state.node_cache_keys.insert(item.idx, item.cache_key);
        state.executed_nodes += 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn run_parallel_wave(
        &mut self,
        job_id: &str,
        graph: &StableDiGraph<NodeInstance, EdgeBinding>,
        workflow_json: Option<&str>,
        batch: Vec<PendingNode>,
        cancel: &CancellationToken,
        emit: &(dyn Fn(ServerEvent) + Send + Sync),
        state: &mut RunState,
    ) -> Result<()> {
        type WaveNodeOutcome = (PendingNode, Result<(HashMap<String, Value>, u64)>);
        let results: Vec<WaveNodeOutcome> = std::thread::scope(|s| {
            let handles: Vec<_> = batch
                .into_iter()
                .map(|item| {
                    let node = &graph[item.idx];
                    s.spawn(move || {
                        let outcome = Self::execute_single_node(
                            job_id,
                            node,
                            workflow_json,
                            &item,
                            cancel,
                            emit,
                            true,
                        );
                        (item, outcome)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("parallel DAG node thread panicked"))
                .collect()
        });

        for (item, res) in results {
            let node = &graph[item.idx];
            let (outputs, elapsed) = res?;
            self.commit_node_result(job_id, node, item, outputs, elapsed, emit, state);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_serial_batch(
        &mut self,
        job_id: &str,
        graph: &StableDiGraph<NodeInstance, EdgeBinding>,
        workflow_json: Option<&str>,
        batch: Vec<PendingNode>,
        cancel: &CancellationToken,
        emit: &(dyn Fn(ServerEvent) + Send + Sync),
        state: &mut RunState,
    ) -> Result<bool> {
        for item in batch {
            if cancel.is_cancelled() {
                emit(ServerEvent::WorkflowCancelled {
                    job_id: job_id.to_string(),
                });
                return Ok(false);
            }
            let node = &graph[item.idx];
            let (outputs, elapsed) =
                Self::execute_single_node(job_id, node, workflow_json, &item, cancel, emit, false)?;
            self.commit_node_result(job_id, node, item, outputs, elapsed, emit, state);
        }
        Ok(true)
    }
}

struct PendingNode {
    idx: NodeIndex,
    cache_key: CacheKey,
    cacheable: bool,
    parallel_safe: bool,
    inputs: HashMap<String, Value>,
    executor: std::sync::Arc<dyn crate::registry::NodeExecutor>,
}

#[derive(Default)]
struct RunState {
    runtime_outputs: FastMap<NodeIndex, HashMap<String, Value>>,
    node_cache_keys: FastMap<NodeIndex, CacheKey>,
    muted_nodes: FastSet<NodeIndex>,
    executed_nodes: usize,
    cached_nodes: usize,
    skipped_nodes: usize,
}

impl RunState {
    fn into_report(self, job_id: &str, start: Instant) -> ExecutionReport {
        ExecutionReport {
            job_id: job_id.to_string(),
            executed_nodes: self.executed_nodes,
            cached_nodes: self.cached_nodes,
            skipped_nodes: self.skipped_nodes,
            elapsed_ms: start.elapsed().as_millis() as u64,
        }
    }
}

#[cfg(test)]
#[path = "executor_tests.rs"]
mod tests;
