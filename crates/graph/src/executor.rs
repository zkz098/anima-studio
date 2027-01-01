use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

use anima_core::{EdgeBinding, NodeInstance, ServerEvent, Value, WorkflowGraph};
use anyhow::{Context, Result, bail};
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

    /// Build a validated `StableDiGraph` and return topological execution order.
    pub fn compile_order(
        &self,
        workflow: &WorkflowGraph,
    ) -> Result<(StableDiGraph<NodeInstance, EdgeBinding>, Vec<NodeIndex>)> {
        let mut graph = StableDiGraph::new();
        let mut id_to_idx: HashMap<&str, NodeIndex> = HashMap::with_capacity(workflow.nodes.len());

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

    /// Execute `workflow` in topological order with incremental BLAKE3 caching
    /// and cooperative cancellation.
    pub fn execute(
        &mut self,
        job_id: &str,
        workflow: &WorkflowGraph,
        cancel: &CancellationToken,
        emit: &dyn Fn(ServerEvent),
    ) -> Result<ExecutionReport> {
        let start = Instant::now();
        let (graph, order) = self.compile_order(workflow)?;
        let workflow_json = serde_json::to_string(workflow).ok();

        let mut runtime_outputs: HashMap<NodeIndex, HashMap<String, Value>> = HashMap::new();
        let mut node_cache_keys: HashMap<NodeIndex, CacheKey> = HashMap::new();
        let mut executed_nodes = 0usize;
        let mut cached_nodes = 0usize;

        for idx in order {
            if cancel.is_cancelled() {
                emit(ServerEvent::WorkflowCancelled {
                    job_id: job_id.to_string(),
                });
                return Ok(ExecutionReport {
                    job_id: job_id.to_string(),
                    executed_nodes,
                    cached_nodes,
                    elapsed_ms: start.elapsed().as_millis() as u64,
                });
            }

            let node = &graph[idx];
            let mut inputs: HashMap<String, Value> = HashMap::new();
            let mut upstream_keys: BTreeMap<String, CacheKey> = BTreeMap::new();

            for edge_ref in graph.edges_directed(idx, petgraph::Direction::Incoming) {
                let src_idx = edge_ref.source();
                let binding = edge_ref.weight();
                if let Some(src_out) = runtime_outputs.get(&src_idx)
                    && let Some(val) = src_out.get(&binding.from_port)
                {
                    inputs.insert(binding.to_port.clone(), val.clone());
                }
                if let Some(src_key) = node_cache_keys.get(&src_idx) {
                    upstream_keys.insert(
                        format!(
                            "{}:{}->{}",
                            binding.from_node, binding.from_port, binding.to_port
                        ),
                        src_key.clone(),
                    );
                }
            }

            let executor = self
                .registry
                .get(&node.node_type)
                .expect("validated during compile_order");
            let cacheable = executor.is_cacheable();

            let cache_key = CacheKey::compute(&node.node_type, &node.params, &upstream_keys);
            if cacheable && let Some(cached) = self.cache.get(&cache_key) {
                runtime_outputs.insert(idx, cached.clone());
                node_cache_keys.insert(idx, cache_key);
                cached_nodes += 1;
                emit(ServerEvent::NodeCached {
                    job_id: job_id.to_string(),
                    node_id: node.id.clone(),
                });
                continue;
            }

            emit(ServerEvent::NodeStarted {
                job_id: job_id.to_string(),
                node_id: node.id.clone(),
                node_type: node.node_type.clone(),
            });

            let node_start = Instant::now();
            let ctx = ExecutionContext {
                job_id,
                node_id: &node.id,
                workflow_json: workflow_json.as_deref(),
                cancel,
                emit,
            };
            anima_core::diag::stage(format!("dag: node {} ({}) start", node.id, node.node_type));
            let outputs = match executor.execute(&ctx, &inputs, &node.params) {
                Ok(out) => {
                    anima_core::diag::stage(format!(
                        "dag: node {} ({}) done",
                        node.id, node.node_type
                    ));
                    out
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
                    return Err(err);
                }
            };

            let node_elapsed = node_start.elapsed().as_millis() as u64;
            emit(ServerEvent::NodeFinished {
                job_id: job_id.to_string(),
                node_id: node.id.clone(),
                elapsed_ms: node_elapsed,
            });

            if cacheable {
                self.cache.insert(cache_key.clone(), outputs.clone());
            }
            runtime_outputs.insert(idx, outputs);
            node_cache_keys.insert(idx, cache_key);
            executed_nodes += 1;
        }

        let elapsed_ms = start.elapsed().as_millis() as u64;
        emit(ServerEvent::WorkflowFinished {
            job_id: job_id.to_string(),
            elapsed_ms,
        });

        Ok(ExecutionReport {
            job_id: job_id.to_string(),
            executed_nodes,
            cached_nodes,
            elapsed_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::NodeExecutor;
    use anima_core::{NodeSchema, PortSchema, PortType, ScalarValue};
    use std::sync::{Arc, Mutex};

    struct ConstNode;
    impl NodeExecutor for ConstNode {
        fn schema(&self) -> NodeSchema {
            NodeSchema {
                id: "test.Const".into(),
                display_name: "Const".into(),
                category: "test".into(),
                description: String::new(),
                inputs: vec![],
                outputs: vec![PortSchema {
                    name: "out".into(),
                    port_type: PortType::Int,
                    optional: false,
                    widget: None,
                }],
                custom_ui: None,
            }
        }
        fn execute(
            &self,
            _ctx: &ExecutionContext<'_>,
            _inputs: &HashMap<String, Value>,
            params: &HashMap<String, serde_json::Value>,
        ) -> Result<HashMap<String, Value>> {
            let v = params.get("value").and_then(|v| v.as_i64()).unwrap_or(0);
            Ok(HashMap::from([(
                "out".into(),
                Value::Scalar(ScalarValue::Int(v)),
            )]))
        }
    }

    struct PassNode;
    impl NodeExecutor for PassNode {
        fn schema(&self) -> NodeSchema {
            NodeSchema {
                id: "test.Pass".into(),
                display_name: "Pass".into(),
                category: "test".into(),
                description: String::new(),
                inputs: vec![PortSchema {
                    name: "in".into(),
                    port_type: PortType::Int,
                    optional: false,
                    widget: None,
                }],
                outputs: vec![PortSchema {
                    name: "out".into(),
                    port_type: PortType::Int,
                    optional: false,
                    widget: None,
                }],
                custom_ui: None,
            }
        }
        fn execute(
            &self,
            _ctx: &ExecutionContext<'_>,
            inputs: &HashMap<String, Value>,
            _params: &HashMap<String, serde_json::Value>,
        ) -> Result<HashMap<String, Value>> {
            let v = inputs.get("in").cloned().expect("missing input");
            Ok(HashMap::from([("out".into(), v)]))
        }
    }

    #[test]
    fn dag_rejects_cycles() {
        let mut reg = NodeRegistry::new();
        reg.register(PassNode);
        let exec = DagExecutor::new(reg);

        let wf = WorkflowGraph {
            nodes: vec![
                NodeInstance {
                    id: "a".into(),
                    node_type: "test.Pass".into(),
                    title: None,
                    x: 0.0,
                    y: 0.0,
                    params: HashMap::new(),
                },
                NodeInstance {
                    id: "b".into(),
                    node_type: "test.Pass".into(),
                    title: None,
                    x: 100.0,
                    y: 0.0,
                    params: HashMap::new(),
                },
            ],
            edges: vec![
                EdgeBinding {
                    id: "e1".into(),
                    from_node: "a".into(),
                    from_port: "out".into(),
                    to_node: "b".into(),
                    to_port: "in".into(),
                },
                EdgeBinding {
                    id: "e2".into(),
                    from_node: "b".into(),
                    from_port: "out".into(),
                    to_node: "a".into(),
                    to_port: "in".into(),
                },
            ],
        };

        assert!(exec.compile_order(&wf).is_err());
    }

    #[test]
    fn dag_caches_unchanged_upstream_nodes() -> Result<()> {
        let mut reg = NodeRegistry::new();
        reg.register(ConstNode);
        reg.register(PassNode);
        let mut exec = DagExecutor::new(reg);
        let cancel = CancellationToken::new();
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_cb = {
            let events = Arc::clone(&events);
            move |ev: ServerEvent| events.lock().unwrap().push(ev)
        };

        let mut wf = WorkflowGraph {
            nodes: vec![
                NodeInstance {
                    id: "n1".into(),
                    node_type: "test.Const".into(),
                    title: None,
                    x: 0.0,
                    y: 0.0,
                    params: HashMap::from([("value".into(), serde_json::json!(42))]),
                },
                NodeInstance {
                    id: "n2".into(),
                    node_type: "test.Pass".into(),
                    title: None,
                    x: 200.0,
                    y: 0.0,
                    params: HashMap::new(),
                },
            ],
            edges: vec![EdgeBinding {
                id: "e1".into(),
                from_node: "n1".into(),
                from_port: "out".into(),
                to_node: "n2".into(),
                to_port: "in".into(),
            }],
        };

        let r1 = exec.execute("job1", &wf, &cancel, &events_cb)?;
        assert_eq!(r1.executed_nodes, 2);
        assert_eq!(r1.cached_nodes, 0);

        let r2 = exec.execute("job2", &wf, &cancel, &events_cb)?;
        assert_eq!(r2.executed_nodes, 0);
        assert_eq!(r2.cached_nodes, 2);

        // Mutate only downstream node parameter: n1 stays cached, n2 re-runs.
        wf.nodes[1]
            .params
            .insert("tag".into(), serde_json::json!("changed"));
        let r3 = exec.execute("job3", &wf, &cancel, &events_cb)?;
        assert_eq!(r3.executed_nodes, 1);
        assert_eq!(r3.cached_nodes, 1);
        Ok(())
    }

    #[test]
    fn dag_always_executes_non_cacheable_sink_while_caching_upstream() -> Result<()> {
        struct NonCacheableSink {
            calls: Arc<std::sync::atomic::AtomicUsize>,
        }
        impl NodeExecutor for NonCacheableSink {
            fn schema(&self) -> NodeSchema {
                NodeSchema {
                    id: "test.Sink".into(),
                    display_name: "Sink".into(),
                    category: "test".into(),
                    description: String::new(),
                    inputs: vec![PortSchema {
                        name: "in".into(),
                        port_type: PortType::Int,
                        optional: false,
                        widget: None,
                    }],
                    outputs: vec![],
                    custom_ui: None,
                }
            }
            fn is_cacheable(&self) -> bool {
                false
            }
            fn execute(
                &self,
                _ctx: &ExecutionContext<'_>,
                _inputs: &HashMap<String, Value>,
                _params: &HashMap<String, serde_json::Value>,
            ) -> Result<HashMap<String, Value>> {
                self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(HashMap::new())
            }
        }

        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut reg = NodeRegistry::new();
        reg.register(ConstNode);
        reg.register(NonCacheableSink {
            calls: Arc::clone(&calls),
        });
        let mut exec = DagExecutor::new(reg);
        let cancel = CancellationToken::new();
        let wf = WorkflowGraph {
            nodes: vec![
                NodeInstance {
                    id: "c1".into(),
                    node_type: "test.Const".into(),
                    title: None,
                    x: 0.0,
                    y: 0.0,
                    params: HashMap::from([("value".into(), serde_json::json!(7))]),
                },
                NodeInstance {
                    id: "s1".into(),
                    node_type: "test.Sink".into(),
                    title: None,
                    x: 200.0,
                    y: 0.0,
                    params: HashMap::new(),
                },
            ],
            edges: vec![EdgeBinding {
                id: "e1".into(),
                from_node: "c1".into(),
                from_port: "out".into(),
                to_node: "s1".into(),
                to_port: "in".into(),
            }],
        };

        let r1 = exec.execute("j1", &wf, &cancel, &|_| {})?;
        assert_eq!(r1.executed_nodes, 2);
        assert_eq!(r1.cached_nodes, 0);

        let r2 = exec.execute("j2", &wf, &cancel, &|_| {})?;
        assert_eq!(r2.executed_nodes, 1);
        assert_eq!(r2.cached_nodes, 1);
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
        Ok(())
    }

    mod prop_tests {
        use super::*;
        use proptest::prelude::*;

        fn make_executor() -> DagExecutor {
            let mut reg = NodeRegistry::new();
            reg.register(PassNode);
            DagExecutor::new(reg)
        }

        fn build_graph(n: usize, edges: &[(usize, usize)]) -> WorkflowGraph {
            let nodes = (0..n)
                .map(|i| NodeInstance {
                    id: format!("n{i}"),
                    node_type: "test.Pass".into(),
                    title: None,
                    x: 0.0,
                    y: 0.0,
                    params: HashMap::new(),
                })
                .collect();
            let edges = edges
                .iter()
                .enumerate()
                .map(|(eid, &(from, to))| EdgeBinding {
                    id: format!("e{eid}"),
                    from_node: format!("n{from}"),
                    from_port: "out".into(),
                    to_node: format!("n{to}"),
                    to_port: "in".into(),
                })
                .collect();
            WorkflowGraph { nodes, edges }
        }

        type DagCase = (usize, Vec<(usize, usize)>, Vec<usize>, Vec<usize>);

        fn dag_strategy() -> impl Strategy<Value = DagCase> {
            (2usize..=12).prop_flat_map(|n| {
                let pairs: Vec<(usize, usize)> = (0..n)
                    .flat_map(|i| ((i + 1)..n).map(move |j| (i, j)))
                    .collect();
                let m = pairs.len();
                (
                    Just(n),
                    prop::collection::vec(any::<bool>(), m),
                    Just((0..n).collect::<Vec<_>>()).prop_shuffle(),
                    Just(pairs),
                )
                    .prop_flat_map(|(n, mask, node_perm, pairs)| {
                        let edges: Vec<(usize, usize)> = pairs
                            .into_iter()
                            .zip(mask)
                            .filter_map(|(e, keep)| keep.then_some(e))
                            .collect();
                        let e_len = edges.len();
                        (
                            Just(n),
                            Just(edges),
                            Just(node_perm),
                            Just((0..e_len).collect::<Vec<_>>()).prop_shuffle(),
                        )
                    })
            })
        }

        proptest! {
            #[test]
            fn random_dag_respects_topological_order(
                (n, edges, node_perm, edge_perm) in dag_strategy(),
            ) {
                let exec = make_executor();
                let base = build_graph(n, &edges);
                let wf = WorkflowGraph {
                    nodes: node_perm.iter().map(|&i| base.nodes[i].clone()).collect(),
                    edges: edge_perm.iter().map(|&i| base.edges[i].clone()).collect(),
                };
                let (graph, order) = exec.compile_order(&wf).expect("valid DAG must compile");
                prop_assert_eq!(order.len(), n);
                let pos: HashMap<&str, usize> = order
                    .iter()
                    .enumerate()
                    .map(|(p, &idx)| (graph[idx].id.as_str(), p))
                    .collect();
                for &(from, to) in &edges {
                    let pf = pos[format!("n{from}").as_str()];
                    let pt = pos[format!("n{to}").as_str()];
                    prop_assert!(pf < pt, "edge {from}->{to} violated order: {pf} >= {pt}");
                }
            }

            #[test]
            fn random_graph_with_back_edge_is_rejected(
                n in 2usize..=10,
                back_len in 1usize..=9,
                start in 0usize..10,
            ) {
                let start = start % (n - 1);
                let end = (start + 1 + (back_len % (n - 1 - start))).min(n - 1);
                let mut edges: Vec<(usize, usize)> = (start..end).map(|i| (i, i + 1)).collect();
                edges.push((end, start));
                let exec = make_executor();
                let wf = build_graph(n, &edges);
                prop_assert!(exec.compile_order(&wf).is_err());
            }
        }
    }
}
