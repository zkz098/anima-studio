use super::*;
use crate::registry::NodeExecutor;
use anima_core::{NodeMode, NodeSchema, PortSchema, PortType, ScalarValue};
use std::sync::{Arc, Mutex};

fn node_inst(
    id: &str,
    node_type: &str,
    params: HashMap<String, serde_json::Value>,
    mode: NodeMode,
) -> NodeInstance {
    NodeInstance {
        id: id.into(),
        node_type: node_type.into(),
        title: None,
        x: 0.0,
        y: 0.0,
        params,
        mode,
    }
}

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
            node_inst("a", "test.Pass", HashMap::new(), NodeMode::Active),
            node_inst("b", "test.Pass", HashMap::new(), NodeMode::Active),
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
        groups: vec![],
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
            node_inst(
                "n1",
                "test.Const",
                HashMap::from([("value".into(), serde_json::json!(42))]),
                NodeMode::Active,
            ),
            node_inst("n2", "test.Pass", HashMap::new(), NodeMode::Active),
        ],
        edges: vec![EdgeBinding {
            id: "e1".into(),
            from_node: "n1".into(),
            from_port: "out".into(),
            to_node: "n2".into(),
            to_port: "in".into(),
        }],
        groups: vec![],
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
            node_inst(
                "c1",
                "test.Const",
                HashMap::from([("value".into(), serde_json::json!(7))]),
                NodeMode::Active,
            ),
            node_inst("s1", "test.Sink", HashMap::new(), NodeMode::Active),
        ],
        edges: vec![EdgeBinding {
            id: "e1".into(),
            from_node: "c1".into(),
            from_port: "out".into(),
            to_node: "s1".into(),
            to_port: "in".into(),
        }],
        groups: vec![],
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

#[test]
fn dag_runs_independent_parallel_safe_nodes_concurrently() -> Result<()> {
    use std::sync::Condvar;
    use std::time::Duration;

    struct ParallelSyncNode {
        state: Arc<(Mutex<(usize, usize)>, Condvar)>,
    }
    impl NodeExecutor for ParallelSyncNode {
        fn schema(&self) -> NodeSchema {
            NodeSchema {
                id: "test.ParallelSync".into(),
                display_name: "ParallelSync".into(),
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
        fn is_parallel_safe(&self) -> bool {
            true
        }
        fn execute(
            &self,
            _ctx: &ExecutionContext<'_>,
            _inputs: &HashMap<String, Value>,
            params: &HashMap<String, serde_json::Value>,
        ) -> Result<HashMap<String, Value>> {
            let (lock, cvar) = &*self.state;
            let mut guard = lock.lock().unwrap();
            guard.0 += 1;
            guard.1 = guard.1.max(guard.0);
            if guard.0 >= 2 {
                cvar.notify_all();
            } else {
                let (g, _) = cvar.wait_timeout(guard, Duration::from_secs(2)).unwrap();
                guard = g;
            }
            guard.0 -= 1;
            drop(guard);
            let v = params.get("value").and_then(|x| x.as_i64()).unwrap_or(0);
            Ok(HashMap::from([(
                "out".into(),
                Value::Scalar(ScalarValue::Int(v)),
            )]))
        }
    }

    let state = Arc::new((Mutex::new((0usize, 0usize)), Condvar::new()));
    let mut reg = NodeRegistry::new();
    reg.register(ParallelSyncNode {
        state: Arc::clone(&state),
    });
    let mut exec = DagExecutor::new(reg);
    let cancel = CancellationToken::new();
    let wf = WorkflowGraph {
        nodes: vec![
            node_inst(
                "p1",
                "test.ParallelSync",
                HashMap::from([("value".into(), serde_json::json!(1))]),
                NodeMode::Active,
            ),
            node_inst(
                "p2",
                "test.ParallelSync",
                HashMap::from([("value".into(), serde_json::json!(2))]),
                NodeMode::Active,
            ),
        ],
        edges: vec![],
        groups: vec![],
    };

    let report = exec.execute("j_par", &wf, &cancel, &|_| {})?;
    assert_eq!(report.executed_nodes, 2);
    let peak_concurrency = state.0.lock().unwrap().1;
    assert_eq!(peak_concurrency, 2, "expected 2 nodes to overlap in wave");
    Ok(())
}

#[test]
fn dag_bypass_forwards_matching_port_and_updates_cache() -> Result<()> {
    struct AddTenNode;
    impl NodeExecutor for AddTenNode {
        fn schema(&self) -> NodeSchema {
            NodeSchema {
                id: "test.AddTen".into(),
                display_name: "AddTen".into(),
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
            let v = match inputs.get("in") {
                Some(Value::Scalar(ScalarValue::Int(x))) => *x,
                _ => anyhow::bail!("missing int"),
            };
            Ok(HashMap::from([(
                "out".into(),
                Value::Scalar(ScalarValue::Int(v + 10)),
            )]))
        }
    }

    struct CaptureSink(Arc<Mutex<Vec<i64>>>);
    impl NodeExecutor for CaptureSink {
        fn schema(&self) -> NodeSchema {
            NodeSchema {
                id: "test.Capture".into(),
                display_name: "Capture".into(),
                category: "test".into(),
                description: String::new(),
                inputs: vec![PortSchema {
                    name: "val".into(),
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
            inputs: &HashMap<String, Value>,
            _params: &HashMap<String, serde_json::Value>,
        ) -> Result<HashMap<String, Value>> {
            if let Some(Value::Scalar(ScalarValue::Int(v))) = inputs.get("val") {
                self.0.lock().unwrap().push(*v);
            }
            Ok(HashMap::new())
        }
    }

    let captured = Arc::new(Mutex::new(Vec::new()));
    let mut reg = NodeRegistry::new();
    reg.register(ConstNode);
    reg.register(AddTenNode);
    reg.register(CaptureSink(Arc::clone(&captured)));
    let mut exec = DagExecutor::new(reg);
    let cancel = CancellationToken::new();

    let mut wf = WorkflowGraph {
        nodes: vec![
            node_inst(
                "c",
                "test.Const",
                HashMap::from([("value".into(), serde_json::json!(5))]),
                NodeMode::Active,
            ),
            node_inst("add", "test.AddTen", HashMap::new(), NodeMode::Bypass),
            node_inst("sink", "test.Capture", HashMap::new(), NodeMode::Active),
        ],
        edges: vec![
            EdgeBinding {
                id: "e1".into(),
                from_node: "c".into(),
                from_port: "out".into(),
                to_node: "add".into(),
                to_port: "in".into(),
            },
            EdgeBinding {
                id: "e2".into(),
                from_node: "add".into(),
                from_port: "out".into(),
                to_node: "sink".into(),
                to_port: "val".into(),
            },
        ],
        groups: vec![],
    };

    let events = Arc::new(Mutex::new(Vec::new()));
    let ev_cb = {
        let events = Arc::clone(&events);
        move |ev: ServerEvent| events.lock().unwrap().push(ev)
    };

    let r1 = exec.execute("j_b1", &wf, &cancel, &ev_cb)?;
    assert_eq!(r1.executed_nodes, 2);
    assert_eq!(r1.skipped_nodes, 1);
    assert_eq!(*captured.lock().unwrap(), vec![5]);
    assert!(events.lock().unwrap().iter().any(|e| matches!(
        e,
        ServerEvent::NodeSkipped {
            node_id,
            mode: NodeMode::Bypass,
            ..
        } if node_id == "add"
    )));

    // Un-bypassing should execute AddTen and produce 15.
    wf.nodes[1].mode = NodeMode::Active;
    let r2 = exec.execute("j_b2", &wf, &cancel, &ev_cb)?;
    assert_eq!(r2.skipped_nodes, 0);
    assert_eq!(*captured.lock().unwrap(), vec![5, 15]);
    Ok(())
}

#[test]
fn dag_mute_skips_required_downstream_but_allows_optional() -> Result<()> {
    struct OptionalConsumer(Arc<Mutex<usize>>);
    impl NodeExecutor for OptionalConsumer {
        fn schema(&self) -> NodeSchema {
            NodeSchema {
                id: "test.OptConsumer".into(),
                display_name: "OptConsumer".into(),
                category: "test".into(),
                description: String::new(),
                inputs: vec![PortSchema {
                    name: "opt_in".into(),
                    port_type: PortType::Int,
                    optional: true,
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
            inputs: &HashMap<String, Value>,
            _params: &HashMap<String, serde_json::Value>,
        ) -> Result<HashMap<String, Value>> {
            assert!(!inputs.contains_key("opt_in"));
            *self.0.lock().unwrap() += 1;
            Ok(HashMap::new())
        }
    }

    let opt_calls = Arc::new(Mutex::new(0usize));
    let mut reg = NodeRegistry::new();
    reg.register(ConstNode);
    reg.register(PassNode);
    reg.register(OptionalConsumer(Arc::clone(&opt_calls)));
    let mut exec = DagExecutor::new(reg);
    let cancel = CancellationToken::new();

    let wf = WorkflowGraph {
        nodes: vec![
            node_inst(
                "muted_src",
                "test.Const",
                HashMap::from([("value".into(), serde_json::json!(9))]),
                NodeMode::Mute,
            ),
            node_inst("req_down", "test.Pass", HashMap::new(), NodeMode::Active),
            node_inst(
                "opt_down",
                "test.OptConsumer",
                HashMap::new(),
                NodeMode::Active,
            ),
        ],
        edges: vec![
            EdgeBinding {
                id: "e1".into(),
                from_node: "muted_src".into(),
                from_port: "out".into(),
                to_node: "req_down".into(),
                to_port: "in".into(),
            },
            EdgeBinding {
                id: "e2".into(),
                from_node: "muted_src".into(),
                from_port: "out".into(),
                to_node: "opt_down".into(),
                to_port: "opt_in".into(),
            },
        ],
        groups: vec![],
    };

    let report = exec.execute("j_m1", &wf, &cancel, &|_| {})?;
    assert_eq!(report.executed_nodes, 1);
    assert_eq!(report.skipped_nodes, 2);
    assert_eq!(*opt_calls.lock().unwrap(), 1);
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
            .map(|i| {
                node_inst(
                    &format!("n{i}"),
                    "test.Pass",
                    HashMap::new(),
                    NodeMode::Active,
                )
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
        WorkflowGraph {
            nodes,
            edges,
            groups: vec![],
        }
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
                groups: vec![],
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
