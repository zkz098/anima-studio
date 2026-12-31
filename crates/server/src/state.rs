use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anima_core::{NodeSchema, ServerEvent, WorkflowGraph};
use anima_graph::{DagExecutor, build_default_registry};
use anima_weights::{ModelInfo, scan_models_dir};
use tokio::sync::{broadcast, mpsc};
use tokio_util::sync::CancellationToken;

pub struct WorkflowJob {
    pub job_id: String,
    pub workflow: WorkflowGraph,
    pub cancel: CancellationToken,
}

#[derive(Clone)]
pub struct AppState {
    pub models_dir: PathBuf,
    pub models: Arc<Mutex<Vec<ModelInfo>>>,
    pub schemas: Arc<Mutex<Vec<NodeSchema>>>,
    pub job_tx: mpsc::UnboundedSender<WorkflowJob>,
    pub event_tx: broadcast::Sender<ServerEvent>,
    pub active_cancel: Arc<Mutex<Option<CancellationToken>>>,
}

impl AppState {
    pub fn new(models_dir: PathBuf) -> Self {
        let models = scan_models_dir(&models_dir);
        let registry = build_default_registry(&models, models_dir.clone());
        let schemas = registry.schemas();

        let (event_tx, _) = broadcast::channel(256);
        let (job_tx, mut job_rx) = mpsc::unbounded_channel::<WorkflowJob>();
        let active_cancel: Arc<Mutex<Option<CancellationToken>>> = Arc::new(Mutex::new(None));

        let worker_event_tx = event_tx.clone();
        let worker_cancel_slot = Arc::clone(&active_cancel);

        // Run DAG execution on a dedicated OS thread so blocking inference
        // never starves Tokio async runtime workers.
        std::thread::Builder::new()
            .name("anima-dag-worker".into())
            .spawn(move || {
                let mut executor = DagExecutor::new(registry);
                while let Some(job) = job_rx.blocking_recv() {
                    {
                        if let Ok(mut slot) = worker_cancel_slot.lock() {
                            *slot = Some(job.cancel.clone());
                        }
                    }

                    let emit = |event: ServerEvent| {
                        let _ = worker_event_tx.send(event);
                    };

                    if let Err(err) =
                        executor.execute(&job.job_id, &job.workflow, &job.cancel, &emit)
                    {
                        tracing::error!(job_id = %job.job_id, error = %err, "workflow failed");
                        let _ = worker_event_tx.send(ServerEvent::Error {
                            job_id: Some(job.job_id.clone()),
                            node_id: None,
                            message: err.to_string(),
                        });
                    }

                    if let Ok(mut slot) = worker_cancel_slot.lock() {
                        *slot = None;
                    }
                }
            })
            .expect("failed to spawn anima-dag-worker thread");

        Self {
            models_dir,
            models: Arc::new(Mutex::new(models)),
            schemas: Arc::new(Mutex::new(schemas)),
            job_tx,
            event_tx,
            active_cancel,
        }
    }
}
