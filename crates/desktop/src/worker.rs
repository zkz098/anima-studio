use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};

use anima_core::{NodeSchema, ServerEvent, VramStrategy, WorkflowGraph};
use anima_graph::{DagExecutor, ModelPool, build_default_registry_with_pool};
use anima_weights::{ModelInfo, scan_models_dir};
use anyhow::{Context, Result};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

pub struct WorkflowJob {
    pub job_id: String,
    pub workflow: WorkflowGraph,
    pub cancel: CancellationToken,
}

enum WorkerCommand {
    Run(WorkflowJob),
    ReloadRegistry(anima_graph::NodeRegistry),
    ClearCache,
    SetCacheMaxEntries(usize),
}

pub struct DesktopBackend {
    models_dir: PathBuf,
    models: Vec<ModelInfo>,
    schemas: Vec<NodeSchema>,
    pool: Arc<ModelPool>,
    job_tx: Sender<WorkerCommand>,
    event_rx: Receiver<ServerEvent>,
    active_cancel: Arc<Mutex<Option<CancellationToken>>>,
}

impl DesktopBackend {
    pub fn new(models_dir: PathBuf, egui_ctx: egui::Context) -> Result<Self> {
        let models = scan_models_dir(&models_dir);
        let (registry, pool) = build_default_registry_with_pool(&models, models_dir.clone());
        let schemas = registry.schemas();

        let (job_tx, job_rx) = mpsc::channel::<WorkerCommand>();
        let (event_tx, event_rx) = mpsc::channel::<ServerEvent>();
        let active_cancel: Arc<Mutex<Option<CancellationToken>>> = Arc::new(Mutex::new(None));

        let worker_cancel_slot = Arc::clone(&active_cancel);
        std::thread::Builder::new()
            .name("anima-dag-worker".into())
            .spawn(move || {
                run_worker_loop(registry, job_rx, event_tx, worker_cancel_slot, egui_ctx);
            })
            .context("failed to spawn anima-dag-worker thread")?;

        Ok(Self {
            models_dir,
            models,
            schemas,
            pool,
            job_tx,
            event_rx,
            active_cancel,
        })
    }

    pub fn set_models_dir(&mut self, models_dir: PathBuf) {
        self.models_dir = models_dir;
        self.refresh_models();
    }

    pub fn set_cache_max_entries(&self, max_entries: usize) {
        let _ = self
            .job_tx
            .send(WorkerCommand::SetCacheMaxEntries(max_entries));
    }

    pub fn clear_cache(&self) {
        let _ = self.job_tx.send(WorkerCommand::ClearCache);
    }

    pub fn refresh_models(&mut self) {
        let prev_strategy = self.pool.vram_strategy();
        let prev_budget = self.pool.vram_budget_percent();
        self.pool.unload_all();
        let models = scan_models_dir(&self.models_dir);
        let (registry, pool) = build_default_registry_with_pool(&models, self.models_dir.clone());
        pool.set_vram_strategy(prev_strategy);
        pool.set_vram_budget_percent(prev_budget);
        self.schemas = registry.schemas();
        self.models = models;
        self.pool = pool;
        let _ = self.job_tx.send(WorkerCommand::ReloadRegistry(registry));
    }

    pub fn vram_strategy(&self) -> VramStrategy {
        self.pool.vram_strategy()
    }

    pub fn set_vram_strategy(&self, strategy: VramStrategy) {
        self.pool.set_vram_strategy(strategy);
    }

    pub fn vram_budget_percent(&self) -> u8 {
        self.pool.vram_budget_percent()
    }

    pub fn set_vram_budget_percent(&self, percent: u8) {
        self.pool.set_vram_budget_percent(percent);
    }

    pub fn unload_models(&self) {
        self.pool.unload_all();
        let _ = self.job_tx.send(WorkerCommand::ClearCache);
    }

    pub fn vram_info_mb(&self) -> Option<(usize, usize)> {
        ModelPool::vram_info_mb()
    }

    pub fn submit(&self, workflow: WorkflowGraph) -> Result<String, String> {
        let job_id = Uuid::new_v4().to_string();
        let cancel = CancellationToken::new();

        self.job_tx
            .send(WorkerCommand::Run(WorkflowJob {
                job_id: job_id.clone(),
                workflow,
                cancel,
            }))
            .map_err(|_| "worker queue closed".to_string())?;

        Ok(job_id)
    }

    pub fn cancel(&self) -> bool {
        if let Ok(slot) = self.active_cancel.lock()
            && let Some(token) = slot.as_ref()
        {
            token.cancel();
            return true;
        }
        false
    }

    pub fn drain_events(&self) -> Vec<ServerEvent> {
        let mut events = Vec::new();
        while let Ok(event) = self.event_rx.try_recv() {
            events.push(event);
        }
        events
    }

    pub fn models(&self) -> &[ModelInfo] {
        &self.models
    }

    pub fn schemas(&self) -> &[NodeSchema] {
        &self.schemas
    }

    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }
}

fn run_worker_loop(
    registry: anima_graph::NodeRegistry,
    job_rx: Receiver<WorkerCommand>,
    event_tx: Sender<ServerEvent>,
    active_cancel: Arc<Mutex<Option<CancellationToken>>>,
    egui_ctx: egui::Context,
) {
    crate::logging::ensure_thread_stack_guarantee();
    anima_core::diag::stage("worker: loop started");
    let mut executor = DagExecutor::new(registry);
    let event_tx = std::sync::Mutex::new(event_tx);
    while let Ok(cmd) = job_rx.recv() {
        let job = match cmd {
            WorkerCommand::Run(job) => job,
            WorkerCommand::ReloadRegistry(new_registry) => {
                executor = DagExecutor::new(new_registry);
                continue;
            }
            WorkerCommand::ClearCache => {
                executor.clear_cache();
                continue;
            }
            WorkerCommand::SetCacheMaxEntries(max_entries) => {
                executor.set_cache_max_entries(max_entries);
                continue;
            }
        };
        if let Ok(mut slot) = active_cancel.lock() {
            *slot = Some(job.cancel.clone());
        }

        if let Ok(tx) = event_tx.lock() {
            let _ = tx.send(ServerEvent::JobQueued {
                job_id: job.job_id.clone(),
            });
        }
        egui_ctx.request_repaint();

        let emit = |event: ServerEvent| {
            if let Ok(tx) = event_tx.lock() {
                let _ = tx.send(event);
            }
            egui_ctx.request_repaint();
        };

        let short_id = &job.job_id[..job.job_id.len().min(8)];
        anima_core::diag::stage(format!("worker: job {short_id} start"));
        if let Err(err) = executor.execute(&job.job_id, &job.workflow, &job.cancel, &emit) {
            anima_core::diag::stage(format!("worker: job {short_id} error: {err}"));
            tracing::error!(job_id = %job.job_id, error = %err, "workflow failed");
            if let Ok(tx) = event_tx.lock() {
                let _ = tx.send(ServerEvent::Error {
                    job_id: Some(job.job_id.clone()),
                    node_id: None,
                    message: err.to_string(),
                });
            }
            egui_ctx.request_repaint();
        } else {
            anima_core::diag::stage(format!("worker: job {short_id} done"));
        }

        if let Ok(mut slot) = active_cancel.lock() {
            *slot = None;
        }
    }
}
