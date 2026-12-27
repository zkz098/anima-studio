use anima_core::{NodeSchema, ServerEvent, WorkflowGraph};
use anima_weights::ModelInfo;
use axum::Json;
use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use futures_util::{SinkExt, StreamExt};
use serde::Serialize;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::state::{AppState, WorkflowJob};

#[derive(Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
    pub version: &'static str,
    pub models_dir: String,
    pub model_count: usize,
}

#[derive(Serialize)]
pub struct SubmitResponse {
    pub job_id: String,
}

#[derive(Serialize)]
pub struct CancelResponse {
    pub cancelled: bool,
}

pub async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    let model_count = state.models.lock().map(|m| m.len()).unwrap_or(0);
    Json(HealthResponse {
        status: "ok",
        version: env!("CARGO_PKG_VERSION"),
        models_dir: state.models_dir.to_string_lossy().into_owned(),
        model_count,
    })
}

pub async fn node_defs(State(state): State<AppState>) -> Json<Vec<NodeSchema>> {
    let schemas = state
        .schemas
        .lock()
        .map(|s| s.clone())
        .unwrap_or_default();
    Json(schemas)
}

pub async fn list_models(State(state): State<AppState>) -> Json<Vec<ModelInfo>> {
    let models = state
        .models
        .lock()
        .map(|m| m.clone())
        .unwrap_or_default();
    Json(models)
}

pub async fn submit_workflow(
    State(state): State<AppState>,
    Json(workflow): Json<WorkflowGraph>,
) -> impl IntoResponse {
    let job_id = Uuid::new_v4().to_string();
    let cancel = CancellationToken::new();

    let _ = state.event_tx.send(ServerEvent::JobQueued {
        job_id: job_id.clone(),
    });

    match state.job_tx.send(WorkflowJob {
        job_id: job_id.clone(),
        workflow,
        cancel,
    }) {
        Ok(()) => (StatusCode::ACCEPTED, Json(SubmitResponse { job_id })).into_response(),
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": "worker queue closed" })),
        )
            .into_response(),
    }
}

pub async fn cancel_workflow(State(state): State<AppState>) -> Json<CancelResponse> {
    let cancelled = if let Ok(slot) = state.active_cancel.lock() {
        if let Some(token) = slot.as_ref() {
            token.cancel();
            true
        } else {
            false
        }
    } else {
        false
    };
    Json(CancelResponse { cancelled })
}

pub async fn ws_handler(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_socket(socket, state))
}

async fn handle_socket(socket: WebSocket, state: AppState) {
    let (mut sender, mut receiver) = socket.split();
    let mut rx = state.event_tx.subscribe();

    let send_task = tokio::spawn(async move {
        while let Ok(event) = rx.recv().await {
            if let Ok(json) = serde_json::to_string(&event)
                && sender.send(Message::Text(json.into())).await.is_err()
            {
                break;
            }
        }
    });

    let recv_task = tokio::spawn(async move {
        while let Some(Ok(msg)) = receiver.next().await {
            if matches!(msg, Message::Close(_)) {
                break;
            }
        }
    });

    tokio::select! {
        _ = send_task => {},
        _ = recv_task => {},
    }
}
