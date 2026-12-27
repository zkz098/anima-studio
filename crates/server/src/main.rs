mod routes;
mod state;

use std::net::SocketAddr;
use std::path::PathBuf;

use axum::Router;
use axum::routing::{get, post};
use tower_http::cors::{Any, CorsLayer};
use tower_http::services::ServeDir;
use tracing_subscriber::EnvFilter;

use crate::state::AppState;

fn default_models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("ANIMA_MODELS_DIR") {
        return PathBuf::from(dir);
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join("ComfyUI").join("models");
    }
    PathBuf::from("/home/zkz098/ComfyUI/models")
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("anima_server=info,info")),
        )
        .init();

    let bind_str = std::env::var("ANIMA_BIND").unwrap_or_else(|_| "127.0.0.1:8189".to_string());
    let addr: SocketAddr = bind_str.parse()?;
    let models_dir = default_models_dir();

    tracing::info!(models_dir = %models_dir.display(), "initializing Anima Studio server");
    let state = AppState::new(models_dir);

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let mut app = Router::new()
        .route("/api/health", get(routes::health))
        .route("/api/node_defs", get(routes::node_defs))
        .route("/api/models", get(routes::list_models))
        .route("/api/workflow/submit", post(routes::submit_workflow))
        .route("/api/workflow/cancel", post(routes::cancel_workflow))
        .route("/ws", get(routes::ws_handler))
        .with_state(state)
        .layer(cors);

    let dist_dir = PathBuf::from("web/dist");
    if dist_dir.exists() {
        tracing::info!(path = %dist_dir.display(), "serving built SolidJS frontend");
        app = app.fallback_service(ServeDir::new(dist_dir));
    }

    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("listening on http://{addr}");
    axum::serve(listener, app).await?;
    Ok(())
}
