mod app;
mod fonts;
mod gallery_panel;
mod graph;
mod i18n;
mod quality_panel;
mod quant_panel;
mod viewer;
mod widgets;
mod worker;
mod workflow_io;

use std::path::PathBuf;

use tracing_subscriber::EnvFilter;

use crate::app::AnimaDesktopApp;

fn default_models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("ANIMA_MODELS_DIR") {
        return PathBuf::from(dir);
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join("ComfyUI").join("models");
    }
    PathBuf::from("/home/zkz098/ComfyUI/models")
}

fn select_renderer() -> (eframe::Renderer, &'static str) {
    #[cfg(all(feature = "glow", feature = "wgpu"))]
    {
        if let Ok(val) = std::env::var("ANIMA_RENDERER")
            && val.eq_ignore_ascii_case("wgpu")
        {
            return (eframe::Renderer::Wgpu, "wgpu");
        }
        return (eframe::Renderer::Glow, "glow");
    }
    #[cfg(all(feature = "glow", not(feature = "wgpu")))]
    {
        (eframe::Renderer::Glow, "glow")
    }
    #[cfg(all(feature = "wgpu", not(feature = "glow")))]
    {
        (eframe::Renderer::Wgpu, "wgpu")
    }
}

fn main() -> eframe::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("anima_desktop=info,info")),
        )
        .init();

    let models_dir = default_models_dir();
    let (renderer, renderer_name) = select_renderer();
    tracing::info!(
        models_dir = %models_dir.display(),
        renderer = renderer_name,
        "starting Anima Studio desktop"
    );

    let native_options = eframe::NativeOptions {
        renderer,
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([960.0, 600.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Anima Studio",
        native_options,
        Box::new(move |cc| {
            let app = AnimaDesktopApp::new(cc, models_dir.clone(), renderer_name)
                .map_err(|err| -> Box<dyn std::error::Error + Send + Sync> { err.into() })?;
            Ok(Box::new(app))
        }),
    )
}
