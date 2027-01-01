mod app;
mod app_helpers;
mod file_dialog;
mod fonts;
mod gallery_panel;
mod graph;
mod i18n;
mod logging;
mod quality_panel;
mod quant_panel;
mod settings;
mod settings_panel;
mod teacache_panel;
mod updater;
mod viewer;
mod widgets;
mod worker;
mod workflow_io;

use crate::app::AnimaDesktopApp;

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
    let log_path = logging::init();
    anima_core::diag::stage("desktop: startup");

    let settings = settings::AppSettings::load_or_default();
    settings.apply_runtime_overrides();
    let models_dir = settings.resolved_models_dir();
    let (renderer, renderer_name) = select_renderer();
    tracing::info!(
        version = env!("CARGO_PKG_VERSION"),
        os = std::env::consts::OS,
        arch = std::env::consts::ARCH,
        log_path = %log_path.display(),
        models_dir = %models_dir.display(),
        renderer = renderer_name,
        cuda_available = anima_cuda_ops::cuda_available(),
        attn_backend = ?anima_cuda_ops::selected_attn_backend(),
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
            let app = AnimaDesktopApp::new(cc, models_dir.clone(), renderer_name, settings.clone())
                .map_err(|err| -> Box<dyn std::error::Error + Send + Sync> { err.into() })?;
            Ok(Box::new(app))
        }),
    )
}
