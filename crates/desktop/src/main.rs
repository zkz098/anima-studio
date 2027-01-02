#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod annotations;
mod app;
mod app_helpers;
mod canvas_shader;
mod command_palette;
mod file_dialog;
mod fonts;
mod gallery_helpers;
mod gallery_panel;
mod graph;
mod history;
mod i18n;
mod lightbox;
mod logging;
mod model_hub;
mod model_hub_custom;
mod models_panel;
mod motion;
mod quality_panel;
mod quant_panel;
mod settings;
mod settings_panel;
mod teacache_panel;
mod theme;
mod ui_kit;
mod updater;
mod viewer;
mod widgets;
mod worker;
mod workflow_io;
mod workflow_layout;
mod workflow_panel;
mod workflow_store;

use crate::app::AnimaDesktopApp;

fn build_wgpu_options() -> eframe::egui_wgpu::WgpuConfiguration {
    let mut wgpu_options = eframe::egui_wgpu::WgpuConfiguration::default();
    if let eframe::egui_wgpu::WgpuSetup::CreateNew(ref mut create_new) = wgpu_options.wgpu_setup {
        // Default to DirectComposition (`DxgiFromVisual`) on DX12 so Windows HDR / MPO / VRR
        // transitions do not cause GUI flickering, while still honoring
        // `WGPU_DX12_PRESENTATION_SYSTEM` overrides (e.g. `Hwnd` for RenderDoc).
        create_new
            .instance_descriptor
            .backend_options
            .dx12
            .presentation_system = eframe::wgpu::Dx12SwapchainKind::DxgiFromVisual.with_env();
    }
    wgpu_options
}

fn main() -> eframe::Result<()> {
    let log_path = logging::init();
    anima_core::diag::stage("desktop: startup");

    let settings = settings::AppSettings::load_or_default();
    settings.apply_runtime_overrides();
    let models_dir = settings.resolved_models_dir();
    let renderer_name = "wgpu";
    let wgpu_options = build_wgpu_options();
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
        renderer: eframe::Renderer::Wgpu,
        wgpu_options,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_dx12_presentation_system_uses_direct_composition() {
        let options = build_wgpu_options();
        match options.wgpu_setup {
            eframe::egui_wgpu::WgpuSetup::CreateNew(setup) => {
                if std::env::var_os("WGPU_DX12_PRESENTATION_SYSTEM").is_none() {
                    assert_eq!(
                        setup
                            .instance_descriptor
                            .backend_options
                            .dx12
                            .presentation_system,
                        eframe::wgpu::Dx12SwapchainKind::DxgiFromVisual
                    );
                }
            }
            eframe::egui_wgpu::WgpuSetup::Existing(_) => {
                panic!("expected WgpuSetup::CreateNew")
            }
        }
    }
}
