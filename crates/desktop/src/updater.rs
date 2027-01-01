use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use sigilup::manifest::{FileEpochStore, semver};
use sigilup::transport::BlockingUpdater;
use sigilup::{
    AvailableUpdate, KeyPinFile, UpdateDecision, UpdateEvaluator, UrlPolicy, VerifyContext,
};

use crate::i18n::{Language, tr, tr_fmt};

const PINS_JSON: &str = include_str!("../../../packaging/sigilup-pins.json");
const DEFAULT_MANIFEST_URL: &str =
    "https://github.com/zkz098/anima-studio/releases/latest/download/latest.hsig.json";
const ALLOWED_DOWNLOAD_PREFIX: &str = "https://github.com/zkz098/anima-studio/releases/download/";
const MAX_INSTALLER_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const PROGRESS_INTERVAL: Duration = Duration::from_millis(120);
const INSTALL_CHANNEL_FILE: &str = "install-channel.txt";
const VALID_INSTALL_CHANNELS: &[&str] = &["nocuda"];

#[cfg(any(target_os = "windows", test))]
const INNO_SILENT_ARGS: &[&str] = &[
    "/SP-",
    "/VERYSILENT",
    "/SUPPRESSMSGBOXES",
    "/CLOSEAPPLICATIONS",
    "/RESTARTAPPLICATIONS",
];

type UpdateInfo = Box<AvailableUpdate<serde_json::Value>>;

enum WorkerEvent {
    NotConfigured,
    UpToDate,
    Available(UpdateInfo),
    Progress {
        version: String,
        downloaded: u64,
        total: Option<u64>,
    },
    Downloaded {
        version: String,
        installer_path: PathBuf,
    },
    Error(String),
}

#[derive(Debug, Clone)]
enum UpdateState {
    Idle,
    NotConfigured,
    Checking,
    UpToDate,
    Available(UpdateInfo),
    Downloading {
        version: String,
        downloaded: u64,
        total: Option<u64>,
    },
    ReadyToInstall {
        version: String,
        installer_path: PathBuf,
    },
    #[cfg_attr(not(target_os = "windows"), expect(dead_code))]
    Installing {
        version: String,
    },
    Error(String),
}

pub struct UpdaterPanelState {
    state: UpdateState,
    rx: Option<Receiver<WorkerEvent>>,
    last_error: Option<String>,
    pending_update: Option<UpdateInfo>,
    installed_notice: Option<String>,
}

impl Default for UpdaterPanelState {
    fn default() -> Self {
        Self::new()
    }
}

impl UpdaterPanelState {
    pub fn new() -> Self {
        Self {
            state: UpdateState::Idle,
            rx: None,
            last_error: None,
            pending_update: None,
            installed_notice: None,
        }
    }

    pub fn has_available_update(&self) -> bool {
        matches!(
            self.state,
            UpdateState::Available(_) | UpdateState::ReadyToInstall { .. }
        )
    }

    pub fn poll(&mut self) {
        let mut events = Vec::new();
        let mut disconnect = false;
        if let Some(rx) = &self.rx {
            loop {
                match rx.try_recv() {
                    Ok(ev) => events.push(ev),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnect = true;
                        break;
                    }
                }
            }
        }
        for ev in events {
            self.apply_event(ev);
        }
        if disconnect {
            self.rx = None;
        }
    }

    fn apply_event(&mut self, event: WorkerEvent) {
        match event {
            WorkerEvent::NotConfigured => {
                self.state = UpdateState::NotConfigured;
                self.last_error = None;
            }
            WorkerEvent::UpToDate => {
                self.pending_update = None;
                self.state = UpdateState::UpToDate;
                self.last_error = None;
            }
            WorkerEvent::Available(info) => {
                self.pending_update = Some(info.clone());
                self.state = UpdateState::Available(info);
                self.last_error = None;
            }
            WorkerEvent::Progress {
                version,
                downloaded,
                total,
            } => {
                self.state = UpdateState::Downloading {
                    version,
                    downloaded,
                    total,
                };
            }
            WorkerEvent::Downloaded {
                version,
                installer_path,
            } => {
                self.state = UpdateState::ReadyToInstall {
                    version,
                    installer_path,
                };
                self.last_error = None;
            }
            WorkerEvent::Error(msg) => {
                self.last_error = Some(msg.clone());
                self.state = UpdateState::Error(msg);
            }
        }
    }

    fn is_busy(&self) -> bool {
        matches!(
            self.state,
            UpdateState::Checking
                | UpdateState::Downloading { .. }
                | UpdateState::Installing { .. }
        )
    }

    fn start_check(&mut self, ctx: egui::Context) {
        if self.is_busy() {
            return;
        }
        self.state = UpdateState::Checking;
        self.last_error = None;
        self.installed_notice = None;
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        thread::spawn(move || {
            let event = run_update_check();
            let _ = tx.send(event);
            ctx.request_repaint();
        });
    }

    fn start_download(&mut self, update: UpdateInfo, ctx: egui::Context) {
        if self.is_busy() {
            return;
        }
        let version = update.version.to_string();
        let total = Some(update.asset.digest.size);
        self.state = UpdateState::Downloading {
            version: version.clone(),
            downloaded: 0,
            total,
        };
        self.last_error = None;
        self.installed_notice = None;
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        thread::spawn(move || {
            run_download(update, version, tx, ctx);
        });
    }

    fn launch_installer(&mut self, ctx: &egui::Context, version: String, installer_path: PathBuf) {
        #[cfg(target_os = "windows")]
        {
            match std::process::Command::new(&installer_path)
                .args(INNO_SILENT_ARGS)
                .spawn()
            {
                Ok(_) => {
                    self.state = UpdateState::Installing { version };
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
                Err(err) => {
                    let msg = err.to_string();
                    self.last_error = Some(msg.clone());
                    self.state = UpdateState::Error(msg);
                }
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = ctx;
            self.installed_notice = Some(format!(
                "Verified installer downloaded for v{version}: {}",
                installer_path.display()
            ));
        }
    }

    pub fn ui_inline(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, lang: Language) {
        ui.label(tr_fmt(
            "Current version: v{}",
            lang,
            &[&env!("CARGO_PKG_VERSION")],
        ));
        ui.add_space(4.0);
        self.render_state_body(ui, lang);
        if let Some(notice) = &self.installed_notice {
            ui.add_space(4.0);
            ui.small(notice);
        }
        ui.add_space(6.0);
        let action = self.render_action_buttons(ui, lang);
        self.apply_action(action, ctx);
    }

    fn apply_action(&mut self, action: WindowAction, ctx: &egui::Context) {
        match action {
            WindowAction::None => {}
            WindowAction::Check => self.start_check(ctx.clone()),
            WindowAction::Download(update) => self.start_download(update, ctx.clone()),
            WindowAction::Install { version, path } => self.launch_installer(ctx, version, path),
        }
    }

    fn render_state_body(&self, ui: &mut egui::Ui, lang: Language) {
        match &self.state {
            UpdateState::Idle => {
                ui.label(tr("Check GitHub Releases for signed updates.", lang));
            }
            UpdateState::NotConfigured => {
                ui.label(tr(
                    "Updates not configured (no trusted signing keys pinned).",
                    lang,
                ));
            }
            UpdateState::Checking => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(tr("Checking for updates...", lang));
                });
            }
            UpdateState::UpToDate => {
                ui.colored_label(
                    egui::Color32::from_rgb(80, 190, 120),
                    tr("You are running the latest version.", lang),
                );
            }
            UpdateState::Available(update) => {
                render_available_details(ui, update, lang);
            }
            UpdateState::Downloading {
                version,
                downloaded,
                total,
            } => {
                render_download_progress(ui, version, *downloaded, *total, lang);
            }
            UpdateState::ReadyToInstall {
                version,
                installer_path,
            } => {
                ui.colored_label(
                    egui::Color32::from_rgb(80, 190, 120),
                    tr_fmt(
                        "Update v{} verified and ready to install.",
                        lang,
                        &[version],
                    ),
                );
                ui.small(installer_path.display().to_string());
            }
            UpdateState::Installing { version } => {
                ui.label(tr_fmt("Installing update v{}...", lang, &[version]));
            }
            UpdateState::Error(err) => {
                ui.colored_label(
                    egui::Color32::from_rgb(220, 90, 90),
                    tr_fmt("Update failed: {}", lang, &[err]),
                );
            }
        }
    }

    fn render_action_buttons(&self, ui: &mut egui::Ui, lang: Language) -> WindowAction {
        let mut action = WindowAction::None;
        ui.horizontal(|ui| {
            let check_btn = ui.add_enabled(
                !self.is_busy(),
                egui::Button::new(tr("Check for Updates", lang)),
            );
            if check_btn.clicked() {
                action = WindowAction::Check;
            }
            match &self.state {
                UpdateState::Available(update) => {
                    if ui.button(tr("Download Update", lang)).clicked() {
                        action = WindowAction::Download(update.clone());
                    }
                }
                UpdateState::ReadyToInstall {
                    version,
                    installer_path,
                } => {
                    let label = if cfg!(target_os = "windows") {
                        tr("Install & Restart", lang)
                    } else {
                        tr("Show Installer", lang)
                    };
                    if ui.button(label).clicked() {
                        action = WindowAction::Install {
                            version: version.clone(),
                            path: installer_path.clone(),
                        };
                    }
                }
                _ => {}
            }
        });
        action
    }
}

enum WindowAction {
    None,
    Check,
    Download(UpdateInfo),
    Install { version: String, path: PathBuf },
}

fn render_available_details(
    ui: &mut egui::Ui,
    update: &AvailableUpdate<serde_json::Value>,
    lang: Language,
) {
    let size_mb = format!("{:.1}", update.asset.digest.size as f64 / (1024.0 * 1024.0));
    ui.strong(tr_fmt(
        "Update available: v{} ({} MB)",
        lang,
        &[&update.version, &size_mb],
    ));
    if !update.notes.trim().is_empty() {
        ui.add_space(4.0);
        egui::ScrollArea::vertical()
            .max_height(140.0)
            .show(ui, |ui| {
                ui.label(update.notes.trim());
            });
    }
}

fn render_download_progress(
    ui: &mut egui::Ui,
    version: &str,
    downloaded: u64,
    total: Option<u64>,
    lang: Language,
) {
    ui.label(tr_fmt("Downloading v{}...", lang, &[&version]));
    let dl_mb = downloaded as f64 / (1024.0 * 1024.0);
    if let Some(total_bytes) = total.filter(|&t| t > 0) {
        let ratio = (downloaded as f64 / total_bytes as f64).clamp(0.0, 1.0) as f32;
        let total_mb = total_bytes as f64 / (1024.0 * 1024.0);
        ui.add(
            egui::ProgressBar::new(ratio)
                .text(format!("{dl_mb:.1} / {total_mb:.1} MB"))
                .animate(true),
        );
    } else {
        ui.add(
            egui::ProgressBar::new(0.0)
                .text(format!("{dl_mb:.1} MB"))
                .animate(true),
        );
    }
}

fn epoch_store_path() -> PathBuf {
    anima_weights::platform_data_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("sigilup-epoch")
}

fn updates_download_dir() -> PathBuf {
    anima_weights::platform_data_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("updates")
}

fn build_url_policy() -> UrlPolicy {
    UrlPolicy::with_prefixes([ALLOWED_DOWNLOAD_PREFIX])
}

fn detect_install_channel_in(dir: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(dir.join(INSTALL_CHANNEL_FILE)).ok()?;
    let channel = raw
        .trim_start_matches('\u{feff}')
        .trim()
        .to_ascii_lowercase();
    if VALID_INSTALL_CHANNELS.contains(&channel.as_str()) {
        Some(channel)
    } else {
        None
    }
}

fn detect_install_channel() -> Option<String> {
    let exe_path = std::env::current_exe().ok()?;
    let exe_dir = exe_path.parent()?;
    detect_install_channel_in(exe_dir)
}

fn current_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn run_update_check() -> WorkerEvent {
    let pins = match KeyPinFile::from_json_str(PINS_JSON) {
        Ok(pins) => pins,
        Err(err) => return WorkerEvent::Error(format!("invalid pin file: {err}")),
    };
    if pins.trusted_keys.is_empty() {
        return WorkerEvent::NotConfigured;
    }
    let current_version = match semver::Version::parse(env!("CARGO_PKG_VERSION")) {
        Ok(v) => v,
        Err(err) => return WorkerEvent::Error(format!("invalid current version: {err}")),
    };

    let mut evaluator = UpdateEvaluator::new(pins.to_trust_store(), current_version)
        .with_url_policy(build_url_policy());
    if let Some(channel) = detect_install_channel() {
        evaluator = evaluator.with_channel(channel);
    }
    #[cfg(target_os = "windows")]
    {
        evaluator = evaluator.with_expected_kind("installer");
    }

    let mut epoch_store = FileEpochStore::new(epoch_store_path());
    let mut verify_ctx = VerifyContext::at_unix(current_unix_secs());
    verify_ctx.min_security_epoch = pins.min_security_epoch;

    let updater = BlockingUpdater::default().with_max_artifact_bytes(MAX_INSTALLER_BYTES);
    match updater.check_for_update::<serde_json::Value, _>(
        DEFAULT_MANIFEST_URL,
        &mut evaluator,
        &mut epoch_store,
        verify_ctx,
    ) {
        Ok(UpdateDecision::UpToDate) => WorkerEvent::UpToDate,
        Ok(UpdateDecision::UpdateAvailable(info)) => WorkerEvent::Available(info),
        Err(err) => WorkerEvent::Error(err.to_string()),
    }
}

fn run_download(update: UpdateInfo, version: String, tx: Sender<WorkerEvent>, ctx: egui::Context) {
    let updater = BlockingUpdater::default().with_max_artifact_bytes(MAX_INSTALLER_BYTES);
    let dest_dir = updates_download_dir();
    let mut last_report = Instant::now();

    let result = updater.download_and_verify(&update, &dest_dir, |downloaded, total| {
        let should_emit =
            last_report.elapsed() >= PROGRESS_INTERVAL || total.is_some_and(|t| downloaded >= t);
        if should_emit {
            let _ = tx.send(WorkerEvent::Progress {
                version: version.clone(),
                downloaded,
                total,
            });
            ctx.request_repaint();
            last_report = Instant::now();
        }
    });

    match result {
        Ok(installer_path) => {
            let _ = tx.send(WorkerEvent::Downloaded {
                version,
                installer_path,
            });
        }
        Err(err) => {
            let _ = tx.send(WorkerEvent::Error(err.to_string()));
        }
    }
    ctx.request_repaint();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_pin_file_is_valid_v2() {
        let pins = KeyPinFile::from_json_str(PINS_JSON).expect("valid sigilup-pins.json");
        assert_eq!(pins.version, 2);
    }

    #[test]
    fn package_version_is_valid_semver() {
        let version =
            semver::Version::parse(env!("CARGO_PKG_VERSION")).expect("valid CARGO_PKG_VERSION");
        assert_eq!(version.to_string(), env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn url_policy_allows_github_releases_and_rejects_untrusted() {
        let policy = build_url_policy();
        let valid = "https://github.com/zkz098/anima-studio/releases/download/v0.2.0/AnimaStudio-0.2.0-windows-x86_64-setup.exe";
        assert!(policy.validate(valid).is_ok());

        let valid_nocuda = "https://github.com/zkz098/anima-studio/releases/download/v0.2.0/AnimaStudio-0.2.0-windows-x86_64-nocuda-setup.exe";
        assert!(policy.validate(valid_nocuda).is_ok());

        let insecure = "http://github.com/zkz098/anima-studio/releases/download/v0.2.0/AnimaStudio-0.2.0-windows-x86_64-setup.exe";
        assert!(policy.validate(insecure).is_err());

        let foreign = "https://example.com/AnimaStudio-0.2.0-windows-x86_64-setup.exe";
        assert!(policy.validate(foreign).is_err());
    }

    #[test]
    fn detect_install_channel_parses_known_values_only() {
        let dir = std::env::temp_dir().join(format!("anima-channel-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let channel_path = dir.join(INSTALL_CHANNEL_FILE);

        assert_eq!(detect_install_channel_in(&dir), None);

        std::fs::write(&channel_path, "").expect("write empty channel");
        assert_eq!(detect_install_channel_in(&dir), None);

        std::fs::write(&channel_path, "unknown\n").expect("write unknown channel");
        assert_eq!(detect_install_channel_in(&dir), None);

        for raw in ["nocuda", "nocuda\n", " NOCUDA \r\n", "\u{feff}nocuda\n"] {
            std::fs::write(&channel_path, raw).expect("write nocuda channel");
            assert_eq!(
                detect_install_channel_in(&dir),
                Some("nocuda".to_string()),
                "failed for input {raw:?}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nocuda_channel_maps_to_expected_sigilup_asset_key() {
        assert_eq!(
            sigilup::manifest::asset_key("windows-x86_64", Some("nocuda")),
            "windows-x86_64-nocuda"
        );
    }

    #[test]
    fn inno_silent_args_include_expected_flags() {
        assert!(INNO_SILENT_ARGS.contains(&"/SP-"));
        assert!(INNO_SILENT_ARGS.contains(&"/VERYSILENT"));
        assert!(INNO_SILENT_ARGS.contains(&"/SUPPRESSMSGBOXES"));
        assert!(INNO_SILENT_ARGS.contains(&"/CLOSEAPPLICATIONS"));
        assert!(INNO_SILENT_ARGS.contains(&"/RESTARTAPPLICATIONS"));
    }
}
