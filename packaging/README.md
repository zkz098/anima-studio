# Packaging & Self-Update Guide

Anima Studio uses **Inno Setup 6** to package a slim Windows desktop installer (no bundled CUDA DLLs) and **sigilup** (hybrid `Ed25519 + ML-DSA-65`) to sign releases and verify self-updates hosted on **GitHub Releases**.

On Windows, updates use **silent Inno Setup upgrades**: `anima-desktop` downloads and cryptographically verifies the signed installer, then launches it silently with `/SP- /VERYSILENT /SUPPRESSMSGBOXES /CLOSEAPPLICATIONS /RESTARTAPPLICATIONS` and exits so Inno Setup updates the binaries, manifest, shortcuts, and Add/Remove Programs version cleanly.

## Slim Installer & On-Demand CUDA Runtime (Option 1 + Option 2A)

Releases publish one slim installer plus one versioned CUDA runtime archive:

| Artifact | Purpose |
| --- | --- |
| `AnimaStudio-<version>-windows-x86_64-setup.exe` | Slim installer containing `anima-studio.exe` (launcher), `anima-desktop.exe`, and `cuda-runtime.json` |
| `AnimaStudio-cuda-runtime-<cuda_version>-windows-x86_64.zip` | Redistributable CUDA runtime DLL archive downloaded once on demand |

Two complementary layers ensure the matching CUDA DLLs are available without bundling hundreds of MB into every update:

1. **Install-time check & download (Inno Setup `[Code]`)**: During interactive installation, Setup checks `%LOCALAPPDATA%\anima-studio\cuda-runtime\<cuda_version>`, `CUDA_PATH`/`CUDA_HOME`, the standard CUDA Toolkit install path, and `PATH` for the exact required DLL filenames. If missing, it downloads the runtime zip from GitHub Releases, verifies its SHA-256 checksum, and extracts it to `%LOCALAPPDATA%\anima-studio\cuda-runtime\<cuda_version>`.
2. **Runtime launcher self-healing (`anima-studio.exe` / `crates/launcher`)**: Shortcuts launch `anima-studio.exe` (a tiny pure-Rust binary with no CUDA link dependencies). It reads `cuda-runtime.json`, checks the same locations in priority order, downloads + SHA-256-verifies + extracts the runtime zip on demand if missing, prepends the resolved DLL directory to the child process `PATH`, and launches `anima-desktop.exe`.

For backward compatibility with older installs, `latest.hsig.json` publishes both `windows-x86_64` and `windows-x86_64-nocuda` asset keys pointing to the unified slim installer, and `[InstallDelete]` removes legacy bundled CUDA DLLs and `install-channel.txt` from `{app}`.

User model weights in `%LOCALAPPDATA%\anima-studio\models` (or `ANIMA_MODELS_DIR`) and downloaded CUDA runtime DLLs in `%LOCALAPPDATA%\anima-studio\cuda-runtime\<cuda_version>` live outside `{app}` and are preserved across upgrades and uninstallation.

## 1. One-Time Key Generation

Install `sigilup-cli`:

```bash
cargo install sigilup-cli --version 0.1.5
```

Generate a release signing keypair (and optionally a root key for future key rotations):

```bash
# For CI secret injection (raw seed string or encrypted .sk.json)
sigilup keygen --out-dir ./keys --name release --unencrypted

# Optional offline root key for authorizing future key rotations
sigilup keygen --out-dir ./keys --name root --root --password "$ROOT_PASSWORD"
```

> **Never commit `*.sk.json` private keys to the repository.** Keep backups offline.

## 2. Commit the Key Pin File

Copy the generated `sigilup-pins.json` into the repository at:

```text
packaging/sigilup-pins.json
```

This file is the single source of truth shared by:
- `crates/desktop/src/updater.rs` (embedded at compile time via `include_str!`)
- `.github/workflows/release.yml` (verified by `sigilup guard` before publishing)

Until `trustedKeys` contains at least one public key, the desktop client reports that updates are not yet configured and performs no network requests.

## 3. Configure GitHub Secrets

In **Settings → Secrets and variables → Actions**, add:

- `SIGILUP_SIGNING_KEY` (required): contents of `release.sk.json` (or `sigilup-sk:v2:...` string).
- `SIGILUP_SIGNING_KEY_PASSWORD` (optional): password if you generated an encrypted `.sk.json`.

## 4. Cut a Release

Bump `version` in `Cargo.toml` (`[workspace.package]`), commit, and push a semver tag:

```bash
git tag v0.2.0
git push origin v0.2.0
```

`.github/workflows/release.yml` will:
1. Download and cache the official `MiSansVF.ttf` font (from Xiaomi's `MiSans.zip`) and embed it directly into `anima-desktop.exe` via `ANIMA_MISANS_FONT`.
2. Build `anima-desktop.exe` with CUDA and `anima-studio.exe` (`anima-launcher`) on `windows-latest`.
3. Run `packaging/scripts/stage-windows-cuda.ps1` to stage `anima-studio.exe`, `anima-desktop.exe`, and `cuda-runtime.json`, and produce `AnimaStudio-cuda-runtime-<cuda_version>-windows-x86_64.zip` + `dist/cuda-runtime-meta.json`.
4. Compile `packaging/inno/anima-studio.iss` with Inno Setup (`ISCC.exe`), embedding the CUDA runtime URL, SHA-256, and required DLL list.
5. Sign the installer and runtime archive (`.hsig`) and generate `latest.hsig.json` containing both `windows-x86_64` and `windows-x86_64-nocuda` pointing to the slim installer.
6. Run `sigilup guard` against `packaging/sigilup-pins.json` for the manifest and installer.
7. Publish the slim installer, CUDA runtime zip, their `.hsig` signatures, and `latest.hsig.json` to GitHub Releases.

## 5. Local Inno Setup Test (Windows)

```powershell
cargo build --release -p anima-desktop --features cuda
cargo build --release -p anima-launcher

.\packaging\scripts\stage-windows-cuda.ps1 `
  -BinaryPath target\release\anima-desktop.exe `
  -LauncherBinaryPath target\release\anima-studio.exe `
  -CudaRoot "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5" `
  -CudaVersion "13.5.1" `
  -StageDir dist\stage `
  -RuntimeZipOut dist\AnimaStudio-cuda-runtime-13.5.1-windows-x86_64.zip `
  -MetaOut dist\cuda-runtime-meta.json

$meta = Get-Content dist\cuda-runtime-meta.json -Raw | ConvertFrom-Json
& "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" `
  /DAppVersion=0.1.0 `
  /DSourceDir="$((Resolve-Path dist\stage).Path)" `
  /DOutputDir="$((Resolve-Path dist).Path)" `
  /DCudaVersion="$($meta.cuda_version)" `
  /DCudaRequiredDlls="$($meta.required_dlls_semicolon)" `
  packaging\inno\anima-studio.iss
```
