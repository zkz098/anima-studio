# Packaging & Self-Update Guide

Anima Studio uses **Inno Setup 6** to package the Windows CUDA desktop application and **sigilup** (hybrid `Ed25519 + ML-DSA-65`) to sign releases and verify self-updates hosted on **GitHub Releases**.

On Windows, updates use **silent Inno Setup upgrades**: `anima-desktop` downloads and cryptographically verifies the signed installer, then launches it silently with `/SP- /VERYSILENT /SUPPRESSMSGBOXES /CLOSEAPPLICATIONS /RESTARTAPPLICATIONS` and exits so Inno Setup updates the binaries, runtime files, shortcuts, and Add/Remove Programs version cleanly.

Two Windows installer variants are published from a single compiled `anima-desktop.exe` binary and share the same `latest.hsig.json` manifest via `sigilup` channels:

| Variant | Installer filename | `sigilup` asset key | Runtime requirement |
| --- | --- | --- | --- |
| Bundled CUDA (default) | `AnimaStudio-<version>-windows-x86_64-setup.exe` | `windows-x86_64` | Self-contained CUDA runtime DLLs |
| No CUDA DLLs (`nocuda`) | `AnimaStudio-<version>-windows-x86_64-nocuda-setup.exe` | `windows-x86_64-nocuda` | Matching system CUDA Toolkit installed with its `bin` directory on `PATH` |

The `nocuda` installer writes `{app}\install-channel.txt` containing `nocuda`. At update time, `anima-desktop` reads that file from the executable's directory and requests the `nocuda` channel from `sigilup` so users stay on the same installer variant. Missing `install-channel.txt` (including upgrades from older releases) defaults to the bundled CUDA variant (`windows-x86_64`). Switching between variants removes the opposite variant's artifacts (`[InstallDelete]`).

User model weights in `%LOCALAPPDATA%\anima-studio\models` (or `ANIMA_MODELS_DIR`) are kept outside the install directory and are never touched during upgrades or uninstallation.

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
1. Download and cache the official `MiSansVF.ttf` font (from Xiaomi's `MiSans.zip`) and embed it directly into `anima-desktop.exe` via `ANIMA_MISANS_FONT` (so both installer variants ship with MiSans VF by default).
2. Build `anima-desktop.exe` with CUDA on `windows-latest`.
3. Stage both variants via `packaging/scripts/stage-windows-cuda.ps1` (bundled CUDA DLLs in `dist/stage`, and `-SkipCudaDlls` in `dist/stage-nocuda`).
4. Compile `packaging/inno/anima-studio.iss` twice with Inno Setup (`ISCC.exe`) for both installers.
5. Sign both installers (`<installer>.hsig`) and generate `latest.hsig.json` containing `windows-x86_64` and `windows-x86_64-nocuda` assets with `sigilup`.
6. Run `sigilup guard` against `packaging/sigilup-pins.json` for the manifest and both installers.
7. Publish both installers, their `.hsig` signatures, and `latest.hsig.json` to GitHub Releases.

You can also trigger the workflow manually with `workflow_dispatch` and specify `tag`, `cuda_version`, `cuda_arch`, `renderer`, and `security_epoch`.

## 5. Local Inno Setup Test (Windows)

```powershell
cargo build --release -p anima-desktop --features cuda
# Bundled CUDA installer
.\packaging\scripts\stage-windows-cuda.ps1 `
  -BinaryPath target\release\anima-desktop.exe `
  -CudaRoot "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5" `
  -StageDir dist\stage
& "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" `
  /DAppVersion=0.1.0 `
  /DSourceDir="$((Resolve-Path dist\stage).Path)" `
  /DOutputDir="$((Resolve-Path dist).Path)" `
  /DInstallChannel= `
  packaging\inno\anima-studio.iss

# No-CUDA-DLL installer (requires matching system CUDA Toolkit on PATH)
.\packaging\scripts\stage-windows-cuda.ps1 `
  -BinaryPath target\release\anima-desktop.exe `
  -StageDir dist\stage-nocuda `
  -SkipCudaDlls
& "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" `
  /DAppVersion=0.1.0 `
  /DSourceDir="$((Resolve-Path dist\stage-nocuda).Path)" `
  /DOutputDir="$((Resolve-Path dist).Path)" `
  /DOutputBaseFilename=AnimaStudio-0.1.0-windows-x86_64-nocuda-setup `
  /DInstallChannel=nocuda `
  packaging\inno\anima-studio.iss
```
