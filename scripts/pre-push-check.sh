#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== [1/6] cargo warden check ==="
cargo warden check

echo "=== [2/6] cargo machete ==="
if command -v cargo-machete >/dev/null 2>&1; then
  cargo machete
else
  echo "INFO: cargo-machete not found; skipping unused dependency check."
fi

echo "=== [3/6] cargo deny check ==="
if command -v cargo-deny >/dev/null 2>&1; then
  cargo deny check
else
  echo "INFO: cargo-deny not found; skipping dependency policy check."
fi

echo "=== [4/6] cargo clippy (default features, -D warnings) ==="
cargo clippy --workspace --all-targets -- -D warnings

if command -v nvcc >/dev/null 2>&1 || [[ -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" ]]; then
  echo "=== [5/6] cargo clippy (cuda feature, -D warnings) ==="
  NVCC_CCBIN="${NVCC_CCBIN:-/usr/bin/g++-15}" \
    cargo clippy -p anima-cuda-ops -p anima-models --features cuda --all-targets -- -D warnings
else
  echo "=== [5/6] Skipped CUDA clippy (nvcc not found) ==="
fi

echo "=== [6/6] workspace tests ==="
if command -v cargo-nextest >/dev/null 2>&1; then
  cargo nextest run --workspace
else
  echo "INFO: cargo-nextest not found; falling back to cargo test."
  cargo test --workspace
fi

echo "All pre-push checks passed."
