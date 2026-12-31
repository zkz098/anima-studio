#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== [1/4] cargo warden check ==="
cargo warden check

echo "=== [2/4] cargo clippy (default features, -D warnings) ==="
cargo clippy --workspace --all-targets -- -D warnings

if command -v nvcc >/dev/null 2>&1 || [[ -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" ]]; then
  echo "=== [3/4] cargo clippy (cuda feature, -D warnings) ==="
  NVCC_CCBIN="${NVCC_CCBIN:-/usr/bin/g++-15}" \
    cargo clippy -p anima-cuda-ops -p anima-models --features cuda --all-targets -- -D warnings
else
  echo "=== [3/4] Skipped CUDA clippy (nvcc not found) ==="
fi

echo "=== [4/4] cargo test --workspace ==="
cargo test --workspace

echo "All pre-push checks passed."
