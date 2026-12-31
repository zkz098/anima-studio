#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODE="summary"
for arg in "$@"; do
  case "$arg" in
    --html) MODE="html" ;;
    --lcov) MODE="lcov" ;;
    *)
      echo "ERROR: unknown argument: $arg (supported: --html, --lcov)" >&2
      exit 2
      ;;
  esac
done

OUT_DIR="target/llvm-cov"
mkdir -p "$OUT_DIR"

if command -v cargo-nextest >/dev/null 2>&1; then
  RUNNER=(cargo llvm-cov nextest --workspace)
else
  echo "INFO: cargo-nextest not found; falling back to cargo llvm-cov." >&2
  RUNNER=(cargo llvm-cov --workspace)
fi

case "$MODE" in
  summary)
    "${RUNNER[@]}" --summary-only
    ;;
  html)
    "${RUNNER[@]}" --html --output-dir "$OUT_DIR/html"
    echo "HTML coverage report written to $OUT_DIR/html/html/index.html"
    ;;
  lcov)
    "${RUNNER[@]}" --lcov --output-path "$OUT_DIR/lcov.info"
    echo "LCOV coverage report written to $OUT_DIR/lcov.info"
    ;;
esac
