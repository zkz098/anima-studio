#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export NVCC_CCBIN="${NVCC_CCBIN:-/usr/bin/g++-15}"
SANITIZER="${CUDA_HOME:-/usr/local/cuda}/bin/compute-sanitizer"
RUN_BENCH=0
REQUIRE_SANITIZER=0
for arg in "$@"; do
  case "$arg" in
    --bench) RUN_BENCH=1 ;;
    --require-sanitizer) REQUIRE_SANITIZER=1 ;;
    *)
      echo "ERROR: unknown argument: $arg (supported: --bench, --require-sanitizer)" >&2
      exit 2
      ;;
  esac
done

echo "=== [1/5] PTXAS register & spill check ==="
python3 scripts/check_ptxas_spills.py

echo "=== [2/5] clang-tidy (CUDA host & API header check) ==="
python3 scripts/check_clang_tidy.py --werror

echo "=== [3/5] Build CUDA tests with ANIMA_NVCC_WERROR=1 ==="
TEST_BIN="$(
  ANIMA_NVCC_WERROR=1 cargo test -p anima-cuda-ops --features cuda --release --no-run --message-format=json \
    | python3 -c '
import json, sys
bin_path = ""
for line in sys.stdin:
    try:
        msg = json.loads(line)
    except json.JSONDecodeError:
        continue
    if msg.get("reason") == "compiler-artifact" and msg.get("target", {}).get("name") == "cuda_ops":
        if msg.get("executable"):
            bin_path = msg["executable"]
print(bin_path)
'
)"
if [[ -z "$TEST_BIN" || ! -x "$TEST_BIN" ]]; then
  echo "ERROR: could not locate compiled cuda_ops test binary" >&2
  exit 1
fi
echo "Test binary: $TEST_BIN"

echo "=== [4/5] compute-sanitizer (memcheck + synccheck + racecheck + initcheck) ==="
MEMCHECK_LOG="$(mktemp)"
trap 'rm -f "$MEMCHECK_LOG"' EXIT
if "$SANITIZER" --tool memcheck --report-api-errors explicit --print-limit 50 --error-exitcode=1 "$TEST_BIN" --test-threads=1 2>&1 | tee "$MEMCHECK_LOG"; then
  "$SANITIZER" --tool synccheck --report-api-errors explicit --print-limit 50 --error-exitcode=1 "$TEST_BIN" --test-threads=1
  ANIMA_SKIP_GPU_BENCH=1 "$SANITIZER" --tool racecheck --racecheck-report=hazard --report-api-errors explicit \
    --kernel-name "regex=_kernel" --kernel-name-exclude "regex=flash_fwd_kernel" \
    --print-limit 50 --error-exitcode=1 "$TEST_BIN" --test-threads=1
  ANIMA_SKIP_GPU_BENCH=1 "$SANITIZER" --tool initcheck --initcheck-address-space all --report-api-errors explicit \
    --kernel-name "regex=_kernel" --kernel-name-exclude "regex=flash_fwd_kernel" \
    --print-limit 50 --error-exitcode=1 "$TEST_BIN" --test-threads=1
elif [[ "$REQUIRE_SANITIZER" -eq 0 ]] && grep -q "Failed to initialize WDDM debugger interface" "$MEMCHECK_LOG"; then
  echo "WARNING: compute-sanitizer is unavailable under WSL2 (WDDM debugger interface disabled)." >&2
  echo "WARNING: Run EnableDebuggerInterface.bat as Administrator on the Windows host to enable compute-sanitizer." >&2
  echo "WARNING: Falling back to direct GPU test execution (pass --require-sanitizer to fail instead)." >&2
  "$TEST_BIN" --test-threads=1
else
  exit 1
fi

if [[ "$RUN_BENCH" -eq 1 ]]; then
  echo "=== [5/5] E2E benchmark (generate_anima) ==="
  ANIMA_NVCC_WERROR=1 cargo build -p anima-models --features cuda --release --example generate_anima
  ./target/release/examples/generate_anima \
    --dit "MiaoMiao RealSkin _Anima2.9b_v1_n_nvfp4.safetensors" \
    --width 1024 --height 1024 --steps 12 --seed 42 --sampler dpmpp_2m \
    --out target/bench_gpu_quality.png
else
  echo "=== [5/5] Skipped E2E benchmark (pass --bench to enable) ==="
fi

echo "GPU quality gate passed."
