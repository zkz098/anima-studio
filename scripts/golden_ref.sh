#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODE=""
MIN_PSNR="45.0"
MAX_MAE="0.5"
REF_DIR="target/golden"
CAND_DIR="target/golden_cand"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --record) MODE="record"; shift ;;
    --verify) MODE="verify"; shift ;;
    --min-psnr) MIN_PSNR="$2"; shift 2 ;;
    --max-mae) MAX_MAE="$2"; shift 2 ;;
    --help|-h)
      cat <<'EOF'
Usage: scripts/golden_ref.sh (--record | --verify) [--min-psnr <dB>] [--max-mae <val>]

Environment variables pointing to local model weights (any unset model is skipped):
  ANIMA_DIT     Anima DiT safetensors path (filename or full path)
  ANIMA_MODELS_DIR  Optional --models-dir for generate_anima
  MOSS_DIR      Directory containing MOSS DiT/VAE/TE files
  FLUX3_DIR     Directory containing FLUX 3 DiT/TE/VAE/tokenizers
  ZIMAGE_DIR    Directory containing Z-Image DiT/TE/VAE/tokenizers
EOF
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$MODE" ]]; then
  echo "ERROR: specify --record or --verify" >&2
  exit 2
fi

mkdir -p "$REF_DIR" "$CAND_DIR"

out_dir="$REF_DIR"
if [[ "$MODE" == "verify" ]]; then
  out_dir="$CAND_DIR"
fi

recorded=()
verified=()
skipped=()
failed=()

run_verify() {
  local name="$1"
  local ref_png="$REF_DIR/${name}.png"
  local cand_png="$CAND_DIR/${name}.png"
  if [[ ! -f "$ref_png" ]]; then
    echo "SKIP [$name]: missing reference $ref_png (run with --record first)"
    skipped+=("$name (no ref)")
    return 0
  fi
  if cargo run -p anima-models --features cuda --release --example eval_quality -- \
    --ref "$ref_png" --cand "$cand_png" --min-psnr "$MIN_PSNR" --max-mae "$MAX_MAE"; then
    verified+=("$name")
  else
    failed+=("$name")
  fi
}

# Anima
if [[ -n "${ANIMA_DIT:-}" ]]; then
  out_png="$out_dir/anima.png"
  extra_args=()
  if [[ -n "${ANIMA_MODELS_DIR:-}" ]]; then
    extra_args+=(--models-dir "$ANIMA_MODELS_DIR")
  fi
  echo "=== [$MODE] anima -> $out_png ==="
  cargo run -p anima-models --features cuda --release --example generate_anima -- \
    "${extra_args[@]}" --dit "$ANIMA_DIT" \
    --width 512 --height 512 --steps 8 --seed 42 --sampler dpmpp_2m \
    --out "$out_png"
  if [[ "$MODE" == "record" ]]; then
    recorded+=("anima")
  else
    run_verify "anima"
  fi
else
  skipped+=("anima (ANIMA_DIT unset)")
fi

# MOSS
if [[ -n "${MOSS_DIR:-}" && -d "$MOSS_DIR" ]]; then
  dit="$(find "$MOSS_DIR" -maxdepth 2 -name '*moss*dit*.safetensors' -o -name '*MOSS*.safetensors' | head -n 1 || true)"
  vae="$(find "$MOSS_DIR" -maxdepth 2 -name '*flux2*vae*.safetensors' -o -name '*vae*.safetensors' | head -n 1 || true)"
  if [[ -n "$dit" && -n "$vae" ]]; then
    out_png="$out_dir/moss.png"
    echo "=== [$MODE] moss -> $out_png ==="
    cargo run -p anima-models --features cuda --release --example generate_moss -- \
      --dit "$dit" --vae "$vae" \
      --width 512 --height 512 --steps 8 --seed 42 \
      --output "$out_png"
    if [[ "$MODE" == "record" ]]; then
      recorded+=("moss")
    else
      run_verify "moss"
    fi
  else
    skipped+=("moss (missing dit/vae in MOSS_DIR)")
  fi
else
  skipped+=("moss (MOSS_DIR unset)")
fi

# FLUX 3
if [[ -n "${FLUX3_DIR:-}" && -d "$FLUX3_DIR" ]]; then
  dit="$FLUX3_DIR/flux3.safetensors"
  te="$FLUX3_DIR/qwen3_vl_4b.safetensors"
  vae="$FLUX3_DIR/flux2-vae_small.safetensors"
  tok="$FLUX3_DIR/tokenizers"
  if [[ -f "$dit" && -f "$te" && -f "$vae" ]]; then
    out_png="$out_dir/flux3.png"
    echo "=== [$MODE] flux3 -> $out_png ==="
    cargo run -p anima-models --features cuda --release --example generate_flux3 -- \
      "$dit" "$te" "$vae" "$tok" "a cinematic photo of a cat" "$out_png"
    if [[ "$MODE" == "record" ]]; then
      recorded+=("flux3")
    else
      run_verify "flux3"
    fi
  else
    skipped+=("flux3 (missing weights in FLUX3_DIR)")
  fi
else
  skipped+=("flux3 (FLUX3_DIR unset)")
fi

# Z-Image
if [[ -n "${ZIMAGE_DIR:-}" && -d "$ZIMAGE_DIR" ]]; then
  dit="$ZIMAGE_DIR/z_image_turbo_nvfp4.safetensors"
  te="$ZIMAGE_DIR/qwen3_4b.safetensors"
  vae="$ZIMAGE_DIR/ae.safetensors"
  tok="$ZIMAGE_DIR/tokenizers"
  if [[ -f "$dit" && -f "$te" && -f "$vae" ]]; then
    out_png="$out_dir/zimage.png"
    echo "=== [$MODE] zimage -> $out_png ==="
    cargo run -p anima-models --features cuda --release --example generate_zimage -- \
      "$dit" "$te" "$vae" "$tok" "a cinematic photo of a cat" "$out_png"
    if [[ "$MODE" == "record" ]]; then
      recorded+=("zimage")
    else
      run_verify "zimage"
    fi
  else
    skipped+=("zimage (missing weights in ZIMAGE_DIR)")
  fi
else
  skipped+=("zimage (ZIMAGE_DIR unset)")
fi

echo ""
echo "=== Golden Reference Summary ($MODE) ==="
echo "Recorded: ${recorded[*]:-none}"
echo "Verified: ${verified[*]:-none}"
echo "Skipped:  ${skipped[*]:-none}"
echo "Failed:   ${failed[*]:-none}"

if [[ ${#failed[@]} -gt 0 ]]; then
  exit 1
fi
