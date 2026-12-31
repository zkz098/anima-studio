#!/usr/bin/env python3
"""Generate compile_commands.json and run clang-tidy on crates/cuda-ops/csrc/bw/*.cu."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CUDA_OPS = ROOT / "crates" / "cuda-ops"
BW_DIR = CUDA_OPS / "csrc" / "bw"
COMPDB_DIR = ROOT / "target" / "clang-tidy"
COMPDB_PATH = COMPDB_DIR / "compile_commands.json"

CANDIDATES = (
    "clang-tidy",
    "clang-tidy-20",
    "clang-tidy-19",
    "clang-tidy-18",
    "clang-tidy-17",
)


def find_clang_tidy() -> str | None:
    env_bin = os.environ.get("CLANG_TIDY")
    if env_bin:
        resolved = shutil.which(env_bin) or (env_bin if Path(env_bin).is_file() else None)
        return resolved
    for name in CANDIDATES:
        resolved = shutil.which(name)
        if resolved:
            return resolved
    return None


def build_compile_commands(cu_files: list[Path], cuda_home: str, gpu_arch: str) -> Path:
    COMPDB_DIR.mkdir(parents=True, exist_ok=True)
    clangxx = shutil.which("clang++") or "clang++"
    entries = []
    for cu in cu_files:
        rel = cu.relative_to(CUDA_OPS)
        entries.append(
            {
                "directory": str(CUDA_OPS),
                "file": str(cu),
                "arguments": [
                    clangxx,
                    "-x",
                    "cuda",
                    "--cuda-host-only",
                    f"--cuda-path={cuda_home}",
                    f"--cuda-gpu-arch={gpu_arch}",
                    "-std=c++17",
                    "-Icsrc/bw",
                    "-Icsrc",
                    "-Wall",
                    "-Wextra",
                    "-Wno-unused-parameter",
                    "-c",
                    str(rel),
                    "-o",
                    "/dev/null",
                ],
            }
        )
    COMPDB_PATH.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    return COMPDB_PATH


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require",
        action="store_true",
        help="Fail instead of warning when clang-tidy is not installed.",
    )
    parser.add_argument(
        "--werror",
        action="store_true",
        help="Pass --warnings-as-errors=* to clang-tidy.",
    )
    args = parser.parse_args()

    clang_tidy = find_clang_tidy()
    if clang_tidy is None:
        msg = (
            "clang-tidy not found in PATH. "
            "Install it with: sudo apt install clang-tidy"
        )
        if args.require:
            print(f"ERROR: {msg}", file=sys.stderr)
            return 1
        print(f"WARNING: {msg} (skipping clang-tidy check).", file=sys.stderr)
        return 0

    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    gpu_arch = os.environ.get("ANIMA_CLANG_TIDY_ARCH", "sm_89")
    cu_files = sorted(BW_DIR.glob("*.cu"))
    if not cu_files:
        print("No CUDA source files found under crates/cuda-ops/csrc/bw.", file=sys.stderr)
        return 0

    build_compile_commands(cu_files, cuda_home, gpu_arch)

    cmd = [
        clang_tidy,
        "-p",
        str(COMPDB_DIR),
        "--config-file",
        str(ROOT / ".clang-tidy"),
    ]
    if args.werror:
        cmd.append("--warnings-as-errors=*")
    cmd.extend(str(cu) for cu in cu_files)

    print(f"Running {clang_tidy} on {len(cu_files)} file(s)...")
    res = subprocess.run(cmd, cwd=ROOT)
    return res.returncode


if __name__ == "__main__":
    sys.exit(main())
