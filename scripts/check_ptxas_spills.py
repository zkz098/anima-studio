#!/usr/bin/env python3
"""Compile all crates/cuda-ops/csrc/bw/*.cu with -Xptxas=-v and check register spills."""

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CUDA_OPS = ROOT / "crates" / "cuda-ops"
BW_DIR = CUDA_OPS / "csrc" / "bw"

# Pre-existing kernels with known register spills can be listed here (empty = strict 0-spill).
ALLOWED_SPILLS: dict[str, tuple[int, int]] = {}

ENTRY_RE = re.compile(r"Compiling entry function '([^']+)'")
PROPS_RE = re.compile(r"Used\s+(\d+)\s+registers")
SMEM_RE = re.compile(r"(\d+)\s+bytes smem")
SPILL_RE = re.compile(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads")


def demangle(name: str) -> str:
    try:
        out = subprocess.check_output(["c++filt", name], text=True).strip()
        return out.split("(")[0] if "(" in out else out
    except Exception:
        return name


def check_file(cu_path: Path, nvcc: str, arch: str, ccbin: str | None) -> list[dict]:
    cmd = [
        nvcc,
        f"-arch={arch}",
        "-O3",
        "--use_fast_math",
        "-std=c++17",
        "-Xptxas=-v",
        "-Wext-lambda-captures-this",
        "-Wdefault-stream-launch",
        "-Werror",
        "default-stream-launch,ext-lambda-captures-this",
        "-Icsrc/bw",
        "-c",
        str(cu_path.relative_to(CUDA_OPS)),
        "-o",
        "/dev/null",
    ]
    if ccbin:
        cmd.extend(["-ccbin", ccbin])
    res = subprocess.run(cmd, cwd=CUDA_OPS, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"ERROR compiling {cu_path.name}:\n{res.stderr}", file=sys.stderr)
        sys.exit(res.returncode)

    kernels: list[dict] = []
    cur: dict | None = None
    for line in (res.stdout + "\n" + res.stderr).splitlines():
        m_entry = ENTRY_RE.search(line)
        if m_entry:
            if cur:
                kernels.append(cur)
            cur = {
                "file": cu_path.name,
                "name": demangle(m_entry.group(1)),
                "regs": 0,
                "smem": 0,
                "spill_stores": 0,
                "spill_loads": 0,
            }
            continue
        if cur is None:
            continue
        m_spill = SPILL_RE.search(line)
        if m_spill:
            cur["spill_stores"] = int(m_spill.group(1))
            cur["spill_loads"] = int(m_spill.group(2))
        m_props = PROPS_RE.search(line)
        if m_props:
            cur["regs"] = int(m_props.group(1))
            m_smem = SMEM_RE.search(line)
            if m_smem:
                cur["smem"] = int(m_smem.group(1))
    if cur:
        kernels.append(cur)
    return kernels


def main() -> int:
    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    nvcc_cand = Path(cuda_home) / "bin" / "nvcc"
    nvcc = str(nvcc_cand) if nvcc_cand.exists() else "nvcc"
    arch = os.environ.get("ANIMA_BW_ARCH", "sm_120a")
    ccbin = os.environ.get("NVCC_CCBIN") or (
        "/usr/bin/g++-15" if Path("/usr/bin/g++-15").exists() else None
    )

    cu_files = sorted(BW_DIR.glob("*.cu"))
    all_kernels: list[dict] = []
    for f in cu_files:
        all_kernels.extend(check_file(f, nvcc, arch, ccbin))

    print(f"{'File':<20} {'Kernel':<48} {'Regs':>5} {'Smem':>7} {'SpillS':>7} {'SpillL':>7}")
    print("-" * 98)
    violations = []
    for k in all_kernels:
        print(
            f"{k['file']:<20} {k['name'][:48]:<48} {k['regs']:>5} "
            f"{k['smem']:>7} {k['spill_stores']:>7} {k['spill_loads']:>7}"
        )
        ss, sl = k["spill_stores"], k["spill_loads"]
        if ss > 0 or sl > 0:
            allowed = ALLOWED_SPILLS.get(k["name"])
            if allowed is None or ss > allowed[0] or sl > allowed[1]:
                violations.append(k)

    print(f"\nTotal kernels scanned: {len(all_kernels)}")
    if violations:
        print(f"FAIL: {len(violations)} kernel(s) with unexpected register spills:")
        for v in violations:
            print(
                f"  - {v['file']}:{v['name']} "
                f"(spill stores={v['spill_stores']}, spill loads={v['spill_loads']})"
            )
        return 1
    print("OK: 0 unexpected register spills.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
