#!/usr/bin/env python3
"""Export official LPIPS v0.1 AlexNet weights to a standalone safetensors file.

Combines:
  1. torchvision ImageNet-1K pretrained AlexNet feature convs (`0, 3, 6, 8, 10`)
  2. Official LPIPS v0.1 linear calibration weights (`lin0..lin4`) from
     richzhang/PerceptualSimilarity (`lpips/weights/v0.1/alex.pth`)

Requires: torch, torchvision, safetensors (no `lpips` package needed).
Usage:
    python3 scripts/export_lpips_alex.py --out /home/zkz098/ComfyUI/models/lpips_alex.safetensors
"""

import argparse
import hashlib
import tempfile
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torchvision.models import AlexNet_Weights, alexnet

LPIPS_ALEX_URL = (
    "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/"
    "master/lpips/weights/v0.1/alex.pth"
)

CONV_INDICES = [0, 3, 6, 8, 10]

REQUIRED_KEYS = [
    *[f"net.features.{idx}.weight" for idx in CONV_INDICES],
    *[f"net.features.{idx}.bias" for idx in CONV_INDICES],
    *[f"lin{i}.model.1.weight" for i in range(5)],
]


def load_lpips_lin_weights(url: str) -> dict[str, torch.Tensor]:
    with tempfile.NamedTemporaryFile(suffix=".pth") as tmp:
        print(f"Downloading LPIPS v0.1 AlexNet linear weights from:\n  {url}")
        with urllib.request.urlopen(url, timeout=60) as resp:
            tmp.write(resp.read())
        tmp.flush()
        state = torch.load(tmp.name, map_location="cpu", weights_only=True)
    return {
        f"lin{i}.model.1.weight": state[f"lin{i}.model.1.weight"]
        .detach()
        .to(dtype=torch.float32, device="cpu")
        .contiguous()
        for i in range(5)
    }


def load_rgb_m11(path: Path) -> torch.Tensor:
    import numpy as np
    from PIL import Image

    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    arr = arr * 2.0 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


@torch.no_grad()
def pytorch_lpips_alex(
    tensors: dict[str, torch.Tensor], img0: torch.Tensor, img1: torch.Tensor
) -> float:
    shift = torch.tensor([-0.030, -0.088, -0.188]).view(1, 3, 1, 1)
    scale = torch.tensor([0.458, 0.448, 0.450]).view(1, 3, 1, 1)

    def extract(x: torch.Tensor) -> list[torch.Tensor]:
        h = (x - shift) / scale
        h = F.relu(F.conv2d(h, tensors["net.features.0.weight"], tensors["net.features.0.bias"], stride=4, padding=2))
        f0 = h
        h = F.max_pool2d(h, kernel_size=3, stride=2)
        h = F.relu(F.conv2d(h, tensors["net.features.3.weight"], tensors["net.features.3.bias"], padding=2))
        f1 = h
        h = F.max_pool2d(h, kernel_size=3, stride=2)
        h = F.relu(F.conv2d(h, tensors["net.features.6.weight"], tensors["net.features.6.bias"], padding=1))
        f2 = h
        h = F.relu(F.conv2d(h, tensors["net.features.8.weight"], tensors["net.features.8.bias"], padding=1))
        f3 = h
        h = F.relu(F.conv2d(h, tensors["net.features.10.weight"], tensors["net.features.10.bias"], padding=1))
        f4 = h
        return [f0, f1, f2, f3, f4]

    def norm_ch(f: torch.Tensor) -> torch.Tensor:
        return f / (torch.sqrt(torch.sum(f * f, dim=1, keepdim=True)) + 1e-10)

    feats0 = extract(img0)
    feats1 = extract(img1)
    total = 0.0
    for i, (f0, f1) in enumerate(zip(feats0, feats1)):
        diff_sq = (norm_ch(f0) - norm_ch(f1)) ** 2
        w = tensors[f"lin{i}.model.1.weight"]
        total += float(F.conv2d(diff_sq, w).mean().item())
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Export LPIPS (AlexNet) weights to safetensors")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/home/zkz098/ComfyUI/models/lpips_alex.safetensors"),
        help="Output .safetensors path",
    )
    parser.add_argument("--verify-ref", type=Path, default=None, help="Optional reference PNG")
    parser.add_argument("--verify-cand", type=Path, default=None, help="Optional candidate PNG")
    args = parser.parse_args()

    print("Loading torchvision AlexNet (IMAGENET1K_V1)...")
    features = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1).features.eval()

    tensors: dict[str, torch.Tensor] = {}
    for idx in CONV_INDICES:
        conv = features[idx]
        if not isinstance(conv, torch.nn.Conv2d) or conv.bias is None:
            raise RuntimeError(f"Expected Conv2d with bias at features[{idx}], got {type(conv)}")
        tensors[f"net.features.{idx}.weight"] = (
            conv.weight.detach().to(dtype=torch.float32, device="cpu").contiguous()
        )
        tensors[f"net.features.{idx}.bias"] = (
            conv.bias.detach().to(dtype=torch.float32, device="cpu").contiguous()
        )

    tensors.update(load_lpips_lin_weights(LPIPS_ALEX_URL))

    missing = set(REQUIRED_KEYS) - set(tensors.keys())
    if missing:
        raise RuntimeError(f"Missing expected LPIPS keys: {sorted(missing)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out))

    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()[:16]
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Saved {len(tensors)} tensors to {args.out} ({size_mb:.2f} MiB, sha256={sha}...)")

    if args.verify_ref and args.verify_cand:
        a = load_rgb_m11(args.verify_ref)
        b = load_rgb_m11(args.verify_cand)
        score = pytorch_lpips_alex(tensors, a, b)
        print(
            f"PyTorch reference LPIPS({args.verify_ref.name}, {args.verify_cand.name}) = {score:.6f}"
        )


if __name__ == "__main__":
    main()
