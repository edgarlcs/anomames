from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any


def collect_hardware() -> dict[str, Any]:
    import torch

    cuda_available = torch.cuda.is_available()
    info: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": _version("torchvision"),
        "anomalib": _version("anomalib"),
        "cuda_available": cuda_available,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda_available else None,
    }
    if cuda_available:
        props = torch.cuda.get_device_properties(0)
        probe = (torch.ones(32, 32, device="cuda") @ torch.ones(32, 32, device="cuda")).sum()
        info.update(
            {
                "gpu": props.name,
                "gpu_memory_bytes": props.total_memory,
                "gpu_compute_capability": f"{props.major}.{props.minor}",
                "cuda_probe": float(probe.cpu()),
            }
        )
    try:
        query = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        info["nvidia_driver"] = query.stdout.strip().splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        info["nvidia_driver"] = None
    return info


def _version(package: str) -> str:
    from importlib.metadata import version

    return version(package)


def validate_cuda(info: dict[str, Any]) -> None:
    if not info["cuda_available"]:
        raise RuntimeError("CUDA is unavailable to PyTorch.")
    if "RTX 4080" not in str(info.get("gpu")):
        raise RuntimeError(f"Expected RTX 4080, detected {info.get('gpu')!r}.")
    if not str(info.get("torch_cuda", "")).startswith("13."):
        raise RuntimeError(f"Expected a CUDA 13.x PyTorch build, got {info.get('torch_cuda')!r}.")


def write_hardware_snapshot(path: Path) -> dict[str, Any]:
    info = collect_hardware()
    validate_cuda(info)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info

