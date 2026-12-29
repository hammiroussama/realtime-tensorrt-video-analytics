#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path


PACKAGES = [
    "torch",
    "torchvision",
    "cv2",
    "onnx",
    "onnxruntime",
    "tensorrt",
    "ultralytics",
    "numpy",
]


def package_status(name: str) -> dict[str, object]:
    try:
        module = importlib.import_module(name)
    except Exception as error:
        return {"available": False, "error": f"{type(error).__name__}: {error}"}
    return {"available": True, "version": getattr(module, "__version__", "unknown")}


def command_output(command: list[str]) -> str | None:
    if shutil.which(command[0]) is None:
        return None
    try:
        return subprocess.run(command, check=True, text=True, capture_output=True, timeout=30).stdout.strip()
    except Exception as error:
        return f"ERROR: {type(error).__name__}: {error}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit training and deployment capabilities.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report: dict[str, object] = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {name: package_status(name) for name in PACKAGES},
        "commands": {
            "nvidia_smi": command_output([
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ]),
            "nvcc": command_output(["nvcc", "--version"]),
            "trtexec": command_output(["trtexec", "--version"]),
            "cmake": command_output(["cmake", "--version"]),
            "g++": command_output(["g++", "--version"]),
        },
    }
    try:
        import torch

        report["torch_cuda"] = {
            "available": torch.cuda.is_available(),
            "bundled_cuda": torch.version.cuda,
            "visible_devices": torch.cuda.device_count(),
            "device_names": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
        }
    except Exception as error:
        report["torch_cuda"] = {"available": False, "error": str(error)}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
