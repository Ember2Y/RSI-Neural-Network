"""Read-only machine diagnostics. Never dump process environment values."""
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
import torch
from common import ROOT, utc_now, write_json

def diagnose():
    gpu_info = None
    if shutil.which("nvidia-smi"):
        process = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=20)
        gpu_info = process.stdout.strip()
    versions = {}
    for name in ("torch", "torchvision", "gepa", "openai", "pytest", "numpy", "matplotlib"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    result = {"timestamp_utc": utc_now(), "project_root": str(ROOT), "cwd": str(__import__("pathlib").Path.cwd()),
              "cwd_matches_project": __import__("pathlib").Path.cwd() == ROOT, "python": sys.version,
              "executable": sys.executable, "platform": platform.platform(), "gpu_driver_report": gpu_info,
              "cuda_available": torch.cuda.is_available(), "torch_cuda_build": torch.version.cuda,
              "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
              "versions": versions}
    write_json(ROOT / "results" / "metrics" / "environment.json", result)
    return result

if __name__ == "__main__":
    print(json.dumps(diagnose(), ensure_ascii=True, indent=2))
