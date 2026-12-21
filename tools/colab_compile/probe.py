"""Report compiler prerequisites without inspecting credentials or environment."""
from importlib.metadata import PackageNotFoundError, version
import json
import platform
from shutil import disk_usage
import torch


def installed(pkg):
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


gpu = torch.cuda.get_device_properties(0)
print(json.dumps(dict(device=gpu.name, sm=[gpu.major, gpu.minor],
                      memory_gib=gpu.total_memory // (1024**3),
                      disk_gib=disk_usage("/content").free // (1024**3),
                      python=platform.python_version(), cuda=torch.version.cuda,
                      versions={p: installed(p) for p in ("torch", "onnx", "onnxruntime-gpu",
                                "tensorrt", "transformers", "safetensors", "numpy")})))
if "A100" not in gpu.name or (gpu.major, gpu.minor) != (8, 0):
    raise RuntimeError("expected A100")
