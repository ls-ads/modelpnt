"""Isolated compiler environment for the assigned Colab runtime."""
from pathlib import Path
import subprocess
import sys

root = Path("/content/modelpnt-compile")
root.mkdir(exist_ok=True)
python = root/"venv/bin/python"
uv = root/"installer/bin/uv"
requirements = """torch==2.6.0+cu124
torchvision==0.21.0+cu124
numpy==1.26.4
onnx==1.17.0
onnxruntime-gpu==1.21.0
tensorrt-cu12==10.9.0.34
tensorrt-cu12-bindings==10.9.0.34
tensorrt-cu12-libs==10.9.0.34
safetensors==0.6.2
transformers==4.57.3
timm==1.0.22
kornia==0.8.2
einops==0.8.1
"""
(root/"requirements.txt").write_text(requirements)
with (root/"setup.log").open("w") as log:
    def run(*argv):
        subprocess.run(argv, stdout=log, stderr=log, check=True)
    run(sys.executable, "-m", "pip", "install", "--target", root/"installer", "uv==0.9.17")
    run(uv, "venv", "--allow-existing", "--python", "3.12.11", python.parents[1])
    run(uv, "pip", "install", "--python", python, "--index-strategy", "unsafe-best-match",
        "--index", "https://download.pytorch.org/whl/cu124",
        "--index", "https://pypi.nvidia.com", "-r", root/"requirements.txt")
subprocess.run([python, "-c", "import torch, tensorrt, onnx, onnxruntime; print(torch.__version__, torch.cuda.get_device_name(), tensorrt.__version__, onnx.__version__, onnxruntime.__version__)"], check=True)
