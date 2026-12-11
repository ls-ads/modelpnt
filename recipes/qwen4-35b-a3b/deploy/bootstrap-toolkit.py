"""Install the CUDA and build tool versions pinned by qwengine."""
import json
from pathlib import Path
import subprocess
import sys

manifest = json.loads(Path("runtime-manifest.json").read_text(encoding="utf-8"))
runtime = manifest["runtime"]
pip = [sys.executable, "-m", "pip", "install", "--no-cache-dir"]
subprocess.run([*pip, *runtime["build_tools"]], check=True)
subprocess.run(
    [*pip, "--no-deps", "--target", ".cuda-toolkit", *runtime["cuda_packages"]],
    check=True,
)

cuda = Path(".cuda-toolkit/nvidia/cu13")
(cuda / "lib64").symlink_to("lib", target_is_directory=True)
for library in ("cudart", "cublas", "cublasLt"):
    (cuda / f"lib/lib{library}.so").symlink_to(f"lib{library}.so.13")
