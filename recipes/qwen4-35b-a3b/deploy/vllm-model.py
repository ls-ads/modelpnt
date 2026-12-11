"""Prepare a vLLM model directory that links the verified qwengine shards."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent
VOLUME = Path("/runpod-volume")
MODEL = json.loads((ROOT / "runtime-manifest.json").read_text(encoding="utf-8"))["model"]
REVISION = MODEL["revision"]
WEIGHTS = VOLUME / "qwengine" / REVISION
VIEW = VOLUME / "vllm" / REVISION
METADATA = [
    "configuration.json", "encoding_qwen4.py", "hf_quant_config.json",
    "preprocessor_config.json", "processing_qwen4.py", "processor_config.json",
    "qwen4_detector.py", "tiktoken.model", "tokenization_qwen4.py", "tokenizer_config.json",
    "video_preprocessor_config.json",
]


def main():
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    with (WEIGHTS.parent / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = WEIGHTS / ".verified-model"
        files = MODEL["files"]
        if not marker.is_file() or not all(
            (WEIGHTS / name).is_file() and (WEIGHTS / name).stat().st_size == pin["size"]
            for name, pin in files.items()
        ):
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/download_model.py"), "--model-dir",
                 str(WEIGHTS), "--skip-dflash"], check=True, stdout=sys.stderr,
            )
            marker.touch()
        VIEW.mkdir(parents=True, exist_ok=True)
        for name in files:
            link = VIEW / name
            link.parent.mkdir(parents=True, exist_ok=True)
            if not link.is_symlink():
                link.symlink_to(WEIGHTS / name)
        if not all((VIEW / name).is_file() for name in METADATA):
            snapshot_download(repo_id=MODEL["repo_id"], revision=REVISION,
                              local_dir=VIEW, allow_patterns=METADATA)
        if not all((VIEW / name).is_file() for name in METADATA):
            raise RuntimeError("Pinned vision processor files are missing")
    print(VIEW)


if __name__ == "__main__":
    main()
