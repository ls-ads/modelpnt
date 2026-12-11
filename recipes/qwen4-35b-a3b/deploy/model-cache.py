"""Prepare the immutable checkpoint once per revision on persistent storage."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
manifest = json.loads((root / "runtime-manifest.json").read_text(encoding="utf-8"))
model, draft = manifest["model"], manifest["dflash2"]
cache = Path("/runpod-volume/qwengine")
directory = cache / model["revision"]
use_draft = sys.argv[1] in {"auto", "dflash"}

def complete(folder, files):
    return all(path.is_file() and path.stat().st_size == pin["size"]
               for name, pin in files.items() for path in [folder / name])

cache.mkdir(parents=True, exist_ok=True)
with (cache / ".download.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    started = time.monotonic()
    marker = directory / f".verified-{draft['revision'] if use_draft else 'model'}"
    draft_dir = directory / draft["subdirectory"]
    hit = marker.is_file() and complete(directory, model["files"]) and (
        not use_draft or complete(draft_dir, draft["files"])
    )
    if not hit:
        marker.unlink(missing_ok=True)
        args = [sys.executable, str(root / "scripts/download_model.py"), "--model-dir", str(directory)]
        if not use_draft:
            args.append("--skip-dflash")
        subprocess.run(args, check=True, stdout=sys.stderr)
        (directory / ".verified-model").touch()
        marker.touch()
    print(f"model_cache={'hit' if hit else 'filled'} seconds={time.monotonic() - started:.2f}",
          file=sys.stderr)
print(directory)
