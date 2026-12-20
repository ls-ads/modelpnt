"""Generate a private, bucketless synthetic DINOv3 encoder trial for Colab."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG_BLOB = "ab2a8b183fd4fd5213e9898a7f499c7c857b1a86"
EXTRACTOR_SHA = "12530b23e8b6a2cc6b87d8cd01922c7b0085199a365b731f19dd0e7ef4919150"

driver = r'''
import json, sys, time
from pathlib import Path
import encoder_pilot as pilot

stage = "addons"
try:
    print("installing addons", flush=True)
    pilot.install(sys.executable, "trt")
    stage = "imports"
    import torch
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    from extractor import DinoV3FeatureExtractor
    stage = "synthetic_init"
    torch.manual_seed(42)
    config = DINOv3ViTConfig.from_dict(json.loads(Path("config.json").read_bytes()))
    obj = DinoV3FeatureExtractor.__new__(DinoV3FeatureExtractor)
    obj.model = DINOv3ViTModel(config).cuda().eval()
    probe = pilot.Probe(obj, "trt", False)
    stage = "forward"
    print("running synthetic probe", flush=True)
    with torch.no_grad():
        _ = obj.extract_features(torch.randn(pilot.INPUT, device="cuda"))
    print("DINO_SYNTHETIC", json.dumps(probe.report(), separators=(",", ":"), allow_nan=False), flush=True)
except Exception as exc:
    print("ERROR", stage, type(exc).__name__, flush=True)
    sys.exit(1)
'''
template = r'''
"""Synthetic seeded DINOv3 only. No checkpoint, storage client or credentials."""
import sys, subprocess, tempfile, time
from pathlib import Path
start = time.monotonic()
def step(stage, cmd, seconds, live=False):
    print(stage, round(time.monotonic()-start,2), flush=True)
    try:
        subprocess.run(cmd, cwd=wd, check=True, timeout=seconds, stdin=subprocess.DEVNULL,
                       stdout=None if live else subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as exc:
        print("ERROR", stage, type(exc).__name__, getattr(exc, "returncode", None), flush=True)
        sys.exit(1)
with tempfile.TemporaryDirectory(prefix="dino-test-") as tmp:
    wd = Path(tmp)
    for k, data in __FILES__.items():
        (wd/k).write_bytes(data)
    step("bootstrap", [sys.executable, "-m", "pip", "--isolated", "install", "--no-deps", "--no-input",
                       "--target", str(wd/"bootstrap"), "uv==0.9.17"], 90)
    uv = str(wd/"bootstrap/bin/uv")
    step("venv", [uv, "--no-config", "--no-cache", "venv", "--seed", "--python", "3.10", "venv"], 120)
    py = str(wd/"venv/bin/python")
    install = [uv, "--no-config", "--no-cache", "pip", "install", "--python", py]
    step("torch", [py, "-m", "pip", "--isolated", "install", "--no-input", "--no-cache-dir",
                  "--index-url", "https://download.pytorch.org/whl/cu124",
                  "torch==2.6.0+cu124", "torchvision==0.21.0+cu124"], 480)
    step("transformers", install + ["transformers==4.57.3","protobuf==5.29.5","numpy==1.26.4",
                                     "setuptools==75.8.0"], 120)
    step("compare", [py, "-u", "run.py"], max(1, int(1580-(time.monotonic()-start))), True)
    print("finished", round(time.monotonic()-start,2), flush=True)
'''


def read(path, limit):
    if path.name.lower().startswith(".env") or path.is_symlink() or not path.is_file():
        raise ValueError("provide a regular input file")
    if not 0 < path.stat().st_size <= limit:
        raise ValueError("unexpected input size")
    return path.read_bytes()


def generate(config_path, extractor_path, output):
    raw = read(config_path, 65536)
    if hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() != CONFIG_BLOB:
        raise ValueError("DINOv3 config does not match the pinned Git blob")
    cfg = json.loads(raw)
    if cfg["hidden_size"] != 1024 or cfg["num_register_tokens"] != 4:
        raise ValueError("unexpected encoder layout")
    extractor = read(extractor_path, 65536)
    if hashlib.sha256(extractor).hexdigest() != EXTRACTOR_SHA:
        raise ValueError("unexpected upstream feature extractor")
    files = {"encoder_pilot.py": read(HERE / "encoder_pilot.py", 65536),
             "extractor.py": extractor, "config.json": raw, "run.py": driver.encode()}
    for name, data in files.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
    code = template.replace("__FILES__", repr(files)).encode()
    compile(code, "pilot.py", "exec")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "pilot.py").open("xb") as dest:
        dest.write(code)
    return hashlib.sha256(code).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("extractor", type=Path)
    args = parser.parse_args()
    output = HERE.parents[1] / "target" / "synthetic-encoder"
    print(generate(args.config, args.extractor, output))
