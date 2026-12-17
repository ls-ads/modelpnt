"""Private TRELLIS.2 job adapter. See docs/cloud-art.md for the two phases."""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import re
import struct

WORKER = "a5266c8d5cd4244c8b67fd7cd7f79859ecdbfa0d179fcd600701a9271b8bfa1f"
DINO_SHA256 = "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179"
CONFIG_BLOBS = {
    "config.json": "ab2a8b183fd4fd5213e9898a7f499c7c857b1a86",
    "preprocessor_config.json": "0126173c1ab7b75bbd9102e37de8a56ffe0a012b",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def check_dino(folder):
    for name, expected in CONFIG_BLOBS.items():
        data = (folder / name).read_bytes()
        blob = b"blob %d\0" % len(data) + data
        if hashlib.sha1(blob).hexdigest() != expected:
            raise ValueError(f"Wrong DINOv3 Git blob for {name}")
    if digest(folder / "model.safetensors") != DINO_SHA256:
        raise ValueError("Wrong DINOv3 weights")


def implementation():
    path = Path("trellis.py").resolve()
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != WORKER:
        raise ValueError("Review the changed trellis.py before updating the pin")
    spec = importlib.util.spec_from_file_location("prop_worker", path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(data, str(path), "exec"), module.__dict__)
    return module


def recipe(image):
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*(?:/[a-z0-9][a-z0-9._-]*)+@sha256:[a-f0-9]{64}", image):
        raise ValueError("Expected registry/repository@sha256:<64 lowercase hex digits>")
    template = Path(__file__).with_name("recipe.ini.in").read_text()
    with Path("trellis2.ini").open("x", encoding="utf-8") as out:
        out.write(template.replace("@WORKER_IMAGE@", image))


def prepare():
    worker = implementation()
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 23 * 2**30:
        raise RuntimeError("This job requires a CUDA GPU with at least 24 GB nominal VRAM")
    worker.install()
    from huggingface_hub import hf_hub_download
    worker.prepare(Path("dino").resolve(), hf_hub_download)


def generate():
    output = Path("candidate.glb")
    if output.exists() or output.is_symlink():
        raise FileExistsError("Move candidate.glb before running another job")
    check_dino(Path("dino"))
    worker = implementation()
    from PIL import Image
    with Image.open("source.png") as image:
        if image.format != "PNG" or image.mode != "RGBA" or image.getchannel("A").getextrema() != (0, 255):
            raise ValueError("Expected a transparent PNG cutout with opaque foreground")
        worker.generate(image)
    with output.open("rb") as f:
        header = struct.unpack("<4sII", f.read(12))
    if header != (b"glTF", 2, output.stat().st_size):
        raise ValueError("Invalid GLB header")
    print(digest(output), output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("recipe").add_argument("image")
    commands.add_parser("check").add_argument("dino", type=Path)
    for name in ("prepare", "generate"):
        commands.add_parser(name)
    args = parser.parse_args()
    if args.action == "recipe":
        recipe(args.image)
    elif args.action == "check":
        check_dino(args.dino)
    else:
        os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                          PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        if args.action == "prepare":
            prepare()
        else:
            os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            generate()


if __name__ == "__main__":
    main()
