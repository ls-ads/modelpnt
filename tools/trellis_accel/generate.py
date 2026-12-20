"""Build a disposable resident-only TRELLIS encoder pilot under target/."""
import argparse
import configparser
import hashlib
from pathlib import Path
import re
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "recipes" / "trellis2-512"
TARGET = ROOT / "target" / "trellis-accel"


def instrument(text, backend, enable):
    hooks = [
        ("    gpu = prepare(run, child)\n    serving = start_resident(run)",
         "    gpu = prepare(run, child)\n"
         "    import encoder_pilot\n"
         f"    encoder_pilot.install(trellis_env.interpreter(), {backend!r})\n"
         "    serving = start_resident(run)"),
        ("    pipeline.cuda()\n",
         "    pipeline.cuda()\n"
         "    import encoder_pilot\n"
         f"    pipeline.encoder_probe = encoder_pilot.Probe(pipeline.image_cond_model, {backend!r}, {enable!r})\n"),
        ("    times.update(made)\n",
         "    times.update(made)\n"
         "    times['encoder'] = pipeline.encoder_probe.report()\n"),
    ]
    for before, after in hooks:
        if text.count(before) != 1:
            raise ValueError("upstream stage changed, review integration")
        text = text.replace(before, after)
    return text


def generate(backend="trt", enable=False, native_pack=None, pack=None, root=TARGET):
    if backend not in ("onnx", "trt") or type(enable) is not bool:
        raise ValueError("unknown backend or mode")
    if native_pack is not None:
        if (not re.fullmatch("[a-f0-9]{64}", native_pack) or not pack or pack.is_symlink()
                or pack.name != "native-pack.zip" or not pack.is_file()
                or not 0 < pack.stat().st_size <= 2 * 1024**3):
            raise ValueError("provide a regular native-pack.zip and trusted digest")
        digest = hashlib.sha256()
        with pack.open("rb") as stream:
            while block := stream.read(1024**2):
                digest.update(block)
        if digest.hexdigest() != native_pack:
            raise ValueError("native pack digest mismatch")
    elif pack is not None:
        raise ValueError("pack requires an independent SHA-256 pin")

    recipe = configparser.ConfigParser(interpolation=None)
    recipe.read(SOURCE / "recipe.ini", encoding="utf-8")
    if (recipe["pins"]["code"] != "75fbf0183001ed9876c8dbb35de6b68552ee08bd"
            or recipe["pins"]["transformers"] != "4.57.3"
            or recipe["pins"]["torch"] != "2.6.0"
            or recipe["pins"]["dino"] != "ea8dc2863c51be0a264bab82070e3e8836b02d51"
            or recipe["params"]["session_pipeline"] != "resident"):
        raise ValueError("review revised encoder pins")
    batch = recipe["batch"]
    scripts = [SOURCE / s.strip() for s in batch["support"].split(",")]
    scripts.append(HERE / "encoder_pilot.py")
    if native_pack:
        recipe["pins"]["native_pack"] = native_pack
        del batch["runpod_image"]
        batch["runpod_gpus"] = "NVIDIA GeForce RTX 4090"
        scripts.append(SOURCE / "trellis_pack.py")
    batch["support"] = ", ".join(p.name for p in scripts)
    mode = "enable" if enable else "compare"
    recipe["recipe"]["title"] = f"TRELLIS.2 private encoder trial {backend} {mode}"
    text = instrument((SOURCE / "run.py").read_text("utf-8"), backend, enable)
    folder = root / f"{backend}-{mode}"
    folder.mkdir(parents=True, exist_ok=False)
    for source in scripts:
        shutil.copyfile(source, folder / source.name)
    if pack:
        shutil.copyfile(pack, folder / "native-pack.zip")
    (folder / "run.py").write_bytes(text.encode())
    with (folder / "recipe.ini").open("x", encoding="utf-8") as out:
        recipe.write(out)
    return folder / "recipe.ini"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("trt", "onnx"), default="trt")
    parser.add_argument("--enable", action="store_true", help="use a candidate only after the gates pass")
    parser.add_argument("--native-pack", help="trusted SHA-256 of a compatible private archive")
    parser.add_argument("--pack", type=Path)
    print(generate(**vars(parser.parse_args())))
