"""Build a disposable resident-only TRELLIS encoder pilot under target/."""
import argparse
import configparser
import runpy
from pathlib import Path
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


def generate(backend="trt", enable=False, native_pack=None, pack=None, root=TARGET, ada=None, matrix=False):
    if matrix and (enable or backend != "trt-fp32"):
        raise ValueError("matrix requires trt-fp32 comparison mode")
    if backend not in ("onnx", "trt", "trt-fp32") or type(enable) is not bool:
        raise ValueError("unknown backend or mode")
    native = runpy.run_path(str(SOURCE / "native_recipe.py"))
    if ada is not None:
        if native_pack is None or ada not in native["ADA"]:
            raise ValueError("Ada comparison needs a supported card and a trusted native archive")
        root = root / ada.replace(" ", "-")
    if pack is not None and native_pack is None:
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
    if native_pack is not None:
        bind = native["host_pins"]
        recipe["params"].update(bind(pack, native_pack, recipe["pins"]))
        recipe["pins"]["native_pack"] = native_pack
        del batch["runpod_image"]
        batch["runpod_gpus"] = ada or "NVIDIA GeForce RTX 4090"
        if ada:
            scripts.append(SOURCE / "native_driver.py")
            recipe["params"].update(native_gpu=ada, native_driver_policy="cuda124", native_install="parallel")
        scripts.append(SOURCE / "trellis_pack.py")
    batch["support"] = ", ".join(p.name for p in scripts)
    mode = "matrix" if matrix else "enable" if enable else "compare"
    recipe["recipe"]["title"] = f"TRELLIS.2 private encoder trial {backend} {mode}"
    text = instrument((SOURCE / "run.py").read_text("utf-8"), backend, enable)
    if matrix:
        original = "encoder_pilot.Probe(pipeline.image_cond_model, 'trt-fp32', False)"
        if text.count(original) != 1:
            raise ValueError("matrix hook changed")
        text = text.replace(original, "encoder_pilot.Matrix(pipeline.image_cond_model)")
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
    parser.add_argument("--backend", choices=("trt", "onnx", "trt-fp32"), default="trt")
    parser.add_argument("--matrix", action="store_true", help="research only, cycle numerically qualified backends")
    parser.add_argument("--enable", action="store_true", help="use a candidate only after the gates pass")
    parser.add_argument("--native-pack", help="trusted SHA-256 of a compatible private archive")
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--ada", help="named Ada card for a private CUDA 12.4 restore comparison")
    print(generate(**vars(parser.parse_args())))
