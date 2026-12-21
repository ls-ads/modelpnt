"""Create the isolated disposable benchmark recipe."""
import configparser
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "recipes" / "trellis2-512"


def generate(folder=ROOT / "target" / "throughput"):
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read(SOURCE / "recipe.ini", encoding="utf8")
    if cfg["pins"]["code"] != "75fbf0183001ed9876c8dbb35de6b68552ee08bd":
        raise ValueError("review sampling stages")
    batch = cfg["batch"]
    for key in ("takes", "product", "many_takes", "many_product"):
        del batch[key]
    scripts = [SOURCE / f.strip() for f in batch["support"].split(",")] + [HERE / "batch_probe.py"]
    batch.update(support=", ".join(f.name for f in scripts), outputs="meshes.tar, result.json")
    code = (SOURCE / "run.py").read_text("utf8")
    start = code.index('    report_name = run.name("validation.json")')
    end = code.index("    return run.result", start)
    code = code[:start] + '    validation, preview = made["timings"]["phase"], None\n' + code[end:]
    hooks = [
        ('    glb = run.name("candidate.glb")', '    glb = run.name("meshes.tar")'),
        ('    mesh.simplify(16777216)', '    return export_member(recipe, o_voxel, mesh, target)\n\n'
         'def export_member(recipe, o_voxel, mesh, target):\n'
         '    from time import perf_counter as clock\n    times, mark = {}, clock()\n'
         '    triangles, texture_size = export_settings(recipe)\n    mesh.simplify(16777216)'),
        ('        made, pieces = make_glb(recipe, pipeline, o_voxel, image, run.path("candidate.glb"))',
         '        import batch_probe\n        made, pieces = batch_probe.generate(recipe, pipeline, o_voxel,'
         ' image, run.path("meshes.tar"), export_member, validate_export)'),
    ]
    for old, new in hooks:
        if code.count(old) != 1:
            raise ValueError("review stage hooks")
        code = code.replace(old, new)
    compile(code, "run.py", "exec")
    folder.mkdir(parents=True, exist_ok=False)
    for script in scripts:
        shutil.copyfile(script, folder / script.name)
    (folder / "run.py").write_bytes(code.encode())
    with (folder / "recipe.ini").open("x", encoding="utf8") as out:
        cfg.write(out)


if __name__ == "__main__":
    generate()
