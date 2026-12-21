"""Run a bounded throughput sweep on an already prepared isolated session."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

from PIL import Image
from tools.throughput.sweep import grid, measure

CASES = ("round", "ring", "steps", "table")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pack(images, path, config=None):
    strip = Image.new("RGBA", (512, 512*len(images)))
    for i, image in enumerate(images):
        if image.size != (512, 512) or image.mode != "RGBA":
            raise ValueError("need 512 RGBA")
        strip.paste(image, (0, i*512))
    from PIL.PngImagePlugin import PngInfo
    meta = PngInfo()
    if config is not None:
        meta.add_text("modelpnt_grid", json.dumps(config))
    strip.save(path, pnginfo=meta)


def verify(folder, session, job, source, images):
    result = json.loads((folder / "result.json").read_bytes())
    probe = result["generate_timings"]
    if (result["session_id"] != session or result["job_id"] != job
            or result["source_sha256"] != digest(source.read_bytes()) or probe["width"] != len(images)):
        raise ValueError("wrong job receipt")
    if probe["phase"] != "complete" or len(probe["members"]) != len(images):
        raise ValueError(f"failed {probe['phase']} {probe.get('error')}")
    with tarfile.open(folder / "meshes.tar", "r:") as tar:
        if tar.getnames() != [f"{i:02}.glb" for i in range(len(images))]:
            raise ValueError("wrong archive layout")
        for file, image, entry in zip(tar.getmembers(), images, probe["members"]):
            if not file.isfile() or file.size > 32*1024**2:
                raise ValueError("invalid archive member")
            mesh = tar.extractfile(file).read()
            if entry != dict(source=digest(image.tobytes()), mesh=digest(mesh)):
                raise ValueError("mismatched member")
            (folder / file.name).write_bytes(mesh)
    return dict(job=job, peak=result["peak_vram_bytes"], **probe)


def run(args, sweep=None):
    if not re.fullmatch("ps-[a-f0-9]{12}", args.session) or not args.db.is_file():
        raise ValueError("supply an existing isolated session")
    images = {name: Image.open(args.inputs / (name+".png")).copy() for name in CASES}
    args.out.mkdir(parents=True, exist_ok=False)
    seen = set()

    def cli(index, action, *options):
        path = args.out / f"{index:03}-{action}"
        with path.with_suffix(".json").open("xb") as out, path.with_suffix(".err").open("xb") as err:
            subprocess.run([args.exe, "--db", args.db, "--recipe", args.recipe, "--json",
                            "podjob", action, *options], stdout=out, stderr=err, check=True)
        return json.loads(path.with_suffix(".json").read_bytes())

    def submit(group, config=None):
        i = len(seen)
        source = args.out / f"{i:03}.png"
        members = [images[c] for c in group]
        pack(members, source, config)
        result = cli(i, "run", "--session-id", args.session, "--inputs", "source.png="+str(source),
                     "--params", "seed=42", "--params", "decimation_target=700",
                     "--params", "texture_size=512", "--max-run-s", "2400" if sweep else "600", "--yes")
        job = result["job_id"]
        if job in seen or not re.fullmatch("pj-[a-f0-9]{12}", job) or result["session_id"] != args.session:
            raise ValueError("wrong submission")
        seen.add(job)
        print(i, job, group, flush=True)
        return i, job, source, members, result.get('queue_position')

    def collect(ticket):
        i, job, source, members, position = ticket
        if cli(i, "wait", "--job-id", job, "--timeout-s", "3600" if sweep else "650")["state"] != "finished":
            raise RuntimeError("job did not finish")
        cli(i, "pull", "--job-id", job, "--dir", args.out)
        return dict(position=position, **verify(args.out / job, args.session, job, source, members))

    items = CASES * 2
    warm = collect(submit(items[:1], getattr(args, 'warm_config', None)))
    if sweep:
        return sweep(args, submit, collect, warm)
    for depth, width in grid(len(items)):
        cell = measure(items, depth, width, submit, collect)
        with (args.out / "cells.jsonl").open("a", encoding="utf8") as out:
            print(json.dumps(cell), file=out)
        print("complete", depth, width, cell["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    for key in ("exe", "db", "recipe", "inputs", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--yes", required=True, action="store_true")
    run(parser.parse_args())
