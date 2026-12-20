"""BATCH-043. Single-shot private TRELLIS runtime verification and handoff."""

import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time

RECIPE = "trellis2-512"
INTERPRETER = "env/bin/python"
ENTRY = "scripts/run.py"
CHECKS = "scripts/trellis_pack.py"
REQUIRED = (INTERPRETER, ENTRY, CHECKS, "scripts/stages.py", "scripts/trellis_env.py",
            "trellis/trellis2/__init__.py", "weights/pipeline.json")
LIMIT = 256 * 1024**3


def require(ok):
    if not ok:
        raise ValueError("runtime check failed")


def safe(path):
    require(not path.name.lower().startswith(".env") and not path.is_symlink() and path.is_file())


def small(path, limit=1 << 20):
    safe(path)
    require(0 < path.stat().st_size <= limit)
    return path.read_bytes()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def inventory(root):
    """Bind every file, relative name and internal link, including extra files."""
    require(root.is_dir() and not root.is_symlink())
    tree = sha256()
    count = total = 0

    def visit(directory):
        nonlocal count, total
        for path in sorted(directory.iterdir(), key=lambda p: p.name):
            name = path.relative_to(root).as_posix()
            require(not path.name.lower().startswith(".env"))
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                visit(path)
                continue
            count += 1
            require(count <= 500000)
            if stat.S_ISLNK(mode):
                # Preserve virtualenv links. Reject missing or external targets.
                resolved = path.resolve(strict=True)
                require(resolved.is_relative_to(root))
                record = [name, "link", str(path.readlink())]
            else:
                require(stat.S_ISREG(mode))
                digest = sha256()
                length = 0
                with path.open("rb") as stream:
                    while block := stream.read(1 << 20):
                        total += len(block)
                        require(total <= LIMIT)
                        length += len(block)
                        digest.update(block)
                record = [name, "file", length, digest.hexdigest()]
            tree.update(encoded(record) + b"\n")

    visit(root)
    require(all((root / name).is_file() for name in REQUIRED))
    return {"sha256": tree.hexdigest(), "files": count, "bytes": total}


def compatible(target):
    require(target["gpu"] == "NVIDIA GeForce RTX 4090" and target["cc"] == [8, 9]
            and target["platform"] == "linux-x86_64" and target["cuda"] == "12.4"
            and target["torch"].split("+")[0] == "2.6.0"
            and target["python"].startswith("3.10.") and target["abi"].startswith("cpython-310-")
            and target["libc"][0] == "glibc" and type(target["cxx11"]) is bool
            and re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", target["driver"]))


def validate(data, root):
    require(data["version"] == 1 and data["recipe"] == RECIPE and data["root"] == str(root))
    fp = data["fingerprint"]
    require(fp["version"] == 1 and re.fullmatch("[a-f0-9]{64}", fp["pins_sha256"]))
    compatible(fp["target"])


def seal(root, receipt, manifest):
    require(not manifest.resolve().is_relative_to(root))
    pack = json.loads(small(receipt))["environment"]["native_pack"]
    require(pack["smoke"] == "passed")
    data = dict(version=1, recipe=RECIPE, root=str(root), fingerprint=pack["fingerprint"],
                inventory=inventory(root))
    validate(data, root)
    body = encoded(data) + b"\n"
    with manifest.open("xb") as dest:
        dest.write(body)
    return sha256(body).hexdigest()


def trusted(root, manifest, pin):
    body = small(manifest, 16384)
    require(sha256(body).hexdigest() == pin)
    data = json.loads(body)
    validate(data, root)
    return data


def programs(root):
    # Use the exact native bundle probes without importing unverified modules.
    nodes = ast.parse(small(root / CHECKS)).body
    code = {node.targets[0].id: ast.literal_eval(node.value) for node in nodes
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ("PROBE", "SMOKE")}
    return code["PROBE"], code["SMOKE"]


def settings():
    # No inherited credentials or package installation. Device drivers and
    # nvidia-smi are mounted by the operator's NVIDIA container runtime.
    return {"PATH": "/usr/local/nvidia/bin:/usr/local/bin:/usr/bin:/bin",
            "LD_LIBRARY_PATH": "/usr/local/nvidia/lib64:/usr/local/nvidia/lib",
            "HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "PYTHONNOUSERSITE": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"}


def probe(root, code):
    return subprocess.run([str(root / INTERPRETER), "-I", "-B", "-c", code], cwd=root,
                          env=settings(), check=True, timeout=120, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout


DINO = ("dino/config.json", "dino/preprocessor_config.json", "dino/model.safetensors")


def session_info(root, session, fp):
    require(not session.is_relative_to(root) and not root.is_relative_to(session)
            and re.fullmatch("ps-[0-9a-f]{12}", session.name))
    # A new private mailbox only. No previous resident, jobs, or release.
    require({p.name for p in session.iterdir()} == {"session.json", "weights"})
    info = json.loads(small(session / "session.json"))
    recipe = info["recipe"]
    require(info["session_id"] == session.name and info["resident"] is True
            and not info.get("bucket") and info["ssh_files"] is True and info["slots"] == 1
            and info["entry"] == "run.py" and not info.get("prebuilt_image")
            and (info.get("work_dir") or str(session / "work")) == str(session / "work")
            and recipe["name"] == RECIPE and recipe["output_use"] == "owner-accepted")
    params = recipe["params"]
    require(params["background"] == "alpha-only" and params["session_pipeline"] == "resident")
    pins = {k: v for k, v in recipe["pins"].items() if k != "native_pack"}
    require(sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest() == fp["pins_sha256"])
    now = time.time()
    require(now + 30 < info["stop_at_unix"] <= now + 43200
            and 30 < info["max_life_s"] <= 43200 and 0 < info["idle_s"] <= 43200
            and 0 < info.get("poll_s", 1) <= 10)
    return info


def encoder(root, session, info):
    import configparser

    recipe = info["recipe"]
    config = configparser.ConfigParser(interpolation=None)
    config.read_string(small(root / "scripts/recipe.ini").decode("utf-8"))
    for key in ("checkpoint", "revision"):
        require(config["recipe"][key] == recipe[key])
    weights = session / "weights"
    dino = weights / "dino"
    require(not weights.is_symlink() and not dino.is_symlink()
            and set(weights.iterdir()) == {dino}
            and set(dino.iterdir()) == {weights / name for name in DINO})
    require(sorted(info["weights"]) == sorted(DINO)
            and sorted(item["input"] for item in recipe["fetch"]) == sorted(DINO))
    for item in recipe["fetch"]:
        name = item["input"]
        safe(weights / name)
        repo, revision, source, digest = config["fetch"][name].split()
        kind, value = digest.split(":")
        require(repo == recipe["pins"]["dino_repo"] and revision == recipe["pins"]["dino"]
                and source == Path(name).name and kind in ("blob", "sha256")
                and value and item[kind] == value)
    import stages
    stages.check_fetched(recipe, weights, DINO)
    return dino


def workspace(root, session, dino):
    config = json.loads(small(root / "weights/pipeline.json"))
    args = config["args"]
    require(args["rembg_model"] == {"name": "AlphaOnly", "args": {}} and args["models"])
    args["image_cond_model"]["args"]["model_name"] = str(dino)
    for stem in args["models"].values():
        require(re.fullmatch(r"ckpts/[A-Za-z0-9_][A-Za-z0-9_.-]*", stem))
        for suffix in (".json", ".safetensors"):
            require((root / "weights" / (stem + suffix)).is_file())
    work = session / "work"
    work.mkdir()
    (work / "weights").mkdir()
    for name in ("env", "trellis", "weights/ckpts"):
        (work / name).symlink_to(root / name, target_is_directory=True)
    (work / "weights/pipeline.json").write_bytes(encoded(config))
    return work


def handoff(root, session, fp):
    """BATCH-045. One verified, offline resident in the standard SSH queue."""
    session = session.resolve(strict=True)
    info = session_info(root, session, fp)
    # The normal queue also launches validation and preview children.
    os.environ.update(settings())
    sys.path[:0] = [str(root / "supervisor"), str(root / "scripts")]
    import pod_session
    import launcher
    import run as recipe

    dino = encoder(root, session, info)
    work = workspace(root, session, dino)
    (session / "scripts").symlink_to(root / "scripts", target_is_directory=True)
    child = None
    ready = False
    cutoff = None

    def prepare(folder, current, deadline):
        nonlocal child, ready, cutoff
        require(current == info and folder == session and time.time() < deadline)
        job = pod_session.prepare_job(folder, info)
        job["stop_at_unix"] = min(job["stop_at_unix"], int(deadline))
        cutoff = job["stop_at_unix"]
        directory = session / "prepare"
        out = directory / "out"
        out.mkdir(parents=True)
        path = directory / "job.json"
        launcher.write_json(path, job)
        env = settings()
        env.update(MODELPNT_JOB=str(path), MODELPNT_RUN_DIR=str(directory),
                   MODELPNT_OUT_DIR=str(out), MODELPNT_INPUT_DIR=str(session / "weights"),
                   MODELPNT_OUTPUT_USE=job["output_use"])
        child = subprocess.Popen([str(root / INTERPRETER), "-B", "-u", str(root / ENTRY), "--serve"],
                                 cwd=work, env=env, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        while child.poll() is None and time.time() < deadline:
            state = launcher.read_json(session / "resident.json", {}) or {}
            if state.get("state") == "ready":
                require(state["pid"] == child.pid and state["session_id"] == session.name
                        and state["weights_key"] == recipe.weights_key(info["recipe"]))
                target = fp["target"]
                receipt = dict(serving=state, gpu={"name": target["gpu"]},
                               environment={"sealed": True, "target": target},
                               stages={"install": {"sealed": True}, "weights": {"verified": True}})
                launcher.write_json(out / "prepared.json", receipt)
                ready = True
                return receipt
            time.sleep(0.1)
        raise RuntimeError("sealed resident did not become ready")

    def wait(seconds):
        if child is not None and child.poll() is not None and time.time() < cutoff:
            raise RuntimeError("sealed resident exited")
        time.sleep(seconds)

    try:
        reason = pod_session.supervise(session, prepare=prepare, sleep=wait)
        require(ready and reason in ("idle", "lifetime"))
    finally:
        if child is not None:
            (session / "release").touch()
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def report(stage, start, **fields):
    print(json.dumps(dict(stage=stage, elapsed_ms=round((time.monotonic()-start)*1000),
                          **fields)), flush=True)


def run(args):
    stage = "bootstrap"
    start = time.monotonic()
    try:
        root = args.root.resolve(strict=True)
        if args.action == "seal":
            stage = "seal"
            report(stage, start, sha256=seal(root, args.receipt, args.manifest))
            return 0
        stage = "manifest"
        manifest = trusted(root, args.manifest, args.sha256)
        report(stage, start, recipe=RECIPE)
        stage = "integrity"
        require(inventory(root) == manifest["inventory"])
        report(stage, start, **manifest["inventory"])
        if args.action == "verify":
            report("verified", start, inference=False)
            return 0
        stage = "compatibility"
        fp = manifest["fingerprint"]
        check, smoke = programs(root)
        actual = json.loads(probe(root, check).splitlines()[-1])
        require(encoded(actual) == encoded(fp["target"]))
        report(stage, start, gpu=actual["gpu"])
        stage = "operators"
        probe(root, smoke)
        report(stage, start, smoke="passed")
        if args.action == "serve":
            stage = "handoff"
            handoff(root, args.session, fp)
        return 0
    except Exception:
        # Never expose commands, manifest contents, provider diagnostics or paths.
        report(stage, start, error="rejected")
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("seal", "verify", "smoke", "serve"):
        sub = actions.add_parser(name)
        sub.add_argument("--root", type=Path, required=True)
        sub.add_argument("--manifest", type=Path, required=True)
        if name == "seal":
            sub.add_argument("--receipt", type=Path, required=True)
        else:
            sub.add_argument("--sha256", required=True)
        if name == "serve":
            sub.add_argument("--session", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
