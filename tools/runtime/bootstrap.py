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
            "HOME": "/tmp", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "PYTHONNOUSERSITE": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"}


def probe(root, code):
    return subprocess.run([str(root / INTERPRETER), "-I", "-B", "-c", code], cwd=root,
                          env=settings(), check=True, timeout=120, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout


def handoff(root, session, fp):
    """Only a trusted controller-staged private mailbox, never a caller's command."""
    session = session.resolve(strict=True)
    require(not session.is_relative_to(root) and re.fullmatch("ps-[0-9a-f]{12}", session.name))
    work = session / "prepare"
    path = work / "job.json"
    require(not work.is_symlink() and not (session / "resident.json").exists())
    info = json.loads(small(session / "session.json"))
    job = json.loads(small(path))
    for obj in (job, info):
        require(obj["session_id"] == session.name and obj["resident"] is True
                and not obj.get("bucket") and obj["recipe"]["name"] == RECIPE)
    require(info["ssh_files"] is True and info["slots"] == 1 and job["session_dir"] == str(session))
    require(job["recipe"] == info["recipe"] and job["work_dir"] == str(root))
    params = job["recipe"]["params"]
    require(params["background"] == "alpha-only" and params["session_pipeline"] == "resident")
    pins = {k: v for k, v in job["recipe"]["pins"].items() if k != "native_pack"}
    require(sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest() == fp["pins_sha256"])
    now = time.time()
    require(now < job["stop_at_unix"] <= info["stop_at_unix"] <= now + 43200)
    env = settings()
    env.update(MODELPNT_JOB=str(path), MODELPNT_RUN_DIR=str(work),
               MODELPNT_OUT_DIR=str(work / "out"), MODELPNT_INPUT_DIR=str(session / "weights"),
               MODELPNT_OUTPUT_USE=job["output_use"])
    os.chdir(root)
    python = str(root / INTERPRETER)
    os.execve(python, [python, "-B", "-u", str(root / ENTRY), "--serve"], env)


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
