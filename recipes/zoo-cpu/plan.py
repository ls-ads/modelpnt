"""Prepare an offline Zoo source archive or return Modelpnt plan_build arguments."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import textwrap


# Only these reviewed scripts and recipes may be consumed. Check them again
# after an upstream edit before changing any pin. CRLF is allowed at checkout.
PINS = {
    "cloud-build.py": "f7da442822567040179407b65ecdf828a8bfa107c217dc14c027e84325ca49b9",
    "watch_build.py": "af63e1585caff76e58fc9b419d7f8fc038e2fffc8d5368ca3357646093795e69",
    "cloudbuild-gfx.yaml": "2769398f4c01300c895af5bb37044f615ccd0c7efeed57ebe0050a8d1f5c1a3a",
    "cloudbuild-rules.yaml": "6dd6abea88e9128b03e0e8792976e45009ba8f172880c687df86614b586c9037",
    "cloudbuild.yaml": "722a369a4ff7060cf9e40a76f493a836e576dd144cca25a2f5e134536d23e4f2",
}
KINDS = {"rules": "cloudbuild-rules.yaml", "gfx": "cloudbuild-gfx.yaml", "playtest": "cloudbuild.yaml"}
IMAGE = "docker.io/library/rust@sha256:544d4010f765adba2f996d292a7c7e17ba6e980e9e55752568d861fa292bd601"
SCRIPT = "modelpnt-build.sh"


def require(value, message):
    if not value:
        raise ValueError(message)


def read(root, name):
    path = root / name
    require(path.resolve() == path and path.is_file() and path.is_relative_to(root), "Unsafe file")
    return path.read_bytes()


def approved(root, name):
    data = read(root, "tools/" + name)
    require(hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() == PINS[name],
            "Review updated Zoo helper or build recipe")
    return data


def recipe(root, kind):
    require(kind in KINDS, "Unsupported test suite")
    data = approved(root, KINDS[kind])
    if kind == "playtest":
        data = data.replace(b"machineType: E2_HIGHCPU_8", b"machineType: E2_STANDARD_2")
        data = data.replace(b"export CARGO_BUILD_JOBS=4",
                            b"export CARGO_BUILD_JOBS=2 RUST_TEST_THREADS=2")
    require(b"machineType: E2_STANDARD_2" in data and b"pool:" not in data and
            data.startswith(b"timeout: 1200s") and b"E2_HIGHCPU" not in data, "Unexpected worker")
    return data


def dry_run(root, kind, project, bucket):
    # Isolated mode excludes the checkout from Python's module search path.
    # Execute only verified bytes, including the helper imported by the driver.
    driver = approved(root, "cloud-build.py")
    watcher = approved(root, "watch_build.py")
    loader = """
import sys, types
sys.argv.pop(0)
__file__ = sys.argv[0]
watch = types.ModuleType("watch_build")
sys.modules["watch_build"] = watch
a, b = sys.stdin.buffer.read().split(b"\\0")
exec(compile(a, "watch_build.py", "exec"), watch.__dict__)
exec(compile(b, __file__, "exec"))
"""
    cmd = [sys.executable, "-I", "-B", "-c", loader, str(root / "tools/cloud-build.py"),
           kind, "--project", project, "--bucket", bucket, "--region", "us-east1", "--dry-run"]
    if kind == "playtest":
        cmd.append("--standard-pool")
    result = subprocess.run(cmd, input=watcher + b"\0" + driver, cwd=root, capture_output=True, timeout=90)
    require(result.returncode == 0, "Zoo dry run failed")
    first, worker, *paths = result.stdout.decode().splitlines()
    match = re.fullmatch(kind + r" source SHA256 ([a-f0-9]{64})", first)
    require(match and worker == f"Worker config tools/{KINDS[kind]} E2_STANDARD_2", "Unexpected dry run")
    return match[1], paths


def allowed(name, kind):
    if not re.fullmatch(r"[a-zA-Z0-9_./-]+", name) or any(
            part.startswith(".") or not part for part in name.split("/")):
        return False
    if name in ("Cargo.lock", "Cargo.toml"):
        return True
    if name.startswith("crates/"):
        return name.endswith((".rs", ".wesl", "/Cargo.toml", "/README.md"))
    if name.startswith("assets/fonts/"):
        return name.endswith((".ttf", ".txt"))
    if name.startswith("packs/") and name.endswith(".jsonc"):
        return True
    return kind == "playtest" and bool(re.fullmatch(
        r"packs/(base/audio/ui/click|base/audio/player/hurt[^/]*|zoo/audio/weapons/machine_gun_fire[^/]*)\.ogg",
        name))


def script(config, kind, digest):
    # Cloud Build normally interpolates this pinned first step. The archived
    # script runs directly under bash, so resolve those substitutions here.
    yaml = config.decode().replace("\r\n", "\n")
    step = yaml.split("  - |\n", 1)[1].split("\n- name:", 1)[0]
    body = textwrap.dedent(step).replace("${_SOURCE}", digest).replace("${_JOB}", kind).replace("$$", "$")
    require("${_" not in body and "gsutil" not in body and "passed.txt" in body, "Unexpected step")
    return ("set -eu\n" + body + "\n").encode()


def bundle(root, kind, project, bucket):
    config = recipe(root, kind)
    expected, paths = dry_run(root, kind, project, bucket)
    require(paths == sorted(set(paths)) and {"Cargo.lock", "Cargo.toml"} <= set(paths), "Invalid inputs")
    key = hashlib.sha256()
    output = io.BytesIO()
    with gzip.GzipFile(fileobj=output, mode="wb", mtime=0, filename="") as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            def add(name, data):
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                entry.mode = 0o644
                tar.addfile(entry, io.BytesIO(data))

            def fingerprint(name, data):
                key.update(name.encode() + b"\0" + hashlib.sha256(data).digest())

            fingerprint("tools/" + KINDS[kind], config)
            for name in paths:
                require(allowed(name, kind), "Unexpected source path")
                data = read(root, name)
                fingerprint(name, data)
                add(name, data)
            require(key.hexdigest() == expected, "Zoo sources changed during preparation")
            add(SCRIPT, script(config, kind, expected))
    return expected, output.getvalue()


def prepare(root, kind, archive, project, bucket, generation=None):
    require(re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", project), "Invalid project")
    require(re.fullmatch(r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", bucket), "Invalid bucket")
    if generation is not None:
        require(re.fullmatch(r"[1-9][0-9]{0,18}", generation) and int(generation) < 2**63,
                "Invalid generation")
    root = root.resolve(strict=True)
    require(not archive.resolve().is_relative_to(root), "Choose an archive outside the checkout")
    digest, data = bundle(root, kind, project, bucket)
    name = f"mp-{kind}-{digest[:16]}"
    sha = hashlib.sha256(data).hexdigest()
    fields = dict(name=name, region="us-east1", source_bucket=bucket,
                  source_object=f"source/{name}/{sha}.tar.gz", source_sha256=sha)
    if generation is None:
        with archive.open("xb") as dest:
            dest.write(data)
        return dict(**fields, zoo_source_sha256=digest, dry_run=True)
    require(not archive.is_symlink() and archive.is_file() and archive.read_bytes() == data,
            "Archive no longer matches this checkout")
    return dict(**fields, source_generation=generation, image=IMAGE, entrypoint="bash",
                identity=f"zz-build@{project}.iam.gserviceaccount.com",
                args='["modelpnt-build.sh"]', artifacts='["passed.txt"]',
                timeout_s=1200, machine="e2-standard-2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Trusted Zoo checkout")
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--source-bucket", dest="bucket", required=True)
    parser.add_argument("--source-generation", dest="generation", help="Verify archive and emit plan_build arguments")
    try:
        print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))
    except (OSError, subprocess.SubprocessError):
        parser.error("File or dry run failed. Use a trusted checkout and a fresh output path.")
    except ValueError as error:
        parser.error(str(error))
