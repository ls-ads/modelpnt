"""Run the caller's own Linux program on a rented GPU and report on the run.

modelpnt starts this on a Pod as a batch recipe. The caller stages two
inputs: app.tar.gz, the program and every file it reads, and run.json,
how to start it:

    {"command": ["./my-game", "--headless", "--frames", "600"],
     "timeout_s": 900, "collect": ["shots/*.png", "stats.json"],
     "env": {"RUST_LOG": "info"}}

or several runs of it, one after another in the same unpacked folder:

    {"runs": [{"name": "low", "command": ["./my-game", "--quality", "low"],
               "timeout_s": 300, "collect": ["shots/low-*.png"]},
              {"name": "high", "command": ["./my-game", "--quality", "high"],
               "timeout_s": 300, "collect": ["shots/high-*.png"]}]}

Either form may add `shared`, naming a data archive that is kept under
another prefix of the same bucket and so is uploaded once, not with every
build. The launcher fetches it and holds it to its SHA-256; it is unpacked
first and app.tar.gz over it:

    "shared": {"data.tar.gz": {"prefix": "playtest/data-3f2a9c1e", "sha256": "3f2a9c1e..."}}

Stages:

    gpu       the card, from nvidia-smi
    graphics  the Vulkan loader and the libraries a wgpu or Vulkan program
              needs without a display; the NVIDIA Vulkan driver's manifest
              written if the container has the driver but not the manifest;
              `vulkaninfo --summary`, and whether it lists the NVIDIA card.
              If not, the driver's EGL entry point is offered instead (the
              GLX one RunPod's toolkit names needs an X server), then a
              newer loader. Only if all fail is Mesa's software Vulkan
              (lavapipe) installed, so the program can still run, and that
              is recorded
    run       the command in the unpacked folder, to its end or its
              timeout, its output in app.log, the card's use and memory
              sampled the whole time
    collect   the files run.json names, under files/, and report.json:
              exit code, wall time, the adapter the program said it used,
              peak GPU use and memory, frames and fps if the log has them

With `runs` the last two are `unpack`, one `run-NAME` stage for each run
(its log, samples and own report under runs/NAME/, its files under
files/NAME/) and `collect`, which writes report.json with every run's
entry and the overall result. A run that fails does not stop the next.

Standard library only: this runs on the image's own Python.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time

import stages

# Where the NVIDIA driver's Vulkan manifest is looked for, first the one
# the container toolkit writes.
ICD_FOLDERS = ("/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d")
ICD_NAME = "nvidia_icd.json"
# The library the manifest names: the driver's GLX library carries its
# Vulkan entry points. Mounted only when the container may use graphics.
NVIDIA_VULKAN_LIBS = ("libGLX_nvidia.so.0", "libnvidia-vulkan-producer.so", "libnvidia-glcore.so")
LIB_FOLDERS = ("/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib", "/lib/x86_64-linux-gnu")
# What the driver's Vulkan needs beside libGLX_nvidia, from the libraries
# NVIDIA's own installer puts down (the SPIR-V compiler, the shader
# compiler of newer drivers, and the GL core it shares with OpenGL). A
# container toolkit that predates one of them does not mount it.
VULKAN_COMPANIONS = ("libnvidia-glcore.so", "libnvidia-glvkspirv.so", "libnvidia-gpucomp.so", "libnvidia-tls.so",
                     "libnvidia-glsi.so")
# What a wgpu (Bevy) or plain Vulkan program loads with no display: the
# loader, its tools, keyboard and Wayland client libraries it links even
# when it opens no window, ALSA and udev. The second list is for releases
# before Ubuntu 24.04 renamed ALSA's library package.
PACKAGES = ("libvulkan1", "vulkan-tools", "libxkbcommon0", "libwayland-client0", "libasound2t64", "libudev1")
OLD_PACKAGES = tuple("libasound2" if p == "libasound2t64" else p for p in PACKAGES)
SOFTWARE_VULKAN = ("mesa-vulkan-drivers",)
# A newer Vulkan loader than the image's, from Ubuntu's own archive: the
# newest libvulkan1 build the pool lists, unpacked beside the run.
LOADER_POOL = "http://archive.ubuntu.com/ubuntu/pool/main/v/vulkan-loader/"
NEW_LOADER = Path("/opt/modelpnt-vulkan-loader")
# Where the repairs below write their manifests.
EGL_ICD = Path("/usr/share/vulkan/icd.d/nvidia_egl_icd.json")
EGL_VENDOR = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
# Kept beside the machine's own files: the graphics stage is finished on
# this machine only.
GRAPHICS_DONE = Path.home() / ".modelpnt-graphics"
# Time left after the program for collecting and uploading.
UPLOAD_MARGIN_S = 120
# The shortest run worth starting, which is also run.json's least timeout.
MIN_RUN_S = 10
MAX_RUNS = 64
# A run's name is a folder of the outputs: runs/NAME and files/NAME.
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
# The one archive run.json's `shared` may name, and how it names it: a
# prefix of the same bucket, of plain parts, and the archive's SHA-256.
DATA_ARCHIVE = "data.tar.gz"
PREFIX_PART = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*")
SHA256 = re.compile(r"[0-9a-f]{64}")
RUN_KEYS = {"command", "timeout_s", "collect", "env"}
MAX_COLLECTED_BYTES = 2 * 10**9
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
ADAPTER = re.compile(r'AdapterInfo \{ name: "([^"]*)".*?device_type: (\w+).*?backend: (\w+)')
FRAME_TIMES = re.compile(r"(\d+) frames\): mean ([0-9.]+) ms")
FPS = re.compile(r"([0-9]+(?:\.[0-9]+)?) ?fps\b", re.IGNORECASE)


def inside(name):
    """A plain relative path, without `..`, on this system or the one that wrote it."""
    parts = name.replace("\\", "/").split("/")
    return bool(name) and ":" not in name and not name.startswith("/") and all(
        part and part not in (".", "..") for part in parts)


def read_run(value, where):
    """One run's command, timeout, patterns and variables, refused unless
    every part is what it should be: the command goes to the system as it
    is, with no shell."""
    command = value.get("command")
    if not isinstance(command, list) or not command or not all(isinstance(w, str) and w for w in command):
        raise ValueError(f"{where} `command` is a list of words, the program first")
    timeout = value.get("timeout_s")
    if not isinstance(timeout, int) or isinstance(timeout, bool) or not MIN_RUN_S <= timeout <= 43_200:
        raise ValueError(f"{where} `timeout_s` is a whole number of seconds, {MIN_RUN_S} to 43200")
    collect = value.get("collect", [])
    if not isinstance(collect, list) or not all(isinstance(g, str) and inside(g) for g in collect):
        raise ValueError(f"{where} `collect` lists patterns relative to the app folder, without `..`")
    env = value.get("env", {})
    if not isinstance(env, dict) or not all(
            isinstance(k, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) and isinstance(v, str)
            and not k.startswith("MODELPNT_") for k, v in env.items()):
        raise ValueError(f"{where} `env` maps variable names to strings")
    return {"command": command, "timeout_s": timeout, "collect": collect, "env": env}


def unknown_keys(value, known, where):
    unknown = sorted(set(value) - known)
    if unknown:
        raise ValueError(f"{where} has unknown keys: {', '.join(unknown)}")


def read_shared(value):
    """run.json's `shared`: the data archive kept under another prefix of
    the bucket, as {"data.tar.gz": {"prefix": ..., "sha256": ...}}. The
    launcher fetches it; this says what it must be. None without one."""
    if value is None:
        return None
    entry = value.get(DATA_ARCHIVE) if isinstance(value, dict) and set(value) == {DATA_ARCHIVE} else None
    if not isinstance(entry, dict) or set(entry) != {"prefix", "sha256"}:
        raise ValueError(f"run.json `shared` names only {DATA_ARCHIVE}, by `prefix` and `sha256`")
    prefix, digest = entry["prefix"], entry["sha256"]
    if not isinstance(prefix, str) or len(prefix) > 200 or not all(
            PREFIX_PART.fullmatch(part) for part in prefix.split("/")):
        raise ValueError("run.json `shared` prefix is a path of plain names in the same bucket")
    if not isinstance(digest, str) or not SHA256.fullmatch(digest):
        raise ValueError("run.json `shared` sha256 is the archive's SHA-256, 64 lower-case hex digits")
    return {"prefix": prefix, "sha256": digest}


def read_settings(path):
    """run.json, refused unless every part is what it should be. Either
    one command, or `runs`: several, each with a name. The answer has
    `runs` either way; `matrix` says which form it was."""
    value = stages.read_json(path)
    if not isinstance(value, dict):
        raise ValueError("run.json is a JSON object")
    data = read_shared(value.get("shared"))
    if "runs" not in value:
        only = read_run(value, "run.json")
        unknown_keys(value, RUN_KEYS | {"shared"}, "run.json")
        return dict(only, runs=[dict(only, name="")], matrix=False, data=data)
    unknown_keys(value, {"runs", "shared"}, "run.json with `runs`")
    listed = value["runs"]
    if not isinstance(listed, list) or not 1 <= len(listed) <= MAX_RUNS or not all(
            isinstance(item, dict) for item in listed):
        raise ValueError(f"run.json `runs` is a list of 1 to {MAX_RUNS} runs")
    runs = []
    for index, item in enumerate(listed):
        name = item.get("name")
        if not isinstance(name, str) or not RUN_NAME.fullmatch(name):
            raise ValueError(f"run.json runs[{index}] `name` is a plain name of letters, digits, `.`, `_` and `-`")
        if any(name.lower() == other["name"].lower() for other in runs):
            raise ValueError(f"run.json names the run {name} twice")
        runs.append(dict(read_run(item, f"run.json run {name}"), name=name))
        unknown_keys(item, RUN_KEYS | {"name"}, f"run.json run {name}")
    return {"runs": runs, "matrix": True, "data": data}


def unpack(archive, folder, keep=False):
    """An archive into the folder, refusing links and any name that would
    leave it. File modes are kept, so the program stays executable. The
    folder is emptied first unless `keep`, which unpacks over what is
    there: the app over its data."""
    folder, label = Path(folder), Path(archive).name
    if not keep:
        shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    with tarfile.open(archive) as source:
        members = source.getmembers()
        for member in members:
            name = member.name.removeprefix("./")
            if member.isdir() and name in ("", "."):
                continue
            if not (member.isfile() or member.isdir()) or not inside(name):
                raise ValueError(f"{label} holds something other than plain files and folders: {member.name}")
            count += member.isfile()
        if not count:
            raise ValueError(f"{label} holds no file")
        if hasattr(tarfile, "data_filter"):
            source.extractall(folder, members=members, filter="data")
        else:
            source.extractall(folder, members=members)
    return count


def command_output(command, timeout=60, run=subprocess.run, env=None):
    """What a command printed, or why it could not run."""
    try:
        done = run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout, env=env)
    except (OSError, subprocess.SubprocessError) as error:
        return None, f"{command[0]}: {type(error).__name__}"
    return done.returncode, done.stdout


def stage_gpu(run_dir, run=subprocess.run):
    code, text = command_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                 "--format=csv,noheader"], run=run)
    if code != 0:
        raise RuntimeError(f"nvidia-smi did not answer: {text.strip()[:200]}")
    _, full = command_output(["nvidia-smi"], run=run)
    (run_dir.out / "gpu.txt").write_text(full or text, encoding="utf-8")
    cards = [line.strip() for line in text.splitlines() if line.strip()]
    return {"cards": cards, "capabilities": os.environ.get("NVIDIA_DRIVER_CAPABILITIES", "")}


def apt_install(packages, run=subprocess.run):
    """Install from the image's own package sources. Returns the tail of
    apt's output when it fails, for the record."""
    environment = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
    for command in (["apt-get", "update", "-q"],
                    ["apt-get", "install", "-y", "-q", "--no-install-recommends", *packages]):
        try:
            done = run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=environment,
                       timeout=900)
        except (OSError, subprocess.SubprocessError) as error:
            return f"{command[0]}: {type(error).__name__}"
        if done.returncode != 0:
            return done.stdout[-600:]
    return None


def find_icd(folders=ICD_FOLDERS):
    for folder in folders:
        path = Path(folder) / ICD_NAME
        if path.is_file():
            return path
    return None


def find_libs(names=NVIDIA_VULKAN_LIBS, folders=LIB_FOLDERS):
    """The NVIDIA driver's graphics libraries the container holds."""
    found = []
    for folder in folders:
        for name in names:
            found += [str(p) for p in sorted(Path(folder).glob(name + "*")) if p.exists()]
    return found


def write_icd(folder=ICD_FOLDERS[0]):
    """The manifest the NVIDIA driver's own package installs, pointing the
    Vulkan loader at the driver's library by name."""
    path = Path(folder) / ICD_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    stages.write_json(path, {"file_format_version": "1.0.0",
                             "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3.0"}})
    return path


def container_capabilities(path="/proc/1/environ"):
    """NVIDIA_DRIVER_CAPABILITIES as the container was started with it: the
    run itself arrives over SSH, whose environment does not carry it."""
    try:
        for item in Path(path).read_bytes().split(b"\0"):
            if item.startswith(b"NVIDIA_DRIVER_CAPABILITIES="):
                return item.split(b"=", 1)[1].decode("utf-8", "replace")
    except OSError:
        return None
    return ""


def why_no_nvidia(libs, run=subprocess.run, lib_folders=LIB_FOLDERS):
    """What is there of the driver's graphics side and what is not, and
    what the Vulkan loader said about it, so the cause can be read."""
    present = sorted({p.name for folder in lib_folders for pattern in ("libnvidia-*.so*", "lib*_nvidia.so*")
                      for p in Path(folder).glob(pattern)})
    missing = [name for name in VULKAN_COMPANIONS if not any(p.startswith(name) for p in present)]
    unresolved = []
    for lib in libs:
        if "libGLX_nvidia" in lib:
            _, text = command_output(["ldd", lib], run=run)
            unresolved += [line.strip() for line in (text or "").splitlines() if "not found" in line]
    _, loader = command_output(["vulkaninfo", "--summary"], run=run,
                               env=dict(os.environ, VK_LOADER_DEBUG="error,warn,driver"))
    # The driver's device files the container was given: Vulkan may need
    # more of them than CUDA does.
    nodes = sorted(str(p) for pattern in ("dev/nvidia*", "dev/dri/*") for p in Path("/").glob(pattern))
    return {"driver_libs": present, "companions_missing": missing, "unresolved": sorted(set(unresolved)),
            "device_nodes": nodes, "loader_tail": (loader or "")[-3000:]}


def probe(env=None, run=subprocess.run):
    """What Vulkan lists with this environment, and the loader's errors
    when it lists no NVIDIA card."""
    _, text = command_output(["vulkaninfo", "--summary"], run=run,
                             env=dict(os.environ, VK_LOADER_DEBUG="error,warn,driver", **(env or {})))
    devices = vulkan_devices(text or "")
    errors = [line.strip() for line in (text or "").splitlines() if "ERROR" in line]
    return devices, list(dict.fromkeys(errors))[-6:], text or ""


def nvidia_in(devices):
    return any("NVIDIA" in d.upper() for d in devices)


def egl_icd(lib_folders=LIB_FOLDERS, api_version="1.3.0", icd=EGL_ICD, vendor=EGL_VENDOR):
    """NVIDIA's display-less Vulkan entry point: the ICD manifest naming
    libEGL_nvidia rather than libGLX_nvidia, which wants an X server, and
    GLVND's EGL vendor file for it. Only the NVIDIA manifest is offered,
    so the loader cannot fall back to anything else."""
    if not find_libs(("libEGL_nvidia.so.0",), lib_folders):
        return None
    stages.write_json(icd, {"file_format_version": "1.0.0",
                            "ICD": {"library_path": "libEGL_nvidia.so.0", "api_version": api_version}})
    if not vendor.is_file():
        stages.write_json(vendor, {"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}})
    return {"VK_DRIVER_FILES": str(icd), "VK_ICD_FILENAMES": str(icd)}


def newest_loader_deb(listing):
    """The newest libvulkan1 amd64 package an archive pool's page names."""
    found = sorted(set(re.findall(r'href="(libvulkan1_([0-9][^"_]*)_amd64\.deb)"', listing)),
                   key=lambda item: [int(n) for n in re.findall(r"[0-9]+", item[1])])
    return found[-1][0] if found else None


def newer_loader(run=subprocess.run, fetch=None, folder=NEW_LOADER):
    """The newest Vulkan loader Ubuntu builds, unpacked into its own
    folder and put first on the library path. Returns (env, facts)."""
    import urllib.request
    fetch = fetch or (lambda url: urllib.request.urlopen(url, timeout=60).read())
    name = newest_loader_deb(fetch(LOADER_POOL).decode("utf-8", "replace"))
    if not name:
        return None, {"error": "no libvulkan1 package listed"}
    deb = Path("/tmp") / name
    deb.write_bytes(fetch(LOADER_POOL + name))
    code, text = command_output(["dpkg-deb", "-x", str(deb), str(folder)], run=run)
    facts = {"package": name, "sha256": stages.sha256(deb)}
    if code != 0:
        return None, dict(facts, error=(text or "")[-300:])
    return {"LD_LIBRARY_PATH": f"{folder}/usr/lib/x86_64-linux-gnu"}, facts


def repairs(icd_api, lib_folders, run):
    """Each way of reaching the NVIDIA driver tried in turn when the
    image's own set-up lists no NVIDIA card, as (name, function returning
    an environment, or None when it cannot apply), and what the newer
    loader's download recorded."""
    loader = {}

    def egl():
        return egl_icd(lib_folders, icd_api, icd=EGL_ICD, vendor=EGL_VENDOR)

    def new_loader():
        loader["env"], loader["facts"] = newer_loader(run=run, folder=NEW_LOADER)
        return loader["env"]

    def both():
        found = egl()
        return {**loader["env"], **found} if loader.get("env") and found else None

    return [("egl-icd", egl), ("newer-loader", new_loader), ("newer-loader+egl-icd", both)], loader


def vulkan_devices(summary):
    """The deviceName lines of `vulkaninfo --summary`."""
    return [line.split("=", 1)[1].strip() for line in summary.splitlines()
            if line.strip().startswith("deviceName") and "=" in line]


def stage_graphics(run_dir, run=subprocess.run, icd_folders=ICD_FOLDERS, lib_folders=LIB_FOLDERS):
    facts = {"capabilities": container_capabilities()}
    failed = apt_install(PACKAGES, run=run)
    if failed:
        facts["apt_first_try"] = failed
        failed = apt_install(OLD_PACKAGES, run=run)
    if failed:
        raise RuntimeError(f"the Vulkan packages did not install: {failed}")
    icd = find_icd(icd_folders)
    libs = find_libs(folders=lib_folders)
    facts.update(icd_found=str(icd) if icd else None, nvidia_graphics_libs=libs)
    if not icd and any("libGLX_nvidia" in lib for lib in libs):
        facts["icd_written"] = str(write_icd(icd_folders[0]))
    devices, errors, summary = probe(run=run)
    facts.update(devices=devices, nvidia_listed=nvidia_in(devices), fallback=None, vulkan_env={}, attempts=[])
    text = "# vulkaninfo --summary\n" + summary
    if not facts["nvidia_listed"] and libs:
        facts["attempts"].append({"name": "as the image is", "devices": devices, "loader_errors": errors})
        api = (stages.read_json(icd) or {}).get("ICD", {}).get("api_version", "1.3.0") if icd else "1.3.0"
        tried, loader = repairs(api, lib_folders, run)
        for name, repair in tried:
            try:
                env = repair()
            except Exception as error:  # a repair that cannot run is a finding, not the run's end
                env, errors = None, [f"{type(error).__name__}: {error}"[:300]]
            if env is None:
                facts["attempts"].append({"name": name, "applied": False})
                continue
            devices, errors, output = probe(env, run=run)
            text += f"\n# {name}: {json.dumps(env)}\n" + output
            facts["attempts"].append({"name": name, "env": env, "devices": devices, "loader_errors": errors})
            if nvidia_in(devices):
                facts.update(devices=devices, nvidia_listed=True, vulkan_env=env, repaired_by=name)
                break
        if "facts" in loader:
            facts["newer_loader"] = loader["facts"]
    if not facts["nvidia_listed"]:
        # The program can still be seen to run, drawn by the CPU, and the
        # report says so: a software adapter is never taken for the card.
        why = ("the container has no NVIDIA graphics libraries" if not libs
               else "the NVIDIA libraries are present but Vulkan does not list the card")
        if libs:
            facts["diagnosis"] = why_no_nvidia(libs, run=run, lib_folders=lib_folders)
        facts["fallback"] = {"vulkan": "lavapipe", "why": why,
                             "install": apt_install(SOFTWARE_VULKAN, run=run) or "ok"}
        _, again = command_output(["vulkaninfo", "--summary"], run=run)
        facts["devices_with_fallback"] = vulkan_devices(again)
        text += "\n# after installing Mesa's software Vulkan\n" + again
    (run_dir.out / "vulkaninfo.txt").write_text(text, encoding="utf-8")
    stages.write_json(run_dir.out / "graphics.json", facts)
    GRAPHICS_DONE.write_text(json.dumps(facts), encoding="utf-8")
    return facts


def nvidia_sample(run=subprocess.run):
    """(utilisation %, memory MiB) of the first card now, or None."""
    code, text = command_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                 "--format=csv,noheader,nounits"], timeout=10, run=run)
    try:
        util, memory = (int(part.strip()) for part in text.splitlines()[0].split(","))
    except (AttributeError, ValueError, IndexError):
        return None
    return (util, memory) if code == 0 else None


class Sampler:
    """nvidia-smi every `interval` seconds on a thread, until stopped."""

    def __init__(self, interval, sample=nvidia_sample, clock=time.monotonic):
        self.interval, self.sample, self.clock = interval, sample, clock
        self.rows, self.stopped = [], threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        started = self.clock()
        while not self.stopped.is_set():
            got = self.sample()
            if got:
                self.rows.append((round(self.clock() - started, 1), *got))
            self.stopped.wait(self.interval)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stopped.set()
        self.thread.join(timeout=15)


def peaks(rows):
    return {"peak_gpu_util_pct": max((r[1] for r in rows), default=None),
            "peak_gpu_memory_mib": max((r[2] for r in rows), default=None),
            "mean_gpu_util_pct": round(sum(r[1] for r in rows) / len(rows), 1) if rows else None,
            "samples": len(rows)}


def program_environment(extra, environment=os.environ):
    """The Pod's environment without modelpnt's own variables, and the
    caller's additions."""
    kept = {k: v for k, v in environment.items() if not k.startswith("MODELPNT_")}
    kept.update(extra)
    return kept


def allowed_s(settings, job, clock=time.time):
    """run.json's timeout, cut so the outputs are uploaded before the
    Pod's own stop time."""
    allowed = settings["timeout_s"]
    stop_at = job.get("stop_at_unix")
    if isinstance(stop_at, (int, float)):
        allowed = min(allowed, max(10, int(stop_at - clock() - UPLOAD_MARGIN_S)))
    return allowed


def play(command, cwd, environment, log_path, timeout_s, start=subprocess.Popen, echo=None):
    """Run the program to its end or its timeout. Its output goes to the
    log and to this script's own, which is the run's run.log."""
    echo = echo or sys.stdout
    started = time.monotonic()
    process = start(command, cwd=str(cwd), env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, start_new_session=True)
    with Path(log_path).open("wb") as log:
        def copy():
            for line in iter(process.stdout.readline, b""):
                log.write(line)
                log.flush()
                echo.write(line.decode("utf-8", "replace"))
                echo.flush()

        reader = threading.Thread(target=copy, daemon=True)
        reader.start()
        timed_out = False
        try:
            code = process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            stop(process)
            code = process.wait()
        reader.join(timeout=30)
    return {"exit_code": code, "timed_out": timed_out, "wall_s": round(time.monotonic() - started, 2)}


def stop(process, grace_s=10):
    """The program and everything it started."""
    import signal
    for sig, wait in ((signal.SIGTERM, grace_s), (signal.SIGKILL, None)):
        try:
            os.killpg(process.pid, sig)
        except (ProcessLookupError, PermissionError, AttributeError):
            process.kill()
        try:
            process.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def time_left(job, clock=time.time):
    """Seconds a program may still run before the batch's hard stop, less
    the time kept for uploading. None when the job names no stop."""
    stop_at = job.get("stop_at_unix")
    return int(stop_at - clock() - UPLOAD_MARGIN_S) if isinstance(stop_at, (int, float)) else None


def unpack_inputs(run_dir, inputs, settings):
    """The work folder's app: the shared data archive first, when run.json
    names one, then app.tar.gz over it. The data archive is the launcher's
    to fetch and check; what arrived is checked again here, whoever staged
    it. Returns (folder, facts)."""
    app, facts, data = run_dir.work / "app", {}, settings["data"]
    if data:
        archive = inputs / DATA_ARCHIVE
        if not archive.is_file():
            raise FileNotFoundError(f"run.json names a shared {DATA_ARCHIVE} but none was fetched")
        if stages.sha256(archive) != data["sha256"]:
            raise ValueError(f"wrong SHA-256 for {DATA_ARCHIVE}")
        facts["data_files_unpacked"] = unpack(archive, app)
    facts["files_unpacked"] = unpack(inputs / "app.tar.gz", app, keep=bool(data))
    return app, facts


def write_samples(path, rows):
    with Path(path).open("w", encoding="utf-8") as table:
        table.write("t_s,gpu_util_pct,gpu_memory_mib\n")
        table.writelines(f"{t},{u},{m}\n" for t, u, m in rows)


def play_run(run_dir, app, spec, timeout_s, log_path, samples_path, sample=nvidia_sample, start=subprocess.Popen):
    """One command in the app folder, with the card sampled meanwhile."""
    program = spec["command"][0]
    if "/" in program and not (app / program).is_file():
        raise FileNotFoundError(f"the command's program {program} is not in app.tar.gz")
    interval = float(run_dir.recipe["params"].get("sample_s", "1"))
    # What the graphics stage found reaches the NVIDIA driver; the caller's
    # own variables win over it.
    found = (stages.read_json(run_dir.out / "graphics.json") or {}).get("vulkan_env") or {}
    environment = program_environment({**found, **spec["env"]})
    with Sampler(interval, sample=sample) as sampler:
        facts = play(spec["command"], app, environment, log_path, timeout_s, start=start)
    write_samples(samples_path, sampler.rows)
    facts.update(peaks(sampler.rows), timeout_s=spec["timeout_s"], vulkan_env=found)
    return facts


def stage_run(run_dir, inputs, job, sample=nvidia_sample, start=subprocess.Popen):
    """The single form's run: unpack, then the one command."""
    settings = read_settings(inputs / "run.json")
    app, unpacked = unpack_inputs(run_dir, inputs, settings)
    facts = play_run(run_dir, app, settings, allowed_s(settings, job), run_dir.out / "app.log",
                     run_dir.out / "gpu-samples.csv", sample=sample, start=start)
    facts.update(unpacked)
    return facts


def collect(app, patterns, target, limit=MAX_COLLECTED_BYTES):
    """Copy what the patterns match under files/, keeping the folders."""
    copied, total = {}, 0
    for pattern in patterns:
        for path in sorted(Path(app).glob(pattern)):
            name = path.relative_to(app).as_posix()
            if not path.is_file() or name in copied:
                continue
            total += path.stat().st_size
            if total > limit:
                raise RuntimeError(f"the files to collect pass {limit} bytes")
            destination = Path(target) / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
            copied[name] = path.stat().st_size
    return copied


def read_log(text):
    """What a log says about the adapter and the frames. Bevy and wgpu log
    the adapter they picked; a frame-time summary gives frames and fps."""
    text = ANSI.sub("", text)
    found = {"adapter": None, "frames": None, "fps": None, "mean_frame_ms": None}
    adapter = ADAPTER.search(text)
    if adapter:
        name, kind, backend = adapter.groups()
        found["adapter"] = {"name": name, "device_type": kind, "backend": backend,
                            "software": kind == "Cpu" or "llvmpipe" in name.lower()}
    times = FRAME_TIMES.findall(text)
    if times:
        frames, mean = times[-1]
        found.update(frames=int(frames), mean_frame_ms=float(mean),
                     fps=round(1000 / float(mean), 1) if float(mean) > 0 else None)
    elif FPS.findall(text):
        found["fps"] = float(FPS.findall(text)[-1])
    return found


def drew_on(adapter, graphics):
    """(on_nvidia_gpu, why). The answer is about what the program drew
    with, so it comes from the adapter the program logged and from nothing
    else: true for the NVIDIA card, false for any other adapter. A program
    that logged no adapter (it ended before drawing, or does not log one)
    gets None, not false: that Vulkan lists the card says the card could
    be reached, not that this program used it."""
    if adapter:
        return bool(not adapter["software"] and "NVIDIA" in adapter["name"].upper()), "the adapter the program logged"
    listed = "lists the NVIDIA card" if graphics.get("nvidia_listed") else "does not list the NVIDIA card"
    return None, f"unknown: the program logged no adapter; Vulkan {listed} (see `vulkan`)"


def run_report(spec, played, log, copied, graphics):
    """What one run did, from its exit, its samples and its log."""
    report = {
        "exit_code": played.get("exit_code"), "timed_out": played.get("timed_out"),
        "wall_s": played.get("wall_s"), "command": spec["command"],
        **{k: played.get(k) for k in ("peak_gpu_util_pct", "peak_gpu_memory_mib", "mean_gpu_util_pct", "samples")},
        **read_log(log),
        "collected": copied,
    }
    report["on_nvidia_gpu"], report["on_nvidia_gpu_basis"] = drew_on(report["adapter"], graphics)
    return report


def vulkan_report(graphics):
    """What the graphics stage ended with. The loader's errors are repeated
    only when the card was not reached: after a repair that worked they
    are history, kept in graphics.json, and not this run's condition."""
    reached = bool(graphics.get("nvidia_listed"))
    return {
        "vulkan": {k: graphics.get(k) for k in ("devices", "nvidia_listed", "repaired_by", "vulkan_env", "fallback",
                                                 "icd_found", "icd_written")},
        "loader_errors": [] if reached else [
            {"tried": a["name"], "errors": a.get("loader_errors")} for a in graphics.get("attempts", [])
            if a.get("loader_errors")],
    }


def passed(entry):
    return entry.get("exit_code") == 0 and not entry.get("timed_out")


def stage_collect(run_dir, inputs, played):
    settings = read_settings(inputs / "run.json")
    copied = collect(run_dir.work / "app", settings["collect"], run_dir.out / "files")
    log = (run_dir.out / "app.log").read_text(encoding="utf-8", errors="replace")
    graphics = stages.read_json(run_dir.out / "graphics.json") or {}
    report = {**run_report(settings, played, log, copied, graphics), **vulkan_report(graphics)}
    report["result"] = "passed" if passed(report) else "failed"
    stages.write_json(run_dir.out / "report.json", report)
    return report


def not_run(spec, why, **facts):
    """The entry of a run that did not happen, or did not finish as a run:
    it counts as failed, and says why."""
    return {"name": spec["name"], "command": spec["command"], "exit_code": None, "timed_out": False,
            "wall_s": None, "collected": {}, "adapter": None, "on_nvidia_gpu": None, **facts, "error": why}


def stage_one(run_dir, spec, job, sample=nvidia_sample, start=subprocess.Popen, clock=time.time):
    """One run of a matrix: its log, samples and report under runs/NAME,
    its files under files/NAME. Whatever goes wrong is this run's entry
    and never the next run's problem. A run is not started with less than
    MIN_RUN_S left before the batch's hard stop, and is cut at that stop
    less the time kept for uploading."""
    name, app = spec["name"], run_dir.work / "app"
    folder = run_dir.out / "runs" / name
    folder.mkdir(parents=True, exist_ok=True)
    log_path, samples_path = folder / "app.log", folder / "gpu-samples.csv"
    left = time_left(job, clock)
    print(f"== run {name}: {json.dumps(spec['command'])}", flush=True)
    if left is not None and left < MIN_RUN_S:
        entry = not_run(spec, "not started: no time left before the batch's hard stop", not_started=True)
    else:
        allowed = spec["timeout_s"] if left is None else min(spec["timeout_s"], left)
        try:
            played = play_run(run_dir, app, spec, allowed, log_path, samples_path, sample=sample, start=start)
            copied = collect(app, spec["collect"], run_dir.out / "files" / name)
            graphics = stages.read_json(run_dir.out / "graphics.json") or {}
            log = log_path.read_text(encoding="utf-8", errors="replace")
            entry = {"name": name, **run_report(spec, played, log, copied, graphics),
                     "timeout_s": spec["timeout_s"], "allowed_s": allowed}
        except Exception as error:  # this run's finding; the others still run
            entry = not_run(spec, f"{type(error).__name__}: {error}"[:300])
    for path in (log_path, samples_path):
        if not path.is_file():
            path.write_text("" if path == log_path else "t_s,gpu_util_pct,gpu_memory_mib\n", encoding="utf-8")
    entry.update(result="passed" if passed(entry) else "failed", log=f"runs/{name}/app.log",
                 samples=f"runs/{name}/gpu-samples.csv", files=f"files/{name}/")
    stages.write_json(folder / "report.json", entry)
    print(f"== run {name}: {entry['result']}, exit code {entry['exit_code']}, {entry['wall_s']} s", flush=True)
    return entry


def stage_matrix_report(run_dir, entries):
    """report.json of a matrix: every run's entry and the overall result,
    which is `passed` only when every run exited 0 inside its time."""
    graphics = stages.read_json(run_dir.out / "graphics.json") or {}
    good = sum(passed(entry) for entry in entries)
    drew = [entry["on_nvidia_gpu"] for entry in entries if entry.get("on_nvidia_gpu") is not None]
    report = {
        "result": "passed" if good == len(entries) else "failed",
        "passed": good, "failed": len(entries) - good,
        "not_started": sum(bool(entry.get("not_started")) for entry in entries),
        "timed_out": any(entry.get("timed_out") for entry in entries),
        "wall_s": round(sum(entry.get("wall_s") or 0 for entry in entries), 2),
        # Every run that logged an adapter drew on the card; None when no
        # run logged one.
        "on_nvidia_gpu": all(drew) if drew else None,
        "runs": entries,
        **vulkan_report(graphics),
    }
    stages.write_json(run_dir.out / "report.json", report)
    return report


def run_key(inputs):
    missing = [n for n in ("app.tar.gz", "run.json") if not (inputs / n).is_file()]
    if missing:
        raise FileNotFoundError(f"missing inputs: {', '.join(missing)}")
    return stages.sha256(inputs / "app.tar.gz") + stages.sha256(inputs / "run.json")


def with_facts(key, facts):
    """A key for the stage that writes report.json from what the runs
    did. An earlier run under this prefix leaves its report in the output
    folder; it stands only for the very runs it was written from."""
    return key + hashlib.sha256(json.dumps(facts, sort_keys=True, default=str).encode()).hexdigest()


def orchestrate(run_dir, inputs, job, steps=None):
    """The stages in order. `steps` stands in for their bodies in tests."""
    steps = {
        "gpu": lambda: stage_gpu(run_dir),
        "graphics": lambda: stage_graphics(run_dir),
        "run": lambda: stage_run(run_dir, inputs, job),
        "collect": lambda played: stage_collect(run_dir, inputs, played),
        "unpack": lambda settings: unpack_inputs(run_dir, inputs, settings)[1],
        "one": lambda spec: stage_one(run_dir, spec, job),
        "matrix": lambda entries: stage_matrix_report(run_dir, entries),
        **(steps or {}),
    }
    settings = read_settings(inputs / "run.json")
    # run.json is part of the key, and names the data archive's SHA-256.
    key = run_key(inputs)
    app = run_dir.work / "app"
    gpu = run_dir.stage("gpu", steps["gpu"])
    graphics = run_dir.stage("graphics", steps["graphics"], local=[GRAPHICS_DONE])
    if settings["matrix"]:
        run_dir.stage("unpack", lambda: steps["unpack"](settings), local=[app], key=key)
        # Each run is a stage of its own, so its evidence is uploaded when
        # it ends and a hard stop costs only the run in flight.
        entries = [
            run_dir.stage(f"run-{spec['name']}", lambda spec=spec: steps["one"](spec), local=[app], key=key,
                          outputs=[f"runs/{spec['name']}/{file}" for file in ("app.log", "gpu-samples.csv",
                                                                               "report.json")])
            for spec in settings["runs"]]
        report = run_dir.stage("collect", lambda: steps["matrix"](entries), outputs=["report.json"],
                               key=with_facts(key, entries))
    else:
        played = run_dir.stage("run", steps["run"], outputs=["app.log", "gpu-samples.csv"], local=[app], key=key)
        report = run_dir.stage("collect", lambda: steps["collect"](played), outputs=["report.json"],
                               key=with_facts(key, played))
    revisions = {"app.tar.gz": stages.sha256(inputs / "app.tar.gz"), "run.json": stages.sha256(inputs / "run.json")}
    if settings["data"]:
        revisions[DATA_ARCHIVE] = settings["data"]["sha256"]
    return run_dir.result(revisions, {"gpu": gpu, "graphics": graphics, "report": report})


def main(argv=None):
    job, out, inputs = stages.load_job()
    run_dir = stages.Run(job, out)
    result = orchestrate(run_dir, inputs, job)
    report = result["report"]
    said = {"result": "result.json", "outcome": report.get("result"), "on_nvidia_gpu": report.get("on_nvidia_gpu")}
    if "runs" in report:
        said["runs"] = {entry["name"]: entry["result"] for entry in report["runs"]}
    else:
        said.update(exit_code=report.get("exit_code"), adapter=report.get("adapter"))
    print(json.dumps(said))
    # The run succeeded if the program did, every time it was run: a crash
    # or a timeout is a finding, and its evidence is uploaded either way.
    return 0 if report.get("result") == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
