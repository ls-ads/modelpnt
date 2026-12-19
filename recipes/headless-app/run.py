"""Run the caller's own Linux program on a rented GPU and report on the run.

modelpnt starts this on a Pod as a batch recipe. The caller stages two
inputs: app.tar.gz, the program and every file it reads, and run.json,
how to start it:

    {"command": ["./my-game", "--headless", "--frames", "600"],
     "timeout_s": 900, "collect": ["shots/*.png", "stats.json"],
     "env": {"RUST_LOG": "info"}}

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

Standard library only: this runs on the image's own Python.
"""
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


def read_settings(path):
    """run.json, refused unless every part is what it should be: the
    command goes to the system as it is, with no shell."""
    value = stages.read_json(path)
    if not isinstance(value, dict):
        raise ValueError("run.json is a JSON object")
    command = value.get("command")
    if not isinstance(command, list) or not command or not all(isinstance(w, str) and w for w in command):
        raise ValueError("run.json `command` is a list of words, the program first")
    timeout = value.get("timeout_s")
    if not isinstance(timeout, int) or isinstance(timeout, bool) or not 10 <= timeout <= 43_200:
        raise ValueError("run.json `timeout_s` is a whole number of seconds, 10 to 43200")
    collect = value.get("collect", [])
    if not isinstance(collect, list) or not all(isinstance(g, str) and inside(g) for g in collect):
        raise ValueError("run.json `collect` lists patterns relative to the app folder, without `..`")
    env = value.get("env", {})
    if not isinstance(env, dict) or not all(
            isinstance(k, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) and isinstance(v, str)
            and not k.startswith("MODELPNT_") for k, v in env.items()):
        raise ValueError("run.json `env` maps variable names to strings")
    unknown = sorted(set(value) - {"command", "timeout_s", "collect", "env"})
    if unknown:
        raise ValueError(f"run.json has unknown keys: {', '.join(unknown)}")
    return {"command": command, "timeout_s": timeout, "collect": collect, "env": env}


def unpack(archive, folder):
    """The app, refusing links and any name that would leave the folder.
    File modes are kept, so the program stays executable."""
    folder = Path(folder)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    count = 0
    with tarfile.open(archive) as source:
        members = source.getmembers()
        for member in members:
            name = member.name.removeprefix("./")
            if member.isdir() and name in ("", "."):
                continue
            if not (member.isfile() or member.isdir()) or not inside(name):
                raise ValueError(f"app.tar.gz holds something other than plain files and folders: {member.name}")
            count += member.isfile()
        if not count:
            raise ValueError("app.tar.gz holds no file")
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


def stage_run(run_dir, inputs, job, sample=nvidia_sample, start=subprocess.Popen):
    settings = read_settings(inputs / "run.json")
    app = run_dir.work / "app"
    files = unpack(inputs / "app.tar.gz", app)
    program = settings["command"][0]
    if "/" in program and not (app / program).is_file():
        raise FileNotFoundError(f"the command's program {program} is not in app.tar.gz")
    interval = float(run_dir.recipe["params"].get("sample_s", "1"))
    # What the graphics stage found reaches the NVIDIA driver; the caller's
    # own variables win over it.
    found = (stages.read_json(run_dir.out / "graphics.json") or {}).get("vulkan_env") or {}
    environment = program_environment({**found, **settings["env"]})
    with Sampler(interval, sample=sample) as sampler:
        facts = play(settings["command"], app, environment, run_dir.out / "app.log",
                     allowed_s(settings, job), start=start)
    with (run_dir.out / "gpu-samples.csv").open("w", encoding="utf-8") as table:
        table.write("t_s,gpu_util_pct,gpu_memory_mib\n")
        table.writelines(f"{t},{u},{m}\n" for t, u, m in sampler.rows)
    facts.update(peaks(sampler.rows), files_unpacked=files, timeout_s=settings["timeout_s"], vulkan_env=found)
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


def stage_collect(run_dir, inputs, played):
    settings = read_settings(inputs / "run.json")
    copied = collect(run_dir.work / "app", settings["collect"], run_dir.out / "files")
    log = (run_dir.out / "app.log").read_text(encoding="utf-8", errors="replace")
    graphics = stages.read_json(run_dir.out / "graphics.json") or {}
    report = {
        "exit_code": played.get("exit_code"), "timed_out": played.get("timed_out"),
        "wall_s": played.get("wall_s"), "command": settings["command"],
        **{k: played.get(k) for k in ("peak_gpu_util_pct", "peak_gpu_memory_mib", "mean_gpu_util_pct", "samples")},
        **read_log(log),
        "vulkan": {k: graphics.get(k) for k in ("devices", "nvidia_listed", "repaired_by", "vulkan_env", "fallback",
                                                 "icd_found", "icd_written")},
        "loader_errors": [{"tried": a["name"], "errors": a.get("loader_errors")} for a in graphics.get("attempts", [])
                          if a.get("loader_errors")],
        "collected": copied,
    }
    adapter = report["adapter"]
    report["on_nvidia_gpu"] = bool(adapter and not adapter["software"] and "NVIDIA" in adapter["name"].upper())
    stages.write_json(run_dir.out / "report.json", report)
    return report


def run_key(inputs):
    missing = [n for n in ("app.tar.gz", "run.json") if not (inputs / n).is_file()]
    if missing:
        raise FileNotFoundError(f"missing inputs: {', '.join(missing)}")
    return stages.sha256(inputs / "app.tar.gz") + stages.sha256(inputs / "run.json")


def orchestrate(run_dir, inputs, job, steps=None):
    """The stages in order. `steps` stands in for the four bodies in tests."""
    steps = steps or {
        "gpu": lambda: stage_gpu(run_dir),
        "graphics": lambda: stage_graphics(run_dir),
        "run": lambda: stage_run(run_dir, inputs, job),
        "collect": lambda played: stage_collect(run_dir, inputs, played),
    }
    read_settings(inputs / "run.json")
    key = run_key(inputs)
    gpu = run_dir.stage("gpu", steps["gpu"])
    graphics = run_dir.stage("graphics", steps["graphics"], local=[GRAPHICS_DONE])
    played = run_dir.stage("run", steps["run"], outputs=["app.log", "gpu-samples.csv"],
                           local=[run_dir.work / "app"], key=key)
    report = run_dir.stage("collect", lambda: steps["collect"](played), outputs=["report.json"], key=key)
    revisions = {"app.tar.gz": stages.sha256(inputs / "app.tar.gz"), "run.json": stages.sha256(inputs / "run.json")}
    return run_dir.result(revisions, {"gpu": gpu, "graphics": graphics, "report": report})


def main(argv=None):
    job, out, inputs = stages.load_job()
    run_dir = stages.Run(job, out)
    result = orchestrate(run_dir, inputs, job)
    report = result["report"]
    print(json.dumps({"result": "result.json", "exit_code": report["exit_code"], "adapter": report["adapter"],
                      "on_nvidia_gpu": report["on_nvidia_gpu"]}))
    # The run succeeded if the program did: a crash or a timeout is a
    # finding, and its evidence is uploaded either way.
    return 0 if report["exit_code"] == 0 and not report["timed_out"] else 1


if __name__ == "__main__":
    sys.exit(main())
