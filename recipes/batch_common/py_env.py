"""A recipe's own Python environment, kept apart from the runtime's.

A rented image moves on: one Colab image had Python 3.13, torch 2.14 and
CUDA 13, where the older stacks these models pin neither install nor
build. So the install stage makes, in the run's own folder:

    env/       a virtual environment on a standalone CPython, made by uv
    python/    that CPython, downloaded by uv

and every stage after install runs on env/bin/python. The gpu stage asks
nvidia-smi, not torch, so it needs nothing from the image's Python.

This is the small general form of trellis_env.py, which stays as it is
for the TRELLIS.2 recipes. Standard library only. modelpnt copies this
file next to the entry script of a recipe that names it under `support`.
"""
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request

import stages

# A notebook runtime exports MPLBACKEND=module://matplotlib_inline..., a
# package the recipe's own environment does not have (measured: MoMask's
# import check failed on Colab for that reason). Every child draws off screen.
os.environ["MPLBACKEND"] = "Agg"

ENV = "env"
# These run before the environment exists, on the runtime's own Python.
LAUNCHER_STAGES = ("gpu", "install")
PLAIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,99}")
VERSION = re.compile(r"[0-9]+(\.[0-9]+){1,2}")
URL = re.compile(r"https://[A-Za-z0-9.-]+/[A-Za-z0-9._/+%-]{1,300}")
DIGEST = re.compile(r"[0-9a-f]{64}")
DRIVE_ID = re.compile(r"[A-Za-z0-9_-]{20,60}")


def interpreter(work=None):
    return Path(work or Path.cwd()) / ENV / "bin" / "python"


def python_for(stage):
    """The interpreter a stage's child process runs on."""
    return sys.executable if stage in LAUNCHER_STAGES else str(interpreter())


def pin(recipe, name, pattern=PLAIN):
    """A pin from the recipe, refused unless it is the plain value it
    should be: it goes into a command line."""
    value = recipe["pins"].get(name, "")
    if stages.UNVERIFIED in value or not pattern.fullmatch(value):
        raise ValueError(f"recipe pin `{name}` is missing or not a plain value")
    return value


def digest_pin(recipe, name):
    """A SHA-256 pin, or None while the recipe still says nobody has
    observed it. Anything else is a mistake, not a pin."""
    value = recipe["pins"].get(name, "")
    if value.startswith(stages.UNVERIFIED):
        return None
    if not DIGEST.fullmatch(value):
        raise ValueError(f"recipe pin `{name}` is a SHA-256 or begins with {stages.UNVERIFIED}")
    return value


def check_digest(recipe, name, path):
    """Hash a file that arrived and hold it to its pin. Where the recipe
    has no digest yet, the observed one is reported so it can be pinned.
    Returns {"sha256", "pinned"}."""
    wanted = digest_pin(recipe, name)
    found = stages.sha256(path)
    if wanted and found != wanted:
        Path(path).unlink()
        raise ValueError(f"wrong SHA-256 for {Path(path).name}: the recipe pins {wanted}, this is {found}")
    if not wanted:
        print(f"{name} observed: {found} (pin it in recipe.ini after this run succeeds)", flush=True)
    return {"sha256": found, "pinned": bool(wanted)}


def gpu(min_vram_gb, output=subprocess.check_output):
    """The first card's name and memory from nvidia-smi, or an error
    naming what is missing. Cards are sold by decimal gigabytes."""
    try:
        text = output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], timeout=30)
        name, mebibytes = text.decode().splitlines()[0].rsplit(",", 1)
        total = int(mebibytes) * 2**20
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        raise RuntimeError("this recipe needs a CUDA GPU, and nvidia-smi reported none") from None
    if total < min_vram_gb * 10**9:
        raise RuntimeError(
            f"this recipe needs {min_vram_gb} GB of GPU memory; {name.strip()} has {total / 10**9:.1f} GB")
    return {"name": name.strip(), "total_vram_bytes": total}


def stage_gpu(run, _inputs=None):
    report = gpu(run.recipe["min_vram_gb"])
    # The image's own Python, for the record: nothing after install uses it.
    report["image"] = stages.environment_report()
    return report


# The shared library a wheel needs, and the Debian/Ubuntu package it is in.
SYSTEM_PACKAGES = {
    "libEGL.so.1": "libegl1", "libGL.so.1": "libgl1", "libgomp.so.1": "libgomp1",
    "libglib-2.0.so.0": "libglib2.0-0", "libX11.so.6": "libx11-6", "libXrender.so.1": "libxrender1",
    "libXi.so.6": "libxi6", "libSM.so.6": "libsm6", "libXext.so.6": "libxext6",
    "libxkbcommon.so.0": "libxkbcommon0", "libXxf86vm.so.1": "libxxf86vm1", "libXfixes.so.3": "libxfixes3",
}


def loadable(library, load=ctypes.CDLL):
    try:
        load(library)
    except OSError:
        return False
    return True


def system_libraries(libraries, call=subprocess.check_call, present=loadable, which=shutil.which, root=None):
    """The system libraries pip cannot bring: bpy, open3d and OpenCV load
    OpenGL, EGL and X libraries a GPU image often lacks, and say so only
    when first imported, minutes into a run. Each is looked for now; the
    missing ones are installed with apt, and if that cannot be done the
    stage stops in one line naming the packages. Returns what was done."""
    missing = [name for name in libraries if not present(name)]
    return _apt(missing, SYSTEM_PACKAGES, present, call, which, root)


# A program a recipe runs, and the Debian/Ubuntu package it is in.
SYSTEM_PROGRAMS = {"git-lfs": "git-lfs"}


def system_programs(programs, call=subprocess.check_call, which=shutil.which, root=None):
    """The same for programs: the runpod/pytorch image has git but not
    git-lfs (measured: HY-Motion's first RunPod run stopped there)."""
    found = lambda name: bool(which(name))  # noqa: E731
    return _apt([name for name in programs if not found(name)], SYSTEM_PROGRAMS, found, call, which, root)


def _apt(missing, provides, present, call, which, root):
    packages = sorted({provides[name] for name in missing})
    if not packages:
        return {"missing": [], "installed": []}
    if root is None:
        root = hasattr(os, "geteuid") and os.geteuid() == 0
    if not root or not which("apt-get"):
        raise RuntimeError(
            f"the image lacks {', '.join(missing)} and this run cannot install them "
            f"(it needs root and apt-get): use an image with {', '.join(packages)}")
    print(f"installing system packages for {', '.join(missing)}: {' '.join(packages)}", flush=True)
    os.environ.setdefault("DEBIAN_FRONTEND", "noninteractive")
    try:
        call(["apt-get", "update", "-q"])
        call(["apt-get", "install", "-y", "-q", "--no-install-recommends", *packages])
    except (OSError, subprocess.CalledProcessError):
        raise RuntimeError(f"apt-get could not install {', '.join(packages)}, which this recipe needs") from None
    still = [name for name in missing if not present(name)]
    if still:
        raise RuntimeError(f"{', '.join(still)} cannot be loaded even after installing {', '.join(packages)}")
    return {"missing": missing, "installed": packages}


def importable(found, names):
    """Refuse an environment where a module the commands need does not
    import: `measure` records that, and this makes it the install
    stage's failure instead of the generate stage's."""
    broken = [f"{name} ({found[name]})" for name in names if str(found.get(name, "")).startswith("not importable")]
    if broken:
        raise RuntimeError(f"the environment was built but cannot import {', '.join(broken)}")
    return found


def import_check(modules, cwd=None, run=subprocess.run):
    """Import, in the environment, the modules upstream's command starts
    by importing: its own entry files and anything it loads late. A
    package the requirements forgot then fails the install stage, in one
    line, instead of the generate stage after the weights are down.
    `cwd` is the checkout, so its own files import as they do when run."""
    probe = (
        "import importlib, json, sys\n"
        "sys.path.insert(0, '')\n"
        "broken = {}\n"
        f"for name in {list(modules)!r}:\n"
        "    try:\n"
        "        importlib.import_module(name)\n"
        "    except BaseException as error:\n"
        "        broken[name] = type(error).__name__ + ': ' + str(error)[:200]\n"
        "print('IMPORT-CHECK ' + json.dumps(broken))\n"
    )
    done = run([str(interpreter()), "-c", probe], cwd=cwd, stdout=subprocess.PIPE)
    lines = [line for line in done.stdout.decode(errors="replace").splitlines() if line.startswith("IMPORT-CHECK ")]
    if not lines:
        raise RuntimeError(f"the import check of {', '.join(modules)} ended without an answer (exit {done.returncode})")
    broken = json.loads(lines[-1][len("IMPORT-CHECK "):])
    if broken:
        listed = "; ".join(f"{name} ({why})" for name, why in sorted(broken.items()))
        raise RuntimeError(f"the environment was built but upstream's code does not import: {listed}")
    return list(modules)


def trust_checkpoints(recipe, files):
    """Let upstream's own loading code unpickle these checkpoints in full.

    torch 2.6 made `torch.load` refuse anything but tensors unless told
    otherwise, and these checkpoints carry their training configuration
    as Python objects, loaded by Lightning from inside upstream's
    command where no argument of ours reaches. A full unpickle runs
    whatever the file says, so it is allowed only for files whose
    SHA-256 the recipe pins and which are hashed again here, immediately
    before the command: `files` maps a digest pin's name to its path. A
    digest that is still UNVERIFIED is refused, not trusted. The switch
    is torch's own environment variable, set for this stage's process
    and its children only; it covers every `torch.load` in them, which
    with the hub offline can only reach files this run put there."""
    for name, path in files.items():
        if digest_pin(recipe, name) is None:
            raise PermissionError(f"recipe pin `{name}` must be a SHA-256 before its checkpoint is unpickled in full")
        check_digest(recipe, name, path)
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    return sorted(files)


def find_uv(call=subprocess.check_call, which=shutil.which):
    """uv, which downloads a standalone CPython. The runtime's own if it
    has one; otherwise installed into this run's folder, not the image."""
    found = which("uv")
    if found:
        return found
    target = Path.cwd() / "uv-tool"
    call([sys.executable, "-m", "pip", "install", "--no-input", "--target", str(target), "uv"])
    return str(target / "bin" / "uv")


def make_venv(recipe, call=subprocess.check_call, which=shutil.which):
    work = Path.cwd()
    uv = find_uv(call, which)
    # The CPython is uv's own download, in this run's folder: a system
    # Python of the same version may have no headers to build against.
    os.environ.update(UV_PYTHON_INSTALL_DIR=str(work / "python"), UV_PYTHON_PREFERENCE="only-managed")
    shutil.rmtree(work / ENV, ignore_errors=True)
    call([uv, "venv", "--seed", "--python", pin(recipe, "python", VERSION), str(work / ENV)])
    return uv


def pip(*packages, options=(), cwd=None, call=subprocess.check_call):
    """Install into the environment. Whatever env-constraints.txt holds
    (torch, once it is in) a later dependency cannot quietly replace."""
    words = [str(interpreter()), "-m", "pip", "install", "--no-input"]
    constraints = Path.cwd() / "env-constraints.txt"
    if constraints.is_file():
        words += ["-c", str(constraints)]
    call([*words, *options, *packages], cwd=cwd)


def install_torch(recipe, extra=(), call=subprocess.check_call):
    """torch at its pin from the pinned index, then held there. `extra`
    names more pins from the same index (torchvision, torchaudio)."""
    wanted = [f"{name}=={pin(recipe, name, VERSION)}" for name in ("torch", *extra)]
    pip(*wanted, options=["--index-url", pin(recipe, "torch_index", URL)], call=call)
    (Path.cwd() / "env-constraints.txt").write_text("\n".join(wanted) + "\n")
    return wanted


def constrain(recipe, packages):
    """Hold more packages at their pins for every later install, as
    {package: pin name}. Upstream requirement files that give only a
    lower bound float to whatever is newest on the day of the run, and
    a library two majors on no longer has what upstream imports."""
    lines = [f"{package}=={pin(recipe, name, VERSION)}" for package, name in packages.items()]
    with (Path.cwd() / "env-constraints.txt").open("a", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    return lines


def fit_allocator(recipe, environment=os.environ):
    """The entry script asks every recipe's torch for expandable memory
    segments. torch before 2.0 does not know the option and refuses to
    start CUDA at all, so for such a pin the setting is taken away from
    this stage and the commands it starts."""
    if int(pin(recipe, "torch", VERSION).split(".")[0]) < 2:
        return environment.pop("PYTORCH_CUDA_ALLOC_CONF", None) is not None
    return False


def file_name(recipe, name):
    """The file a URL pin names."""
    return urllib.parse.unquote(pin(recipe, name, URL).rsplit("/", 1)[1])


def download(url, target):
    partial = Path(str(target) + ".part")
    with urllib.request.urlopen(url) as source, partial.open("wb") as sink:
        shutil.copyfileobj(source, sink)
    os.replace(partial, target)


def fetch_url(recipe, name, folder, fetch=download):
    """Download the file a URL pin names and hold it to `NAME_sha256`.
    Returns (path, facts)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / file_name(recipe, name)
    fetch(pin(recipe, name, URL), target)
    return target, check_digest(recipe, name + "_sha256", target)


def fetch_drive(recipe, name, target, call=subprocess.check_call):
    """One Google Drive file by the id upstream's own script names, with
    gdown in the environment, held to `NAME_sha256`. Drive has no
    revisions: the digest is the only thing that says which file came."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    # The id alone, which every gdown release takes; `--id` came and went.
    call([str(interpreter()), "-m", "gdown", pin(recipe, name, DRIVE_ID), "-O", str(target)])
    return check_digest(recipe, name + "_sha256", target)


def fetch_drive_folder(recipe, name, target, wanted, call=subprocess.check_call):
    """A Google Drive folder by the id upstream's instructions link, with
    gdown in the environment. A folder has no digest and its file list is
    not something a recipe can pin, so each of the `wanted` files must be
    there afterwards and is reported with the SHA-256 that arrived."""
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    call([str(interpreter()), "-m", "gdown", "--folder", pin(recipe, name, DRIVE_ID), "-O", str(target)])
    missing = [path for path in wanted if not (target / path).is_file()]
    if missing:
        raise RuntimeError(f"the Drive folder did not hold {', '.join(missing)} where upstream's layout puts them")
    return {path: {"sha256": stages.sha256(target / path), "pinned": False} for path in wanted}


def measure(modules=("torch",), output=subprocess.check_output):
    """Versions read from the environment itself: result.json states what
    ran, not what was asked for."""
    probe = (
        "import json, platform, importlib\n"
        f"found = {{'python': platform.python_version()}}\n"
        f"for name in {list(modules)!r}:\n"
        "    try:\n"
        "        found[name] = getattr(importlib.import_module(name), '__version__', 'no version')\n"
        "    except Exception as error:\n"
        "        found[name] = 'not importable: ' + type(error).__name__ + ': ' + str(error)[:160]\n"
        "try:\n"
        "    import torch\n"
        "    found['cuda'] = torch.version.cuda\n"
        "except Exception:\n"
        "    pass\n"
        "print(json.dumps(found))\n"
    )
    lines = output([str(interpreter()), "-c", probe]).decode().strip().splitlines()
    found = json.loads(lines[-1])
    found["interpreter"] = str(interpreter())
    return found


def held(recipe, found, names=("python", "torch")):
    """Refuse an environment that is not the pinned one."""
    wrong = [
        f"{name} {found.get(name)} (pinned {pin(recipe, name, VERSION)})" for name in names
        if not (str(found.get(name, "")).split("+")[0] + ".").startswith(pin(recipe, name, VERSION) + ".")
    ]
    if wrong:
        raise RuntimeError(f"the environment is not the pinned one: {', '.join(wrong)}")
    return found


def use_environment():
    """Put env/bin first on PATH, for an upstream shell script that calls
    plain `python`."""
    os.environ["PATH"] = str(interpreter().parent) + os.pathsep + os.environ.get("PATH", "")
    os.environ["VIRTUAL_ENV"] = str(interpreter().parent.parent)
