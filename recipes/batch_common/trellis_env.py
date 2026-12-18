"""The TRELLIS.2 environment, built the way upstream's setup.sh builds it
and kept apart from the runtime's own Python.

A Colab image moves on: the first real run found Python 3.13, torch 2.14
and CUDA toolkit 13, for which flash-attn has no wheel and does not
build. Upstream documents Python 3.10, torch 2.6.0 from the cu124 index
and CUDA 12.4, so the install stage makes exactly that, in the run's own
folder on the local disk:

    env/       a virtual environment on a standalone CPython, made by uv
    python/    that CPython, downloaded by uv
    cuda/      nvcc, the CUDA runtime headers and CCCL, from NVIDIA's own
               redistributable archives: what the native extensions are
               compiled with, since the image's toolkit is another major
    wheels/    the prebuilt flash-attn wheel; flash-attn is never compiled

Every version is a pin in recipe.ini. The stages after install run with
env/bin/python, not with the interpreter that started the run.

Standard library only, like stages.py. modelpnt copies this file next to
the entry script of a recipe that names it under `support`.
"""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.parse
import urllib.request

import stages

ENV = "env"
# These run before the environment exists, on the runtime's own Python.
LAUNCHER_STAGES = ("gpu", "install")
# These read a finished GLB. A runtime that restored one has no
# environment, and they then say what they could not import.
READING_STAGES = ("validate", "preview")

PLAIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,99}")
VERSION = re.compile(r"[0-9]+(\.[0-9]+){1,2}")
URL = re.compile(r"https://[A-Za-z0-9.-]+/[A-Za-z0-9._/+-]{1,300}")
DIGEST = re.compile(r"[0-9a-f]{64}")

VERSION_PINS = ("python", "torch", "torchvision", "cuda", "flash_attn")
# What the native extensions are built with: --no-build-isolation means
# pip brings no build requirement of its own, so these are the environment's.
BUILD_PINS = ("setuptools", "wheel")
PLAIN_PINS = VERSION_PINS + BUILD_PINS + ("transformers", "utils3d", "nvdiffrast", "nvdiffrec", "cumesh", "flexgemm")
TOOLKIT_PINS = ("cuda_nvcc", "cuda_cudart", "cuda_cccl")
URL_PINS = ("torch_index", "flash_attn_wheel") + TOOLKIT_PINS
WHEEL_DIGEST = "flash_attn_wheel_sha256"
# CUDA 12.4's own host_config.h refuses a newer gcc. Change with `cuda`.
GCC_NEWEST = 13

BUILD_PROBE = (
    "import json, setuptools, sysconfig, wheel; "
    "print(json.dumps({'setuptools': setuptools.__version__, 'wheel': wheel.__version__, "
    "'CC': sysconfig.get_config_var('CC'), 'CXX': sysconfig.get_config_var('CXX'), "
    "'include': sysconfig.get_paths()['include']}))"
)
PROBE = (
    "import json, platform, torch, torchvision, flash_attn, transformers; "
    "print(json.dumps({'python': platform.python_version(), 'torch': torch.__version__, "
    "'cuda': torch.version.cuda, 'torchvision': torchvision.__version__, "
    "'flash_attn': flash_attn.__version__, 'transformers': transformers.__version__}))"
)


def interpreter(work=None):
    return Path(work or Path.cwd()) / ENV / "bin" / "python"


def python_for(stage):
    """The interpreter a stage's child process runs on."""
    if stage in LAUNCHER_STAGES:
        return sys.executable
    if stage in READING_STAGES and not interpreter().exists():
        return sys.executable
    return str(interpreter())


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


def short(version):
    return ".".join(version.split(".")[:2])


def check_pins(recipe):
    """Every pin the environment needs is there, and they agree with each
    other: the wheel is the one built for this Python, torch and CUDA."""
    for name in PLAIN_PINS:
        pin(recipe, name, VERSION if name in VERSION_PINS + BUILD_PINS else PLAIN)
    for name in URL_PINS:
        pin(recipe, name, URL)
    for name in TOOLKIT_PINS:
        if digest_pin(recipe, name + "_sha256") is None:
            raise ValueError(f"recipe pin `{name}_sha256` is NVIDIA's published SHA-256, not {stages.UNVERIFIED}")
        if f"-{pin(recipe, 'cuda')}." not in wheel_name(recipe, name):
            raise ValueError(f"recipe pin `{name}` is not a CUDA {pin(recipe, 'cuda')} archive")
    digest_pin(recipe, WHEEL_DIGEST)
    cuda = pin(recipe, "cuda")
    if not pin(recipe, "torch_index", URL).endswith("/cu" + cuda.replace(".", "")):
        raise ValueError(f"recipe pin `torch_index` is not the CUDA {cuda} index")
    tag = "cp" + pin(recipe, "python").replace(".", "")
    wanted = (
        f"flash_attn-{pin(recipe, 'flash_attn')}+cu{cuda.split('.')[0]}torch{short(pin(recipe, 'torch'))}cxx11abiFALSE"
        f"-{tag}-{tag}-linux_x86_64.whl"
    )
    if wheel_name(recipe, "flash_attn_wheel") != wanted:
        raise ValueError(f"recipe pin `flash_attn_wheel` is not {wanted}, the wheel for the pinned Python, torch and CUDA")


def wheel_name(recipe, name):
    """The file a URL pin names."""
    return urllib.parse.unquote(pin(recipe, name, URL).rsplit("/", 1)[1])


def download(url, target):
    partial = Path(str(target) + ".part")
    with urllib.request.urlopen(url) as source, partial.open("wb") as sink:
        shutil.copyfileobj(source, sink)
    os.replace(partial, target)


def fetch_pinned(recipe, name, folder, fetch=download):
    """Download the file a URL pin names and check it against its SHA-256
    pin. Returns (path, observed SHA-256, whether the recipe pinned it)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / wheel_name(recipe, name)
    wanted = digest_pin(recipe, name + "_sha256")
    fetch(pin(recipe, name, URL), target)
    found = stages.sha256(target)
    if wanted and found != wanted:
        target.unlink()
        raise ValueError(f"wrong SHA-256 for {target.name}: the recipe pins {wanted}, the download is {found}")
    return target, found, bool(wanted)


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
    held = [f"{name}=={pin(recipe, name, VERSION)}" for name in ("torch", "torchvision") + BUILD_PINS]
    (work / "env-constraints.txt").write_text("\n".join(held) + "\n")
    activate()
    # uv seeds whatever setuptools is newest that day. The build tools are
    # pinned instead, with ninja, which torch's extension builder runs.
    pip(*held[2:], "ninja", call=call)
    return uv


def pip(*packages, options=(), call=subprocess.check_call):
    """Install into the environment. torch, torchvision and the build
    tools are held at their pins, so a dependency cannot quietly replace
    them."""
    words = [str(interpreter()), "-m", "pip", "install", "--no-input"]
    constraints = Path.cwd() / "env-constraints.txt"
    if constraints.is_file():
        words += ["-c", str(constraints)]
    call([*words, *options, *packages])


def unpack(archive, folder):
    """An NVIDIA redistributable archive, without its one top folder."""
    with tarfile.open(archive) as tar:
        for member in tar:
            rest = member.name.partition("/")[2]
            if not rest:
                continue
            member.name = rest
            if member.islnk():
                member.linkname = member.linkname.partition("/")[2]
            tar.extract(member, folder, filter="data")


def said(output, command):
    """A tool's own words for its version on one line, or why there are none."""
    try:
        text = output(command, stderr=subprocess.STDOUT)
    except (OSError, subprocess.CalledProcessError) as error:
        return f"not available ({type(error).__name__})"
    return "; ".join(line.strip() for line in text.decode(errors="replace").splitlines() if line.strip()) or "no output"


def make_toolkit(recipe, output=subprocess.check_output, fetch=download):
    """A CUDA toolkit of the pinned release for the native extensions to
    compile with, or one line saying why there is none. The image's own
    toolkit is reported and not used: it follows the image, not torch."""
    cuda = Path.cwd() / "cuda"
    found = {
        "image_nvcc": said(output, ["/usr/local/cuda/bin/nvcc", "--version"]),
        "gcc": said(output, ["gcc", "-dumpfullversion", "-dumpversion"]),
    }
    print("toolkit found on the image:", json.dumps(found, sort_keys=True), flush=True)
    major = re.match(r"\d+", found["gcc"])
    if not major:
        raise RuntimeError(f"no gcc to compile the native extensions with: {found['gcc']}")
    if int(major.group()) > GCC_NEWEST:
        raise RuntimeError(
            f"gcc {found['gcc']} is newer than CUDA {pin(recipe, 'cuda')}'s nvcc accepts ({GCC_NEWEST}): "
            "the native extensions cannot be compiled on this image"
        )
    shutil.rmtree(cuda, ignore_errors=True)
    cuda.mkdir()
    for name in TOOLKIT_PINS:
        archive, _digest, _pinned = fetch_pinned(recipe, name, Path.cwd() / "archives", fetch)
        unpack(archive, cuda)
        archive.unlink()
    if not (cuda / "lib64").exists():
        (cuda / "lib64").symlink_to("lib")
    found["nvcc"] = said(output, [str(cuda / "bin" / "nvcc"), "--version"])
    release = re.search(r"release (\d+\.\d+)", found["nvcc"])
    missing = [part for part in ("bin/nvcc", "include/cuda_runtime.h", "lib/libcudart.so") if not (cuda / part).exists()]
    if missing or not release or release.group(1) != pin(recipe, "cuda"):
        raise RuntimeError(
            f"the CUDA {pin(recipe, 'cuda')} toolkit in {cuda} is not usable: "
            f"nvcc says `{found['nvcc']}`, missing {', '.join(missing) or 'nothing'}"
        )
    activate()
    return found


def activate():
    """What every stage's process needs: the attention backend both
    TRELLIS.2 paths accept, the environment as an activated one, and the
    toolkit the extensions were built with, in case one compiles
    something more when it is first used."""
    # Sparse attention has no sdpa or naive path, so there is no choice.
    os.environ.update(ATTN_BACKEND="flash_attn", SPARSE_ATTN_BACKEND="flash_attn")
    paths = os.environ.get("PATH", "").split(os.pathsep)
    env, cuda = Path.cwd() / ENV, Path.cwd() / "cuda"
    if (env / "bin").is_dir():
        # Upstream builds inside an activated environment: a build looks
        # for `ninja` and `python` on PATH, not beside the interpreter.
        os.environ["VIRTUAL_ENV"] = str(env)
        paths = [str(env / "bin")] + [p for p in paths if p != str(env / "bin")]
        # A standalone CPython may name a compiler the image does not have.
        os.environ.setdefault("CC", "gcc")
        os.environ.setdefault("CXX", "g++")
        # torch's own headers include cusparse.h, cublas and the rest. The
        # unpacked toolkit has only the compiler and runtime, but the CUDA
        # wheels torch depends on ship those headers and libraries (measured:
        # a live build stopped at `cusparse.h: No such file`).
        wheels = sorted(env.glob("lib/python*/site-packages/nvidia/*"))
        _prepend("CPATH", [w / "include" for w in wheels])
        _prepend("LIBRARY_PATH", [w / "lib" for w in wheels])
    if (cuda / "bin").is_dir():
        os.environ["CUDA_HOME"] = str(cuda)
        paths = [str(cuda / "bin")] + [p for p in paths if p != str(cuda / "bin")]
    os.environ["PATH"] = os.pathsep.join(paths)


def _prepend(name, folders):
    """Put the folders that exist at the front of a search-path variable."""
    have = [p for p in os.environ.get(name, "").split(os.pathsep) if p]
    new = [str(f) for f in folders if f.is_dir() and str(f) not in have]
    if new or have:
        os.environ[name] = os.pathsep.join(new + have)


def checkout(folder, url, revision, call=subprocess.check_call):
    """Upstream's code at one commit, with its submodules."""
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("code is checked out at one full commit")
    if not Path(folder, ".git").is_dir():
        call(["git", "init", str(folder)])
    git = ["git", "-C", str(folder)]
    call(git + ["fetch", "--depth=1", url, revision])
    call(git + ["checkout", "--detach", revision])
    call(git + ["submodule", "update", "--init", "--recursive"])


def build_tools(output=subprocess.check_output):
    """What the native extensions are about to be built with, in the log
    before the first one starts and in result.json afterwards."""
    found = {"ninja": said(output, ["ninja", "--version"])}
    probe = said(output, [str(interpreter()), "-c", BUILD_PROBE])
    try:
        found.update(json.loads(probe.rsplit("; ", 1)[-1]))
    except ValueError:
        found["python"] = probe
    print("native extensions build with:", json.dumps(found, sort_keys=True), flush=True)
    return found


def build_native(package, call=subprocess.check_call):
    """Compile one native extension as upstream does, without build
    isolation. -v makes pip pass the compiler's own output through as it
    happens: without it a failed build can say nothing at all."""
    # Again, now that torch's CUDA wheels are installed: their header and
    # library folders did not exist when the environment was first made.
    activate()
    try:
        pip(package, options=["-v", "--no-build-isolation"], call=call)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"the native extension {package} did not build (pip exit {error.returncode}): "
            "the compiler's output is above this line in run.log"
        ) from None


def measure(recipe, output=subprocess.check_output):
    """Versions read from the environment itself, and refused if they are
    not the pinned ones: result.json states what ran, not what was asked."""
    lines = output([str(interpreter()), "-c", PROBE]).decode().strip().splitlines()
    found = json.loads(lines[-1])
    wanted = {name: pin(recipe, name, VERSION) for name in VERSION_PINS}
    wrong = [
        f"{name} {found[name]} (pinned {wanted[name]})" for name in VERSION_PINS
        if not (found[name].split("+")[0] + ".").startswith(wanted[name] + ".")
    ]
    if wrong:
        raise RuntimeError(f"the environment is not the pinned one: {', '.join(wrong)}")
    return found


def install(recipe, code="code", call=subprocess.check_call, output=subprocess.check_output,
            which=shutil.which, fetch=download):
    """Build the whole environment and return what it turned out to be.
    The cheap refusals come first: pins, compiler, toolkit."""
    check_pins(recipe)
    os.environ.update(MAX_JOBS="2", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    uv = make_venv(recipe, call, which)
    facts = make_toolkit(recipe, output, fetch)
    facts["uv"] = said(output, [uv, "--version"])
    torch = [f"torch=={pin(recipe, 'torch')}", f"torchvision=={pin(recipe, 'torchvision')}"]
    pip(*torch, options=["--index-url", pin(recipe, "torch_index", URL)], call=call)
    checkout("trellis", "https://github.com/microsoft/TRELLIS.2.git", pin(recipe, code), call)
    pip(
        "pillow", "imageio", "imageio-ffmpeg", "tqdm", "easydict", "opencv-python-headless",
        "trimesh", "matplotlib", "einops", f"transformers=={pin(recipe, 'transformers')}", "tensorboard",
        "pandas", "lpips", "zstandard", "kornia", "timm",
        f"git+https://github.com/EasternJournalist/utils3d.git@{pin(recipe, 'utils3d')}",
        call=call,
    )
    # The prebuilt wheel, by file: its dependencies are already there, and
    # --no-deps leaves pip nothing to resolve, build or replace.
    wheel, digest, pinned = fetch_pinned(recipe, "flash_attn_wheel", Path.cwd() / "wheels", fetch)
    if not pinned:
        print(f"{WHEEL_DIGEST} observed: {digest} (pin it in recipe.ini after this run succeeds)", flush=True)
    pip(str(wheel), options=["--no-deps"], call=call)
    facts["build"] = build_tools(output)
    for package in (
        f"git+https://github.com/NVlabs/nvdiffrast.git@{pin(recipe, 'nvdiffrast')}",
        f"git+https://github.com/JeffreyXiang/nvdiffrec.git@{pin(recipe, 'nvdiffrec')}",
        f"git+https://github.com/JeffreyXiang/CuMesh.git@{pin(recipe, 'cumesh')}",
        f"git+https://github.com/JeffreyXiang/FlexGEMM.git@{pin(recipe, 'flexgemm')}",
        "./trellis/o-voxel",
    ):
        build_native(package, call)
    facts.update(measure(recipe, output))
    facts.update({"interpreter": str(interpreter()), WHEEL_DIGEST: digest, WHEEL_DIGEST + "_pinned": pinned})
    return {"environment": facts}
