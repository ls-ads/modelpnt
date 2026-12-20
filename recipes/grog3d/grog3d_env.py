"""The GROG3D environment, built the way upstream's environment.yml and
install.sh build it, and kept apart from the runtime's own Python.

Upstream makes a conda environment (Python 3.11, torch 2.8.0 from the
cu128 index, xformers, nvcc 12.8, Eigen headers) and then compiles
flash-attn, its vendored CUDA packages and itself against it. No conda
here: pinned_env.py makes the standalone CPython and the virtual
environment with torch held at its pin, trellis_env.py unpacks nvcc, the
CUDA runtime headers and CCCL from NVIDIA's own archives, and this file
adds what is GROG3D's own:

    eigen/     Eigen's headers, which CuMesh's BVH extension includes
    upstream/  grog3d at its pinned commit, installed editable as upstream
               does, with its vendored packages under third_party/

flash-attn 2.8.2 is the newest xformers 0.0.32.post2 accepts, and its
release has no prebuilt wheel for torch 2.8, so it is compiled, as
upstream's install.sh would. It is compiled for the A100's architecture
alone (sm_80), whose code runs on every card of that major generation:
A40, RTX A6000, L40S, RTX 6000 Ada. The recipe's max_cuda_capability
keeps a run off any other generation, and the gpu stage refuses one.

Standard library only, like stages.py. modelpnt copies this file,
pinned_env.py and trellis_env.py next to the entry script.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pinned_env
import stages
import trellis_env

URL_PINS = ("torch_index", "eigen") + trellis_env.TOOLKIT_PINS
VERSION_PINS = pinned_env.BASE_PINS + ("flash_attn", "transformers")
# Not plain versions (0.0.32.post2), but held exactly all the same.
EXACT_PINS = ("xformers",)
# What the native extensions are compiled for: the one major generation
# flash-attn is built for. Change with the recipe's max_cuda_capability.
GENERATION = 8
TORCH_CUDA_ARCH_LIST = "8.0;8.6;8.9"
FLASH_ATTN_CUDA_ARCHS = "80"
# One compile job per this much memory: flash-attn's kernels are the
# largest, and an out-of-memory compiler dies without saying why.
BYTES_PER_JOB = 8 * 2**30
# The vendored packages, in install.sh's order.
VENDORED = ("vggt-omega", "FlexGEMM", "CuMesh", "trellis2_cuda", "nvdiffrast")
# install.sh's own last check, less the nvdiffrast context it makes: that
# needs a card, and the generate stage is the real proof.
IMPORT_CHECK = (
    "import torch, grog3d.utils._grid_crossings_C, grog3d.utils._fps_C, cumesh, flex_gemm, flash_attn, "
    "xformers.ops, nvdiffrast.torch, nvdiffrast.plugin, vggt_omega, trellis2_lite, trellis2_cuda; "
    "import grog3d.inference.pipeline, grog3d.inference.bake; print('grog3d environment OK')"
)
PROBE = pinned_env.probe(("torchvision", "xformers", "flash_attn", "transformers"))
SMI = ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"]


def check_pins(recipe):
    """Every pin the environment needs is there and they agree: the index
    is CUDA 12.8's, and each NVIDIA archive is of that release with its
    published SHA-256. Nothing is fetched before this passes."""
    pinned_env.check_base(recipe, flash_attn=False)
    for name in VERSION_PINS:
        pinned_env.pin(recipe, name, pinned_env.VERSION)
    for name in EXACT_PINS:
        pinned_env.pin(recipe, name)
    for name in URL_PINS:
        pinned_env.pin(recipe, name, pinned_env.URL)
    cuda = pinned_env.pin(recipe, "cuda")
    for name in trellis_env.TOOLKIT_PINS + ("eigen",):
        if pinned_env.digest_pin(recipe, name + "_sha256") is None:
            raise ValueError(f"recipe pin `{name}_sha256` is a published SHA-256, not {stages.UNVERIFIED}")
    for name in trellis_env.TOOLKIT_PINS:
        if f"-{cuda}." not in pinned_env.wheel_name(recipe, name):
            raise ValueError(f"recipe pin `{name}` is not a CUDA {cuda} archive")


def gpu(min_vram_gb, output=subprocess.check_output):
    """The first card from nvidia-smi, refused unless it has the memory and
    is of the generation the native code is compiled for. Asked of
    nvidia-smi, not torch: this runs before the environment exists."""
    try:
        text = output(SMI, timeout=30).decode()
        name, mebibytes, capability = (part.strip() for part in text.splitlines()[0].rsplit(",", 2))
        total = int(mebibytes) * 2**20
        major = int(capability.split(".")[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        raise RuntimeError("this recipe needs a CUDA GPU, and nvidia-smi reported none") from None
    if total < min_vram_gb * 10**9:
        raise RuntimeError(
            f"this recipe needs {min_vram_gb} GB of GPU memory; {name} has {total / 10**9:.1f} GB")
    if major != GENERATION:
        raise RuntimeError(
            f"this recipe's native code is compiled for CUDA compute capability {GENERATION}.x; "
            f"{name} is {capability}")
    return {"name": name, "total_vram_bytes": total, "compute_capability": capability}


def compile_jobs(cpus=None, memory=None):
    """How many compilers run at once: one per CPU, at most one per
    BYTES_PER_JOB of memory, at least one."""
    if cpus is None:
        try:
            cpus = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            cpus = os.cpu_count() or 1
    if memory is None:
        try:
            memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (AttributeError, ValueError, OSError):
            memory = BYTES_PER_JOB
        # sysconf can report the whole host inside a container. Respect
        # the Pod's cgroup limit as well (v2 or v1, if exposed).
        for limit in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
            try:
                memory = min(memory, int(Path(limit).read_text()))
            except (OSError, ValueError):
                pass  # Absent or unlimited ("max").
    return max(1, min(cpus, memory // BYTES_PER_JOB))


def make_eigen(recipe, fetch=pinned_env.download):
    """Eigen's headers, from the pinned release archive, where CuMesh's
    setup.py is told to look."""
    eigen = Path.cwd() / "eigen"
    shutil.rmtree(eigen, ignore_errors=True)
    eigen.mkdir()
    archive, _digest, _pinned = pinned_env.fetch_pinned(recipe, "eigen", Path.cwd() / "archives", fetch)
    trellis_env.unpack(archive, eigen)
    archive.unlink()
    if not (eigen / "Eigen" / "Dense").is_file():
        raise RuntimeError("the Eigen archive has no Eigen/Dense")
    os.environ["EIGEN_INCLUDE_DIR"] = str(eigen)
    return str(eigen)


def activate():
    """What every stage's process needs: the environment as an activated
    one, with the toolkit the extensions were built with."""
    trellis_env.activate()
    eigen = Path.cwd() / "eigen"
    if eigen.is_dir():
        os.environ["EIGEN_INCLUDE_DIR"] = str(eigen)


def build_native(package, call=subprocess.check_call, options=("--no-build-isolation",)):
    pinned_env.build_native(package, call, activate, options)


def measure(recipe, output=subprocess.check_output):
    """Versions read from the environment itself, refused if not the
    pinned ones: result.json states what ran, not what was asked."""
    found = pinned_env.measure(recipe, VERSION_PINS, PROBE, output)
    for name in EXACT_PINS:
        wanted = pinned_env.pin(recipe, name)
        if found[name].split("+")[0] != wanted:
            raise RuntimeError(f"the environment is not the pinned one: {name} {found[name]} (pinned {wanted})")
    return found


def install(recipe, code="code", call=subprocess.check_call, output=subprocess.check_output,
            which=shutil.which, fetch=pinned_env.download):
    """Build the whole environment and return what it turned out to be.
    The cheap refusals come first: pins, compiler, toolkit."""
    check_pins(recipe)
    jobs = compile_jobs()
    os.environ.update(
        MAX_JOBS=str(jobs), NVCC_THREADS="2", TORCH_CUDA_ARCH_LIST=TORCH_CUDA_ARCH_LIST,
        FLASH_ATTN_CUDA_ARCHS=FLASH_ATTN_CUDA_ARCHS,
        # The release has no wheel for torch 2.8: don't ask GitHub for one.
        FLASH_ATTENTION_FORCE_BUILD="TRUE",
    )
    held = ["numpy<2", f"xformers=={pinned_env.pin(recipe, 'xformers')}",
            f"transformers=={pinned_env.pin(recipe, 'transformers')}"]
    uv = pinned_env.make_venv(recipe, call, which, activate, held)
    facts = trellis_env.make_toolkit(recipe, output, fetch)
    facts["eigen"] = make_eigen(recipe, fetch)
    facts["uv"] = pinned_env.said(output, [uv, "--version"])
    facts["compile"] = {"MAX_JOBS": jobs, "TORCH_CUDA_ARCH_LIST": TORCH_CUDA_ARCH_LIST,
                        "FLASH_ATTN_CUDA_ARCHS": FLASH_ATTN_CUDA_ARCHS}
    pinned_env.install_torch(recipe, call)
    # environment.yml's pip list, less pytest, with its extra index.
    pinned_env.pip(
        f"xformers=={pinned_env.pin(recipe, 'xformers')}", "triton",
        f"transformers=={pinned_env.pin(recipe, 'transformers')}", "numpy<2", "scipy", "pillow", "safetensors",
        "trimesh", "einops", "opencv-python-headless", "tqdm", "filelock", "packaging", "psutil",
        options=["--extra-index-url", pinned_env.pin(recipe, "torch_index", pinned_env.URL)], call=call,
    )
    pinned_env.checkout("upstream", "https://github.com/facebookresearch/grog3d.git", pinned_env.pin(recipe, code),
                        call)
    facts["build"] = pinned_env.build_tools(output)
    build_native(f"flash-attn=={pinned_env.pin(recipe, 'flash_attn')}", call)
    for folder in VENDORED:
        # vggt-omega asks for opencv-python, which needs the desktop's GL
        # libraries; the headless build above provides the same cv2.
        extra = ("--no-deps",) if folder == "vggt-omega" else ()
        build_native(f"./upstream/third_party/{folder}", call, ("--no-build-isolation", *extra))
    build_native(["-e", "./upstream"], call)
    facts["import_check"] = pinned_env.said(output, [str(pinned_env.interpreter()), "-c", IMPORT_CHECK])
    if not facts["import_check"].endswith("grog3d environment OK"):
        raise RuntimeError(f"the built environment does not import: {facts['import_check'][-400:]}")
    facts.update(measure(recipe, output))
    facts["interpreter"] = str(pinned_env.interpreter())
    print("grog3d environment:", json.dumps(facts, sort_keys=True), flush=True)
    return {"environment": facts}


def command_path():
    """upstream's own command, as its setup.py installs it."""
    return pinned_env.interpreter().parent / "grog3d"
