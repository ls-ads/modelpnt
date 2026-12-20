"""What the rigging and motion recipes share: a prompt read from a file,
body-model files only the person may supply, and a check that what came
out is a rig or a motion and not just a file of the right name.

Standard library only at import, like stages.py and batch.py, which this
builds on without changing either. modelpnt copies this file next to the
entry script of a recipe that names it under `support`.
"""
import json
import math
from pathlib import Path
import shutil
import struct

import batch
import stages

PROMPT_LIMIT = 400
SMPL_TERMS = (
    "register and download it yourself from the Max Planck site (smpl.is.tue.mpg.de, "
    "smpl-x.is.tue.mpg.de), then stage it as this input. Its licence is non-commercial and forbids "
    "passing the file on, so modelpnt never downloads it, never copies it into an output and never fetches it for you"
)


def read_prompt(path):
    """The one line of text a text-to-motion run is asked for.

    It arrives as a small input file the caller stages, so it is hashed
    into the run's key like any input and written nowhere else: not the
    ledger, not result.json, not a command line that a process list
    shows. `#` is refused because upstream's prompt files use it to
    separate the text from a length."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ValueError("prompt.txt must be UTF-8 text") from None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError("prompt.txt holds exactly one line: one motion per run")
    prompt = lines[0]
    if len(prompt) > PROMPT_LIMIT or "#" in prompt or not prompt.isprintable():
        raise ValueError(f"the prompt is one printable line of at most {PROMPT_LIMIT} characters without `#`")
    return prompt


def missing_licensed(recipe, inputs, licensed):
    """Refuse, in words that say what to do, when a file only the person
    may obtain is not among the inputs. `licensed` maps input names to
    what each is."""
    absent = [name for name in licensed if not (Path(inputs) / name).is_file()]
    if absent:
        listed = "; ".join(f"{name} ({licensed[name]})" for name in absent)
        raise FileNotFoundError(
            f"recipe {recipe['name']} needs your own licensed copy of: {listed}. For each, {SMPL_TERMS}")


def run_commands(commands, cwd):
    """Upstream's commands, one after another, as (label, words) or
    (label, words, product). The peak is the highest any of them reached;
    each is timed under its label.

    A `product` is the file that command must leave behind. Upstream's
    shell wrappers end with `echo done` and exit 0 whatever their Python
    did, so the exit code proves nothing: the first command whose product
    is missing is the failure, named here, and nothing after it runs."""
    peak, timings, source = None, {}, ""
    for label, words, *product in commands:
        for path in product:
            Path(path).unlink(missing_ok=True)
        facts = batch.run_measured(words, cwd=str(cwd))
        timings[f"{label}_s"] = facts["timings"]["command_s"]
        source = facts["peak_vram_source"]
        if facts["peak_vram_bytes"] is not None:
            peak = facts["peak_vram_bytes"] if peak is None else max(peak, facts["peak_vram_bytes"])
        for path in product:
            if not Path(path).is_file() or not Path(path).stat().st_size:
                raise RuntimeError(
                    f"upstream's `{label}` step ended without writing {Path(path).name}: "
                    "its own error is the last traceback above this line in the log")
    return {"peak_vram_bytes": peak, "peak_vram_source": source, "timings": timings, "gpu": batch.gpu_name()}


def keep(source, run, name):
    """Copy upstream's product into the output folder under its name."""
    target = run.path(name)
    shutil.copyfile(source, target)
    return target


def report(run, value):
    """validation.json, written by the stage that made the product, on
    the environment that can read it."""
    stages.write_json(run.path("validation.json"), value)
    return value


# --- what a rig is -------------------------------------------------------

def gltf_document(path):
    """The JSON chunk of a binary glTF file."""
    if not stages.glb_header(path):
        raise ValueError("the output is not a complete GLB file")
    with Path(path).open("rb") as source:
        source.seek(12)
        length, kind = struct.unpack("<I4s", source.read(8))
        if kind != b"JSON":
            raise ValueError("the GLB does not start with a JSON chunk")
        return json.loads(source.read(length))


def validate_rig(path):
    """A rig has joints, and a mesh bound to them with weights. Read back
    from the GLB's own description; the weight values are not opened."""
    document = gltf_document(path)
    skins = document.get("skins") or []
    joints = max((len(skin.get("joints", [])) for skin in skins), default=0)
    skinned = [
        primitive for mesh in document.get("meshes", []) for primitive in mesh.get("primitives", [])
        if {"JOINTS_0", "WEIGHTS_0"} <= set(primitive.get("attributes", {}))
    ]
    if not joints:
        raise ValueError("the output GLB has no skin with joints: it is not a rig")
    if not skinned:
        raise ValueError("the output GLB has joints but no mesh with JOINTS_0 and WEIGHTS_0: nothing is skinned")
    accessors = document.get("accessors", [])
    vertices = sum(accessors[p["attributes"]["WEIGHTS_0"]].get("count", 0) for p in skinned)
    if not vertices:
        raise ValueError("the output GLB's skin weights are empty")
    return {"file": Path(path).name, "bytes": Path(path).stat().st_size, "header_ok": True,
            "rig": {"skins": len(skins), "joints": joints, "skinned_primitives": len(skinned),
                    "weighted_vertices": vertices,
                    "note": "counts from the GLB's JSON chunk; weight values were not read"}}


# --- what a motion is ----------------------------------------------------

def validate_bvh(path):
    """A BVH motion: a skeleton, the frame count it claims, and a finite
    number for every channel of every frame."""
    words = Path(path).read_text(encoding="utf-8", errors="replace").split()
    if not words or words[0] != "HIERARCHY" or "MOTION" not in words:
        raise ValueError("the output is not a BVH file")
    split = words.index("MOTION")
    head, tail = words[:split], words[split + 1:]
    joints = head.count("ROOT") + head.count("JOINT")
    channels = sum(int(head[i + 1]) for i, word in enumerate(head) if word == "CHANNELS")
    if tail[:1] != ["Frames:"] or tail[2:4] != ["Frame", "Time:"]:
        raise ValueError("the BVH motion block does not state its frames and frame time")
    frames, frame_time = int(tail[1]), float(tail[4])
    values = [float(word) for word in tail[5:]]
    if not joints or not channels or frames < 1 or not frame_time > 0:
        raise ValueError("the BVH has no joints, no channels or no frames")
    if len(values) != frames * channels:
        raise ValueError(f"the BVH claims {frames} frames of {channels} channels and holds {len(values)} values")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("the BVH holds a value that is not a finite number")
    return {"file": Path(path).name, "bytes": Path(path).stat().st_size,
            "motion": {"format": "bvh", "frames": frames, "joints": joints, "channels": channels,
                       "frame_time_s": frame_time, "finite": True}}


def validate_arrays(path, arrays, joints):
    """A motion given as arrays whose first axis is time, as [(name,
    shape, all finite)]: the stage that can load the file measures them."""
    if not arrays:
        raise ValueError("the output holds no motion arrays")
    frames = {shape[0] for _name, shape, _finite in arrays if shape}
    if len(frames) != 1 or min(frames) < 1:
        raise ValueError(f"the motion's arrays do not agree on a frame count: {sorted(frames)}")
    wrong = [name for name, _shape, finite in arrays if not finite]
    if wrong:
        raise ValueError(f"the motion holds values that are not finite numbers in {', '.join(wrong)}")
    if joints < 1:
        raise ValueError("the motion has no joints")
    return {"file": Path(path).name, "bytes": Path(path).stat().st_size,
            "motion": {"format": Path(path).suffix.lstrip("."), "frames": frames.pop(), "joints": joints,
                       "finite": True, "arrays": {name: list(shape) for name, shape, _finite in arrays}}}


def validate_fbx(path):
    """An FBX file by its header only. Nothing here can open one: the
    frame and joint counts are not checked, and the report says so."""
    with Path(path).open("rb") as source:
        head = source.read(23)
    binary = head.startswith(b"Kaydara FBX Binary  \x00")
    if not binary and not head.lstrip().startswith(b"; FBX"):
        raise ValueError("the output is not an FBX file")
    size = Path(path).stat().st_size
    if size < 1024:
        raise ValueError("the output FBX is too small to hold an animation")
    return {"file": Path(path).name, "bytes": size,
            "motion": {"format": "fbx", "binary": binary,
                       "not_checked": "frame count, joint count and finite values: no FBX reader is used"}}


class Script(batch.Script):
    """A rigging or motion recipe's entry script. It is batch.Script for a
    product that is not a mesh to preview, plus two things:

    licensed     input name -> what it is, for files only the person may
                 obtain; a run without one stops with how to get it
    validation   whatever the generate stage wrote to validation.json is
                 repeated in result.json
    """

    def __init__(self, file, doc, bodies, product, needs, check=None, extra=None, python=None, licensed=None,
                 many=None, warm=None):
        self.licensed = dict(licensed or {})
        self.more = extra
        self.run = None
        super().__init__(file, doc, bodies, product, needs, mesh=False, check=check, extra=self.facts,
                         python=python, many=many, warm=warm)

    def facts(self, recipe):
        found = dict(self.more(recipe)) if self.more else {}
        if self.licensed:
            found["licensed_inputs"] = sorted(self.licensed)
        validation = stages.read_json(self.run.path("validation.json")) if self.run else None
        if validation:
            found["validation"] = validation
        return found

    def orchestrate(self, run, inputs, child=None):
        missing_licensed(run.recipe, inputs, self.licensed)
        self.run = run
        return super().orchestrate(run, inputs, child)
