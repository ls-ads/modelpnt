"""What the mesh-retopology recipes share: a dense mesh in, a low-poly
mesh out, by an autoregressive model's own command line.

These recipes come after an image-to-3D recipe: their `mesh.glb` is that
recipe's GLB. Each one

    builds its own environment (pinned_env.py) from upstream's documented
    Python and torch, and installs upstream's requirements at one commit;
    puts the weights modelpnt staged where upstream looks for them, in an
    offline Hugging Face cache of the run's own: nothing is downloaded
    from the hub inside the runtime, and no key is there to do it with;
    strips the input to bare geometry, runs upstream's command, and turns
    the OBJ it writes into `retopo.glb`, placed where the input was;
    counts the faces against the model's limit;
    repairs what holds the mesh together and counts its faults before and
    after (mesh_tidy.py).

A recipe's run.py states only what differs: the repository, the cache
layout, the command and the limit.

Standard library only at import, like stages.py; trimesh is the
environment's, imported inside the step that needs it. modelpnt copies
this file next to the entry script of a recipe that names it under
`support`.
"""
import os
from pathlib import Path
import re
import shutil
import subprocess

import batch
import pinned_env
import stages

SOURCE = "mesh.glb"
PRODUCT = "retopo.glb"
RECORD = "retopology.json"
WORK = "retopo-work"
# What upstream code may ask the hub for: `owner/name`, or one of the old
# ids without an owner (`bert-base-uncased`).
ASKED = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?")
DECIMAL = re.compile(r"[0-9]{1,2}(\.[0-9]{1,3})?")


def needs(flash_attn, more=()):
    """The pins a run uses by name. The index and wheel URLs are checked
    by `check`, since a URL is not a plain value."""
    flash = (pinned_env.FLASH_PIN,) if flash_attn else ()
    return ("code", *pinned_env.BASE_PINS, *pinned_env.BUILD_PINS, *flash, *more)


def check(recipe, flash_attn):
    pinned_env.check_base(recipe, flash_attn)
    batch.flag(recipe, "fit_to_input")


def decimal(recipe, name, low, high):
    """A param that is a small decimal number, as the word upstream's
    command line takes."""
    value = recipe["params"].get(name, "")
    if not DECIMAL.fullmatch(value) or not low <= float(value) <= high:
        raise ValueError(f"recipe param `{name}` is a number from {low} to {high}")
    return value


def requirements(listed, skip):
    """Upstream's requirements file, or a copy without the lines `skip`
    names. A name that is not there means the file is not the one the
    recipe was written against, and nothing is guessed."""
    listed = Path(listed)
    if not listed.is_file():
        raise RuntimeError("upstream has no requirements.txt at the pinned commit")
    if not skip:
        return listed, []
    kept, dropped = [], []
    for line in listed.read_text(encoding="utf-8").splitlines():
        name = re.split(r"[\s=<>!~\[;]", line.strip(), maxsplit=1)[0].lower()
        (dropped if name in skip else kept).append(line)
    missing = sorted(set(skip) - {re.split(r"[\s=<>!~\[;]", line.strip(), maxsplit=1)[0].lower() for line in dropped})
    if missing:
        raise RuntimeError(f"upstream's requirements.txt no longer lists {', '.join(missing)}")
    target = Path.cwd() / "requirements-kept.txt"
    target.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return target, dropped


def install(recipe, url, flash_attn, held=(), skip=(), modules=("trimesh", "numpy"),
            call=subprocess.check_call, output=subprocess.check_output, which=shutil.which,
            fetch=pinned_env.download):
    """Build the environment and return what it turned out to be.

    held      pins, besides torch, that later installs are constrained to
    skip      requirement names left out, because they cannot install on
              the pinned Python and inference does not import them
    modules   whose versions are read back for result.json
    """
    pinned_env.check_base(recipe, flash_attn)
    constraints = [f"{name}=={pinned_env.pin(recipe, name, pinned_env.VERSION)}" for name in held]
    revision = batch.commit(recipe, "code")
    uv = pinned_env.make_venv(recipe, call, which, held=constraints)
    facts = {
        "uv": pinned_env.said(output, [uv, "--version"]),
        # mesh2sdf and its like compile from source with the image's gcc.
        "gcc": pinned_env.said(output, ["gcc", "-dumpfullversion", "-dumpversion"]),
    }
    pinned_env.install_torch(recipe, call)
    pinned_env.checkout("upstream", url, revision, call)
    listed, dropped = requirements(Path("upstream") / "requirements.txt", skip)
    facts["build"] = pinned_env.build_tools(output)
    # Some of these compile from source against the torch just installed.
    # Upstream installs them with pip's own build isolation, so that is
    # kept; the compiler's output still reaches the log.
    pinned_env.build_native(("-r", str(listed)), call, options=())
    pinned = pinned_env.BASE_PINS
    probed = ("torchvision", *modules)
    if flash_attn:
        facts.update(pinned_env.install_flash_attn(recipe, call, fetch))
        pinned, probed = pinned + (pinned_env.FLASH_PIN,), ("flash_attn", *probed)
    facts.update(pinned_env.measure(recipe, pinned, pinned_env.probe(probed), output))
    facts.update({"interpreter": str(pinned_env.interpreter()), "requirements_skipped": dropped})
    return {"environment": facts}


def cache_folder(asked, revision):
    """Where the hub's cache keeps `asked` at one commit. The folder is
    named after the id exactly as upstream's code spells it."""
    if not ASKED.fullmatch(asked) or not batch.COMMIT.fullmatch(revision):
        raise ValueError("a snapshot is a Hugging Face repository at one full commit")
    return batch.hub() / ("models--" + asked.replace("/", "--")) / "snapshots" / revision


def seed(recipe, inputs, layout):
    """Put the staged files into the run's own cache as the pinned
    snapshots. `layout` maps an input to (the id upstream asks the hub
    for, the file's name there). Each file is first checked, byte for
    byte, against its [fetch] pin: what modelpnt staged by."""
    stages.check_fetched(recipe, inputs, needed=tuple(layout))
    pinned = {item["input"]: item for item in recipe["fetch"]}
    placed = {}
    for name, (asked, filename) in layout.items():
        revision = pinned[name]["revision"]
        folder = cache_folder(asked, revision)
        if not batch.inside(filename):
            raise ValueError(f"unexpected file name {filename}")
        (folder / filename).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(inputs) / name, folder / filename)
        # Upstream asks without a revision; offline that resolves through
        # refs/main, and the pinned snapshot is the only one there is.
        refs = folder.parent.parent / "refs"
        refs.mkdir(parents=True, exist_ok=True)
        (refs / "main").write_text(revision, encoding="utf-8")
        placed[asked] = revision
    return {"cache": placed}


def corners(mesh):
    return [[float(value) for value in corner] for corner in mesh.bounds]


def bare_mesh(source, target, trimesh=None):
    """The input as one mesh of vertices and faces and nothing else, in a
    format every upstream reads. A GLB loads as a scene with materials;
    upstream's loaders expect a single mesh."""
    if trimesh is None:
        import trimesh
    mesh = trimesh.load(str(source), force="mesh")
    if not len(mesh.faces):
        raise ValueError(f"{Path(source).name} holds no triangles")
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False).export(str(target))
    return {"vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces)), "bounds": corners(mesh)}


def placement(found, wanted):
    """How to put a box where another is without changing its shape:
    (the found box's centre, one scale for all three axes, the wanted
    box's centre). Upstream normalises its input, so its output comes
    back unit-sized at the origin."""
    extent = max(high - low for low, high in zip(*found))
    if extent <= 0:
        raise ValueError("the output mesh has no size")
    scale = max(high - low for low, high in zip(*wanted)) / extent
    return ([(low + high) / 2 for low, high in zip(*found)], scale,
            [(low + high) / 2 for low, high in zip(*wanted)])


def face_limit(faces, limit, hard):
    """The face count against the model's limit. A count over a `hard`
    limit cannot be the model's own output and is refused."""
    if faces is None:
        return {"limit": limit, "hard": hard, "skipped": "the geometry was not read"}
    if hard and faces > limit:
        raise ValueError(f"the output has {faces} faces; the model's limit is {limit}")
    return {"limit": limit, "hard": hard, "faces": faces, "within": faces <= limit}


def collect(made, target, limit, hard, wanted, fit, trimesh=None):
    """Upstream's OBJ as the product GLB: geometry only, counted, and
    placed over the input when `fit` says so."""
    if trimesh is None:
        import trimesh
    mesh = trimesh.load(str(made), force="mesh", process=False)
    faces = int(len(mesh.faces))
    if not faces:
        raise RuntimeError("upstream wrote a mesh with no faces")
    facts = {"vertices": int(len(mesh.vertices)), "faces": faces, "face_limit": face_limit(faces, limit, hard),
             "upstream_bounds": corners(mesh), "fit_to_input": bool(fit)}
    if fit:
        centre, scale, home = placement(corners(mesh), wanted)
        mesh.apply_translation([-value for value in centre])
        mesh.apply_scale(scale)
        mesh.apply_translation(home)
        facts["placement"] = {"scale": scale, "moved_from": centre, "moved_to": home}
    facts["bounds"] = corners(mesh)
    # numpy is the environment's, like trimesh: imported where it is used.
    import mesh_tidy
    vertices, faces, facts["cleanup"] = mesh_tidy.tidy(mesh.vertices, mesh.faces)
    if not len(faces):
        raise RuntimeError("upstream wrote no triangle with any area")
    trimesh.Trimesh(vertices=vertices, faces=faces, process=False).export(str(target))
    return facts


def generate(run, inputs, words, pattern, limit, hard, trimesh=None):
    """The generate stage. `words(source, folder)` is upstream's command
    for one mesh file and an output folder; `pattern` finds the one OBJ
    it writes there."""
    recipe = run.recipe
    source = (Path(inputs) / SOURCE).resolve()
    # A truncated upload is found here, not after the model has loaded.
    if not stages.glb_header(source):
        raise ValueError(f"{SOURCE} is not a complete GLB file")
    work = Path(WORK).resolve()
    shutil.rmtree(work, ignore_errors=True)
    (work / "out").mkdir(parents=True)
    before = bare_mesh(source, work / "in" / "mesh.obj", trimesh)
    command = words(work / "in" / "mesh.obj", work / "out")

    def gather():
        after = collect(batch.only(work / "out", pattern), run.path(PRODUCT), limit, hard, before["bounds"],
                        batch.flag(recipe, "fit_to_input"), trimesh)
        # The command as upstream documents it: this runtime's interpreter
        # is left out and its folders are named, not spelt.
        names = {str(work / "in" / "mesh.obj"): "MESH", str(work / "out"): "OUT"}
        stages.write_json(run.path(RECORD), {"input": before, "output": after, "arguments": [
            names.get(str(word), Path(word).name if Path(word).is_absolute() else str(word))
            for word in command[1:]]})

    return batch.upstream_command(run, command, gather)


class Script(batch.Script):
    """A retopology recipe's entry script: batch.Script on the recipe's
    own environment, with the face limit in the validation."""

    def __init__(self, file, doc, bodies, needs, check, limit, hard):
        super().__init__(file, doc, bodies, product=PRODUCT, needs=needs, check=check,
                         extra=lambda recipe: {"textured": False, "max_faces": limit, "max_faces_is_hard": hard},
                         python=pinned_env.python_for)
        self.limit, self.hard = limit, hard

    def validate(self, run, _inputs=None):
        report = stages.validate_glb(run.path(self.product))
        report["face_limit"] = face_limit(report["geometry"].get("faces"), self.limit, self.hard)
        # What the cleanup found in upstream's mesh and left in the product.
        record = Path(run.path(RECORD))
        if record.is_file():
            report["cleanup"] = stages.read_json(record).get("output", {}).get("cleanup")
        return report

    def main(self, argv=None):
        # Every hub file this run uses was staged as an input. From the
        # first stage on, anything upstream reaches for beyond them fails
        # instead of arriving unpinned.
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        # Once install has made the environment, every stage runs in it
        # as an activated one, as upstream's commands expect.
        pinned_env.activate()
        return super().main(argv)
