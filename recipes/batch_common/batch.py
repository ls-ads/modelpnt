"""What one image-to-3D entry script does the same way as the next: read
its pins and choices from the recipe, refuse to start while a pin it needs
is unverified, check out upstream at one commit, put pinned weights where
upstream will look for them, run upstream's own command, and order the
stages. A recipe's run.py states only what differs.

Standard library only at import, like stages.py. modelpnt copies both
files next to a recipe's entry script.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time

import stages

PLAIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,99}")
REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
COMMIT = re.compile(r"[0-9a-f]{40}")
CHILD_STAGES = ("gpu", "install", "weights", "generate")
# Children too when a recipe builds its own Python environment: reading
# the product back needs that environment's libraries.
READING_STAGES = ("validate", "preview")


def pin(recipe, name):
    """A pin from the recipe, refused unless it is the plain commit, tag,
    version or repository it should be: it goes into a command line."""
    value = recipe["pins"].get(name, "")
    if stages.UNVERIFIED in value or not PLAIN.fullmatch(value):
        raise ValueError(f"recipe pin `{name}` is missing or not a plain value")
    return value


def commit(recipe, name):
    value = pin(recipe, name)
    if not COMMIT.fullmatch(value):
        raise ValueError(f"recipe pin `{name}` is one full commit, 40 lower-case hex digits")
    return value


def waiting_pins(recipe, names):
    """The pins among `names` nobody has verified yet, or that are absent."""
    pins = recipe["pins"]
    return sorted(name for name in names if pins.get(name, stages.UNVERIFIED).startswith(stages.UNVERIFIED))


def require_pins(recipe, names):
    """Refuse to start while a pin this run needs still begins with
    UNVERIFIED. Nothing is installed, fetched or written before this."""
    waiting = waiting_pins(recipe, names)
    if waiting:
        raise PermissionError(
            f"recipe {recipe['name']} cannot start: {', '.join(waiting)} in [pins] still "
            f"{'begins' if len(waiting) == 1 else 'begin'} with {stages.UNVERIFIED}. "
            "Pin each to what was checked upstream, then run again"
        )
    for name in names:
        pin(recipe, name)


def not_implemented(recipe, why):
    """A recipe whose inference path has not been written says so, rather
    than running something that only looks like upstream."""
    raise NotImplementedError(f"recipe {recipe['name']} is not implemented: {why}")


def check_territory(recipe, where):
    """Accepting a licence's restrictions does not move anyone out of a
    territory it excludes, and nothing here can check where anyone is."""
    if recipe["output_use"] == "releasable" or not recipe.get("restriction"):
        raise PermissionError(f"recipe {recipe['name']} is under a restricted licence: the recipe must say how")
    if recipe["params"].get("eligible_territory") != "confirmed":
        raise PermissionError(
            f"set eligible_territory = confirmed in the recipe only if you and the runtime are outside {where}"
        )


def number(recipe, name, low, high):
    value = int(recipe["params"][name])
    if not low <= value <= high:
        raise ValueError(f"recipe param `{name}` is {low} to {high}")
    return value


def choice(recipe, name, allowed):
    value = recipe["params"].get(name, allowed[0])
    if value not in allowed:
        raise ValueError(f"recipe param `{name}` is one of {', '.join(allowed)}")
    return value


def flag(recipe, name):
    return choice(recipe, name, ("false", "true")) == "true"


def revisions(recipe):
    """Every revision the run used, for result.json."""
    found = {recipe["checkpoint"]: recipe["revision"]}
    found.update({k: v for k, v in recipe["pins"].items() if stages.UNVERIFIED not in v})
    return found


def settings_key(recipe):
    material = json.dumps([revisions(recipe), recipe["params"]], sort_keys=True)
    return hashlib.sha256(material.encode()).hexdigest()


def run_key(recipe, inputs, known=None):
    """What a finished generate stage is finished for: these input files,
    these pins, these settings. Change any and it runs again. `known` holds
    digests a session's preparation already took of files every job shares
    (tens of GB of weights), so a job hashes only its own inputs."""
    known = known or {}
    missing = [name for name in recipe["inputs"] if not (inputs / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing inputs: {', '.join(missing)}")
    files = [known.get(name) or stages.sha256(inputs / name) for name in recipe["inputs"]]
    return hashlib.sha256(json.dumps([files, settings_key(recipe)]).encode()).hexdigest()


def check_capability(torch, minimum):
    """Upstream's native code is built for a CUDA compute capability; a
    card below it fails late and obscurely, so it is refused here."""
    found = tuple(torch.cuda.get_device_capability(0))
    if found < tuple(minimum):
        need = ".".join(str(part) for part in minimum)
        have = ".".join(str(part) for part in found)
        raise RuntimeError(f"this recipe needs CUDA compute capability {need}; this card has {have}")
    return list(found)


def stage_gpu(run, min_vram_gb=None, min_capability=None):
    import torch

    report = stages.check_gpu(min_vram_gb or run.recipe["min_vram_gb"], torch)
    if min_capability:
        report["compute_capability"] = check_capability(torch, min_capability)
    report["environment"] = stages.environment_report()
    return report


def checkout(folder, url, revision, call=subprocess.check_call):
    """Upstream's code at one commit, with its submodules."""
    if not COMMIT.fullmatch(revision):
        raise ValueError("code is checked out at one full commit")
    if not Path(folder, ".git").is_dir():
        call(["git", "init", str(folder)])
    git = ["git", "-C", str(folder)]
    call(git + ["fetch", "--depth=1", url, revision])
    call(git + ["checkout", "--detach", revision])
    call(git + ["submodule", "update", "--init", "--recursive"])


def pip(*packages, options=(), cwd=None, call=subprocess.check_call):
    call([sys.executable, "-m", "pip", "install", "--no-input", *options, *packages], cwd=cwd)


def install_upstream(folder, package=False, call=subprocess.check_call):
    """Upstream's own dependency list at the pinned commit, and the package
    itself when its command line is an installed one. Which of the two a
    repository has was not read: a checkout with neither is an error."""
    folder = Path(folder)
    done = []
    if (folder / "requirements.txt").is_file():
        pip("-r", "requirements.txt", cwd=str(folder), call=call)
        done.append("requirements.txt")
    if package or not done:
        if not any((folder / name).is_file() for name in ("pyproject.toml", "setup.py")):
            raise RuntimeError("upstream has no requirements.txt, pyproject.toml or setup.py at the pinned commit")
        pip(".", cwd=str(folder), call=call)
        done.append("package")
    return {"installed": done}


def hub():
    """This run's own Hugging Face cache, so what is in it is what was put."""
    return Path.cwd() / "hf" / "hub"


def snapshot_folder(repo, revision):
    if not REPOSITORY.fullmatch(repo) or not COMMIT.fullmatch(revision):
        raise ValueError("a snapshot is a Hugging Face repository at one full commit")
    return hub() / ("models--" + repo.replace("/", "--")) / "snapshots" / revision


def point_main(repo, revision):
    """Upstream code asks for a repository without a revision. With the
    hub offline that resolves through refs/main, which is pointed at the
    pinned commit: the pinned snapshot is the only one there is."""
    refs = snapshot_folder(repo, revision).parent.parent / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(revision, encoding="utf-8")


def fetch_snapshot(repo, revision, patterns=None, download=None):
    """Public weights at one commit, fetched without any token."""
    if download is None:
        from huggingface_hub import snapshot_download as download
    snapshot_folder(repo, revision)
    path = download(repo, revision=revision, token=False, allow_patterns=patterns, cache_dir=str(hub()))
    point_main(repo, revision)
    return str(path)


def seed_files(repo, revision, files):
    """Put the person's own approved copy of a gated repository's files
    into the cache as the pinned snapshot. `files` maps names to paths."""
    folder = snapshot_folder(repo, revision)
    for name, source in files.items():
        target = folder / name
        if not inside(name):
            raise ValueError(f"unexpected file name {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    point_main(repo, revision)
    return folder


def inside(name):
    """A plain relative path, on this system or the one that wrote it."""
    parts = name.replace("\\", "/").split("/")
    return ":" not in name and all(part and part not in (".", "..") for part in parts)


def seed_archive(repo, revision, archive):
    """The same from one tar of the person's approved snapshot: a gated
    repository's file list is not something a recipe can know. Only plain
    files and folders inside the snapshot are accepted."""
    folder = snapshot_folder(repo, revision)
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    with tarfile.open(archive) as source:
        for member in source:
            if member.isdir():
                continue
            # `tar -cf x.tar .` writes every name with a leading "./".
            name = member.name.removeprefix("./")
            if not member.isfile() or not inside(name):
                raise ValueError(f"the archive for {repo} holds something other than a plain file: {member.name}")
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as data, target.open("wb") as out:
                shutil.copyfileobj(data, out)
            count += 1
    if not count:
        raise ValueError(f"the archive for {repo} is empty")
    point_main(repo, revision)
    return {"repository": repo, "revision": revision, "files": count, "archive_sha256": stages.sha256(archive)}


def nvidia_used_bytes():
    """Memory in use on the first card now, or None where nothing can say."""
    try:
        text = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, timeout=10)
        return int(text.splitlines()[0]) * 2**20
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def run_measured(command, cwd=None, sample=nvidia_used_bytes, interval=1.0, clock=time.perf_counter):
    """Run upstream's command to the end, timing it. The work happens in
    another process, so its peak memory is the highest the card reported
    while it ran: the whole card, sampled, not an allocator's own count."""
    started, peak = clock(), None
    process = subprocess.Popen(command, cwd=cwd)
    while True:
        used = sample()
        if used is not None:
            peak = used if peak is None else max(peak, used)
        try:
            code = process.wait(timeout=interval)
            break
        except subprocess.TimeoutExpired:
            continue
    if code:
        raise RuntimeError(f"upstream's command ended with exit code {code}")
    return {"peak_vram_bytes": peak, "peak_vram_source": "nvidia-smi samples of the whole card",
            "timings": {"command_s": round(clock() - started, 3)}}


def gpu_name():
    try:
        import torch
        return torch.cuda.get_device_name(0)
    except Exception:  # the name is a fact for the record, never a reason to fail
        return ""


def only(folder, pattern):
    """The one file upstream wrote that matches. None or several means the
    command did not do what the recipe expects, and nothing is guessed."""
    found = sorted(path for path in Path(folder).rglob(pattern) if path.is_file())
    if len(found) != 1:
        raise RuntimeError(f"expected one {pattern} under {Path(folder).name}, found {len(found)}")
    return found[0]


def only_new(folder, pattern, before):
    """The one matching file that was not there before the command ran,
    for a command that chooses its own output path."""
    found = sorted(path for path in Path(folder).rglob(pattern) if path.is_file() and path not in before)
    if len(found) != 1:
        raise RuntimeError(f"expected one new {pattern} under {Path(folder).name}, found {len(found)}")
    return found[0]


def matching(folder, pattern):
    return {path for path in Path(folder).rglob(pattern) if path.is_file()}


def pack(folder, target):
    """Everything upstream wrote under `folder`, as one tar in a fixed
    order, for an output whose file layout the recipe does not know."""
    folder = Path(folder)
    files = sorted(path for path in folder.rglob("*") if path.is_file())
    if not files:
        raise RuntimeError(f"upstream wrote nothing under {folder.name}")
    with tarfile.open(target, "w") as archive:
        for path in files:
            archive.add(path, arcname=path.relative_to(folder).as_posix(), recursive=False)
    return {"packed": {path.relative_to(folder).as_posix(): path.stat().st_size for path in files}}


def git_blob(path):
    """A file's Git blob id, as Hugging Face lists it for a small file."""
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def check_cutout(path, alpha_only):
    """The source image, refused unless it is a PNG, and with no
    background model a transparent cutout with an opaque subject."""
    from PIL import Image

    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError(f"{Path(path).name} must be a PNG")
        if alpha_only and (image.mode != "RGBA" or image.getchannel("A").getextrema() != (0, 255)):
            raise ValueError("background = alpha-only needs a transparent cutout with an opaque subject")


def upstream_command(run, command, collect, folder="upstream"):
    """The generate stage of a recipe that runs upstream's own command
    line: run it in the checkout, then `collect` its product."""
    facts = run_measured(command, cwd=str(Path(folder).resolve()))
    facts.update(collect() or {})
    facts["gpu"] = gpu_name()
    return facts


class Script:
    """One recipe's entry script: its stage bodies and what it needs.

    bodies       stage name -> function(run, inputs) returning facts
    product      the file the generate stage writes
    needs        function(recipe) -> names of the pins this run uses
    mesh         whether the product is a GLB to validate and preview
    check        function(recipe), run before anything else, to refuse
    extra        function(recipe) -> more fields for result.json
    local        the upstream checkout's folder under the work folder
    python       function(stage) -> the interpreter that stage runs on,
                 for a recipe whose install stage builds its own
                 environment; without it every stage runs on this one
    many         function(script, run, inputs, child) for a recipe with a
                 many-items form (many.py): it returns that run's result,
                 or None when the run is the single form
    warm         function(run, inputs) -> facts, run last by `--prepare` on
                 a RunPod session, to load what the recipe can keep loaded
                 for every job (a model server); without it a session keeps
                 the environment and the weights ready, and each job loads
                 the model itself
    """

    revisions = staticmethod(revisions)

    def __init__(self, file, doc, bodies, product, needs, mesh=True, check=None, extra=None, local="upstream",
                 python=None, many=None, warm=None):
        self.file, self.doc, self.bodies, self.product = Path(file).resolve(), doc, dict(bodies), product
        self.needs, self.mesh, self.check, self.extra, self.local = needs, mesh, check, extra, local
        self.python, self.many, self.warm = python, many, warm
        if python and mesh:
            self.bodies.update(validate=self.validate, preview=self.preview)
        self.stages = tuple(name for name in CHILD_STAGES + READING_STAGES if name in self.bodies)

    def frames(self, run):
        return [(run.path(f"preview-{angle:03d}.png"), angle) for angle in (30, 210)]

    def validate(self, run, _inputs=None):
        return stages.validate_glb(run.path(self.product))

    def preview(self, run, _inputs=None):
        return stages.render_preview(run.path(self.product), self.frames(run))

    def parse_args(self, argv=None):
        parser = argparse.ArgumentParser(description=self.doc.strip().splitlines()[0])
        parser.add_argument("--stage", choices=self.stages, help="run one stage's body in this process")
        parser.add_argument("--prepare", action="store_true",
                            help="a RunPod session's preparation: everything before generate, once")
        return parser.parse_args(argv)

    def refuse(self, recipe):
        """Every reason not to start, before anything is written."""
        if self.check:
            self.check(recipe)
        require_pins(recipe, self.needs(recipe))

    def child(self, stage):
        """Run a stage's body in a fresh interpreter and read back its facts."""
        python = self.python(stage) if self.python else sys.executable
        subprocess.check_call([python, str(self.file), "--stage", stage])
        return stages.read_json(Path(f"{stage}.info.json")) or {}

    def prepare(self, run, child):
        """Everything before generate: the card, the install, the weights.
        Returns what the gpu stage found. A job on a RunPod session finds
        all of it done once by the session's preparation, on this Pod."""
        recipe = run.recipe
        prepared = session_prepared(run.job)
        if prepared:
            return dict(prepared.get("gpu") or {}, note="checked once by the session's preparation")
        gpu = child("gpu")
        work = Path.cwd()
        local = [work / self.local]
        if self.python:
            # The environment is the install's product as much as the checkout.
            local.append(Path(self.python("generate")))
        run.stage("install", lambda: child("install"), local=local, key=settings_key(recipe), shared=True)
        if "weights" in self.bodies:
            run.stage("weights", lambda: child("weights"), local=[work / "hf"], key=settings_key(recipe))
        return gpu

    def orchestrate(self, run, inputs, child=None):
        child = child or self.child
        if self.many:
            result = self.many(self, run, inputs, child)
            if result is not None:
                return result
        recipe = run.recipe
        product = run.name(self.product)
        key = run_key(recipe, inputs, (session_prepared(run.job) or {}).get("digests"))
        gpu = {}
        # A fresh runtime that restored a finished product needs no GPU
        # stack to validate and preview it.
        if not run.proven("generate", key):
            gpu = self.prepare(run, child)
        made = run.stage("generate", lambda: child("generate"), outputs=[product], key=key)
        facts = {
            "gpu": gpu or {"name": made.get("gpu", ""), "note": "generate was restored, not rerun, on this runtime"},
            "peak_vram_bytes": made.get("peak_vram_bytes"),
            "peak_vram_source": made.get("peak_vram_source", "torch.cuda.max_memory_allocated"),
            "generate_timings": made.get("timings", {}),
        }
        environment = run.recorded("install").get("environment")
        if environment:
            facts["environment"] = environment
        if "packed" in made:
            facts["packed"] = made["packed"]
        if self.mesh:
            report_name = run.name("validation.json")

            def validate():
                report = child("validate") if self.python else self.validate(run)
                stages.write_json(run.out / report_name, report)
                return report

            facts["validation"] = run.stage("validate", validate, outputs=[report_name], key=key)
            draw = (lambda: child("preview")) if self.python else (lambda: self.preview(run))
            facts["preview"] = run.stage("preview", draw, key=key)
        if self.extra:
            facts.update(self.extra(recipe))
        return run.result(revisions(recipe), facts)

    def main(self, argv=None):
        args = self.parse_args(argv)
        job, out, inputs = stages.load_job()
        self.refuse(job["recipe"])
        os.environ.update(HF_HOME=str(Path.cwd() / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                          PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        if args.stage == "generate":
            # Everything pinned is in the cache by now. Anything upstream
            # reaches for beyond it fails instead of arriving unpinned.
            os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        run = stages.Run(job, out)
        if args.prepare:
            prepared = self.session_prepare(run, inputs)
            print(json.dumps({"prepared": run.name(PREPARED)}))
            return 0 if prepared else 1
        if args.stage:
            stages.write_json(Path(f"{args.stage}.info.json"), self.bodies[args.stage](run, inputs))
            return 0
        result = self.orchestrate(run, inputs)
        print(json.dumps({"result": run.name("result.json"), "outputs": sorted(result["outputs"])}))
        # Only a run of many items says how it went as a whole, and it
        # fails only when no item finished.
        return 1 if result.get("result") == "failed" else 0


    def session_prepare(self, run, inputs, child=None):
        """A RunPod session's preparation, once, before any job: the card,
        the install and the weights stages as a run has them, the digests of
        the files every job shares, and whatever `warm` loads. Writes
        prepared.json, which every job on the session reads."""
        child = child or self.child
        self.refuse(run.recipe)
        started = time.perf_counter()
        gpu = self.prepare(run, child)
        stages_s = round(time.perf_counter() - started, 1)
        shared = [name for name in run.recipe["inputs"] if (inputs / name).is_file()]
        # Hashed side by side: hashlib lets go of the interpreter lock, and
        # tens of GB one file after another is most of a minute.
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=max(1, min(8, len(shared)))) as pool:
            digests = dict(zip(shared, pool.map(lambda name: stages.sha256(inputs / name), shared)))
        serving = self.warm(run, inputs) if self.warm else None
        prepared = {"gpu": gpu, "digests": digests, "stages_s": stages_s, "serving": serving,
                    # How long each stage took here, or that it was proven.
                    "stages": {name: stages.stage_summary(run.stages[name]) for name in ("install", "weights")
                               if name in run.stages}}
        stages.write_json(run.out / PREPARED, prepared)
        return prepared


# A RunPod session's preparation, read by every job on it.
PREPARED = "prepared.json"


def session_prepared(job):
    """What the session this job runs on prepared, or None for a run of
    its own. Only a file in the session's own folder counts."""
    folder = job.get("session_dir")
    if not folder:
        return None
    return stages.read_json(Path(folder) / "prepare" / "out" / PREPARED)


class Stub:
    """A recipe that is complete as a description and has no inference
    path yet. It refuses, whatever is pinned, and writes nothing."""

    stages = ()

    def __init__(self, doc, why):
        self.doc, self.why = doc, why

    def parse_args(self, argv=None):
        return argparse.ArgumentParser(description=self.doc.strip().splitlines()[0]).parse_args(argv)

    def main(self, argv=None):
        self.parse_args(argv)
        job, _out, _inputs = stages.load_job()
        not_implemented(job["recipe"], self.why)
