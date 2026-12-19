"""BPT: one dense mesh to one artist-style mesh of up to about 8k faces, by
upstream's own command.

modelpnt starts this inside a Colab runtime (`colab run --recipe`). Every
pin comes from recipe.ini through the run's job file. The script refuses to
start while a pin it needs is UNVERIFIED, or until `eligible_territory`
says `confirmed`. Stages:

    gpu       the card and its memory, checked against the recipe's minimum
    install   Python 3.9 and torch 2.1.2 in the run's own folder (see
              pinned_env.py), then BPT at its pinned commit and its
              requirements, less the one that has no wheel for Python 3.9;
              main.py is switched from half to full precision
    generate  the staged checkpoint checked against its pin, then
              python main.py --config config/BPT-open-8k-8-16.yaml
              --model_path bpt-8-16-500m.pt --output_path OUT --batch_size 1
              --temperature T --input_type mesh --input_path mesh.obj
    validate, preview, result   as in ../batch_common, with the face count

There is no weights stage: main.py takes the checkpoint as a path and asks
the Hugging Face hub for nothing. Everything after install runs on the
environment's Python, not on the Colab image's.
"""
from pathlib import Path
import sys

import batch
import retopo
import stages

URL = "https://github.com/Tencent-Hunyuan/bpt.git"
WEIGHTS = "weights/bpt-8-16-500m.pt"
CONFIG = "config/BPT-open-8k-8-16.yaml"
# The released config's own name for its size. Upstream states no hard
# count, so a mesh over it is reported and kept.
NOMINAL_FACES = 8000
# PyPI has open3d-python for Python 2.7 to 3.7 only, and nothing main.py
# imports uses it.
SKIPPED = ("open3d-python",)
# main.py runs the model in fp16. A live run on an A100 died a third of
# the way through sampling with "probability tensor contains either inf,
# nan or element < 0" from torch.multinomial: half precision overflowing.
# The 500m model at fp32 fits any card the recipe asks for.
FULL_PRECISION = (
    ("    model = model.half()\n", "    model = model.float()\n"),
    ("pc = data['pc_normal'].cuda().half(),", "pc = data['pc_normal'].cuda().float(),"),
)
EXCLUDED = "the European Union, the United Kingdom and South Korea, where the licence grants nothing"


def needs(_recipe):
    return retopo.needs(flash_attn=False, more=("trimesh",))


def check(recipe):
    batch.check_territory(recipe, EXCLUDED)
    retopo.check(recipe, flash_attn=False)
    retopo.decimal(recipe, "temperature", 0, 2)


def command(recipe, weights, source, folder):
    # The generate stage is already on the environment's interpreter.
    return [sys.executable, "main.py", "--config", CONFIG, "--model_path", str(weights), "--output_path", str(folder),
            "--batch_size", "1", "--temperature", retopo.decimal(recipe, "temperature", 0, 2),
            "--input_type", "mesh", "--input_path", str(source)]


def stage_gpu(run, _inputs):
    return batch.stage_gpu(run)


def full_precision(main):
    """Edit upstream's main.py to run in fp32. Each line it changes must be
    there exactly once, so a different main.py stops here, not mid-run."""
    text = Path(main).read_text(encoding="utf-8")
    for old, new in FULL_PRECISION:
        if text.count(old) == 1:
            text = text.replace(old, new)
        elif text.count(new) != 1:
            raise RuntimeError(f"main.py no longer has the line this recipe edits: {old.strip()}")
    Path(main).write_text(text, encoding="utf-8")
    return "fp32"


def stage_install(run, _inputs):
    # trimesh is held at its pin: upstream's loader needs the older one.
    facts = retopo.install(run.recipe, URL, flash_attn=False, held=("trimesh",), skip=SKIPPED) or {}
    facts.setdefault("environment", {})["precision"] = full_precision(Path("upstream") / "main.py")
    return facts


def stage_generate(run, inputs):
    recipe = run.recipe
    # The checkpoint is a pickle: only the pinned bytes are ever loaded.
    stages.check_fetched(recipe, inputs, needed=(WEIGHTS,))
    weights = (inputs / WEIGHTS).resolve()
    # main.py writes OUT/mesh_mesh.obj, and the points it sampled beside it.
    return retopo.generate(run, inputs, lambda source, folder: command(recipe, weights, source, folder),
                           "*_mesh.obj", NOMINAL_FACES, hard=False)


SCRIPT = retopo.Script(
    __file__, __doc__, {"gpu": stage_gpu, "install": stage_install, "generate": stage_generate},
    needs=needs, check=check, limit=NOMINAL_FACES, hard=False,
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())
