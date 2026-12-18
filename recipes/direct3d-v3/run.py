"""Direct3D-V3: one image to one untextured GLB, by upstream's own command.

modelpnt starts this inside a Colab runtime (`colab run --recipe`). Every
pin comes from recipe.ini through the run's job file, and the script
refuses to start while a pin it needs is UNVERIFIED. Stages:

    gpu       the card and its memory, checked against the recipe's minimum
    install   Direct3D-V3 at its pinned commit, with what it requires
    weights   the chosen variant, VecShape, BiRefNet and the person's
              DINOv3 copy, each at its pin, in a cache of the run's own
    generate  python infer.py --image source.png --no-enhance
    validate, preview, result   as in ../batch_common

The recipe is releasable because `enhance = false`. With `enhance = true`
the run uses a non-commercial model, and says so in result.json.
"""
import shutil
import sys

import batch

URL = "https://github.com/DreamTechAI/Direct3D-V3.git"
VARIANTS = ("V3", "V3-1.1")
PUBLIC = ("vecshape", "birefnet")
ENHANCE_RESTRICTION = ("Non-commercial use only: the enhance step uses Qwen-Image-2.1-Turbo, "
                       "which is under a non-commercial licence.")


def variant(recipe):
    return batch.choice(recipe, "variant", VARIANTS)


def weights(recipe):
    """The repository and commit of the chosen variant."""
    if variant(recipe) == "V3":
        return recipe["checkpoint"], recipe["revision"]
    return batch.pin(recipe, "v3_1_1_repo"), batch.commit(recipe, "v3_1_1")


def needs(recipe):
    names = ["code", "dino_repo", "dino"] + [name + suffix for name in PUBLIC for suffix in ("_repo", "")]
    if variant(recipe) != "V3":
        names += ["v3_1_1_repo", "v3_1_1", "variant_option"]
    if batch.flag(recipe, "enhance"):
        names += ["enhance_repo", "enhance"]
    return tuple(names)


def use(recipe):
    """What result.json says the outputs may be used for. The recipe's own
    word holds while enhance is off; on, the run is restricted whatever
    the recipe says, and a restriction already there is kept."""
    if not batch.flag(recipe, "enhance"):
        return {"enhance": False, "variant": variant(recipe), "textured": False}
    restriction = " ".join(part for part in (recipe.get("restriction", ""), ENHANCE_RESTRICTION) if part)
    output_use = "owner-accepted" if recipe["output_use"] == "releasable" else recipe["output_use"]
    return {"enhance": True, "variant": variant(recipe), "textured": False,
            "output_use": output_use, "restriction": restriction}


def command(recipe, source):
    words = [sys.executable, "infer.py", "--image", str(source)]
    if not batch.flag(recipe, "enhance"):
        words.append("--no-enhance")
    if variant(recipe) != "V3":
        words += ["--" + batch.pin(recipe, "variant_option"), weights(recipe)[0]]
    return words


def stage_gpu(run, _inputs):
    return batch.stage_gpu(run)


def stage_install(run, _inputs):
    batch.checkout("upstream", URL, batch.commit(run.recipe, "code"))
    return batch.install_upstream("upstream")


def stage_weights(run, inputs):
    recipe = run.recipe
    batch.fetch_snapshot(*weights(recipe))
    for name in PUBLIC + (("enhance",) if batch.flag(recipe, "enhance") else ()):
        batch.fetch_snapshot(batch.pin(recipe, name + "_repo"), batch.commit(recipe, name))
    return {"dino": batch.seed_archive(batch.pin(recipe, "dino_repo"), batch.commit(recipe, "dino"),
                                       inputs / "dino.tar")}


def stage_generate(run, inputs):
    recipe = run.recipe
    source = (inputs / "source.png").resolve()
    before = batch.matching("upstream", "*.glb")

    def collect():
        shutil.copyfile(batch.only_new("upstream", "*.glb", before), run.path("candidate.glb"))

    return batch.upstream_command(run, command(recipe, source), collect)


SCRIPT = batch.Script(
    __file__, __doc__,
    {"gpu": stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="candidate.glb", needs=needs, check=use, extra=use,
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())
