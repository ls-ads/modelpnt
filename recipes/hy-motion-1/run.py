"""HY-Motion 1.0: one line of text to one skeletal animation (FBX), by
upstream's own batch command.

modelpnt starts this on a rented GPU as a batch recipe. It refuses to
start until the recipe's `eligible_territory` says `confirmed`: the
licence grants nothing in the European Union, the United Kingdom or South
Korea. Every pin comes from recipe.ini through the run's job file. Stages:

    gpu       the card and its memory, from nvidia-smi
    install   the pinned Python and torch in the run's own folder (see
              py_env.py), HY-Motion-1.0 at its pinned commit with its
              Git LFS files, and its requirements
    weights   the chosen model, CLIP ViT-L/14 and Qwen3-8B at pinned
              revisions, laid out as upstream's ckpts/README.md says
    generate  python local_infer.py --model_path ckpts/tencent/MODEL
              --input_text_dir prompts --output_dir out
              --disable_duration_est --disable_rewrite --num_seeds 1
    result    result.json

The prompt is read from prompt.txt and handed to upstream in a file. The
LLM prompt rewriter and duration estimator are switched off: they are a
third model (Text2MotionPrompter, about 61 GB) this recipe does not stage.
"""
import os
from pathlib import Path
import subprocess
import sys

import anim
import batch
import py_env

URL = "https://github.com/Tencent-Hunyuan/HY-Motion-1.0.git"
EXCLUDED = "the European Union, the United Kingdom and South Korea"
VARIANTS = {"standard": "HY-Motion-1.0", "lite": "HY-Motion-1.0-Lite"}
# What transformers needs of CLIP: not the Flax, TensorFlow or pickle copies.
CLIP_FILES = ["config.json", "model.safetensors", "preprocessor_config.json", "merges.txt", "vocab.json",
              "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
FPS = 30


def needs(_recipe):
    return ("code", "python", "torch", "torchvision", "clip_repo", "clip", "qwen_repo", "qwen")


def model(recipe):
    return VARIANTS[batch.choice(recipe, "variant", tuple(VARIANTS))]


def check(recipe):
    batch.check_territory(recipe, EXCLUDED)
    model(recipe)
    batch.number(recipe, "frames", 30, 300)
    batch.number(recipe, "cfg_scale", 1, 20)
    py_env.pin(recipe, "torch_index", py_env.URL)
    for name in ("standard_sha256", "lite_sha256", "clip_sha256"):
        py_env.digest_pin(recipe, name)


def prompt_line(recipe, prompt):
    """One task in upstream's prompt-file form: text#frames#id."""
    return f"{prompt}#{batch.number(recipe, 'frames', 30, 300)}#0\n"


def command(recipe, prompts, target):
    return [str(py_env.interpreter()), "local_infer.py", "--model_path", f"ckpts/tencent/{model(recipe)}",
            "--input_text_dir", str(prompts), "--output_dir", str(target),
            "--disable_duration_est", "--disable_rewrite", "--num_seeds", "1",
            "--cfg_scale", str(batch.number(recipe, "cfg_scale", 1, 20))]


def lfs_pull(folder, call=subprocess.check_call):
    """The body template and statistics are Git LFS files, and a checkout
    by commit has no remote to pull them from until one is named."""
    git = ["git", "-C", str(folder)]
    call(git + ["config", "remote.origin.url", URL])
    try:
        call(git + ["lfs", "install", "--local"])
    except (OSError, subprocess.CalledProcessError):
        raise RuntimeError("this recipe needs git-lfs: the checkout's model files are Git LFS") from None
    call(git + ["lfs", "pull", "origin"])


def stage_install(run, _inputs):
    recipe = run.recipe
    # The runpod/pytorch image has git without git-lfs.
    system = py_env.system_programs(("git-lfs",))
    py_env.make_venv(recipe)
    py_env.install_torch(recipe, extra=("torchvision",))
    # With git-lfs installed, a checkout would run its smudge filter on
    # every LFS file before the remote it needs is named (measured: the
    # second RunPod run stopped there). The files are pulled after.
    os.environ["GIT_LFS_SKIP_SMUDGE"] = "1"
    batch.checkout("upstream", URL, batch.commit(recipe, "code"))
    del os.environ["GIT_LFS_SKIP_SMUDGE"]
    lfs_pull("upstream")
    py_env.pip("-r", "requirements.txt", cwd="upstream")
    found = py_env.held(recipe, py_env.measure(("torch", "transformers", "diffusers", "fbx", "numpy")))
    found["system_programs"] = system
    return {"environment": found}


def stage_weights(run, _inputs):
    from huggingface_hub import snapshot_download

    recipe = run.recipe
    name = model(recipe)
    # The marker for this stage names hf/ as its proof on this disk.
    Path("hf").mkdir(exist_ok=True)
    ckpts = Path("upstream") / "ckpts"
    snapshot_download(recipe["checkpoint"], revision=recipe["revision"], token=False,
                      allow_patterns=[f"{name}/*"], local_dir=str(ckpts / "tencent"))
    variant = batch.choice(recipe, "variant", tuple(VARIANTS))
    facts = {"model": py_env.check_digest(recipe, f"{variant}_sha256", ckpts / "tencent" / name / "latest.ckpt")}
    snapshot_download(batch.pin(recipe, "clip_repo"), revision=batch.commit(recipe, "clip"), token=False,
                      allow_patterns=CLIP_FILES, local_dir=str(ckpts / "clip-vit-large-patch14"))
    facts["clip"] = py_env.check_digest(recipe, "clip_sha256", ckpts / "clip-vit-large-patch14" / "model.safetensors")
    snapshot_download(batch.pin(recipe, "qwen_repo"), revision=batch.commit(recipe, "qwen"), token=False,
                      local_dir=str(ckpts / "Qwen3-8B"))
    return facts


def stage_generate(run, inputs):
    recipe = run.recipe
    prompt = anim.read_prompt(inputs / "prompt.txt")
    work = (Path.cwd() / "motion").resolve()
    prompts, made = work / "prompts", work / "out"
    for folder in (prompts, made):
        folder.mkdir(parents=True, exist_ok=True)
    (prompts / "prompt.txt").write_text(prompt_line(recipe, prompt), encoding="utf-8")
    # Read the encoders from ckpts/, never from the hub by name.
    os.environ["USE_HF_MODELS"] = "0"
    before = batch.matching(made, "*.fbx")
    facts = anim.run_commands([("infer", command(recipe, prompts, made))], Path("upstream").resolve())
    product = anim.keep(batch.only_new(made, "*.fbx", before), run, "motion.fbx")
    report = anim.validate_fbx(product)
    report["motion"].update(requested_frames=batch.number(recipe, "frames", 30, 300), fps=FPS,
                            skeleton="upstream's own humanoid template, not SMPL files")
    anim.report(run, report)
    return facts


SCRIPT = anim.Script(
    __file__, __doc__,
    {"gpu": py_env.stage_gpu, "install": stage_install, "weights": stage_weights, "generate": stage_generate},
    product="motion.fbx", needs=needs, check=check, python=py_env.python_for,
    extra=lambda recipe: {"model": model(recipe)},
)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())
