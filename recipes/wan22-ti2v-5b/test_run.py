"""python -B -m unittest discover -s recipes/wan22-ti2v-5b"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import anim_cases  # noqa: E402
import run as recipe_run  # noqa: E402
import wan_infer  # noqa: E402


class Wan22Test(anim_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "releasable"
    PRODUCES = "video"

    def test_it_takes_a_picture_and_a_prompt_and_gives_a_video(self):
        recipe = self.recipe
        self.assertEqual(recipe["inputs"], ["source.png", "prompt.txt"])
        self.assertEqual(recipe_run.SCRIPT.product, "video.mp4")
        text = (HERE / "recipe.ini").read_text(encoding="utf-8")
        self.assertIn("takes = image source.png, prompt prompt.txt", text)
        self.assertIn("product = video video.mp4", text)
        # Everything the script may write is a declared output.
        for name in ("video-driving.mp4", *[f"preview-{slot}.png" for slot in range(recipe_run.PREVIEWS)]):
            self.assertIn(name, recipe["outputs"])
        # Its own two files travel with the entry script.
        self.assertIn("wan_infer.py", text)
        self.assertIn("clip_check.py", text)

    def test_the_command_is_upstreams_options_and_never_holds_the_prompt(self):
        recipe = self.recipe
        words = recipe_run.infer_command(recipe, "ckpt", "in/source.png", "in/prompt.txt", "v.mp4", "facts.json")
        self.assertTrue(words[1].endswith("wan_infer.py"))
        for option, value in (("--ckpt_dir", "ckpt"), ("--image", "in/source.png"), ("--prompt_file", "in/prompt.txt"),
                              ("--save_file", "v.mp4"), ("--size", "928"), ("--frame_num", "121"),
                              ("--sample_steps", "50"), ("--sample_guide_scale", "5.0"), ("--sample_shift", "5.0"),
                              ("--base_seed", "42")):
            self.assertEqual(words[words.index(option) + 1], value)
        self.assertNotIn("--prompt", words)
        self.assertNotIn("--t5_cpu", words)
        on_cpu = self.pinned(t5_cpu="true")["recipe"]
        self.assertIn("--t5_cpu", recipe_run.infer_command(on_cpu, "c", "i", "p", "v", "f"))
        # The driver reads the same words back.
        args = wan_infer.parse(words[2:])
        self.assertEqual((args.size, args.frame_num, args.sample_steps, args.sample_guide_scale, args.base_seed),
                         (928, 121, 50, 5.0, 42))
        self.assertFalse(args.check or args.t5_cpu)

    def test_the_defaults_are_upstreams_and_the_frame_is_a_square_it_can_make(self):
        params = self.recipe["params"]
        # wan/configs/wan_ti2v_5B.py at the pinned commit.
        self.assertEqual((params["frames"], params["steps"], params["guidance_tenths"], params["shift_tenths"]),
                         ("121", "50", "50", "50"))
        side = recipe_run.size(self.recipe)
        self.assertEqual(side % wan_infer.STEP, 0)
        self.assertLessEqual(side * side, wan_infer.MOST_AREA)
        # And it is the largest such square.
        self.assertGreater((side + wan_infer.STEP) ** 2, wan_infer.MOST_AREA)
        self.assertEqual(recipe_run.SIZE[1], side)

    def test_a_choice_upstream_cannot_take_is_refused_before_anything_starts(self):
        for name, value in (("size", "900"), ("size", "960"), ("size", "448"), ("frames", "120"), ("frames", "165"),
                            ("steps", "0"), ("guidance_tenths", "5"), ("seed", "-1"), ("t5_cpu", "yes")):
            with self.assertRaises(ValueError, msg=f"{name}={value}"):
                recipe_run.SCRIPT.refuse(self.pinned(**{name: value})["recipe"])
        for name in ("vae_sha256", "flash_attn_wheel_sha256"):
            with self.assertRaises(ValueError):
                recipe_run.check(dict(self.recipe, pins=dict(self.recipe["pins"], **{name: "abc"})))
        for words in (["--size", "900"], ["--size", "960"], ["--frame_num", "120"], []):
            with self.assertRaises(SystemExit):
                wan_infer.main(["--ckpt_dir", "c", "--image", "i", "--prompt_file", "p", "--save_file", "v"] + words)

    def test_every_weight_file_is_held_to_a_digest_at_one_revision(self):
        pins = self.recipe["pins"]
        self.assertEqual(self.recipe["checkpoint"], "Wan-AI/Wan2.2-TI2V-5B")
        self.assertRegex(self.recipe["revision"], r"^[0-9a-f]{40}$")
        self.assertEqual(len(set(recipe_run.DIGESTS.values())), len(recipe_run.DIGESTS))
        for file, name in recipe_run.DIGESTS.items():
            self.assertRegex(pins[name], r"^[0-9a-f]{64}$", file)
        # The three checkpoints upstream's configuration names, and every
        # part of the transformer.
        for file in ("Wan2.2_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth",
                     *[f"diffusion_pytorch_model-0000{part}-of-00003.safetensors" for part in (1, 2, 3)]):
            self.assertIn(file, recipe_run.DIGESTS)

        asked = {}

        def download(repo, revision, token, allow_patterns, cache_dir):
            asked.update(repo=repo, revision=revision, token=token, patterns=allow_patterns)
            folder = Path(cache_dir) / "snapshot"
            for name in allow_patterns:
                (folder / name).parent.mkdir(parents=True, exist_ok=True)
                (folder / name).write_bytes(b"stand-in")
            return str(folder)

        import batch
        import stages
        from unittest import mock

        run = stages.Run(self.pinned(), self.out, machine=lambda: "this machine")
        fetch = batch.fetch_snapshot
        with mock.patch.object(batch, "fetch_snapshot", lambda *a, **k: fetch(*a, download=download, **k)):
            # A stand-in file is not the pinned one, and the stage says so.
            with self.assertRaises(ValueError) as refused:
                recipe_run.stage_weights(run, self.inputs)
        self.assertIn("wrong SHA-256", str(refused.exception))
        self.assertEqual((asked["repo"], asked["revision"], asked["token"]),
                         ("Wan-AI/Wan2.2-TI2V-5B", self.recipe["revision"], False))
        self.assertEqual(sorted(asked["patterns"]), sorted([*recipe_run.DIGESTS, *recipe_run.SMALL]))

    def test_the_install_is_what_the_ti2v_path_imports(self):
        wanted = recipe_run.packages(self.recipe)
        for word in ("diffusers==0.34.0", "transformers==4.51.3", "imageio-ffmpeg==0.6.0", "easydict==1.13"):
            self.assertIn(word, wanted)
        # Upstream's other pipelines' packages are not installed, and
        # flash-attn comes from its wheel, never a build.
        everything = " ".join([*wanted, *recipe_run.UNPINNED])
        for word in ("flash", "dashscope", "torchaudio", "opencv", "decord", "peft"):
            self.assertNotIn(word, everything)
        self.assertTrue(self.recipe["pins"]["flash_attn_wheel"].endswith("cp310-cp310-linux_x86_64.whl"))
        self.assertIn("torch2.5", self.recipe["pins"]["flash_attn_wheel"])
        self.assertEqual((self.recipe["pins"]["python"], self.recipe["pins"]["torch"]), ("3.10", "2.5.1"))
        source = (HERE / "run.py").read_text(encoding="utf-8")
        self.assertNotIn('"-r", "requirements.txt"', source)
        self.assertIn('"--check"], cwd="upstream")', source)

    def test_calls_are_timed_and_the_thing_timed_is_still_itself(self):
        class Encoder:
            model = "weights"

            def __call__(self, text):
                return text.upper()

        synced = []
        timed = wan_infer.Timed(Encoder(), lambda: synced.append(1))
        self.assertEqual(timed("a"), "A")
        self.assertEqual(timed.model, "weights")
        self.assertEqual(len(synced), 2)
        self.assertGreaterEqual(timed.seconds, 0.0)


if __name__ == "__main__":
    unittest.main()
