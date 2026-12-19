"""python -B -m unittest discover -s recipes/wan22-i2v-a14b"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import anim_cases  # noqa: E402
import run as recipe_run  # noqa: E402
import wan_driver  # noqa: E402


class Wan22Test(anim_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "releasable"
    PRODUCES = "video"

    def with_params(self, **params):
        return dict(self.recipe, params=dict(self.recipe["params"], **params))

    def test_it_takes_an_image_and_a_prompt_and_gives_a_video(self):
        recipe = self.recipe
        self.assertEqual(recipe["inputs"], ["source.png", "prompt.txt"])
        self.assertEqual(recipe_run.SCRIPT.product, "video.mp4")
        text = (HERE / "recipe.ini").read_text(encoding="utf-8")
        self.assertIn("takes = image source.png, prompt prompt.txt", text)
        self.assertIn("product = video video.mp4", text)
        # Everything the script may write is a declared output.
        for name in ("video-driving.mp4", *(f"preview-{slot}.png" for slot in range(recipe_run.PREVIEWS))):
            self.assertIn(name, recipe["outputs"])
        # The files the entry script imports and starts travel with it.
        for name in ("wan_driver.py", "clip_fitness.py"):
            self.assertIn(name, text.split("support =")[1].splitlines()[0])

    def test_the_command_is_upstreams_single_gpu_one_with_its_offload_options(self):
        words = recipe_run.command(self.recipe, "facts.json", "prompt.txt", "ckpt", "first.png", "clip.mp4")
        self.assertEqual(Path(words[1]).name, "wan_driver.py")
        self.assertEqual(words[2:4], ["facts.json", "prompt.txt"])
        for option, value in (("--task", "i2v-A14B"), ("--size", "480*832"), ("--ckpt_dir", "ckpt"),
                              ("--offload_model", "True"), ("--image", "first.png"), ("--frame_num", "81"),
                              ("--sample_steps", "40"), ("--sample_shift", "5.0"), ("--sample_guide_scale", "3.5"),
                              ("--base_seed", "-1"), ("--save_file", "clip.mp4")):
            self.assertEqual(words[words.index(option) + 1], value)
        self.assertIn("--convert_model_dtype", words)
        # The prompt goes by file: it is on no command line.
        self.assertNotIn("--prompt", words)
        seeded = recipe_run.command(self.with_params(seed="7", frames="33"), "f", "p", "c", "i", "o")
        self.assertEqual((seeded[seeded.index("--base_seed") + 1], seeded[seeded.index("--frame_num") + 1]), ("7", "33"))

    def test_a_choice_upstream_cannot_take_is_refused_before_anything_starts(self):
        for name, value in (("size", "624*624"), ("frames", "80"), ("frames", "85"), ("steps", "0"), ("seed", "-2"),
                            ("guidance", "high"), ("guidance", "0.5"), ("shift", "40")):
            with self.assertRaises(ValueError, msg=f"{name}={value}"):
                recipe_run.SCRIPT.refuse(self.with_params(**{name: value}))
        with self.assertRaises(ValueError):
            recipe_run.check(dict(self.recipe, pins=dict(self.recipe["pins"], low_3_sha256="abc")))

    def test_every_large_weight_file_is_held_to_a_digest(self):
        pins = self.recipe["pins"]
        self.assertEqual(len(recipe_run.WEIGHTS), 16)
        for name, path in recipe_run.WEIGHTS.items():
            self.assertRegex(pins[name], r"^[0-9a-f]{64}$", name)
            # Whatever is hashed is also fetched.
            self.assertTrue(any(Path(path).match(pattern) for pattern in recipe_run.PATTERNS), path)
        self.assertEqual(len({pins[name] for name in recipe_run.WEIGHTS}), 16)
        self.assertIn("low_noise_model/diffusion_pytorch_model-00006-of-00006.safetensors", recipe_run.WEIGHTS.values())
        self.assertRegex(pins["flash_attn_wheel_sha256"], r"^[0-9a-f]{64}$")
        # The wheel is the build for the pinned Python and torch.
        self.assertIn("torch2.6", pins["flash_attn_wheel"])
        self.assertIn("cp310", pins["flash_attn_wheel"])
        self.assertTrue(pins["torch"].startswith("2.6."))
        self.assertEqual(pins["python"], "3.10")

    def test_the_install_is_pinned_and_never_compiles_flash_attn(self):
        wanted = recipe_run.packages(self.recipe)
        for word in ("diffusers==0.34.0", "transformers==4.51.3", "numpy==1.26.4", "peft==0.15.2", "decord==0.6.0"):
            self.assertIn(word, wanted)
        self.assertFalse([word for word in wanted if "flash" in word])
        source = (HERE / "run.py").read_text(encoding="utf-8")
        self.assertNotIn('"-r", "requirements.txt"', source)
        self.assertIn('py_env.import_check(IMPORTS, cwd="upstream")', source)
        self.assertEqual(recipe_run.IMPORTS, ("generate", "wan", "flash_attn"))

    def test_the_driving_clip_is_what_puppeteer_anim_reads(self):
        words = recipe_run.driving_command("video.mp4", "video-driving.mp4")
        self.assertEqual(words[words.index("-vf") + 1], "fps=10")
        self.assertEqual(words[words.index("-frames:v") + 1], "60")
        self.assertEqual(words[-1], "video-driving.mp4")
        # 81 frames at 16 a second are 51 at 10: under the limit of 60.
        self.assertLessEqual(81 / recipe_run.FPS * recipe_run.DRIVING_FPS, recipe_run.DRIVING_FRAMES)
        self.assertEqual(recipe_run.preview_slots(81), [0, 27, 53, 80])
        self.assertEqual(recipe_run.preview_slots(5), [0, 1, 3, 4])

    def test_the_driver_keeps_the_prompt_out_of_the_log_and_times_calls(self):
        import logging

        keep = wan_driver.without("a secret walk")
        said = logging.LogRecord("root", logging.INFO, "f", 1, "Input prompt: %s", ("a secret walk",), None)
        other = logging.LogRecord("root", logging.INFO, "f", 1, "Generating video ...", (), None)
        self.assertFalse(keep(said))
        self.assertTrue(keep(other))
        times = {}
        self.assertEqual(wan_driver.timed(times, "load_s", lambda value: value + 1)(1), 2)
        self.assertGreaterEqual(times["load_s"], 0)


if __name__ == "__main__":
    unittest.main()
