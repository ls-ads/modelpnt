"""python -B -m unittest discover -s recipes/ltx2-i2v"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import anim_cases  # noqa: E402
import ltx_generate  # noqa: E402
import run as recipe_run  # noqa: E402


class Ltx2ImageToVideoTest(anim_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("LTX-2 Community License Agreement", "10,000,000", "Attachment A", "machine generated",
             "competes with Lightricks", "Gemma Terms of Use", "not read")
    PRODUCES = "video"

    def test_it_takes_an_image_and_a_prompt_and_gives_a_video(self):
        recipe = self.recipe
        self.assertEqual(recipe["inputs"], ["source.png", "prompt.txt"])
        self.assertEqual(recipe_run.SCRIPT.product, "video.mp4")
        text = (HERE / "recipe.ini").read_text(encoding="utf-8")
        self.assertIn("takes = image source.png, prompt prompt.txt", text)
        self.assertIn("product = video video.mp4", text)
        for name in ("video-driving.mp4", *[f"preview-{slot}.png" for slot in range(recipe_run.PREVIEWS)]):
            self.assertIn(name, recipe["outputs"])
        # The licence is the model's own, at the commit the code is pinned to.
        self.assertEqual(recipe["licence"], "LicenseRef-LTX-2-Community")
        self.assertIn(recipe["pins"]["code"], recipe["licence_url"])

    def test_every_weight_file_is_held_to_a_digest(self):
        pins = self.recipe["pins"]
        names = recipe_run.digests()
        self.assertEqual(len(names), 4 + recipe_run.GEMMA_SHARDS)
        for name in names:
            self.assertRegex(pins[name], r"^[0-9a-f]{64}$", name)
        self.assertEqual(len({pins[name] for name in names}), len(names))
        with self.assertRaises(ValueError):
            recipe_run.check(dict(self.recipe, pins=dict(pins, gemma_00007_sha256="abc")))
        # The text encoder is Lightricks' own ungated copy: the language
        # model's shards and the tokenizer, never the gated Google one.
        self.assertEqual(pins["gemma_repo"], "Lightricks/LTX-2")
        self.assertEqual(self.recipe["gated"], [])
        self.assertIn("text_encoder/model-*.safetensors", recipe_run.GEMMA_FILES)
        self.assertFalse([name for name in recipe_run.GEMMA_FILES if "diffusion_pytorch_model" in name])
        paths = recipe_run.weight_paths(self.recipe)
        self.assertEqual(paths["checkpoint"].name, "ltx-2.3-22b-distilled-1.1.safetensors")
        self.assertIn(self.recipe["revision"], paths["checkpoint"].parts)
        self.assertIn(pins["gemma"], paths["gemma_source"].parts)
        # Upstream is given the bf16 copy, never the float32 download.
        self.assertEqual(paths["gemma_root"].name, recipe_run.HALVED)
        dev = recipe_run.weight_paths(self.pinned(pipeline="one-stage")["recipe"])
        self.assertEqual(dev["checkpoint"].name, "ltx-2.3-22b-dev.safetensors")

    def test_the_settings_hold_every_choice_and_no_prompt(self):
        folder = Path("work")
        weights = {"checkpoint": "c.safetensors", "upsampler": "u.safetensors", "gemma_root": "gemma"}
        told = recipe_run.settings(self.recipe, folder, weights)
        self.assertEqual((told["pipeline"], told["seed"], told["size"], told["frames"], told["fps"]),
                         ("distilled", 10, 960, 121, 24))
        self.assertEqual(told["quantization"], "fp8-cast")
        self.assertEqual(told["upsampler"], "u.safetensors")
        # The distilled schedule is upstream's and fixed: it is told no
        # steps and no guidance.
        self.assertNotIn("steps", told)
        self.assertNotIn("guidance", told)
        self.assertEqual(Path(told["prompt_file"]).name, "prompt.txt")
        self.assertNotIn("prompt", [name for name in told if name != "prompt_file"])
        one = recipe_run.settings(self.pinned(pipeline="one-stage", size="768")["recipe"], folder, weights)
        self.assertEqual((one["steps"], one["guidance"]), (30, 3.0))
        self.assertNotIn("upsampler", one)
        ltx_generate.read_settings(self.write(told))
        with self.assertRaises(ValueError):
            ltx_generate.read_settings(self.write({"pipeline": "distilled"}))

    def write(self, value):
        path = self.root / "settings.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def test_a_choice_upstream_cannot_take_is_refused_before_anything_starts(self):
        for params in ({"pipeline": "two-stage"}, {"size": "1000"}, {"size": "4096"}, {"frames": "120"},
                       {"frames": "1"}, {"fps": "0"}, {"steps": "0"}, {"guidance": "high"}, {"guidance": "0.5"},
                       {"quantization": "int4"}, {"seed": "-1"}):
            with self.assertRaises(ValueError, msg=params):
                recipe_run.SCRIPT.refuse(self.pinned(**params)["recipe"])
        # One stage samples at the full size: a multiple of 32 will do.
        recipe_run.SCRIPT.refuse(self.pinned(pipeline="one-stage", size="736")["recipe"])
        with self.assertRaises(ValueError):
            recipe_run.SCRIPT.refuse(self.pinned(size="736")["recipe"])

    def test_the_install_is_upstreams_two_packages_at_pinned_versions(self):
        wanted = recipe_run.packages(self.recipe)
        self.assertEqual(wanted[:2], ["./packages/ltx-core", "./packages/ltx-pipelines"])
        for word in ("transformers==5.14.1", "av==19.1.0", "openimageio==3.2.3.0"):
            self.assertIn(word, wanted)
        self.assertEqual(self.recipe["pins"]["python"], "3.12")
        self.assertTrue(self.recipe["pins"]["torch_index"].endswith("/cu128"))

    def test_the_first_frame_is_squared_up_on_white_and_a_wide_one_is_refused(self):
        from PIL import Image

        cutout = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        cutout.paste((200, 40, 40, 255), (16, 16, 48, 48))
        cutout.save(self.root / "source.png")
        made = recipe_run.first_frame(self.root / "source.png", self.root / "first.png", 128)
        self.assertEqual((made.mode, made.size), ("RGB", (128, 128)))
        self.assertEqual(made.getpixel((2, 2)), (255, 255, 255))
        self.assertEqual(made.getpixel((64, 64)), (200, 40, 40))
        Image.new("RGB", (64, 48), "white").save(self.root / "wide.png")
        with self.assertRaises(ValueError) as refused:
            recipe_run.first_frame(self.root / "wide.png", self.root / "first.png", 128)
        self.assertIn("square", str(refused.exception))
        Image.new("RGB", (64, 64), "white").save(self.root / "photo.jpg")
        with self.assertRaises(ValueError):
            recipe_run.first_frame(self.root / "photo.jpg", self.root / "first.png", 128)

    def test_the_text_encoder_is_written_again_in_bf16_with_its_other_files(self):
        try:
            import torch
            from safetensors.torch import load_file, save_file
        except ImportError:
            self.skipTest("torch and safetensors are in the recipe's environment, not here")
        source, target = self.root / "gemma", self.root / "half"
        (source / "text_encoder").mkdir(parents=True)
        (source / "tokenizer").mkdir()
        (source / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
        save_file({"weight": torch.arange(6, dtype=torch.float32), "ids": torch.arange(3)},
                  str(source / "text_encoder" / "model-00001-of-00001.safetensors"))
        written = recipe_run.halve(source, target)
        made = load_file(str(target / "text_encoder" / "model-00001-of-00001.safetensors"))
        self.assertEqual((made["weight"].dtype, made["ids"].dtype), (torch.bfloat16, torch.int64))
        self.assertEqual(made["weight"].tolist(), [0, 1, 2, 3, 4, 5])
        self.assertGreater(written, 0)
        self.assertEqual((target / "tokenizer" / "tokenizer.json").read_text(encoding="utf-8"), "{}")

    def test_the_generating_script_reads_the_prompt_itself_and_writes_no_audio(self):
        source = (HERE / "ltx_generate.py").read_text(encoding="utf-8")
        self.assertIn('Path(settings["prompt_file"]).read_text', source)
        self.assertIn("pipeline.audio_decoder = None", source)
        self.assertIn("audio=None", source)
        entry = (HERE / "run.py").read_text(encoding="utf-8")
        self.assertNotIn("--prompt", entry + source)
        # A clip that came back with sound is a failure, not a product.
        self.assertIn("if audio:", entry)

    def test_each_diffusion_stage_is_timed_without_replacing_the_object(self):
        class Stage:
            def __call__(self, value):
                return value + 1

        ticks = iter([10.0, 12.5, 20.0, 21.0])
        seconds = []
        ltx_generate.timed_stage(Stage, seconds, clock=lambda: next(ticks))
        stage = Stage()
        self.assertEqual((stage(1), stage(5)), (2, 6))
        self.assertEqual(seconds, [2.5, 1.0])
        self.assertIsInstance(stage, Stage)

    def test_audio_is_left_out_of_every_segment(self):
        import dataclasses

        @dataclasses.dataclass(frozen=True)
        class Segment:
            video: str
            audio: object = None

        kept = list(ltx_generate.silent([Segment("a", "sound"), Segment("b")]))
        self.assertEqual([(part.video, part.audio) for part in kept], [("a", None), ("b", None)])


class TempFolder(unittest.TestCase):
    def test_settings_must_be_a_file_of_json(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            path = Path(folder) / "settings.json"
            path.write_text("{}", encoding="utf-8")
            ltx_generate.read_settings(path)


if __name__ == "__main__":
    unittest.main()
