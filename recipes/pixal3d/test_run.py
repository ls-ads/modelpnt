"""python -B -m unittest discover -s recipes/pixal3d"""
import hashlib
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import batch  # noqa: E402
import recipe_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class Pixal3dTest(recipe_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("Non-commercial", "nvdiffrast", "nvdiffrec", "RMBG-2.0", "CC BY-NC", "European Union")
    GATED = ["facebook/dinov3-vitl16-pretrain-lvd1689m", "briaai/RMBG-2.0"]
    PARAM_SETS = ({}, {"background": "ZhengPeng7/BiRefNet"})

    def test_the_territory_must_be_confirmed_before_any_pin_matters(self):
        self.assertEqual(self.recipe["params"]["eligible_territory"], "unconfirmed")
        pinned = self.pinned()["recipe"]
        unconfirmed = dict(pinned, params=dict(pinned["params"], eligible_territory="unconfirmed"))
        with self.assertRaises(PermissionError) as refused:
            recipe_run.SCRIPT.refuse(unconfirmed)
        self.assertIn("European Union", str(refused.exception))

    def test_the_default_background_loads_no_model_and_another_needs_its_commit(self):
        self.assertEqual(recipe_run.background(self.recipe), "alpha-only")
        self.assertNotIn("background_revision", recipe_run.needs(self.recipe))
        other = dict(self.recipe, params=dict(self.recipe["params"], background="ZhengPeng7/BiRefNet"))
        self.assertIn("background_revision", recipe_run.needs(other))
        self.assertIn("background_revision", batch.waiting_pins(other, recipe_run.needs(other)))
        for bad in ("not a repo", "../x/y"):
            with self.assertRaises(ValueError):
                recipe_run.background({"params": {"background": bad}})

    def test_the_command_is_the_model_cards_and_the_trellis_pins_are_trellis2_512s(self):
        words = recipe_run.command(self.recipe, "in.png", "out.glb")
        self.assertEqual(words[1:], ["inference.py", "--image", "in.png", "--output", "out.glb"])
        low = dict(self.recipe, params=dict(self.recipe["params"], low_vram="true"))
        self.assertEqual(recipe_run.command(low, "in.png", "out.glb")[-1], "--low_vram")
        trellis = recipe_cases.recipe_job.job(HERE.parent / "trellis2-512")["recipe"]["pins"]
        for name in ("dino", "utils3d", "nvdiffrast", "nvdiffrec", "cumesh", "flexgemm", "flash_attn",
                     "transformers"):
            self.assertEqual(self.recipe["pins"][name], trellis[name], name)
        self.assertEqual(self.recipe["pins"]["trellis_code"], trellis["code"])
        # The same three DINOv3 files, pinned the same way.
        self.assertEqual(self.recipe["fetch"], recipe_cases.recipe_job.job(HERE.parent / "trellis2-512")["recipe"]["fetch"])
        self.assertEqual(len(self.recipe["fetch"]), 3)

    def test_dino_files_must_be_the_pinned_ones(self):
        dino = self.inputs / "dino"
        blob = lambda data: hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: E731
        config = (dino / "config.json").read_bytes()
        preprocessor = (dino / "preprocessor_config.json").read_bytes()
        pinned = {"fetch": [
            {"input": "dino/config.json", "blob": blob(config)},
            {"input": "dino/preprocessor_config.json", "blob": blob(preprocessor)},
            {"input": "dino/model.safetensors",
             "sha256": hashlib.sha256((dino / "model.safetensors").read_bytes()).hexdigest()},
        ]}
        recipe_run.check_dino(pinned, self.inputs)
        with self.assertRaises(ValueError):
            recipe_run.check_dino({"fetch": pinned["fetch"][1:]}, self.inputs)
        (dino / "model.safetensors").write_bytes(b"other")
        with self.assertRaises(ValueError):
            recipe_run.check_dino(pinned, self.inputs)
        with self.assertRaises(ValueError):
            recipe_run.check_dino(self.recipe, self.inputs)


if __name__ == "__main__":
    unittest.main()
