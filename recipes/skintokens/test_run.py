"""python -B -m unittest discover -s recipes/skintokens"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import anim_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class SkinTokensTest(anim_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "releasable"
    PRODUCES = "rig"

    def test_it_takes_a_mesh_and_runs_upstreams_command(self):
        self.assertEqual(self.recipe["inputs"], ["mesh.glb"])
        words = recipe_run.command(self.recipe, "m.glb", "r.glb")
        self.assertEqual(words[1:], ["demo.py", "--input", "m.glb", "--output", "r.glb", "--use_transfer"])
        plain = dict(self.recipe, params={"use_transfer": "false"})
        self.assertNotIn("--use_transfer", recipe_run.command(plain, "m.glb", "r.glb"))
        with self.assertRaises(ValueError):
            recipe_run.SCRIPT.refuse(dict(self.recipe, params={"use_transfer": "maybe"}))

    def test_the_language_model_arrives_without_its_weights(self):
        # Upstream builds its own network from Qwen3-0.6B's configuration.
        self.assertEqual(recipe_run.QWEN_SKIPPED, ["*.bin", "*.safetensors"])
        self.assertEqual(self.recipe["pins"]["qwen_repo"], "Qwen/Qwen3-0.6B")
        for name in ("tokenrig_sha256", "skin_vae_sha256"):
            self.assertRegex(self.recipe["pins"][name], r"^[0-9a-f]{64}$")
        self.assertIn("torch2.7", self.recipe["pins"]["flash_attn_wheel"])


if __name__ == "__main__":
    unittest.main()
