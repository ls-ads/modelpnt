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

    def test_the_unirig_runs_failures_are_met_here_too(self):
        self.assertIn("libEGL.so.1", recipe_run.LIBRARIES)
        source = (HERE / "run.py").read_text(encoding="utf-8")
        self.assertIn("py_env.system_libraries(LIBRARIES)", source)
        self.assertIn('{"tokenrig_sha256": upstream / TOKENRIG, "skin_vae_sha256": upstream / SKIN_VAE}', source)
        self.assertNotIn("weights_only=False", source)

    def test_what_upstream_leaves_open_ended_is_held_before_its_requirements_install(self):
        pins = self.recipe["pins"]
        self.assertEqual((pins["diffusers"], pins["transformers"], pins["bpy"], pins["numpy"]),
                         ("0.37.1", "4.57.6", "4.2.0", "1.26.4"))
        self.assertEqual(sorted(recipe_run.HELD), ["bpy", "diffusers", "numpy", "transformers"])
        source = (HERE / "run.py").read_text(encoding="utf-8")
        self.assertLess(source.index("py_env.constrain(recipe, HELD)"),
                        source.index('py_env.pip("-r", "requirements.txt"'))
        for name in recipe_run.HELD.values():
            self.assertIn(name, recipe_run.needs(self.recipe))

    def test_what_upstream_imports_and_does_not_list_is_installed_and_checked_at_install(self):
        self.assertEqual(recipe_run.UNLISTED, ("scipy",))
        for name in ("demo", "bpy_server", "scipy", "open3d"):
            self.assertIn(name, recipe_run.IMPORTS)
        source = (HERE / "run.py").read_text(encoding="utf-8")
        self.assertLess(source.index("py_env.pip(*UNLISTED)"), source.index("py_env.import_check(IMPORTS"))


if __name__ == "__main__":
    unittest.main()
