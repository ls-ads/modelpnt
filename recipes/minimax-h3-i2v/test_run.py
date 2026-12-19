"""python -B -m unittest discover -s recipes/minimax-h3-i2v"""
import json
from pathlib import Path
import re
import sys
import unittest
import unittest.mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import anim_cases  # noqa: E402
import driving_clip  # noqa: E402
import run as recipe_run  # noqa: E402
import stages  # noqa: E402


class MiniMaxH3Test(anim_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("MiniMax H3 Community License Agreement", "European Union", "United Kingdom", "South Korea",
             "United States", "improve any other AI model", "Acceptable Use Policy", "20 million US dollars")
    PRODUCES = "video"
    TERRITORY = True

    def test_it_refuses_until_the_territory_is_confirmed_and_names_the_united_states(self):
        self.assertEqual(self.recipe["params"]["eligible_territory"], "unconfirmed")
        with self.assertRaises(PermissionError) as refused:
            recipe_run.SCRIPT.refuse(self.recipe)
        for place in ("European Union", "United Kingdom", "South Korea", "United States"):
            self.assertIn(place, str(refused.exception))
        confirmed = self.pinned()["recipe"]
        recipe_run.SCRIPT.refuse(confirmed)
        # Confirming the territory never makes the outputs releasable.
        self.assertEqual(confirmed["output_use"], "owner-accepted")

    def test_the_united_states_cannot_be_taken_off_the_excluded_list(self):
        # modelpnt reads this param to keep the Pod out of the country.
        self.assertEqual(self.recipe["params"]["also_excluded"], "US")
        for value in ("", "CA", None):
            recipe = self.pinned()["recipe"]
            if value is None:
                del recipe["params"]["also_excluded"]
            else:
                recipe["params"]["also_excluded"] = value
            with self.assertRaises(PermissionError) as refused:
                recipe_run.SCRIPT.refuse(recipe)
            self.assertIn("also_excluded = US", str(refused.exception))
        recipe_run.SCRIPT.refuse(self.pinned(also_excluded="us, CA")["recipe"])

    def test_the_recipe_and_its_page_say_it_has_not_run(self):
        text = (HERE / "recipe.ini").read_text(encoding="utf-8")
        self.assertIn("NOT RUN", text.splitlines()[1])
        self.assertIn("NOT RUN", recipe_run.__doc__)
        for name in ("runtime", "digests", "api", "vram"):
            self.assertIn(name, self.recipe["unverified"])
        self.assertIn("video video.mp4", text)
        self.assertIn("image source.png, prompt prompt.txt", text)

    def test_the_settings_are_the_models_own_and_others_are_refused(self):
        recipe = self.pinned()["recipe"]
        self.assertEqual(recipe_run.settings(recipe), {"seed": 0, "steps": 50, "frames": 124, "size": 768})
        self.assertEqual(recipe_run.SCRIPT.more(recipe)["workflow"], "fl2va")
        for params in ({"frames": "60"}, {"frames": "125"}, {"size": "770"}, {"size": "1024"}, {"steps": "1"},
                       {"seed": "-1"}, {"guidance": "7.5"}):
            with self.assertRaises(ValueError, msg=params):
                recipe_run.SCRIPT.refuse(self.pinned(**params)["recipe"])
        recipe_run.SCRIPT.refuse(self.pinned(frames="141", size="512", steps="30", seed="7")["recipe"])

    def test_every_large_weight_file_is_held_to_a_digest(self):
        files = recipe_run.weight_files()
        self.assertEqual(len(files), 32)
        self.assertEqual(files["transformer_14_sha256"],
                         "transformer/diffusion_pytorch_model-00014-of-00014.safetensors")
        self.assertEqual(files["text_encoder_01_sha256"], "text_encoder/model-00001-of-00014.safetensors")
        self.assertEqual(files["vae_03_sha256"], "vae/diffusion_pytorch_model-00003-of-00003.safetensors")
        digests = [self.recipe["pins"][name] for name in files]
        self.assertTrue(all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in digests))
        self.assertEqual(len(set(digests)), 32)
        # Each file's folder is one the snapshot asks for, and the other
        # transformer, which this workflow never loads, is not.
        folders = {pattern.split("/")[0] for pattern in recipe_run.SNAPSHOT}
        self.assertLessEqual({path.split("/")[0] for path in files.values()}, folders)
        self.assertNotIn("transformer_ref", folders)
        broken = self.pinned()["recipe"]
        broken["pins"]["vae_01_sha256"] = "not a digest"
        with self.assertRaises(ValueError):
            recipe_run.SCRIPT.refuse(broken)

    def test_the_weights_stage_asks_for_the_pinned_revision_and_checks_every_file(self):
        recipe = self.pinned()["recipe"]
        asked, checked = [], []

        def snapshot(repo, revision, patterns=None):
            asked.append((repo, revision, patterns))
            return "snap"

        def digest(_recipe, name, path):
            checked.append((name, Path(path).as_posix()))
            return {"sha256": "0" * 64, "pinned": True}

        run = stages.Run(self.pinned(), self.out, machine=lambda: "this machine")
        with unittest.mock.patch.object(recipe_run.batch, "fetch_snapshot", snapshot), \
                unittest.mock.patch.object(recipe_run.py_env, "check_digest", digest):
            facts = recipe_run.stage_weights(run, self.inputs)
        self.assertEqual(asked, [("MiniMaxAI/MiniMax-H3", recipe["revision"], recipe_run.SNAPSHOT)])
        self.assertEqual(len(checked), 32)
        self.assertIn(("audio_vae_sha256", "snap/audio_vae/diffusion_pytorch_model.safetensors"), checked)
        self.assertEqual(len(facts["files"]), 32)

    def test_the_install_is_diffusers_at_its_commit_on_the_pinned_torch(self):
        calls = []
        recipe = self.pinned()["recipe"]
        run = stages.Run(self.pinned(), self.out, machine=lambda: "this machine")
        measured = {"python": "3.11.9", "torch": "2.6.0+cu124"}
        patch = unittest.mock.patch.object
        with patch(recipe_run.py_env, "make_venv", lambda r: calls.append("venv")), \
                patch(recipe_run.py_env, "install_torch", lambda r, extra=(): calls.append(("torch", extra))), \
                patch(recipe_run.py_env, "constrain", lambda r, held: calls.append(("hold", held))), \
                patch(recipe_run.batch, "checkout", lambda *words: calls.append(("checkout", *words))), \
                patch(recipe_run.py_env, "pip", lambda *words, cwd=None: calls.append(("pip", words, cwd))), \
                patch(recipe_run.py_env, "measure", lambda modules: measured):
            facts = recipe_run.stage_install(run, self.inputs)
        self.assertEqual(calls[:5], [
            "venv", ("torch", ("torchvision",)), ("hold", {"transformers": "transformers"}),
            ("checkout", "upstream", recipe_run.URL, recipe["pins"]["code"]), ("pip", (".",), "upstream")])
        self.assertEqual(calls[5], ("pip", tuple(recipe_run.PACKAGES), None))
        self.assertEqual(facts, {"environment": measured})

    def test_what_a_run_keeps_has_no_sound_and_records_what_was_measured(self):
        from PIL import Image

        recipe = self.pinned(size="64")["recipe"]
        chosen = dict(recipe_run.settings(self.pinned()["recipe"]), size=64)
        run = stages.Run(dict(self.pinned(), recipe=recipe), self.out, machine=lambda: "this machine")
        frames = np.full((124, 64, 64, 3), 255, dtype=np.uint8)
        frames[:, 24:40, 24:40] = 30
        source = Image.fromarray(frames[0])
        written = {}

        def write(path, images, fps):
            written[Path(path).name] = (len(images), fps)
            Path(path).write_bytes(b"mp4")

        facts = {"peak_vram_bytes": 7, "peak_vram_source": "stand-in",
                 "timings": {"load_s": 1.0, "sampling_s": 2.0}, "gpu": "Test GPU"}
        report = recipe_run.keep(run, frames, source, chosen, facts, write=write, count=lambda path: 124)
        self.assertEqual(written, {"video.mp4": (124, 24), "video-driving.mp4": (52, 10)})
        self.assertEqual(json.loads((self.out / "validation.json").read_text()), report)
        video = report["video"]
        self.assertEqual((video["frames"], video["fps"], video["width"], video["height"], video["square"]),
                         (124, 24, 64, 64, True))
        self.assertEqual((video["seed"], video["steps"], video["sampling_s"], video["peak_vram_bytes"]),
                         (0, 50, 2.0, 7))
        self.assertIn("none", video["audio"])
        self.assertEqual((report["driving"]["frames"], report["driving"]["fps"]), (52, 10))
        self.assertLessEqual(report["driving"]["frames"], 60)
        self.assertEqual(set(report["fitness"]), {"background", "camera", "first_frame", "judged"})
        self.assertEqual(report["fitness"]["first_frame"]["silhouette_iou"], 1.0)
        self.assertEqual([still["frame"] for still in report["previews"]], [0, 41, 82, 123])
        names = sorted(path.name for path in self.out.iterdir())
        self.assertLessEqual(set(names), set(recipe["outputs"]))
        self.assertEqual(len([name for name in names if name.startswith("preview-")]), 4)
        # A file that does not read back as it was written is a failure.
        with self.assertRaises(RuntimeError):
            recipe_run.keep(run, frames, source, chosen, facts, write=write, count=lambda path: 100)

    def test_the_prompt_reaches_the_pipeline_and_no_file(self):
        self.assertEqual(self.recipe["inputs"], ["source.png", "prompt.txt"])
        source = (HERE / "run.py").read_text(encoding="utf-8")
        self.assertIn('workflow=WORKFLOW', source)
        self.assertNotIn("guidance_scale", source)
        self.assertNotIn("negative_prompt", source)
        self.assertNotRegex(source, r"audio=|audio_sample_rate")
        self.assertEqual(driving_clip.FPS, 24)


if __name__ == "__main__":
    import unittest.mock  # noqa: F401
    unittest.main()
