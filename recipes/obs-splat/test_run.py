"""python -B -m unittest discover -s recipes/obs-splat"""
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import anim_cases  # noqa: E402
import obs_upscale  # noqa: E402
import run as recipe_run  # noqa: E402


class ObsSplatTest(anim_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "releasable"
    PRODUCES = "video"

    def test_it_takes_a_video_and_gives_a_video(self):
        recipe = self.recipe
        self.assertEqual(recipe["inputs"], ["video.mp4"])
        self.assertEqual(recipe_run.SCRIPT.product, "video.mp4")
        text = (HERE / "recipe.ini").read_text(encoding="utf-8")
        # So it can sit between a recipe that makes a clip and one that reads one.
        self.assertIn("takes = video video.mp4", text)
        self.assertIn("product = video video.mp4", text)
        for name in ("preview-0.png", "preview-1.png", "validation.json"):
            self.assertIn(name, recipe["outputs"])
        # Its own two files travel with the entry script.
        self.assertIn("obs_upscale.py", text)
        self.assertIn("upscale_check.py", text)

    def test_the_command_is_upstreams_options_on_folders_of_frames(self):
        words = recipe_run.upscale_command(self.recipe, "w.safetensors", "in", "out", 16.0, "report.json")
        self.assertTrue(words[1].endswith("obs_upscale.py"))
        self.assertEqual(words[2:5], ["--report", "report.json", "upscale"])
        for option, value in (("--input", "in"), ("--out", "out"), ("--weights", "w.safetensors"), ("--scale", "2"),
                              ("--time-scale", "1"), ("--fps", "16"), ("--output-format", "png"), ("--tile", "auto"),
                              ("--backend", "auto"), ("--device", "cuda")):
            self.assertEqual(words[words.index(option) + 1], value)
        # A rate that is not whole keeps its fraction.
        self.assertIn("29.97", recipe_run.upscale_command(self.recipe, "w", "i", "o", 29.97, "r"))
        larger = self.pinned(scale="4", time_scale="2", tile="256", backend="pytorch")["recipe"]
        words = recipe_run.upscale_command(larger, "w", "i", "o", 16.0, "r")
        for option, value in (("--scale", "4"), ("--time-scale", "2"), ("--tile", "256"), ("--backend", "pytorch")):
            self.assertEqual(words[words.index(option) + 1], value)
        # The wrapper hands upstream everything after its own two words.
        self.assertEqual(obs_upscale.split(words[2:]), ("r", words[4:]))
        self.assertEqual(obs_upscale.split(["info", "--json"]), (None, ["info", "--json"]))

    def test_the_defaults_are_twice_the_size_and_the_same_frames(self):
        params = self.recipe["params"]
        self.assertEqual((params["scale"], params["time_scale"], params["tile"], params["backend"]),
                         ("2", "1", "auto", "auto"))
        self.assertEqual((recipe_run.scale(self.recipe), recipe_run.time_scale(self.recipe)), (2, 1))

    def test_a_choice_upstream_cannot_take_is_refused_before_anything_starts(self):
        for name, value in (("scale", "3"), ("scale", "1"), ("scale", "16"), ("time_scale", "0"), ("time_scale", "3"),
                            ("tile", "100"), ("tile", "big"), ("backend", "cpu")):
            with self.assertRaises(ValueError, msg=f"{name}={value}"):
                recipe_run.SCRIPT.refuse(self.pinned(**{name: value})["recipe"])
        with self.assertRaises(ValueError):
            recipe_run.check(dict(self.recipe, pins=dict(self.recipe["pins"], weights_sha256="abc")))
        with self.assertRaises(ValueError):
            recipe_run.check(dict(self.recipe, pins=dict(self.recipe["pins"], torch_index="http://plain")))

    def test_the_weights_are_one_file_held_to_a_digest_at_one_revision(self):
        self.assertEqual(self.recipe["checkpoint"], "LatrixLabs/obs-splat")
        self.assertRegex(self.recipe["revision"], r"^[0-9a-f]{40}$")
        self.assertRegex(self.recipe["pins"]["weights_sha256"], r"^[0-9a-f]{64}$")
        asked = {}

        def download(repo, revision, token, allow_patterns, cache_dir):
            asked.update(repo=repo, revision=revision, token=token, patterns=allow_patterns)
            folder = Path(cache_dir) / "snapshot"
            folder.mkdir(parents=True)
            (folder / recipe_run.WEIGHTS).write_bytes(b"stand-in")
            return str(folder)

        import batch
        import stages

        run = stages.Run(self.pinned(), self.out, machine=lambda: "this machine")
        fetch = batch.fetch_snapshot
        with mock.patch.object(batch, "fetch_snapshot", lambda *a, **k: fetch(*a, download=download, **k)):
            # A stand-in file is not the pinned one, and the stage says so.
            with self.assertRaises(ValueError) as refused:
                recipe_run.stage_weights(run, self.inputs)
        self.assertIn("wrong SHA-256", str(refused.exception))
        self.assertEqual((asked["repo"], asked["revision"], asked["token"], asked["patterns"]),
                         ("LatrixLabs/obs-splat", self.recipe["revision"], False, ["obssplat.safetensors"]))

    def test_the_install_is_pinned_and_torch_comes_first(self):
        wanted = recipe_run.packages(self.recipe)
        for word in ("numpy==2.2.6", "opencv-python-headless==4.12.0.88", "safetensors==0.5.3",
                     "imageio-ffmpeg==0.6.0"):
            self.assertIn(word, wanted)
        # torch is not upstream's dependency: it is installed first, from
        # its own index, and upstream's package after it without any.
        self.assertFalse([word for word in wanted if word.startswith(("torch", "triton", "obs"))])
        self.assertEqual((self.recipe["pins"]["python"], self.recipe["pins"]["torch"]), ("3.12", "2.14.1"))
        self.assertTrue(self.recipe["pins"]["torch_index"].endswith("/cu126"))
        source = (HERE / "run.py").read_text(encoding="utf-8")
        self.assertIn('options=["--no-deps"]', source)
        self.assertLess(source.index("py_env.install_torch"), source.index('batch.checkout("upstream"'))

    def test_upstreams_printed_report_is_kept_and_still_printed(self):
        printed = 'compiling kernels\n{\n  "seconds": 2.5,\n  "output_size": [\n    1248,\n    1248\n  ]\n}\n'
        self.assertEqual(obs_upscale.last_object(printed), {"seconds": 2.5, "output_size": [1248, 1248]})
        self.assertIsNone(obs_upscale.last_object("nothing of the kind\n"))
        self.assertIsNone(obs_upscale.last_object("{\n  broken\n"))

        def upstream(words):
            print(printed, end="")
            return 0

        cli = mock.Mock(main=upstream)
        shown = io.StringIO()
        with mock.patch.dict(sys.modules, {"obssplat": mock.Mock(cli=cli), "obssplat.cli": cli}), \
                contextlib.redirect_stdout(shown):
            code = obs_upscale.main(["--report", str(self.root / "report.json"), "upscale"])
        self.assertEqual((code, shown.getvalue()), (0, printed))
        self.assertIn('"seconds": 2.5', (self.root / "report.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
