"""python -B -m unittest discover -s recipes/moss-soundeffect-v2"""
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import anim_cases  # noqa: E402
import moss_generate  # noqa: E402
import run as recipe_run  # noqa: E402
import stages  # noqa: E402


class MossSoundEffectTest(anim_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "releasable"
    PRODUCES = "audio"

    def test_it_takes_a_file_of_lines_and_gives_an_archive_of_sounds(self):
        recipe = self.recipe
        self.assertEqual(recipe["inputs"], ["prompt.txt"])
        self.assertEqual(recipe_run.SCRIPT.product, "sounds.tar")
        text = (HERE / "recipe.ini").read_text(encoding="utf-8")
        self.assertIn("takes = prompt prompt.txt", text)
        self.assertIn("product = audio sounds.tar", text)
        for name in ("sounds.json", "preview.png", "validation.json"):
            self.assertIn(name, recipe["outputs"])
        # The licence is the code's own, at the commit the code is pinned to.
        self.assertEqual(recipe["licence"], "Apache-2.0")
        self.assertIn(recipe["pins"]["code"], recipe["licence_url"])
        # What could not be read is said, not left out.
        for name in ("weights_licence", "vae_origin", "training_data"):
            self.assertIn(name, recipe["unverified"])

    def test_every_weight_file_is_held_to_a_digest(self):
        pins = self.recipe["pins"]
        for name in recipe_run.DIGESTS:
            self.assertRegex(pins[name], r"^[0-9a-f]{64}$", name)
        self.assertEqual(len({pins[name] for name in recipe_run.DIGESTS}), 5)
        with self.assertRaises(ValueError):
            recipe_run.check(dict(self.recipe, pins=dict(pins, vae_sha256="abc")))
        # Every file with weights in it is one of them, and is fetched.
        heavy = [path for path in recipe_run.DIGESTS.values() if path.endswith((".safetensors", ".pth"))]
        self.assertEqual(len(heavy), 4)
        self.assertFalse([path for path in recipe_run.FILES if path.endswith((".safetensors", ".pth", ".bin"))])
        self.assertEqual(self.recipe["gated"], [])
        folder = recipe_run.model_folder(self.recipe)
        self.assertIn(self.recipe["revision"], folder.parts)

    def test_the_settings_hold_every_choice_and_no_prompt(self):
        told = recipe_run.settings(self.recipe, Path("work"), Path("upstream"))
        # Upstream's defaults, and five seconds a sound.
        self.assertEqual((told["seconds"], told["seed"], told["variations"], told["steps"], told["guidance"],
                          told["shift"]), (5.0, 0, 1, 100, 4.0, 5.0))
        self.assertEqual(Path(told["prompt_file"]).name, "prompt.txt")
        self.assertNotIn("prompt", [name for name in told if name != "prompt_file"])
        moss_generate.read_settings(self.write(told))
        with self.assertRaises(ValueError):
            moss_generate.read_settings(self.write({"seconds": 5}))
        long = recipe_run.settings(self.pinned(seconds="12.34", variations="3")["recipe"], Path("w"), Path("u"))
        self.assertEqual((long["seconds"], long["variations"]), (12.3, 3))

    def write(self, value):
        path = self.root / "settings.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def test_a_choice_upstream_cannot_take_is_refused_before_anything_starts(self):
        for params in ({"seconds": "31"}, {"seconds": "0"}, {"seconds": "long"}, {"variations": "0"},
                       {"variations": "9"}, {"seed": "-1"}, {"steps": "0"}, {"guidance": "0.5"}, {"shift": "0"}):
            with self.assertRaises(ValueError, msg=params):
                recipe_run.SCRIPT.refuse(self.pinned(**params)["recipe"])
        recipe_run.SCRIPT.refuse(self.pinned(seconds="30", variations="8")["recipe"])

    def test_the_install_is_what_upstream_imports_at_upstreams_pins(self):
        wanted = recipe_run.packages(self.recipe)
        for word in ("transformers==4.57.1", "diffusers==0.37.1", "descript-audiotools==0.7.2", "numpy==1.26.4",
                     "soundfile==0.13.1"):
            self.assertIn(word, wanted)
        # The demo's web server is not part of making a sound.
        self.assertFalse([word for word in wanted if word.startswith(("gradio", "torchcodec"))])
        self.assertEqual(self.recipe["pins"]["python"], "3.12")
        self.assertTrue(self.recipe["pins"]["torch_index"].endswith("/cu128"))

    def test_the_generating_script_reads_the_lines_itself_and_prints_none(self):
        source = (HERE / "moss_generate.py").read_text(encoding="utf-8")
        self.assertIn('sounds.read_prompts(settings["prompt_file"])', source)
        entry = (HERE / "run.py").read_text(encoding="utf-8")
        self.assertNotIn("--prompt", entry + source)
        # The one line it prints for a sound names the file, not the text.
        prints = [line for line in source.splitlines() if "print(" in line]
        self.assertEqual(len(prints), 1)
        self.assertNotIn("lines[", prints[0])
        # Upstream's own script turns compilation off, and so does this.
        self.assertIn('os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")', source)
        self.assertEqual(moss_generate.quiet([3, 2, 1]), [3, 2, 1])

    def made(self, run, lines, variations, silent=()):
        """Stand in for the generating process: write each sound it would
        have written, and its report."""
        try:
            import numpy
            import soundfile
        except ImportError:
            self.skipTest("soundfile is in the recipe's environment, not here")
        folder = self.root / "moss" / "sounds"
        folder.mkdir(parents=True)
        report = []
        for line, take, name in recipe_run.sounds.names(lines, variations):
            wave = 0.5 * numpy.sin(numpy.arange(48000 * 5) * 0.05 * line)
            if name in silent:
                wave = wave * 0
            soundfile.write(str(folder / name), wave, 48000, subtype="PCM_24")
            report.append({"line": line, "take": take, "file": name, "seed": take - 1, "generate_s": 2.0 + line,
                           "peak_before_writing": 0.5})
        told = dict(recipe_run.choices(run.recipe), folder=str(folder))
        return {"sounds": report, "load_s": 9.0, "sample_rate": 48000, "subtype": "PCM_24",
                "torch_peak_bytes": 7, "compiled": False}, told

    def test_every_sound_is_kept_indexed_measured_drawn_and_packed(self):
        job = self.pinned(variations="2")
        run = stages.Run(job, self.out)
        made, told = self.made(run, 3, 2)
        recipe_run.collect(run, made, told, 3)
        index = json.loads((self.out / "sounds.json").read_text(encoding="utf-8"))
        self.assertEqual([item["file"] for item in index["sounds"]],
                         [f"sounds/0{line}-{take}.wav" for line in (1, 2, 3) for take in (1, 2)])
        self.assertEqual((index["sample_rate"], index["format"], index["lines"]), (48000, "WAV PCM_24", 3))
        for item in index["sounds"]:
            self.assertEqual(set(item), {"line", "take", "file", "duration_s", "seed", "bytes", "sha256"})
            self.assertEqual(item["duration_s"], 5.0)
            self.assertEqual(stages.sha256(self.out / item["file"]), item["sha256"])
        with tarfile.open(self.out / "sounds.tar") as archive:
            self.assertEqual(archive.getnames(), ["sounds.json", *[item["file"] for item in index["sounds"]]])
        report = json.loads((self.out / "validation.json").read_text(encoding="utf-8"))
        self.assertEqual((report["count"], report["check"]["ok"]), (6, True))
        one = report["sounds"]["sounds/02-1.wav"]
        self.assertEqual((one["sample_rate"], one["channels"], one["duration_s"], one["generate_s"]),
                         (48000, 1, 5.0, 4.0))
        self.assertAlmostEqual(one["peak_dbfs"], -6.02, places=1)
        self.assertEqual(report["sampling"]["sound_s"], {"mean": 4.0, "least": 3.0, "most": 5.0})
        self.assertEqual(report["preview"]["panels"], 6)
        self.assertTrue((self.out / "preview.png").is_file())

    def test_a_silent_sound_is_named_and_a_missing_one_ends_the_run(self):
        run = stages.Run(self.pinned(), self.out)
        made, told = self.made(run, 2, 1, silent=("02-1.wav",))
        recipe_run.collect(run, made, told, 2)
        check = json.loads((self.out / "validation.json").read_text(encoding="utf-8"))["check"]
        self.assertEqual((check["ok"], check["silent"]), (False, ["sounds/02-1.wav"]))
        with self.assertRaises(RuntimeError) as ended:
            recipe_run.collect(run, made, told, 3)
        self.assertIn("03-1.wav", str(ended.exception))


class SettingsTest(unittest.TestCase):
    def test_settings_must_name_every_path_and_choice(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            path = Path(folder) / "settings.json"
            path.write_text("{}", encoding="utf-8")
            moss_generate.read_settings(path)


if __name__ == "__main__":
    unittest.main()
