"""python -B -m unittest discover -s recipes/stable-audio-3"""
import json
from pathlib import Path
import re
import sys
import tarfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import anim_cases  # noqa: E402
import run as recipe_run  # noqa: E402
import sfx_generate  # noqa: E402
import stages  # noqa: E402
from test_sound_check import tone, write  # noqa: E402

REPO = "stabilityai/stable-audio-3-small-sfx"


class StableAudio3Test(anim_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("Stability AI Community License Agreement", "1,000,000 US dollars", "registered",
             "Acceptable Use Policy", "foundational generative AI model", "Gemma Terms of Use")
    GATED = [REPO]
    PRODUCES = "audio"

    def test_the_recipe_states_its_licence_use_and_gates(self):
        """As every rigging and motion recipe does, except that this one's
        weights are gated: it names the repository the person must be
        granted and pins the files modelpnt stages for them."""
        recipe = self.recipe
        self.assertRegex(recipe["revision"], anim_cases.COMMIT)
        self.assertRegex(recipe["pins"]["code"], anim_cases.COMMIT)
        self.assertEqual(recipe["licence"], "LicenseRef-Stability-AI-Community")
        self.assertIn(f"https://huggingface.co/{REPO}/blob/{recipe['revision']}/LICENSE.md", recipe["licence_url"])
        self.assertEqual(recipe["output_use"], self.USE)
        self.assertEqual(self.job["out_name"], "out")
        self.assertTrue(recipe["restriction"].endswith("."))
        for word in self.WORDS:
            self.assertIn(word, recipe["restriction"])
        self.assertEqual((recipe["checkpoint"], recipe["gated"]), (REPO, self.GATED))
        self.assertEqual(recipe["produces"], self.PRODUCES)
        self.assertIn("runtime", recipe["unverified"])
        # What was not read is said, not passed over.
        for name in ("gemma_terms", "acceptable_use", "other_variants", "flash_attention"):
            self.assertIn(name, recipe["unverified"])
        # No Hugging Face token is in the recipe, and no code here asks for one.
        text = (HERE / "recipe.ini").read_text(encoding="utf-8")
        self.assertNotRegex(text, r"hf_[A-Za-z0-9]{20,}")
        source = "".join((HERE / name).read_text(encoding="utf-8") for name in ("run.py", "sfx_generate.py"))
        for word in ("HF_TOKEN", "snapshot_download", "hf_hub_download", "fetch_snapshot", "token="):
            self.assertNotIn(word, source)

    def test_it_takes_a_file_of_prompts_and_gives_an_archive_of_sounds(self):
        recipe = self.recipe
        self.assertEqual(recipe["inputs"][0], "prompt.txt")
        self.assertEqual(recipe["inputs"][1:], [recipe_run.staged(name) for name in recipe_run.FILES])
        self.assertEqual(recipe["outputs"], ["sounds.tar", "sounds.json", "preview.png", "validation.json",
                                             "result.json"])
        self.assertEqual(recipe_run.SCRIPT.product, "sounds.tar")
        text = (HERE / "recipe.ini").read_text(encoding="utf-8")
        self.assertIn("takes = prompt prompt.txt", text)
        self.assertIn("product = audio sounds.tar", text)
        self.assertEqual(recipe["params"], {"seconds": "5", "seed": "0", "variations": "1", "steps": "8",
                                            "guidance": "1.0"})

    def test_every_gated_file_is_pinned_from_the_checkpoint_at_its_revision(self):
        recipe = self.recipe
        fetched = {item["input"]: item for item in recipe["fetch"]}
        self.assertEqual(sorted(fetched), sorted(recipe_run.staged(name) for name in recipe_run.FILES))
        for name in recipe_run.FILES:
            item = fetched[recipe_run.staged(name)]
            self.assertEqual((item["repo"], item["revision"], item["path"]), (REPO, recipe["revision"], name))
            # Large files by SHA-256, small ones by Git blob id.
            large = name.endswith((".safetensors", "tokenizer.json", "tokenizer.model"))
            self.assertEqual(bool(item["sha256"]), large, name)
            self.assertEqual(bool(item["blob"]), not large, name)
        self.assertEqual(len({item["sha256"] or item["blob"] for item in fetched.values()}), len(fetched))
        # The licence, the card and the picture are not weights.
        for item in fetched.values():
            self.assertNotRegex(item["path"], r"(?i)licen|readme|\.png")
        # A recipe that lost a line, or points one elsewhere, does not start.
        short = dict(recipe, fetch=recipe["fetch"][1:])
        with self.assertRaises(ValueError) as refused:
            recipe_run.SCRIPT.refuse(short)
        self.assertIn("[fetch]", str(refused.exception))
        moved = [dict(item, repo="someone/else") for item in recipe["fetch"]]
        with self.assertRaises(ValueError):
            recipe_run.SCRIPT.refuse(dict(recipe, fetch=moved))

    def test_a_choice_upstream_cannot_take_is_refused_before_anything_starts(self):
        for params in ({"seconds": "0"}, {"seconds": "121"}, {"seed": "-1"}, {"variations": "0"},
                       {"variations": "9"}, {"steps": "0"}, {"guidance": "strong"}, {"guidance": "0.5"}):
            with self.assertRaises(ValueError, msg=params):
                recipe_run.SCRIPT.refuse(self.pinned(**params)["recipe"])
        recipe_run.SCRIPT.refuse(self.pinned(seconds="120", variations="8", guidance="7")["recipe"])

    def test_the_install_is_upstreams_checkout_and_its_locked_versions(self):
        wanted = recipe_run.packages(self.recipe)
        for word in ("transformers==5.8.0", "huggingface-hub==1.7.1", "numpy==2.2.6", "einops-exts==0.0.4",
                     "pillow==12.3.0"):
            self.assertIn(word, wanted)
        pins = self.recipe["pins"]
        self.assertEqual((pins["python"], pins["torch"], pins["torchaudio"]), ("3.10", "2.7.1", "2.7.1"))
        self.assertTrue(pins["torch_index"].startswith("https://download.pytorch.org/whl/cu"))
        # Upstream's package is imported from the checkout, never built.
        self.assertFalse([word for word in wanted if word.startswith(".")])
        self.assertIn("stable_audio_3", recipe_run.IMPORTS)

    def test_the_settings_hold_every_choice_and_no_prompt(self):
        told = recipe_run.settings(self.recipe, Path("work"), Path("upstream"))
        self.assertEqual((told["model"], told["seconds"], told["seed"], told["variations"], told["steps"],
                          told["guidance"]), ("small-sfx", 5, 0, 1, 8, 1.0))
        self.assertEqual(Path(told["prompt_file"]).name, "prompt.txt")
        self.assertNotIn("prompt", [name for name in told if name != "prompt_file"])
        path = self.root / "settings.json"
        path.write_text(json.dumps(told), encoding="utf-8")
        self.assertEqual(sfx_generate.read_settings(path), told)
        path.write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            sfx_generate.read_settings(path)

    def test_the_staged_weights_are_checked_and_become_the_pinned_snapshot(self):
        recipe = dict(self.recipe)
        # Stand-ins for the files, pinned by what they really hash to.
        recipe["fetch"] = []
        for name in recipe_run.FILES:
            path = self.inputs / recipe_run.staged(name)
            item = {"input": recipe_run.staged(name), "repo": REPO, "revision": recipe["revision"], "path": name,
                    "sha256": None, "blob": None}
            item["sha256" if name.endswith(".safetensors") else "blob"] = (
                stages.sha256(path) if name.endswith(".safetensors") else stages.git_blob(path))
            recipe["fetch"].append(item)
        run = stages.Run(dict(self.job, recipe=recipe), self.out, machine=lambda: "this machine")
        facts = recipe_run.stage_weights(run, self.inputs)
        self.assertEqual((facts["repository"], facts["files"]), (REPO, len(recipe_run.FILES)))
        hub = self.root / "hf" / "hub" / "models--stabilityai--stable-audio-3-small-sfx"
        self.assertEqual((hub / "refs" / "main").read_text(), recipe["revision"])
        snapshot = hub / "snapshots" / recipe["revision"]
        self.assertEqual(sorted(p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()),
                         sorted(recipe_run.FILES))
        # A file that is not the pinned one stops the stage.
        (self.inputs / recipe_run.staged("model_config.json")).write_text("{}")
        with self.assertRaises(ValueError) as refused:
            recipe_run.stage_weights(run, self.inputs)
        self.assertIn("model_config.json", str(refused.exception))

    def test_the_prompt_file_is_one_to_thirty_two_lines_and_errors_never_repeat_it(self):
        path = self.root / "prompt.txt"
        path.write_text("\ufeffa door creaks\n\n  glass breaks  \r\n", encoding="utf-8")
        self.assertEqual(sfx_generate.read_prompts(path), ["a door creaks", "glass breaks"])
        for text in ("", "\n\n", "x\n" * 33, "fine\n" + "y" * 401, "fine\nsecret\x07bell"):
            path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError) as refused:
                sfx_generate.read_prompts(path)
            self.assertNotIn("secret", str(refused.exception))
            self.assertNotIn("yyy", str(refused.exception))
        path.write_bytes(b"\xff\xfe\x00")
        with self.assertRaises(ValueError):
            sfx_generate.read_prompts(path)
        self.assertEqual(sfx_generate.sound_name(3, 2), "03-2.wav")
        self.assertEqual(sfx_generate.sound_name(32, 8), "32-8.wav")

    def test_a_failure_is_logged_without_the_callers_words(self):
        prompts = ["a door", "a door creaks open slowly"]
        text = sfx_generate.redact("ValueError: bad 'a door creaks open slowly' and 'a door'", prompts)
        self.assertEqual(text, "ValueError: bad '<line 2>' and '<line 1>'")
        source = (HERE / "sfx_generate.py").read_text(encoding="utf-8") + (HERE / "run.py").read_text(encoding="utf-8")
        # No prompt goes on a command line, and upstream's own command,
        # which takes them as arguments, is not what runs.
        self.assertNotIn("--prompt", source)
        self.assertNotRegex(source, r"print\([^)]*prompt[^_]")

    def test_generate_writes_each_sound_the_index_the_sheet_and_the_archive(self):
        job = self.pinned(variations="2")
        (self.inputs / "prompt.txt").write_text("a low hum\na high whistle\n", encoding="utf-8")
        run = stages.Run(job, self.out, machine=lambda: "this machine")

        def commands(listed, _cwd):
            """Stands in for upstream: two takes of two lines, as files."""
            (_label, words, report), = listed
            self.assertEqual(Path(words[1]).name, "sfx_generate.py")
            self.assertEqual(len(words), 3)
            told = json.loads(Path(words[2]).read_text(encoding="utf-8"))
            sounds = []
            for line, pitch in ((1, 110), (2, 3000)):
                for take in (1, 2):
                    name = sfx_generate.sound_name(line, take)
                    write(Path(told["folder"]) / name, tone(pitch + 40 * take, seconds=0.5))
                    sounds.append({"line": line, "take": take, "file": name, "seed": take - 1, "generate_s": 0.25})
            Path(report).write_text(json.dumps({
                "model": told["model"], "sample_rate": 44100, "load_s": 3.0, "sounds": sounds,
                "half_precision": True, "device": "cuda", "torch_peak_bytes": 7, "gpu": "Test GPU",
                "torch": "2.7.1"}), encoding="utf-8")
            return {"peak_vram_bytes": 9, "peak_vram_source": "test", "timings": {"generate_s": 1.5}, "gpu": "Test GPU"}

        with mock.patch.object(recipe_run.anim, "run_commands", side_effect=commands):
            facts = recipe_run.stage_generate(run, self.inputs)
        self.assertEqual(facts["peak_vram_bytes"], 9)
        names = ["01-1.wav", "01-2.wav", "02-1.wav", "02-2.wav"]
        self.assertEqual(sorted(p.name for p in (self.out / "sounds").iterdir()), names)
        listing = json.loads((self.out / "sounds.json").read_text())
        self.assertEqual([(s["line"], s["take"], s["file"], s["seed"], s["seconds"], s["channels"])
                          for s in listing["sounds"]],
                         [(1, 1, "sounds/01-1.wav", 0, 0.5, 2), (1, 2, "sounds/01-2.wav", 1, 0.5, 2),
                          (2, 1, "sounds/02-1.wav", 0, 0.5, 2), (2, 2, "sounds/02-2.wav", 1, 0.5, 2)])
        with tarfile.open(self.out / "sounds.tar") as archive:
            self.assertEqual(archive.getnames(), ["sounds.json", *names])
        self.assertEqual((self.out / "preview.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        report = json.loads((self.out / "validation.json").read_text())
        self.assertTrue(report["checks"]["ok"])
        self.assertEqual((report["checks"]["sounds"], report["lines"], report["preview"]["panels"]), (4, 2, 4))
        self.assertEqual(report["request"], {"model": "small-sfx", "seconds": 5, "seed": 0, "variations": 2,
                                             "steps": 8, "guidance": 1.0})
        self.assertEqual(report["sampling"]["generate_s_total"], 1.0)
        self.assertEqual({s["sample_rate"] for s in report["sounds"]}, {44100})
        # Nothing the run wrote repeats a line of the prompt file.
        for path in self.out.rglob("*"):
            if path.is_file() and path.suffix in (".json", ".tar"):
                self.assertNotIn(b"a low hum", path.read_bytes(), path.name)
                self.assertNotIn(b"whistle", path.read_bytes(), path.name)
        told = (self.root / "sfx" / "settings.json").read_text()
        self.assertNotIn("hum", told)

    def test_a_batch_of_nothing_but_silence_fails_after_saying_so(self):
        run = stages.Run(self.pinned(), self.out, machine=lambda: "this machine")
        (self.inputs / "prompt.txt").write_text("anything\n", encoding="utf-8")

        def commands(listed, _cwd):
            (_label, words, report), = listed
            told = json.loads(Path(words[2]).read_text(encoding="utf-8"))
            write(Path(told["folder"]) / "01-1.wav", tone(440, seconds=0.2, level=0))
            Path(report).write_text(json.dumps({
                "model": "small-sfx", "sample_rate": 44100, "load_s": 1.0, "half_precision": True, "device": "cuda",
                "torch_peak_bytes": 1, "gpu": "", "torch": "2.7.1",
                "sounds": [{"line": 1, "take": 1, "file": "01-1.wav", "seed": 0, "generate_s": 0.1}]}))
            return {"peak_vram_bytes": 1, "peak_vram_source": "test", "timings": {}, "gpu": ""}

        with mock.patch.object(recipe_run.anim, "run_commands", side_effect=commands), \
                self.assertRaises(RuntimeError) as refused:
            recipe_run.stage_generate(run, self.inputs)
        self.assertIn("silent", str(refused.exception))
        report = json.loads((self.out / "validation.json").read_text())
        self.assertEqual((report["checks"]["ok"], report["checks"]["silent"]), (False, ["01-1.wav"]))

    def test_the_readme_names_what_the_recipe_pins(self):
        text = (HERE / "README.md").read_text(encoding="utf-8")
        for word in (self.recipe["revision"], self.recipe["pins"]["code"], REPO, "sounds.tar", "preview.png"):
            self.assertIn(word, text)
        self.assertFalse(re.search(r"hf_[A-Za-z0-9]{20,}", text))


if __name__ == "__main__":
    unittest.main()
