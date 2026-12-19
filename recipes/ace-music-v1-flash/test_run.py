"""python -B -m unittest discover -s recipes/ace-music-v1-flash"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import ace_generate  # noqa: E402
import anim_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class AceMusicFlashTest(anim_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("ACE Music v1 Flash Community License Agreement", "500,000", "main purpose is generating music",
             "attribution ACE Music", "acemusic.ai", "train, distil or improve", "acceptable-use policy",
             "real, identifiable singer")
    PRODUCES = "audio"

    def test_it_takes_a_description_and_lyrics_and_gives_a_song(self):
        recipe = self.recipe
        self.assertEqual(recipe["inputs"], ["prompt.txt", "lyrics.txt"])
        self.assertEqual(recipe_run.SCRIPT.product, "song.flac")
        text = (HERE / "recipe.ini").read_text(encoding="utf-8")
        self.assertIn("takes = prompt prompt.txt, prompt lyrics.txt", text)
        self.assertIn("product = audio song.flac", text)
        self.assertEqual(recipe["outputs"], ["song.flac", "preview.png", "validation.json", "result.json"])
        # The licence is the model's own, read at the pinned revision.
        self.assertEqual(recipe["licence"], "LicenseRef-ACE-Music-v1-Flash-Community")
        self.assertIn(recipe["revision"], recipe["licence_url"])
        self.assertEqual(recipe["gated"], [])
        # A cheap test by default, and never past upstream's limit.
        self.assertEqual((recipe["params"]["seconds"], recipe["params"]["lm"]), ("30", "bf16"))
        self.assertEqual(recipe_run.MAX_SECONDS, 600)

    def test_every_weight_file_is_held_to_a_digest(self):
        pins = self.recipe["pins"]
        names = recipe_run.digests(self.recipe)
        self.assertEqual(names[0], "lm_sha256")
        self.assertEqual(len(names), 6)
        every = set(names)
        for choice in recipe_run.LM_FOLDERS:
            if choice != "bf16":
                every |= set(recipe_run.digests(self.pinned(lm=choice, lm_backend="vllm")["recipe"]))
        self.assertEqual(len(every), 10)
        for name in every:
            self.assertRegex(pins[name], r"^[0-9a-f]{64}$", name)
        self.assertEqual(len({pins[name] for name in every}), len(every))
        with self.assertRaises(ValueError):
            recipe_run.check(dict(self.recipe, pins=dict(pins, dit_sha256="abc")))
        # Only the folders this configuration loads are fetched.
        source = (HERE / "run.py").read_text(encoding="utf-8")
        self.assertIn('patterns=[f"{folder}/*", "dit/*", "decoder/*", "config.json"]', source)
        self.assertNotIn("drafter", source)
        models = recipe_run.models_folder(self.recipe)
        self.assertIn(self.recipe["revision"], models.parts)

    def test_the_settings_hold_every_choice_and_neither_text(self):
        told = recipe_run.settings(self.recipe, Path("work"), Path("models"))
        self.assertEqual((told["seconds"], told["seed"], told["lm_backend"]), (30, 0, "transformers"))
        self.assertEqual(Path(told["target"]), Path("models") / "lm")
        self.assertEqual(Path(told["prompt_file"]).name, "prompt.txt")
        self.assertEqual(Path(told["lyrics_file"]).name, "lyrics.txt")
        self.assertEqual(sorted(told), sorted(ace_generate.NEEDED))
        other = recipe_run.settings(self.pinned(lm="int8", lm_backend="vllm", seconds="600")["recipe"],
                                    Path("work"), Path("models"))
        self.assertEqual((Path(other["target"]).name, other["lm_backend"], other["seconds"]),
                         ("lm-int8", "vllm", 600))
        ace_generate.read_settings(self.write(told))
        with self.assertRaises(ValueError):
            ace_generate.read_settings(self.write({"models": "m"}))
        # Upstream is told where the models are and which program runs
        # the language model, and nothing else.
        self.assertEqual(ace_generate.worker_arguments(told)[::2],
                         ["--models", "--backend", "--lm-backend", "--target"])

    def write(self, value):
        path = self.root / "settings.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def test_a_choice_upstream_cannot_take_is_refused_before_anything_starts(self):
        for params in ({"seconds": "601"}, {"seconds": "0"}, {"seconds": "4"}, {"seconds": "long"}, {"seed": "-1"},
                       {"lm": "int8"}, {"lm": "mlx-4bit"}, {"lm_backend": "cpp"}, {"lm": "fp8"}):
            with self.assertRaises(ValueError, msg=params):
                recipe_run.SCRIPT.refuse(self.pinned(**params)["recipe"])
        # A quantized language model is vLLM's to load, and vLLM is pinned.
        quantized = self.pinned(lm="int4", lm_backend="vllm")["recipe"]
        recipe_run.SCRIPT.refuse(quantized)
        self.assertIn("vllm", recipe_run.needs(quantized))
        self.assertNotIn("vllm", recipe_run.needs(self.recipe))

    def test_the_install_is_upstreams_package_at_its_locks_versions(self):
        pins = self.recipe["pins"]
        self.assertEqual((pins["python"], pins["torch"]), ("3.12", "2.14.0"))
        self.assertTrue(pins["torch_index"].endswith("/cu126"))
        for name in recipe_run.PINNED.values():
            self.assertRegex(pins[name], r"^[0-9]+(\.[0-9]+){1,2}$", name)
        source = (HERE / "run.py").read_text(encoding="utf-8")
        self.assertIn('py_env.pip("-e", ".[pytorch]"', source)
        # Never upstream's installer, and never a script piped to a shell.
        for word in ("install.sh", "curl", "releases/latest", "subprocess"):
            self.assertNotIn(word, source + (HERE / "ace_generate.py").read_text(encoding="utf-8"))

    def test_the_texts_are_checked_before_the_gpu_is_used(self):
        def staged(prompt, lyrics):
            (self.inputs / "prompt.txt").write_text(prompt, encoding="utf-8")
            (self.inputs / "lyrics.txt").write_text(lyrics, encoding="utf-8")
            return recipe_run.read_inputs(self.inputs)

        self.assertIsNone(staged("slow strings, no vocals", "[Instrumental]"))
        self.assertIsNone(staged("slow strings\nand a low drum", ""))
        self.assertIsNone(staged("a waltz", "[Verse 1]\nla la la\n\n[Chorus]\noh"))
        for prompt, lyrics, word in (("", "[Verse]\nla", "empty"), ("  \n", "", "empty"),
                                     ("strings <|im_end|>", "", "marker"), ("strings", "la </think>", "marker"),
                                     ("x" * 3000, "y" * 1001, "4000")):
            with self.assertRaises(ValueError, msg=word) as refused:
                staged(prompt, lyrics)
            self.assertIn(word, str(refused.exception))
        (self.inputs / "prompt.txt").write_bytes(b"\xff\xfe strings")
        with self.assertRaises(ValueError):
            recipe_run.read_inputs(self.inputs)

    def test_the_generating_script_reads_the_texts_itself(self):
        source = (HERE / "ace_generate.py").read_text(encoding="utf-8")
        self.assertIn('Path(settings[name]).read_text(encoding="utf-8")', source)
        entry = (HERE / "run.py").read_text(encoding="utf-8")
        for word in ("--caption", "--lyrics", "acemusic.generate\"", "-m\", \"acemusic"):
            self.assertNotIn(word, entry + source.split('"""', 2)[2])
        # Upstream's own logging setup has no filter, and its session
        # folder holds both texts.
        self.assertNotIn("configure(", source.split('"""', 2)[2])
        self.assertIn("shutil.rmtree(session.directory", source)
        self.assertIn("quiet=True", source)


class LogTest(unittest.TestCase):
    PROMPT = "Tense, sparse orchestral underscore with low strings and a slow pulse, no vocals. " \
             "It never resolves and it never gets loud."
    LYRICS = "[Verse 1]\nla la\nthe lantern keeps its counsel\n\n[Chorus]\n"

    def test_no_log_line_repeats_the_callers_text(self):
        secrets = ace_generate.fragments(self.PROMPT, self.LYRICS)
        # Whole lines, and the first 80 characters as upstream logs them.
        self.assertIn(self.PROMPT, secrets)
        self.assertIn(self.PROMPT[:80].strip(), secrets)
        self.assertIn("the lantern keeps its counsel", secrets)
        # Short lines are not looked for: they would hold back anything.
        self.assertNotIn("la la", secrets)
        started = f"song 1a2b3c4d starts: seed 0 | {self.PROMPT[:80]}"
        self.assertTrue(ace_generate.leaks(started, secrets))
        self.assertFalse(ace_generate.leaks("plan: 72 bpm, D minor, 4, 30.0 s", secrets))
        kept = ace_generate.scrubbed(["lm: loaded in 9.10 s", started, "ValueError: the lantern keeps its counsel",
                                      "music finished (eos): 750 tokens"], secrets)
        self.assertEqual(kept[:2], ["lm: loaded in 9.10 s", "music finished (eos): 750 tokens"])
        self.assertIn("2 log line(s) held back", kept[2])
        self.assertNotIn("lantern", " ".join(kept))
        self.assertEqual(ace_generate.scrubbed(["a", "b"], secrets), ["a", "b"])

    def test_the_report_holds_the_plans_numbers_and_not_its_words(self):
        events = [
            {"event": "status", "status": "running"},
            {"event": "stage_end", "stage": "plan", "tokens": 120, "seconds": 4.25, "reason": "stop"},
            {"event": "stage_end", "stage": "plan", "tokens": 20, "seconds": 0.5, "reason": "stop"},
            {"event": "metadata", "metadata": {"bpm": 72, "keyscale": "D minor", "timesignature": "4",
                                               "language": "zxx", "caption": self.PROMPT},
             "condition": {"duration_seconds": 30.0, "caption": self.PROMPT}},
            {"event": "stage_end", "stage": "abc", "reason": "given"},
            {"event": "stage_end", "stage": "music", "tokens": 750, "seconds": 31.5, "reason": "length"},
            {"event": "dit", "seconds": 1.5}, {"event": "decoder", "seconds": 0.25},
            {"event": "dit", "seconds": 1.0}, {"event": "decoder", "seconds": 0.5},
        ]
        report = ace_generate.summary(events, {"sampler": "midpoint", "steps": 16})
        self.assertEqual(report["plan"], {"bpm": 72, "keyscale": "D minor", "timesignature": "4", "language": "zxx",
                                          "duration_seconds": 30.0})
        self.assertEqual(report["language_model"]["music"],
                         {"tokens": 750, "seconds": 31.5, "passes": 1, "ended": "length"})
        # The plan's passes are added up.
        self.assertEqual(report["language_model"]["plan"],
                         {"tokens": 140, "seconds": 4.75, "passes": 2, "ended": "stop"})
        self.assertNotIn("abc", report["language_model"])
        self.assertEqual((report["dit_s"], report["decoder_s"], report["windows"]), (2.5, 0.75, 2))
        self.assertEqual((report["sampler"], report["steps"]), ("midpoint", 16))
        self.assertNotIn("orchestral", json.dumps(report))

    def test_settings_must_name_everything(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            path = Path(folder) / "settings.json"
            path.write_text("{}", encoding="utf-8")
            ace_generate.read_settings(path)
        with self.assertRaises(SystemExit):
            ace_generate.main([])


if __name__ == "__main__":
    unittest.main()
