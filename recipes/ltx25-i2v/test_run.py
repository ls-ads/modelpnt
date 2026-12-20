"""python -B -m unittest discover -s recipes/ltx25-i2v"""
import hashlib
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import anim_cases  # noqa: E402
import ltx_generate  # noqa: E402
import run as recipe_run  # noqa: E402


class Ltx25ImageToVideoTest(anim_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("LTX-2.x Community License Agreement", "10,000,000", "non-commercial purpose", "Attachment A",
             "acceptable use policy", "machine generated", "competes with Lightricks", "watermark",
             "content provenance")
    GATED = ["Lightricks/LTX-2.5"]
    PRODUCES = "video"

    def test_the_recipe_states_its_licence_use_and_gates(self):
        # The shared case, but for its last line: this recipe's gated
        # files are pinned, so it does have a [fetch] section. The key
        # that fetches them is still no part of the recipe.
        recipe = self.recipe
        self.assertEqual(recipe["output_use"], self.USE)
        self.assertTrue(recipe["restriction"].endswith("."))
        for word in self.WORDS:
            self.assertIn(word, recipe["restriction"])
        self.assertEqual(recipe["gated"], self.GATED)
        self.assertEqual(recipe["produces"], self.PRODUCES)
        self.assertEqual(recipe["licence"], "LicenseRef-LTX-2.x-Community")
        self.assertTrue(recipe["licence_url"].endswith(recipe["pins"]["code"] + "/LICENSE-2_x"))
        self.assertIn("runtime", recipe["unverified"])
        # The watermark upstream offers is not applied, and the recipe says so.
        self.assertIn("marking", recipe["unverified"])
        text = (HERE / "recipe.ini").read_text(encoding="utf-8")
        self.assertNotRegex(text, r"hf_[A-Za-z0-9]{20,}")

    def test_every_model_file_is_a_pinned_input_from_the_gated_repository(self):
        recipe = self.recipe
        fetched = {item["input"]: item for item in recipe["fetch"]}
        self.assertEqual(sorted(fetched), sorted(recipe_run.FILES.values()))
        for name, item in fetched.items():
            self.assertIn(name, recipe["inputs"])
            self.assertEqual((item["repo"], item["revision"]), (recipe["checkpoint"], recipe["revision"]))
            self.assertRegex(item["sha256"], r"^[0-9a-f]{64}$")
            # Staged under the name upstream gives the file.
            self.assertEqual(Path(name).name, Path(item["path"]).name)
        self.assertEqual(len({item["sha256"] for item in fetched.values()}), 5)
        # The convolutional VAE: upstream's default decoder needs another torch.
        self.assertIn("conv", recipe_run.FILES["video_vae"])
        # The run asks Hugging Face for nothing.
        source = (HERE / "run.py").read_text(encoding="utf-8") + (HERE / "ltx_generate.py").read_text(encoding="utf-8")
        for word in ("fetch_snapshot", "hf_hub_download", "HF_TOKEN", "from_pretrained"):
            self.assertNotIn(word, source)
        with self.assertRaises(ValueError):
            recipe_run.check(dict(recipe, fetch=recipe["fetch"][1:]))

    def test_a_staged_file_that_is_not_the_pinned_one_stops_the_run(self):
        class Run:
            recipe = self.recipe

        # The stand-in inputs are not the model: every digest is wrong.
        with self.assertRaises(ValueError) as refused:
            recipe_run.stage_weights(Run, self.inputs)
        self.assertIn("wrong SHA-256", str(refused.exception))
        fetch = [dict(item, sha256=hashlib.sha256((self.inputs / item["input"]).read_bytes()).hexdigest())
                 for item in self.recipe["fetch"]]
        Run.recipe = dict(self.recipe, fetch=fetch)
        facts = recipe_run.stage_weights(Run, self.inputs)
        self.assertEqual(sorted(facts["files"]), sorted(recipe_run.FILES.values()))

    def test_it_takes_an_image_and_a_prompt_and_gives_a_video(self):
        recipe = self.recipe
        self.assertEqual(recipe["inputs"][:2], ["source.png", "prompt.txt"])
        self.assertEqual(recipe_run.SCRIPT.product, "video.mp4")
        text = (HERE / "recipe.ini").read_text(encoding="utf-8")
        self.assertIn("takes = image source.png, prompt prompt.txt", text)
        self.assertIn("product = video video.mp4", text)
        for name in ("video-driving.mp4", *[f"preview-{slot}.png" for slot in range(recipe_run.PREVIEWS)]):
            self.assertIn(name, recipe["outputs"])

    def test_the_settings_hold_every_path_and_choice_and_no_prompt(self):
        told = recipe_run.settings(self.recipe, Path("work"), self.inputs)
        self.assertEqual((told["seed"], told["size"], told["frames"], told["fps"], told["quantization"]),
                         (10, 960, 121, 24, "fp8-cast"))
        for role, name in recipe_run.FILES.items():
            self.assertEqual(Path(told[role]), (self.inputs / name).resolve())
        self.assertEqual(Path(told["prompt_file"]).name, "prompt.txt")
        self.assertNotIn("prompt", [name for name in told if name != "prompt_file"])
        path = self.root / "settings.json"
        path.write_text(json.dumps(told), encoding="utf-8")
        ltx_generate.read_settings(path)
        path.write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            ltx_generate.read_settings(path)

    def test_a_choice_upstream_cannot_take_is_refused_before_anything_starts(self):
        for params in ({"size": "1000"}, {"size": "992"}, {"size": "4096"}, {"frames": "120"}, {"frames": "1"},
                       {"fps": "0"}, {"quantization": "int4"}, {"seed": "-1"}):
            with self.assertRaises(ValueError, msg=params):
                recipe_run.SCRIPT.refuse(self.pinned(**params)["recipe"])

    def test_the_install_is_upstreams_two_packages_at_pinned_versions(self):
        wanted = recipe_run.packages(self.recipe)
        self.assertEqual(wanted[:2], ["./packages/ltx-core", "./packages/ltx-pipelines"])
        for word in ("transformers==5.14.1", "av==19.1.0", "openimageio==3.2.3.0"):
            self.assertIn(word, wanted)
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

    def test_the_generating_script_writes_no_audio_and_touches_no_watermark(self):
        source = (HERE / "ltx_generate.py").read_text(encoding="utf-8")
        self.assertIn('Path(settings["prompt_file"]).read_text', source)
        self.assertIn("pipeline.audio_decoder = None", source)
        entry = (HERE / "run.py").read_text(encoding="utf-8")
        self.assertNotIn("--prompt", entry + source)
        # A clip that came back with sound is a failure, not a product.
        self.assertIn("if audio:", entry)
        # video.mp4 is upstream's own file: kept, never re-encoded.
        self.assertIn('anim.keep(told["output"], run, "video.mp4")', entry)
        # No marker is loaded, and no detector that could be used to strip one.
        for word in ("marking", "video_marker", "videoseal"):
            self.assertNotIn(word, source.split('"""', 2)[2])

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

    def test_a_session_builds_the_pipeline_once_and_rebuilds_only_for_another_model(self):
        told = recipe_run.settings(self.recipe, self.root / "work", self.inputs)
        folder = self.root / "serve"
        (folder / "inbox").mkdir(parents=True)
        ltx_generate.write_json(folder / "model.json", recipe_run.model_of(told))
        built, drawn = [], []

        class Built:
            def __init__(self, settings):
                built.append(settings["quantization"])
                self.key, self.build_s = ltx_generate.model_key(settings), 30.0

        def draw(loaded, settings):
            drawn.append(settings["seed"])
            if settings["seed"] == 13:
                raise RuntimeError("out of memory")
            return {"generate_s": 9.0, "seed": settings["seed"]}

        for name, changes in (("a", {}), ("b", {"seed": 12}), ("c", {"seed": 13}),
                              ("d", {"quantization": "none"})):
            ltx_generate.write_json(folder / "inbox" / f"{name}.json", dict(told, **changes))
        self.assertEqual(ltx_generate.serve(folder, build=Built, draw=draw, sleep=lambda _s: None, turns=1), 0)
        self.assertEqual(built, ["fp8-cast", "none"])
        self.assertEqual(drawn, [10, 12, 13, 10])
        answers = {p.stem: json.loads(p.read_text()) for p in (folder / "outbox").iterdir()}
        self.assertEqual(answers["b"], {"ok": True, "report": {"generate_s": 9.0, "seed": 12, "build_s": 0.0}})
        self.assertEqual(answers["c"], {"ok": False, "error": "RuntimeError: out of memory"})
        self.assertEqual(list((folder / "inbox").iterdir()), [])
        server = json.loads((folder / "server.json").read_text())
        self.assertEqual((server["state"], server["requests"]), ("ready", 4))
        # Told to stop, it stops; a pipeline it cannot build is said once.
        (folder / "stop").write_text("")
        self.assertEqual(ltx_generate.serve(folder, build=Built, draw=draw, sleep=lambda _s: None), 0)

        def broken(settings):
            raise RuntimeError("no card")

        (folder / "stop").unlink()
        self.assertEqual(ltx_generate.serve(folder, build=broken, sleep=lambda _s: None, turns=1), 1)
        self.assertEqual(json.loads((folder / "server.json").read_text())["error"], "RuntimeError: no card")

    def test_a_job_on_a_session_asks_the_loaded_model_and_keeps_the_answer(self):
        import os

        told = recipe_run.settings(self.recipe, self.root / "work", self.inputs)
        folder = self.root / "serve"
        folder.mkdir()
        ltx_generate.write_json(folder / "model.json", recipe_run.model_of(told))
        ltx_generate.write_json(folder / "server.json", {"pid": os.getpid(), "state": "ready"})
        (self.root / "work").mkdir(exist_ok=True)

        def answer(_seconds):
            # The server's side: one request in, the clip and its report out.
            request = next((folder / "inbox").glob("*.json"))
            Path(told["output"]).write_bytes(b"mp4")
            ltx_generate.write_json(folder / "outbox" / request.name,
                                    {"ok": True, "report": {"torch_peak_bytes": 5, "gpu": "card", "frames": 121}})
            request.unlink()

        (folder / "outbox").mkdir()
        facts, made = recipe_run.ask_server(folder, told, "j-1", sleep=answer)
        self.assertEqual(made["frames"], 121)
        self.assertEqual((facts["peak_vram_bytes"], facts["model_loaded"]), (5, True))
        self.assertEqual(json.loads(Path(told["report"]).read_text())["gpu"], "card")
        with self.assertRaises(ValueError):
            recipe_run.ask_server(folder, told, "../j")
        # A request for another model goes to the same process, which
        # rebuilds: no second server is started beside the first.
        started = []
        recipe_run.start_server(folder, dict(recipe_run.model_of(told), quantization="none"),
                                popen=lambda *a, **k: started.append(a))
        self.assertEqual(started, [])

        def refuse(_seconds):
            request = next((folder / "inbox").glob("*.json"))
            ltx_generate.write_json(folder / "outbox" / request.name, {"ok": False, "error": "RuntimeError: oom"})

        with self.assertRaises(RuntimeError) as raised:
            recipe_run.ask_server(folder, told, "j-2", sleep=refuse)
        self.assertIn("oom", str(raised.exception))

    def test_audio_is_left_out_of_every_segment(self):
        import dataclasses

        @dataclasses.dataclass(frozen=True)
        class Segment:
            video: str
            audio: object = None

        kept = list(ltx_generate.silent([Segment("a", "sound"), Segment("b")]))
        self.assertEqual([(part.video, part.audio) for part in kept], [("a", None), ("b", None)])


if __name__ == "__main__":
    unittest.main()
