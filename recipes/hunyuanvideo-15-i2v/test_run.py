"""python -B -m unittest discover -s recipes/hunyuanvideo-15-i2v"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import anim_cases  # noqa: E402
import drive  # noqa: E402
import run as recipe_run  # noqa: E402


class HunyuanVideoTest(anim_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("Tencent Hunyuan Community License", "European Union", "United Kingdom", "South Korea",
             "improve any other AI model", "100 million monthly active users", "military",
             "machine-generated", "FLUX.1 [dev] Non-Commercial License", "Glyph-ByT5")
    PRODUCES = "video"
    TERRITORY = True

    def changed(self, **params):
        return self.pinned(**params)["recipe"]

    def test_it_refuses_until_the_territory_is_confirmed(self):
        self.assertEqual(self.recipe["params"]["eligible_territory"], "unconfirmed")
        with self.assertRaises(PermissionError) as refused:
            recipe_run.SCRIPT.refuse(self.recipe)
        self.assertIn("South Korea", str(refused.exception))
        confirmed = self.changed()
        recipe_run.SCRIPT.refuse(confirmed)
        # Confirming the territory never makes the outputs releasable.
        self.assertEqual(confirmed["output_use"], "owner-accepted")

    def test_it_takes_an_image_and_a_prompt_and_gives_a_video_a_later_step_can_take(self):
        recipe = self.recipe
        self.assertEqual(recipe["inputs"], ["source.png", "prompt.txt"])
        self.assertEqual(recipe_run.SCRIPT.product, "video.mp4")
        text = (HERE / "recipe.ini").read_text(encoding="utf-8")
        self.assertIn("takes = image source.png, prompt prompt.txt", text)
        self.assertIn("product = video video.mp4", text)
        # The name puppeteer-anim takes its video under is this product's.
        other = (HERE.parent / "puppeteer-anim" / "recipe.ini").read_text(encoding="utf-8")
        self.assertIn("video video.mp4", other)
        for name in ("video-driving.mp4", "preview-0.png", "preview-3.png", "validation.json"):
            self.assertIn(name, recipe["outputs"])

    def test_the_defaults_are_upstreams_for_the_standard_480p_model(self):
        params = self.recipe["params"]
        self.assertEqual([params[name] for name in ("resolution", "variant", "steps", "guidance", "flow_shift",
                                                    "frames", "seed")],
                         ["480p", "standard", "50", "6", "5", "121", "123"])
        asked = recipe_run.request(self.changed(), Path("clip"), Path("upstream"))
        self.assertEqual((asked["transformer"], asked["guidance"], asked["flow_shift"]), ("480p_i2v", 6.0, 5.0))

    def test_the_prompt_reaches_upstream_inside_the_process_never_on_a_command_line(self):
        words = recipe_run.command(Path("clip"))
        self.assertEqual([Path(words[1]).name, words[2], Path(words[3]).name],
                         ["drive.py", "--request", "request.json"])
        asked = recipe_run.request(self.changed(), Path("clip"), Path("upstream"))
        self.assertNotIn("prompt", [name for name in asked if name != "prompt_file"])
        given = drive.arguments(asked, "The animal walks.")
        self.assertEqual(given[0], "--prompt=The animal walks.")
        for option, value in (("--resolution", "480p"), ("--num_inference_steps", "50"), ("--video_length", "121"),
                              ("--seed", "123"), ("--sr", "false"), ("--rewrite", "false"),
                              ("--save_generation_config", "false"), ("--offloading", "true"),
                              ("--group_offloading", "false")):
            self.assertEqual(given[given.index(option) + 1], value, option)
        self.assertNotIn("--cfg_distilled", given)
        # Upstream's command has no option for these two: they go into its table.
        table = {"480p_i2v": {"guidance_scale": 6.0, "flow_shift": 5.0, "embedded_guidance_scale": None}}
        entry = drive.set_guidance(table, dict(asked, guidance=4.5, flow_shift=7.0))
        self.assertEqual((entry["guidance_scale"], entry["flow_shift"]), (4.5, 7.0))

    def test_each_variant_names_its_own_transformer_and_offloading(self):
        for params, folder, flag in (
            ({"variant": "cfg-distilled", "guidance": "1"}, "480p_i2v_distilled", "--cfg_distilled"),
            ({"variant": "step-distilled", "guidance": "1", "steps": "12", "flow_shift": "7"},
             "480p_i2v_step_distilled", "--enable_step_distill"),
            ({"resolution": "720p", "variant": "cfg-distilled", "guidance": "1", "flow_shift": "7"},
             "720p_i2v_distilled", "--cfg_distilled"),
        ):
            recipe = self.changed(**params)
            recipe_run.SCRIPT.refuse(recipe)
            self.assertEqual(recipe_run.transformer(recipe), folder)
            self.assertIn(flag, drive.arguments(recipe_run.request(recipe, Path("c"), Path("u")), "p"))
            # Every transformer that can be chosen has its digest pinned.
            self.assertRegex(recipe["pins"][recipe_run.digest_name(recipe)], r"^[0-9a-f]{64}$")
        self.assertEqual(recipe_run.transformer(self.changed(resolution="720p")), "720p_i2v")
        for offload, expected in (("group", ["true", "true"]), ("none", ["false", "false"])):
            given = drive.arguments(recipe_run.request(self.changed(offload=offload), Path("c"), Path("u")), "p")
            self.assertEqual([given[given.index(o) + 1] for o in ("--offloading", "--group_offloading")], expected)

    def test_a_choice_upstream_cannot_take_is_refused_before_anything_starts(self):
        for params in ({"resolution": "1080p"}, {"variant": "turbo"}, {"frames": "120"}, {"frames": "133"},
                       {"steps": "0"}, {"guidance": "six"}, {"guidance": "0.5"}, {"flow_shift": "5.25"},
                       {"offload": "disk"}, {"seed": "-1"},
                       {"variant": "cfg-distilled"},                      # guidance is still 6
                       {"variant": "step-distilled", "guidance": "1"},    # 50 steps
                       {"variant": "step-distilled", "guidance": "1", "steps": "8", "resolution": "720p"}):
            with self.assertRaises(ValueError, msg=params):
                recipe_run.SCRIPT.refuse(self.changed(**params))

    def test_every_weight_file_is_pinned_by_revision_and_digest(self):
        pins = self.recipe["pins"]
        for name in ("qwen", "byt5", "siglip", "code"):
            self.assertRegex(pins[name], r"^[0-9a-f]{40}$")
        digests = [name for name in pins if name.endswith("_sha256")]
        self.assertEqual(len(digests), 17)
        for name in digests:
            self.assertRegex(pins[name], r"^[0-9a-f]{64}$", name)
        # A ModelScope file has no Hugging Face revision: its commit is in the address.
        for name in ("glyph_weights", "glyph_colours", "glyph_fonts"):
            self.assertRegex(pins[name], r"/resolve/[0-9a-f]{40}/")
        # A run with a digest taken away does not start.
        for name in ("vae_sha256", "qwen_3_sha256", "transformer_480p_i2v_sha256"):
            unset = dict(self.changed(), pins=dict(pins, **{name: "UNVERIFIED: not read"}))
            with self.assertRaises(ValueError):
                recipe_run.check(unset)
        # Nothing gated is fetched: the image encoder's source says why.
        self.assertEqual(self.recipe["gated"], [])
        self.assertNotIn("black-forest-labs", pins["siglip_repo"])
        self.assertIn("siglip_source", self.recipe["unverified"])

    def test_the_driver_sets_what_torchrun_would_and_halves_the_text_encoder_at_the_load(self):
        self.assertEqual(drive.ONE_PROCESS["WORLD_SIZE"], "1")
        seen = {}

        class Auto:
            @staticmethod
            def from_pretrained(path, **options):
                seen.update(options, path=path)
                return "model"

        class Module:
            AutoModel = Auto

        drive.load_text_encoder_in_half(Module, "half")
        self.assertEqual(Module.AutoModel.from_pretrained("llm", low_cpu_mem_usage=True), "model")
        self.assertEqual(seen, {"path": "llm", "low_cpu_mem_usage": True, "torch_dtype": "half"})

        class Cuda:
            reset_peak_memory_stats = staticmethod(lambda: None)
            max_memory_allocated = staticmethod(lambda: 7)
            max_memory_reserved = staticmethod(lambda: 9)

        class Torch:
            cuda = Cuda

        class Pipeline:
            def __call__(self, value):
                return value + 1

        facts, ticks = {}, iter([10.0, 12.5])
        drive.time_pipeline(Pipeline, facts, Torch, clock=lambda: next(ticks))
        self.assertEqual(Pipeline()(1), 2)
        self.assertEqual(facts, {"pipeline_s": 2.5, "torch_peak_allocated_bytes": 7, "torch_peak_reserved_bytes": 9})


if __name__ == "__main__":
    unittest.main()
