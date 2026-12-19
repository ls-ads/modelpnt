"""python -B -m unittest discover -s recipes/puppeteer-anim"""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import anim_cases  # noqa: E402
import run as recipe_run  # noqa: E402


class PuppeteerAnimTest(anim_cases.Runs, unittest.TestCase):
    HERE, MODULE = HERE, recipe_run
    USE = "owner-accepted"
    WORDS = ("Apache-2.0", "CoTracker3", "Video-Depth-Anything-Large", "CC BY-NC 4.0", "non-commercial", "Sintel")
    PRODUCES = "motion"

    def test_it_takes_a_rig_and_a_video_and_gives_the_rig_back_animated(self):
        recipe = self.recipe
        self.assertEqual(recipe["inputs"], ["rigged.glb", "video.mp4"])
        self.assertEqual(recipe_run.SCRIPT.product, "animated.glb")
        text = (HERE / "recipe.ini").read_text(encoding="utf-8")
        self.assertIn("takes = rig rigged.glb, video video.mp4", text)
        self.assertIn("product = motion animated.glb", text)
        # Every preview the script may write is a declared output.
        for slot in range(recipe_run.PREVIEWS):
            self.assertIn(f"preview-{slot}.png", recipe["outputs"])

    def test_upstreams_three_commands_are_its_readmes(self):
        recipe = self.recipe
        frames = recipe_run.frames_command(recipe, "v.mp4", "imgs")
        self.assertEqual(frames[:6], ["ffmpeg", "-y", "-loglevel", "error", "-i", "v.mp4"])
        # Upstream's `fps=10`, with the frames at the size it renders at.
        self.assertEqual(frames[6:8], ["-vf", "fps=10,scale=960:960:flags=area"])
        self.assertTrue(frames[8].endswith("frame_%04d.png"))
        flow = recipe_run.flow_command(Path("data"), "w.ckpt")
        self.assertEqual(flow[1:], ["utils/save_flow.py", "--input_path", "data", "--seq_name", "clip",
                                    "--checkpoint", "w.ckpt"])
        fit = recipe_run.optimise_command(recipe, Path("data"), Path("results"))
        self.assertEqual(fit[1], "optimization.py")
        for option, value in (("--iter", "200"), ("--img_size", "960"), ("--main_renderer", "front"),
                              ("--seq_name", "clip"), ("--additional_renderers", "back,left,right")):
            self.assertEqual(fit[fit.index(option) + 1], value)
        # Upstream's last step indexes three more views, never the main one.
        for view in recipe_run.VIEWS:
            others = recipe_run.other_views(view)
            self.assertEqual(len(others), 3)
            self.assertNotIn(view, others)

    def test_a_choice_upstream_cannot_take_is_refused_before_anything_starts(self):
        for name, value in (("view", "above"), ("iterations", "0"), ("image_size", "2048"), ("fps", "0"),
                            ("proxy_faces", "10")):
            with self.assertRaises(ValueError):
                recipe_run.SCRIPT.refuse(dict(self.recipe, params=dict(self.recipe["params"], **{name: value})))
        with self.assertRaises(ValueError):
            recipe_run.check(dict(self.recipe, pins=dict(self.recipe["pins"], depth_sha256="abc")))

    def test_the_weights_are_the_two_upstream_downloads_and_the_flow_checkpoint(self):
        pins = self.recipe["pins"]
        self.assertEqual((pins["cotracker_repo"], pins["depth_repo"]),
                         ("facebook/cotracker3", "depth-anything/Video-Depth-Anything-Large"))
        for name in ("cotracker_sha256", "depth_sha256"):
            self.assertRegex(pins[name], r"^[0-9a-f]{64}$")
        self.assertTrue(pins["flow_weights"].endswith("/dpflow-sintel-b44b072c.ckpt"))
        # The repository pinned as `checkpoint` is the code: this stage has
        # no weights of Puppeteer's own.
        self.assertEqual(self.recipe["revision"], pins["code"])
        # Only the animation submodules are fetched, each held to its commit.
        self.assertEqual(sorted(recipe_run.SUBMODULES), ["cotracker_code", "depth_code", "flow_code"])
        self.assertFalse([path for path in recipe_run.SUBMODULES.values() if "skeleton" in path or "skinning" in path])
        calls = []
        commits = {path: pins[name] for name, path in recipe_run.SUBMODULES.items()}

        def output(words):
            return (commits[Path(words[2]).relative_to("upstream").as_posix()] + "\n").encode()

        recipe_run.checkout(self.recipe, call=calls.append, output=output)
        self.assertIn(["git", "-C", "upstream", "checkout", "--detach", pins["code"]], calls)
        self.assertEqual(calls[-1][3:7], ["submodule", "update", "--init", "--depth=1"])
        with self.assertRaises(RuntimeError):
            recipe_run.checkout(self.recipe, call=calls.append, output=lambda words: b"0" * 40 + b"\n")

    def test_the_install_is_what_the_animation_folder_imports(self):
        wanted = recipe_run.packages(self.recipe)
        for word in ("opencv-python==4.9.0.80", "libigl==2.5.1", "imageio-ffmpeg==0.4.7", "fast-simplification==0.1.7"):
            self.assertIn(word, wanted)
        # The rigging half's dependencies are not installed.
        self.assertFalse([word for word in wanted if "flash" in word or "bpy" in word or "pymeshlab" in word])
        source = (HERE / "run.py").read_text(encoding="utf-8")
        self.assertNotIn('"-r", "requirements.txt"', source)
        self.assertIn('py_env.import_check(IMPORTS, cwd=str(Path("upstream") / "animation"))', source)
        self.assertIn("optimization", recipe_run.IMPORTS)
        # The depth model falls back to an attention that does not fit in
        # memory at upstream's frame size unless xformers imports.
        self.assertIn("xformers.ops", recipe_run.IMPORTS)
        self.assertIn('"--no-deps", "--index-url", py_env.pin(recipe, "torch_index", py_env.URL)', source)
        self.assertEqual(self.recipe["pins"]["python"], "3.10")

    def test_several_command_runs_report_one_peak_and_every_time(self):
        one = {"peak_vram_bytes": None, "peak_vram_source": "s", "timings": {"frames_s": 1.0}, "gpu": "G"}
        two = {"peak_vram_bytes": 7, "peak_vram_source": "s", "timings": {"flow_s": 2.0, "optimise_s": 3.0}, "gpu": "G"}
        both = recipe_run.merged(one, two)
        self.assertEqual(both["peak_vram_bytes"], 7)
        self.assertEqual(sorted(both["timings"]), ["flow_s", "frames_s", "optimise_s"])
        self.assertIsNone(recipe_run.merged(one)["peak_vram_bytes"])


if __name__ == "__main__":
    unittest.main()
