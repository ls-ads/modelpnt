"""python -B -m unittest discover -s recipes/trellis2-512"""
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "batch_common")]
import many  # noqa: E402
import prebuilt  # noqa: E402
import recipe_job  # noqa: E402
import run as recipe_run  # noqa: E402
import stages  # noqa: E402
import trellis_env  # noqa: E402

ENVIRONMENT = {"python": "3.10.19", "torch": "2.6.0+cu124", "cuda": "12.4", "flash_attn": "2.7.3"}


def write_glb(path):
    body = b"{}  "
    Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)


# What mesh_pieces.keep_largest reports of a mesh with two stray pieces.
PIECES = {"rule": "largest connected piece by surface area", "pieces": 3, "removed_pieces": 2, "faces_before": 1000,
          "removed_faces": 40, "removed_face_share": 0.04, "removed_area_share": 0.01}


def pieces_for(recipe):
    """What make_glb reports of the pieces it dropped: a record when the
    recipe asks for the largest piece only, else None."""
    return dict(PIECES) if recipe["params"].get("largest_piece_only") == "true" else None


class TrellisTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.job = recipe_job.job(HERE)
        self.recipe = self.job["recipe"]
        # Existing non-session fixtures exercise the standard export.
        self.recipe["params"].update(decimation_target="50000", texture_size="2048")
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        (self.inputs / "source.png").write_bytes(b"image one")
        self.out = self.root / self.job["out_name"]
        self.out.mkdir()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)

    def test_arguments(self):
        self.assertIsNone(recipe_run.parse_args([]).stage)
        self.assertEqual(recipe_run.parse_args(["--stage", "generate"]).stage, "generate")
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            recipe_run.parse_args(["--stage", "result"])

    def test_the_recipe_carries_an_accepted_restriction_and_both_gated_repositories(self):
        self.assertEqual(self.recipe["output_use"], "owner-accepted")
        self.assertEqual(self.job["out_name"], "out")
        for word in ("RMBG-2.0", "CC BY-NC", "nvdiffrast", "nvdiffrec", "non-commercial"):
            self.assertIn(word, self.recipe["restriction"])
        self.assertEqual(self.recipe["gated"], ["facebook/dinov3-vitl16-pretrain-lvd1689m", "briaai/RMBG-2.0"])
        self.assertEqual(self.recipe["min_vram_gb"], 24)
        self.assertEqual(self.recipe["accelerators"], ["A100", "L4"])

    def test_every_pin_the_script_asks_for_is_a_plain_value_in_the_recipe(self):
        source = (HERE / "run.py").read_text(encoding="utf-8")
        import re
        asked = set(re.findall(r"""pin\(recipe, ['"]([a-z0-9_]+)['"]\)""", source))
        # The three DINOv3 file pins are [fetch] lines, not named pins,
        # and the environment's pins are checked where it is built.
        self.assertEqual(asked, {"decoder_repo", "decoder"})
        for name in asked:
            recipe_run.pin(self.recipe, name)
        trellis_env.check_pins(self.recipe)
        for item in self.recipe["fetch"]:
            self.assertEqual((item["repo"], item["revision"]),
                             (self.recipe["pins"]["dino_repo"], self.recipe["pins"]["dino"]))
            self.assertRegex(item["sha256"] or item["blob"], r"^([0-9a-f]{40}|[0-9a-f]{64})$")
        for name in ("code", "decoder", "dino", "nvdiffrec", "cumesh", "flexgemm", "utils3d"):
            self.assertRegex(self.recipe["pins"][name], r"^[0-9a-f]{40}$")
        self.assertRegex(self.recipe["revision"], r"^[0-9a-f]{40}$")
        # What nobody has measured says so, and cannot be used as a pin.
        self.assertIn("vram_at_512", self.recipe["unverified"])
        with self.assertRaises(ValueError):
            recipe_run.pin(self.recipe, "vram_at_512")
        with self.assertRaises(ValueError):
            recipe_run.pin({"pins": {"code": "abc; rm -rf /"}}, "code")

    def resident(self):
        import time
        session = self.root / "ps-test"
        self.job = recipe_job.job(HERE)
        self.job.update(resident=True, session_dir=str(session), session_id=session.name,
                        run_id=session.name, stop_at_unix=time.time() + 30)
        stages.write_json(session / "session.json", dict(session_id=session.name, resident=True,
                                                        ssh_files=True, bucket="", slots=1))
        run = stages.Run(self.job, session / "prepare/out")
        return session, run

    def resident_job(self, session, seed):
        ident = f"pj-{seed:012x}"
        root = session / "jobs" / ident
        job = json.loads(json.dumps(self.job))
        job.update(run_id=ident, colab_id=ident, local_transfer=True, inputs=["source.png"], bucket="")
        job["recipe"]["params"]["seed"] = str(seed)
        stages.write_json(root / "job.json", job)
        stages.write_json(root / "status.json", dict(state="running", run_id=ident,
                                                   deadline_unix=job["stop_at_unix"] - 5))
        (root / "inputs").mkdir()
        (root / "inputs/source.png").write_bytes(str(seed).encode())
        (root / "out").mkdir()
        return stages.Run(job, root / "out"), root / "inputs"

    def test_one_loaded_pipeline_three_independent_jobs(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        session, prep = self.resident()
        model = object()
        loader = mock.Mock(return_value=(model, "voxel", 68))
        deadlines = []
        seen = []

        def make(recipe, pipeline, voxel, image, target):
            self.assertIs(pipeline, model)
            self.assertEqual(recipe_run.export_settings(recipe), [(700, 512), (1350, 512), (6500, 1024)][len(seen)])
            seen.append(recipe["params"]["seed"])
            target.write_bytes(image + b"-mesh")
            return {"sample_s": 20}, None

        def child(name):
            self.assertIn(name, {"validate", "preview"})
            return {"stage": name}

        # Opening the previous status during os.replace locks it on Windows.
        # Observe publication of the real file before reading the ready state.
        published = threading.Event()
        write = stages.write_json

        def record(path, value):
            write(path, value)
            if path == session / "resident.json" and value.get("state") == "ready":
                published.set()

        torch = mock.Mock()
        torch.cuda.max_memory_allocated.return_value = 123
        torch.cuda.get_device_name.return_value = "test"
        with mock.patch.object(recipe_run, "pipeline_alive", return_value=True), \
                mock.patch.dict(sys.modules, {"torch": torch}), \
                mock.patch.object(recipe_run, "make_glb", make), \
                mock.patch.object(recipe_run, "check_source", lambda p, alpha: p.read_bytes()), \
                mock.patch.object(stages, "write_json", record), \
                ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(recipe_run.serve, prep, loader, deadlines.append)
            try:
                if not published.wait(timeout=3):
                    if task.done():
                        task.result()
                    self.fail("resident did not publish readiness")
                serving = stages.read_json(session / "resident.json")
                self.assertEqual(serving["state"], "ready")
                stages.write_json(prep.out / "prepared.json", {"serving": serving, "gpu": {"name": "test"}})
                receipts = []
                for seed in (42, 43, 44):
                    run, inputs = self.resident_job(session, seed)
                    if seed in (43, 44):
                        target, size = {43: ("1350", "512"), 44: ("6500", "1024")}[seed]
                        run.recipe["params"].update(decimation_target=target, texture_size=size)
                        stages.write_json(run.out.parent / "job.json", run.job)
                    result = recipe_run.orchestrate(run, inputs, child=child)
                    self.assertEqual(result["serving"]["load_s"], 68)
                    self.assertEqual(result["generate_timings"]["load_s"], 0)
                    self.assertEqual(result["params"]["seed"], str(seed))
                    self.assertEqual(result["job_id"], run.job["run_id"])
                    self.assertEqual(result["source_sha256"], stages.sha256(inputs / "source.png"))
                    self.assertEqual(result["outputs"]["candidate.glb"]["sha256"],
                                     stages.sha256(run.out / "candidate.glb"))
                    receipts.append(result)
                self.assertEqual(len({r["job_id"] for r in receipts}), 3)
                self.assertEqual(len({r["outputs"]["candidate.glb"]["sha256"] for r in receipts}), 3)
                self.assertEqual(seen, ["42", "43", "44"])
                loader.assert_called_once()
            finally:
                (session / "release").touch()
            self.assertEqual(task.result(timeout=3), 0)
        self.assertEqual(stages.read_json(session / "resident.json")["state"], "stopped")
        stop = prep.job["stop_at_unix"]
        self.assertEqual(deadlines, [stop] + [stop - 5, stop] * 3)

    def test_resident_fails_closed_on_stale_reply_and_mismatched_session(self):
        session, prep = self.resident()
        run, _ = self.resident_job(session, 42)
        stages.write_json(run.out.parent / "reply.json", {"job_id": "other"})
        with self.assertRaisesRegex(RuntimeError, "stale"):
            recipe_run.resident_generate(run, "digest", {})
        self.assertFalse((session / "request.json").exists())
        run.job["session_id"] = "other"
        with self.assertRaisesRegex(ValueError, "isolated"):
            recipe_run.resident_session(run.job)
        prep.job["bucket"] = "unexpected"
        with self.assertRaisesRegex(ValueError, "isolated"):
            recipe_run.resident_session(prep.job)

    def test_resident_expiry_and_failed_load(self):
        session, prep = self.resident()
        with self.assertRaises(TimeoutError):
            recipe_run.arm_deadline(0)
        with self.assertRaisesRegex(RuntimeError, "load failed"):
            recipe_run.serve(prep, mock.Mock(side_effect=RuntimeError("load failed")), lambda deadline: None)
        self.assertEqual(stages.read_json(session / "resident.json")["state"], "failed")
        run, inputs = self.resident_job(session, 42)
        stages.write_json(prep.out / "prepared.json", {
            "serving": {"weights_key": "different", "session_id": session.name}, "gpu": {}})
        with self.assertRaisesRegex(ValueError, "match"):
            recipe_run.orchestrate(run, inputs)
        self.assertFalse((session / "request.json").exists())

    def test_prop_settings_before_sampling_and_distinct_artifacts(self):
        self.job["session_id"] = "s-1"
        source = self.inputs / "source.png"
        params = self.recipe["params"]
        params.update(decimation_target="700", texture_size="512")
        self.assertEqual(recipe_run.export_settings(self.recipe), (700, 512))
        calls = []
        self.orchestrate(calls, prepare=True)
        for n, (name, value) in enumerate([("seed", "43"), ("texture_size", "1024"),
                                           ("decimation_target", "600"), ("largest_piece_only", "true")]):
            before = dict(params)
            if name == "texture_size":
                params["decimation_target"] = "50000"
            key = recipe_run.generate_key(self.recipe, source)
            params[name] = value
            self.assertNotEqual(key, recipe_run.generate_key(self.recipe, source))
            self.out = self.root / f"job-{n}" / "out"
            self.out.mkdir(parents=True)
            calls.clear()
            self.orchestrate(calls)
            self.assertEqual(calls, ["gpu", "generate", "validate", "preview"])
            params.clear()
            params.update(before)
        previous = recipe_run.weights_key(self.recipe)
        params["background"] = "test/model"
        self.assertNotEqual(previous, recipe_run.weights_key(self.recipe))
        params["background"] = "alpha-only"
        self.recipe["revision"] = "different"
        self.assertNotEqual(previous, recipe_run.weights_key(self.recipe))
        for target, size in [("99", "512"), ("700", "2048")]:
            params.update(decimation_target=target, texture_size=size)
            calls.clear()
            with self.assertRaises(ValueError):
                self.orchestrate(calls)
            self.assertEqual(calls, [])

    def test_direct_prop_export(self):
        pipeline, voxel = mock.Mock(), mock.Mock()
        pipeline.run.return_value = [mock.Mock()]
        self.recipe["params"].update(decimation_target="700", texture_size="512")
        recipe_run.make_glb(self.recipe, pipeline, voxel, None, self.out / "candidate.glb")
        args = voxel.postprocess.to_glb.call_args.kwargs
        self.assertEqual((args["decimation_target"], args["texture_size"]), (700, 512))
        voxel.postprocess.to_glb.return_value.export.assert_called_once_with(
            str(self.out / "candidate.glb"), extension_webp=False)

    def test_prop_checks_written_geometry_and_images(self):
        from PIL import Image
        path = self.out / "candidate.glb"
        attrs = {"POSITION": 1, "NORMAL": 2, "TEXCOORD_0": 3}
        prim = {"indices": 0, "attributes": attrs, "material": 0}
        material = {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}
        doc = {"meshes": [{"primitives": [prim]}], "accessors": [{"count": 2100}],
               "materials": [material], "textures": [{"source": 0}],
               "images": [{"mimeType": "image/png", "bufferView": 0}]}

        def check(size=512):
            png = io.BytesIO()
            Image.new("RGB", (size, size)).save(png, "PNG")
            data = png.getvalue()
            doc["bufferViews"] = [{"buffer": 0, "byteLength": len(data)}]
            data += bytes(-len(data) % 4)
            doc["buffers"] = [{"byteLength": len(data)}]
            body = json.dumps(doc).encode()
            body += b" " * (-len(body) % 4)
            path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, len(body) + len(data) + 28, len(body), b"JSON")
                             + body + struct.pack("<I4s", len(data), b"BIN\0") + data)
            return recipe_run.check_prop(path)

        self.assertEqual(check()["triangles"], 700)
        with self.assertRaisesRegex(ValueError, "512x512"):
            check(256)
        material["normalTexture"] = {"index": 0}
        with self.assertRaisesRegex(ValueError, "tangents"):
            check()
        attrs["TANGENT"] = 4
        self.assertEqual(check()["embedded_pngs"], 1)
        doc["accessors"][0]["count"] = 801 * 3
        with self.assertRaisesRegex(ValueError, "outside prop budget"):
            check()
        del prim["indices"]
        with self.assertRaisesRegex(ValueError, "indexed"):
            check()

    def test_params_are_checked(self):
        self.assertEqual(recipe_run.background(self.recipe), "alpha-only")
        self.assertEqual(recipe_run.number(self.recipe, "seed", 0, 100), 42)
        other = {"params": {"background": "ZhengPeng7/BiRefNet", "seed": "-1"}}
        self.assertEqual(recipe_run.background(other), "ZhengPeng7/BiRefNet")
        with self.assertRaises(ValueError):
            recipe_run.number(other, "seed", 0, 100)
        for bad in ({"params": {"background": "not a repo"}}, {"params": {"background": "../x/y"}}):
            with self.assertRaises(ValueError):
                recipe_run.background(bad)

    def test_there_is_no_attention_choice_because_sparse_attention_has_no_sdpa(self):
        self.assertNotIn("attn_backend", self.recipe["params"])
        self.assertFalse(hasattr(recipe_run, "attention"))
        for name in ("run.py", "recipe.ini", "README.md"):
            self.assertNotIn("sdpa", (HERE / name).read_text(encoding="utf-8"), name)
        self.assertEqual(self.recipe["pins"]["flash_attn"], "2.7.3")
        self.assertNotIn("flash_attn_wheel_sha256", self.recipe["unverified"])
        (self.root / "job.json").write_text(json.dumps(self.job))
        settings = {"MODELPNT_JOB": str(self.root / "job.json"), "MODELPNT_OUT_DIR": str(self.out),
                    "MODELPNT_INPUT_DIR": str(self.inputs), "ATTN_BACKEND": "sdpa"}
        with mock.patch.dict(os.environ, settings), \
                mock.patch.dict(recipe_run.BODIES, {"gpu": lambda run, inputs: {}}):
            recipe_run.main(["--stage", "gpu"])
            self.assertEqual((os.environ["ATTN_BACKEND"], os.environ["SPARSE_ATTN_BACKEND"]),
                             ("flash_attn", "flash_attn"))
            # No Hugging Face key is looked for inside the runtime.
            self.assertEqual(os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"], "1")

    def test_stages_after_install_run_on_the_environments_interpreter(self):
        env_python = str(self.root.resolve() / "env" / "bin" / "python")
        ran = []
        with mock.patch.object(recipe_run.subprocess, "check_call", side_effect=ran.append):
            for stage in recipe_run.CHILD_STAGES:
                recipe_run.child(stage)
            self.assertEqual([c[0] for c in ran[:2]], [sys.executable, sys.executable])
            self.assertEqual([c[0] for c in ran[2:4]], [env_python, env_python])
            # No environment on this machine yet: a restored GLB is still read.
            self.assertEqual([c[0] for c in ran[4:]], [sys.executable, sys.executable])
            Path(env_python).parent.mkdir(parents=True)
            Path(env_python).write_text("")
            del ran[:]
            for stage in ("validate", "preview"):
                recipe_run.child(stage)
            self.assertEqual([c[0] for c in ran], [env_python, env_python])
        self.assertEqual([c[-2:] for c in ran], [["--stage", "validate"], ["--stage", "preview"]])
        with mock.patch.object(trellis_env, "install", return_value={"environment": ENVIRONMENT}) as install:
            self.assertEqual(recipe_run.stage_install(stages.Run(self.job, self.out), self.inputs),
                             {"environment": ENVIRONMENT})
        install.assert_called_once_with(self.recipe)

    def test_dino_files_must_be_the_pinned_ones(self):
        dino = self.inputs / "dino"
        dino.mkdir()
        files = {"config.json": b"{}", "preprocessor_config.json": b"[]", "model.safetensors": b"weights"}
        for name, data in files.items():
            (dino / name).write_bytes(data)
        blob = lambda data: hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: E731
        pinned = {"fetch": [
            {"input": "dino/config.json", "blob": blob(b"{}"), "sha256": None},
            {"input": "dino/preprocessor_config.json", "blob": blob(b"[]")},
            {"input": "dino/model.safetensors", "sha256": hashlib.sha256(b"weights").hexdigest()},
        ]}
        recipe_run.check_dino(pinned, self.inputs)
        # A recipe that stopped pinning one of the three is refused, not trusted.
        with self.assertRaises(ValueError):
            recipe_run.check_dino({"fetch": pinned["fetch"][:2]}, self.inputs)
        with self.assertRaises(ValueError):
            recipe_run.check_dino({"fetch": [dict(pinned["fetch"][0], blob=None)] + pinned["fetch"][1:]}, self.inputs)
        (dino / "config.json").write_bytes(b"{ }")
        with self.assertRaises(ValueError):
            recipe_run.check_dino(pinned, self.inputs)
        (dino / "config.json").write_bytes(b"{}")
        (dino / "model.safetensors").write_bytes(b"other")
        with self.assertRaises(ValueError):
            recipe_run.check_dino(pinned, self.inputs)
        # The shipped recipe pins all three, and these stand-ins are not them.
        self.assertEqual(sorted(item["input"] for item in self.recipe["fetch"]), sorted(recipe_run.DINO_FILES))
        with self.assertRaises(ValueError):
            recipe_run.check_dino(self.recipe, self.inputs)

    def orchestrate(self, calls, prepare=False):
        run = stages.Run(self.job, self.out)

        def child(stage):
            calls.append(stage)
            if stage == "generate":
                write_glb(run.path("candidate.glb"))
                made = {"peak_vram_bytes": 123, "timings": {"sample_s": 1.5}, "gpu": "Test A100"}
                if pieces_for(run.recipe):
                    made["pieces"] = pieces_for(run.recipe)
                return made
            if stage == "install":
                Path("trellis").mkdir(exist_ok=True)
                Path("env/bin").mkdir(parents=True, exist_ok=True)
                Path("env/bin/python").write_text("")
                return {"environment": ENVIRONMENT}
            if stage == "validate":
                return {"header_ok": True, "geometry": {"vertices": 3, "faces": 1}}
            if stage == "preview":
                return {"skipped": "no headless renderer could run", "tried": [], "frames": []}
            if stage == "weights":
                Path("weights").mkdir(exist_ok=True)
                Path("weights/pipeline.json").write_text("{}")
            if stage == "gpu":
                return {"name": "Test A100", "total_vram_bytes": 42 * 10**9, "environment": {"python": "3.13.1"}}
            return {}

        if prepare:
            return recipe_run.session_prepare(run, child)
        return recipe_run.orchestrate(run, self.inputs, child=child)

    def test_session_prepares_before_source_and_reuses_pipeline_in_another_job(self):
        self.assertTrue(recipe_run.parse_args(["--prepare"]).prepare)
        self.job["session_id"] = "s-1"
        source = self.inputs / "source.png"
        source.unlink()
        calls = []
        self.orchestrate(calls, prepare=True)
        self.assertEqual(calls, ["gpu", "install", "weights"])
        self.assertIn("weights", json.loads((self.out / "prepared.json").read_text())["stages"])
        self.out = self.root / "job" / "out"
        self.out.mkdir(parents=True)
        source.write_bytes(b"image one")
        calls.clear()
        self.orchestrate(calls)
        self.assertEqual(calls, ["gpu", "generate", "validate", "preview"])

    def test_a_run_writes_its_declared_outputs_and_a_complete_result(self):
        calls = []
        result = self.orchestrate(calls)
        self.assertEqual(calls, ["gpu", "install", "weights", "generate", "validate", "preview"])
        names = sorted(p.name for p in self.out.iterdir() if p.is_file() and p.name != "progress.json")
        self.assertEqual(names, ["candidate.glb", "result.json", "validation.json"])
        # Every file written is one the recipe declares.
        self.assertLessEqual(set(names), set(self.recipe["outputs"]))
        saved = json.loads((self.out / "result.json").read_text())
        self.assertEqual(saved, result)
        self.assertEqual(saved["peak_vram_bytes"], 123)
        self.assertEqual(saved["gpu"]["name"], "Test A100")
        # What generated is the environment, not the image the check ran on.
        self.assertEqual(saved["environment"], ENVIRONMENT)
        self.assertEqual(saved["gpu"]["image"], {"python": "3.13.1"})
        self.assertNotIn("environment", saved["gpu"])
        for name in ("python", "torch", "torchvision", "torch_index", "cuda", "flash_attn", "flash_attn_wheel"):
            self.assertEqual(saved["revisions"][name], self.recipe["pins"][name])
        self.assertRegex(saved["revisions"]["flash_attn_wheel_sha256"], r"^[0-9a-f]{64}$")
        self.assertIn("native_build", saved["unverified"])
        self.assertEqual(saved["revisions"]["microsoft/TRELLIS.2-4B"], self.recipe["revision"])
        self.assertEqual(saved["revisions"]["code"], self.recipe["pins"]["code"])
        self.assertNotIn("vram_at_512", saved["revisions"])
        self.assertEqual(saved["licence"], self.recipe["licence"])
        self.assertEqual(saved["output_use"], "owner-accepted")
        self.assertEqual(saved["restriction"], self.recipe["restriction"])
        self.assertFalse(saved["private"])
        self.assertEqual(saved["produces"], "object-mesh")
        self.assertEqual(saved["generate_timings"], {"sample_s": 1.5})
        self.assertEqual(set(saved["stages"]), {"install", "weights", "generate", "validate", "preview"})
        self.assertIn("skipped", saved["preview"])
        self.assertEqual(saved["validation"]["geometry"]["faces"], 1)
        # Not on a prebuilt image: nothing is said of one.
        self.assertNotIn("image", saved)
        self.assertEqual(set(saved["stages"]["install"]), {"seconds", "skipped", "cache"})

    # --- the prebuilt image ------------------------------------------------

    def on_image(self, pins=None):
        """A run told it is on the recipe's prebuilt image, in a work
        folder holding what the image build leaves."""
        self.job["prebuilt_image"] = "registry.example/trellis-env@sha256:" + "a" * 64
        Path("trellis").mkdir()
        Path("env/bin").mkdir(parents=True)
        Path("env/bin/python").write_text("")
        prebuilt.write_marker(self.root, "trellis2-512", "install", pins or recipe_run.revisions(self.recipe),
                              {"environment": ENVIRONMENT})

    def test_on_its_prebuilt_image_install_is_skipped_once_the_environment_is_shown_to_be_the_pinned_one(self):
        self.on_image()
        calls = []
        with mock.patch.object(trellis_env, "measure", return_value=ENVIRONMENT) as measure:
            result = self.orchestrate(calls)
        self.assertEqual(calls, ["gpu", "weights", "generate", "validate", "preview"])
        # The marker's word was checked against what is really installed.
        measure.assert_called_once_with(self.recipe)
        self.assertEqual(result["image"]["reference"], self.job["prebuilt_image"])
        self.assertIs(result["image"]["install_skipped"], True)
        self.assertTrue(result["stages"]["install"]["skipped"])
        self.assertEqual(result["stages"]["install"]["image"], result["image"])
        self.assertEqual(result["environment"], ENVIRONMENT)
        # The image holds no weights: the stage that fetches them still ran.
        self.assertFalse(result["stages"]["weights"]["skipped"])

    def test_an_image_built_from_other_pins_is_not_used_and_the_result_says_why(self):
        other = dict(recipe_run.revisions(self.recipe), code="0" * 40, torch="2.5.0")
        self.on_image(other)
        calls = []
        with mock.patch.object(trellis_env, "measure") as measure, mock.patch("sys.stdout", io.StringIO()):
            result = self.orchestrate(calls)
        self.assertEqual(calls, ["gpu", "install", "weights", "generate", "validate", "preview"])
        measure.assert_not_called()
        self.assertIs(result["image"]["install_skipped"], False)
        self.assertIn("other pins: code, torch", result["image"]["fallback"])
        self.assertFalse(result["stages"]["install"]["skipped"])
        # An environment that is not the pinned one is refused the same way.
        self.out = self.root / "second"
        self.out.mkdir()
        prebuilt.write_marker(self.root, "trellis2-512", "install", recipe_run.revisions(self.recipe),
                              {"environment": ENVIRONMENT})
        for marker in Path(stages.LOCAL_MARKERS).glob("*.json"):
            marker.unlink()
        calls = []
        with mock.patch.object(trellis_env, "measure", side_effect=RuntimeError("not the pinned one")), \
                mock.patch("sys.stdout", io.StringIO()):
            result = self.orchestrate(calls)
        self.assertIn("install", calls)
        self.assertIn("did not pass its check", result["image"]["fallback"])

    def test_the_install_check_says_which_image_it_ran_on(self):
        self.job["recipe"] = dict(self.recipe, params=dict(self.recipe["params"], stop_after="install"))
        self.recipe = self.job["recipe"]
        self.on_image()
        calls = []
        with mock.patch.object(trellis_env, "measure", return_value=ENVIRONMENT):
            self.orchestrate(calls)
        self.assertEqual(calls, ["gpu"])
        saved = json.loads((self.out / "install-check.json").read_text())
        self.assertTrue(saved["image"]["install_skipped"])
        self.assertTrue(saved["stages"]["install"]["skipped"])

    def test_the_image_is_built_by_the_install_stage_from_the_recipes_own_files(self):
        dockerfile = (HERE / "image" / "Dockerfile").read_text(encoding="utf-8")
        # The base is pinned by digest, and it is the only image named.
        self.assertRegex(dockerfile, r"(?m)^FROM \S+@sha256:[0-9a-f]{64}$")
        self.assertEqual(dockerfile.count("\nFROM "), 1)
        # Every script a run is given is in the image's build, and the
        # stage is the recipe's own: no pip or git line of the Dockerfile's.
        read = prebuilt.read_recipe(HERE / "recipe.ini")
        for name in [read["entry"], "recipe.ini"] + [Path(path).name for path in read["support"]]:
            self.assertIn(name, dockerfile, name)
        self.assertIn('prebuilt.py" build', dockerfile)
        for word in ("pip install", "git clone", "git+", "HF_TOKEN", "--mount=type=secret", "hf_hub"):
            self.assertNotIn(word, dockerfile, word)
        # One source of truth: no pin's value is written a second time here.
        for name, value in self.recipe["pins"].items():
            if "UNVERIFIED" not in value and len(value) >= 5:
                self.assertNotIn(value, dockerfile, name)
        # An image the recipe names is one a build pushed: pinned by digest,
        # never by a tag alone.
        named = [line for line in (HERE / "recipe.ini").read_text(encoding="utf-8").splitlines()
                 if line.startswith("runpod_image")]
        for line in named:
            self.assertRegex(line, r"^runpod_image = \S+/\S+@sha256:[0-9a-f]{64}$")

    def test_stopping_after_install_never_looks_like_a_model_run(self):
        self.assertEqual(recipe_run.stop_after(self.recipe), "none")
        with self.assertRaises(ValueError):
            recipe_run.stop_after({"params": {"stop_after": "generate"}})
        self.job["recipe"] = dict(self.recipe, params=dict(self.recipe["params"], stop_after="install"))
        # Not even the image is needed: nothing reads it.
        (self.inputs / "source.png").unlink()
        calls = []
        result = self.orchestrate(calls)
        self.assertEqual(calls, ["gpu", "install"])
        self.assertEqual(result, {"file": "install-check.json", "outputs": []})
        names = sorted(p.name for p in self.out.iterdir() if p.is_file() and p.name != "progress.json")
        self.assertEqual(names, ["install-check.json"])
        saved = json.loads((self.out / "install-check.json").read_text())
        self.assertIs(saved["model_run"], False)
        self.assertEqual(saved["stopped_after"], "install")
        self.assertEqual(saved["environment"], ENVIRONMENT)
        self.assertEqual(saved["gpu"]["name"], "Test A100")
        self.assertEqual(set(saved["stages"]), {"install"})
        for word in ("peak_vram_bytes", "generate_timings", "validation", "outputs", "textured"):
            self.assertNotIn(word, saved)
        # The stages that would make a model run refuse to start at all.
        (self.root / "job.json").write_text(json.dumps(self.job))
        settings = {"MODELPNT_JOB": str(self.root / "job.json"), "MODELPNT_OUT_DIR": str(self.out),
                    "MODELPNT_INPUT_DIR": str(self.inputs)}
        body = mock.Mock(return_value={})
        with mock.patch.dict(os.environ, settings), \
                mock.patch.dict(recipe_run.BODIES, {name: body for name in recipe_run.CHILD_STAGES}):
            for stage in ("weights", "generate", "validate", "preview"):
                with self.assertRaises(PermissionError):
                    recipe_run.main(["--stage", stage])
            body.assert_not_called()
            recipe_run.main(["--stage", "install"])
            body.assert_called_once()

    def test_a_rerun_skips_only_what_it_can_prove(self):
        self.orchestrate([])
        # Same folder, same image: nothing heavy runs, and the facts of
        # the original generate stage are carried, marked as restored.
        calls = []
        result = self.orchestrate(calls)
        # A preview is never proven, so it is drawn again; nothing else runs.
        self.assertEqual(calls, ["preview"])
        self.assertTrue(result["stages"]["generate"]["skipped"])
        self.assertEqual(result["environment"], ENVIRONMENT)
        self.assertEqual(result["peak_vram_bytes"], 123)
        self.assertIn("restored", result["gpu"]["note"])
        # Another image: what depends on it runs again. The install and
        # the staged weights are still proven, on this machine.
        (self.inputs / "source.png").write_bytes(b"image two")
        calls = []
        self.orchestrate(calls)
        self.assertEqual(calls, ["gpu", "generate", "validate", "preview"])
        # Without the environment the install is not finished, whatever its marker says.
        Path("env/bin/python").unlink()
        calls = []
        self.orchestrate(calls)
        self.assertEqual(calls, ["preview"])
        (self.inputs / "source.png").write_bytes(b"image three")
        calls = []
        self.orchestrate(calls)
        self.assertEqual(calls, ["gpu", "install", "generate", "validate", "preview"])

    # --- keeping the largest piece ----------------------------------------

    def with_params(self, **params):
        self.job["recipe"] = dict(self.recipe, params=dict(self.recipe["params"], **params))
        self.recipe = self.job["recipe"]

    def test_largest_piece_only_is_off_unless_asked_for_and_is_true_or_false(self):
        self.assertNotIn("largest_piece_only", self.recipe["params"])
        self.assertFalse(recipe_run.largest_piece_only(self.recipe))
        self.assertTrue(recipe_run.largest_piece_only({"params": {"largest_piece_only": "true"}}))
        with self.assertRaises(ValueError):
            recipe_run.largest_piece_only({"params": {"largest_piece_only": "yes"}})

    def make_glb(self, glb, **params):
        """make_glb on a stand-in pipeline whose GLB step returns `glb`."""
        self.with_params(**params)
        mesh = mock.MagicMock()
        pipeline = mock.MagicMock()
        pipeline.run.return_value = [mesh]
        o_voxel = mock.MagicMock()
        o_voxel.postprocess.to_glb.return_value = glb
        return recipe_run.make_glb(self.recipe, pipeline, o_voxel, b"image", self.root / "candidate.glb")

    def test_the_pieces_are_dropped_from_the_mesh_before_it_is_written_and_only_when_asked(self):
        fake = mock.MagicMock()
        sys.modules.setdefault("mesh_pieces", fake)
        self.addCleanup(lambda: sys.modules.pop("mesh_pieces") if sys.modules.get("mesh_pieces") is fake else None)
        order = []
        glb = mock.MagicMock()
        glb.export.side_effect = lambda *_a, **_k: order.append("export")
        with mock.patch("mesh_pieces.keep_largest", side_effect=lambda m: order.append("keep") or dict(PIECES)) as keep:
            times, pieces = self.make_glb(glb)
            keep.assert_not_called()
            self.assertIsNone(pieces)
            self.assertEqual(set(times), {"sample_s", "export_s"})
            order.clear()
            _times, pieces = self.make_glb(glb, largest_piece_only="true")
            keep.assert_called_once_with(glb)
        self.assertEqual((order, pieces), (["keep", "export"], PIECES))
        # Something other than one mesh is refused rather than written unfiltered.
        with self.assertRaises(RuntimeError):
            self.make_glb(object(), largest_piece_only="true")

    def test_validation_says_what_was_dropped_and_turning_it_on_makes_the_mesh_again(self):
        self.orchestrate([])
        self.assertNotIn("pieces", json.loads((self.out / "validation.json").read_text()))
        self.with_params(largest_piece_only="true")
        calls = []
        result = self.orchestrate(calls)
        # Piece selection changes the mesh while preserving staged weights.
        self.assertEqual(calls, ["gpu", "generate", "validate", "preview"])
        saved = json.loads((self.out / "validation.json").read_text())
        self.assertEqual(saved["pieces"], PIECES)
        self.assertEqual(saved["geometry"]["faces"], 1)
        self.assertEqual(result["validation"]["pieces"], PIECES)

    def test_each_item_of_many_records_its_own_pieces(self):
        self.with_params(largest_piece_only="true")
        self.stage_pictures({"owl": b"owl", "fox": b"fox"})
        result, _loads, made, _ = self.orchestrate_many([])
        self.assertEqual(made, ["fox", "owl"])
        for name in ("fox", "owl"):
            saved = json.loads((self.out / "items" / name / "validation.json").read_text())
            self.assertEqual(saved["pieces"], PIECES)
        self.assertEqual([e["state"] for e in result["items"]], ["finished", "finished"])

    # --- the many-items form ---------------------------------------------

    def stage_pictures(self, pictures):
        """items.tar in place of source.png."""
        (self.inputs / "source.png").unlink(missing_ok=True)
        with tarfile.open(self.inputs / "items.tar", "w") as archive:
            for name, data in pictures.items():
                member = tarfile.TarInfo(f"{name}.png")
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))

    def orchestrate_many(self, calls, job=None, clock=None):
        run = stages.Run(job or self.job, self.out)
        loads, made = [], []
        torch = mock.MagicMock()
        torch.cuda.max_memory_allocated.return_value = 11 * 2**30
        torch.cuda.get_device_name.return_value = "Test A100"

        def check_source(path, _alpha_only):
            if path.read_bytes() == b"not a cutout":
                raise ValueError("background = alpha-only needs a transparent cutout with an opaque subject")
            return path.read_bytes()

        def load_pipeline(_recipe):
            loads.append(1)
            return "pipeline", "o_voxel", 34.0

        def make_glb(recipe, pipeline, o_voxel, image, target):
            self.assertEqual((pipeline, o_voxel), ("pipeline", "o_voxel"))
            made.append(target.parent.name)
            if clock:
                clock.now += 150
            if image == b"breaks":
                raise RuntimeError("CUDA out of memory")
            write_glb(target)
            return {"sample_s": 50.0, "export_s": 8.0}, pieces_for(recipe)

        geometry = {"header_ok": True, "geometry": {"vertices": 3, "faces": 1}}

        def child(stage):
            calls.append(stage)
            if stage == "generate":
                with mock.patch.dict(sys.modules, {"torch": torch}), mock.patch("traceback.print_exc"), \
                        mock.patch.object(recipe_run, "load_pipeline", load_pipeline), \
                        mock.patch.object(recipe_run, "make_glb", make_glb), \
                        mock.patch.object(recipe_run, "check_source", check_source), \
                        mock.patch.object(stages, "validate_glb", return_value=geometry):
                    return recipe_run.generate_many(run, self.inputs, many.form(run.recipe))
            if stage == "preview":
                with mock.patch.object(stages, "render_preview",
                                       return_value={"renderer": "test", "frames": ["preview-030.png"]}):
                    return recipe_run.preview_many(run)
            if stage == "install":
                Path("trellis").mkdir(exist_ok=True)
                Path("env/bin").mkdir(parents=True, exist_ok=True)
                Path("env/bin/python").write_text("")
                return {"environment": ENVIRONMENT}
            if stage == "weights":
                Path("weights").mkdir(exist_ok=True)
                Path("weights/pipeline.json").write_text("{}")
            if stage == "gpu":
                return {"name": "Test A100", "total_vram_bytes": 42 * 10**9, "environment": {"python": "3.13.1"}}
            return {}

        result = recipe_run.orchestrate(run, self.inputs, child=child)
        return result, loads, made, torch

    def test_the_recipe_states_a_many_items_form_that_takes_a_picture_archive(self):
        self.assertEqual(self.recipe["many"],
                         {"takes": {"kind": "image", "file": "items.tar", "replaces": "source.png"},
                          "product": {"kind": "mesh", "file": "meshes.tar", "of": "candidate.glb"}})
        self.assertIn("../batch_common/many.py", (HERE / "recipe.ini").read_text(encoding="utf-8"))
        self.assertIn("source.png", self.recipe["inputs"])
        self.assertNotIn("items.tar", self.recipe["inputs"])
        # The gated DINOv3 files are staged and checked the same in both forms.
        self.assertEqual(sorted(item["input"] for item in self.recipe["fetch"]), sorted(recipe_run.DINO_FILES))

    def test_many_pictures_are_made_by_one_loaded_pipeline_each_into_its_own_folder(self):
        self.stage_pictures({"owl": b"owl", "fox": b"fox", "flat": b"not a cutout", "big": b"breaks"})
        calls = []
        result, loads, made, torch = self.orchestrate_many(calls)
        self.assertEqual(calls, ["gpu", "install", "weights", "generate", "preview"])
        # The pipeline is loaded once, whatever the number of pictures; a
        # picture refused before the model never reaches it.
        self.assertEqual((loads, made), ([1], ["big", "fox", "owl"]))
        self.assertEqual([(e["name"], e["state"]) for e in result["items"]],
                         [("big", "failed"), ("flat", "failed"), ("fox", "finished"), ("owl", "finished")])
        self.assertIn("out of memory", result["items"][0]["error"])
        self.assertIn("transparent cutout", result["items"][1]["error"])
        # The card is cleared after every picture, the failed one too.
        self.assertEqual(torch.cuda.empty_cache.call_count, 3)
        self.assertEqual(torch.cuda.reset_peak_memory_stats.call_count, 3)
        fox = result["items"][2]
        self.assertEqual((fox["peak_vram_bytes"], fox["timings"]), (11 * 2**30, {"sample_s": 50.0, "export_s": 8.0}))
        self.assertEqual(fox["preview"]["frames"], ["preview-030.png"])
        self.assertNotIn("preview", result["items"][0])
        for name in ("fox", "owl"):
            folder = self.out / "items" / name
            self.assertEqual(sorted(p.name for p in folder.iterdir()),
                             ["candidate.glb", "result.json", "validation.json"])
            saved = json.loads((folder / "result.json").read_text())
            self.assertEqual((saved["item"], saved["state"], saved["output_use"]), (name, "finished", "owner-accepted"))
            self.assertEqual(saved["restriction"], self.recipe["restriction"])
            self.assertEqual(saved["revisions"]["code"], self.recipe["pins"]["code"])
            self.assertEqual(saved["validation"]["geometry"]["faces"], 1)
            # Nothing was asked to be dropped, so nothing is said of pieces.
            self.assertNotIn("pieces", saved["validation"])
        saved = json.loads((self.out / "result.json").read_text())
        self.assertEqual(saved, result)
        self.assertEqual((saved["form"], saved["result"], saved["finished"], saved["failed"]), ("many", "partial", 2, 2))
        self.assertEqual((saved["load_s"], saved["resolution"], saved["textured"]), (34.0, 512, True))
        self.assertEqual(saved["environment"], ENVIRONMENT)
        self.assertEqual(saved["gpu"]["image"], {"python": "3.13.1"})
        self.assertEqual((saved["output_use"], saved["restriction"]), ("owner-accepted", self.recipe["restriction"]))
        self.assertEqual(saved["gated"], self.recipe["gated"])
        self.assertEqual(saved["peak_vram_bytes"], 11 * 2**30)
        names = sorted(p.name for p in self.out.iterdir() if p.is_file() and p.name != "progress.json")
        self.assertEqual(names, ["meshes.tar", "result.json"])
        with tarfile.open(self.out / "meshes.tar") as archive:
            self.assertEqual(archive.getnames(), ["items.json", "fox.glb", "owl.glb"])

    def test_a_many_items_rerun_makes_only_what_is_not_proven_and_loads_nothing_when_all_is(self):
        self.stage_pictures({"owl": b"owl", "fox": b"fox"})
        self.orchestrate_many([])
        calls = []
        result, loads, made, _ = self.orchestrate_many(calls)
        # A preview is never proven, so it is drawn again; nothing else runs.
        self.assertEqual((calls, loads, made), (["preview"], [], []))
        self.assertEqual((result["result"], [e["reused"] for e in result["items"]]), ("passed", [True, True]))
        self.assertIn("restored", result["gpu"]["note"])
        # One more picture: it alone is made, by a pipeline loaded once.
        self.stage_pictures({"owl": b"owl", "fox": b"fox", "cat": b"cat"})
        calls = []
        result, loads, made, _ = self.orchestrate_many(calls)
        self.assertEqual((calls, loads, made), (["gpu", "generate", "preview"], [1], ["cat"]))
        self.assertEqual(result["finished"], 3)

    def test_a_many_items_run_near_its_hard_stop_starts_nothing_it_cannot_finish(self):
        self.stage_pictures({"a": b"a", "b": b"b", "c": b"c"})

        class Clock:
            now = 5000.0

        clock = Clock()
        # 90 s are kept back and the first item is allowed 240: 400 s to the
        # stop is room for a, which takes 150 s. That leaves 160, and b may
        # take a quarter more than a did: neither b nor c is started.
        job = dict(self.job, stop_at_unix=5400.0)
        with mock.patch.object(many.time, "time", lambda: clock.now):
            result, loads, made, _ = self.orchestrate_many([], job=job, clock=clock)
        self.assertEqual((loads, made), ([1], ["a"]))
        self.assertEqual([e["state"] for e in result["items"]], ["finished", "not started", "not started"])
        self.assertEqual((result["result"], result["not_started"]), ("partial", 2))
        self.assertIn("may take 187 s", result["items"][1]["reason"])
        # What finished is still handed on.
        with tarfile.open(self.out / "meshes.tar") as archive:
            self.assertEqual(archive.getnames(), ["items.json", "a.glb"])
        # With less left than the first item is allowed, the model is not even loaded.
        self.setUp()
        self.stage_pictures({"a": b"a"})
        job = dict(self.job, stop_at_unix=5200.0)
        with mock.patch.object(many.time, "time", lambda: 5000.0):
            result, loads, made, _ = self.orchestrate_many([], job=job)
        self.assertEqual((loads, made), ([], []))
        self.assertEqual((result["result"], result["not_started"]), ("failed", 1))
        self.assertIn("hard stop", result["items"][0]["reason"])


if __name__ == "__main__":
    unittest.main()
