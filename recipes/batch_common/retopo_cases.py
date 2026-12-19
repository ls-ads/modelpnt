"""Tests every mesh-retopology recipe passes, on top of recipe_cases: the
stand-ins they share, and what is true of all of them. Nothing here
reaches a network, a GPU or trimesh."""
import os
from pathlib import Path
import types
from unittest import mock

import batch
import pinned_env
import recipe_cases
import retopo
import stages


class Mesh:
    """As much of a trimesh.Trimesh as retopo.py touches."""

    def __init__(self, faces, low=(0.0, 0.0, 0.0), high=(1.0, 1.0, 1.0)):
        # A strip of real triangles from one corner of the box to the
        # other, so the cleanup has a mesh with area to work on.
        steps = faces + 1
        self.vertices = [[lo + (hi - lo) * k / steps if axis != 1 else (lo if k % 2 else hi)
                          for axis, (lo, hi) in enumerate(zip(low, high))] for k in range(faces + 2)] if faces else []
        self.faces = [(k, k + 1, k + 2) for k in range(faces)]
        self.bounds = [list(low), list(high)]

    def apply_translation(self, by):
        self.bounds = [[value + move for value, move in zip(corner, by)] for corner in self.bounds]

    def apply_scale(self, by):
        self.bounds = [[value * by for value in corner] for corner in self.bounds]

    def export(self, target):
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        if str(target).endswith(".glb"):
            recipe_cases.write_glb(target)
        else:
            Path(target).write_text(f"{len(self.faces)} faces")


def fake_trimesh(loaded):
    """A stand-in module: `loaded` maps a file suffix to the mesh found there."""
    def trimesh_of(vertices=None, faces=None, process=True):
        mesh = Mesh(len(faces))
        mesh.vertices = vertices
        return mesh

    return types.SimpleNamespace(load=lambda path, **_: loaded[Path(path).suffix], Trimesh=trimesh_of)


class Cases(recipe_cases.Runs):
    PRODUCES = "retopology"
    USE = "owner-accepted"
    CODE_PINNED = True
    LIMIT, HARD = 0, True
    FLASH = True
    PYTHON = "3.10"

    def test_it_takes_a_mesh_and_builds_its_own_environment(self):
        recipe = self.recipe
        self.assertEqual(recipe["inputs"][0], "mesh.glb")
        self.assertEqual(self.script.product, "retopo.glb")
        for name in ("retopo.glb", "retopology.json", "validation.json", "result.json"):
            self.assertIn(name, recipe["outputs"])
        for name in ("stages.py", "batch.py", "pinned_env.py", "retopo.py"):
            self.assertIn(f"../batch_common/{name}", (Path(self.HERE) / "recipe.ini").read_text(encoding="utf-8"))
        pinned_env.check_base(recipe, self.FLASH)
        self.assertEqual(recipe["pins"]["python"], self.PYTHON)
        self.assertEqual("flash_attn" in self.script.needs(recipe), self.FLASH)
        self.assertEqual("flash_attn_wheel_sha256" in recipe["unverified"], self.FLASH)
        # Stages after install run on the environment, not on the image.
        self.assertEqual(self.script.python("gpu"), self.script.python("install"))
        self.assertTrue(self.script.python("generate").endswith(str(Path("env") / "bin" / "python")))
        self.assertEqual((self.script.limit, self.script.hard), (self.LIMIT, self.HARD))

    def test_every_weight_is_a_pinned_public_file_and_no_key_or_hub_call_is_in_the_runtime(self):
        recipe = self.recipe
        self.assertTrue(recipe["fetch"])
        self.assertEqual(recipe["gated"], [])
        for item in recipe["fetch"]:
            self.assertIn(item["input"], recipe["inputs"])
            self.assertRegex(item["revision"], r"^[0-9a-f]{40}$")
            self.assertRegex(item["sha256"] or item["blob"], r"^([0-9a-f]{40}|[0-9a-f]{64})$")
        own = [item for item in recipe["fetch"] if item["repo"] == recipe["checkpoint"]]
        self.assertTrue(own and all(item["revision"] == recipe["revision"] for item in own))
        # The weights themselves are a large file, pinned by SHA-256.
        self.assertTrue(any(item["sha256"] for item in own))
        source = (Path(self.HERE) / "run.py").read_text(encoding="utf-8")
        for word in ("fetch_snapshot", "hf_hub_download", "snapshot_download", "token", "HF_TOKEN"):
            self.assertNotIn(word, source)
        ran = []
        with self.environment(self.pinned()), mock.patch.dict(self.script.bodies, {"gpu": lambda run, inputs: {}}), \
                mock.patch.object(stages, "write_json", side_effect=lambda *a: ran.append(dict(os.environ))):
            self.MODULE.main(["--stage", "gpu"])
        self.assertEqual((ran[0]["HF_HUB_OFFLINE"], ran[0]["TRANSFORMERS_OFFLINE"]), ("1", "1"))
        self.assertEqual(ran[0]["HF_HUB_DISABLE_IMPLICIT_TOKEN"], "1")

    def generated(self, faces, **params):
        """Run the generate stage with upstream's command stood in for:
        it writes one OBJ of `faces` faces where the recipe looks."""
        job = self.pinned(**params)
        run = stages.Run(job, self.out)
        recipe_cases.write_glb(self.inputs / "mesh.glb")
        dense = Mesh(50000, low=(-2.0, 0.0, -1.0), high=(2.0, 8.0, 1.0))
        made = Mesh(faces, low=(-0.5, -0.5, -0.5), high=(0.5, 0.5, 0.5))
        commands = []

        def upstream(command, cwd=None):
            commands.append((command, cwd))
            folder = Path(command[command.index(self.OUT_FLAG) + 1])
            target = folder / self.WRITES
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("an obj")
            return {"peak_vram_bytes": 7, "timings": {"command_s": 2.0}}

        real = retopo.generate

        def with_stand_in(*args, **more):
            return real(*args, **dict(more, trimesh=fake_trimesh({".glb": dense, ".obj": made})))

        with mock.patch.object(batch, "run_measured", side_effect=upstream), \
                mock.patch.object(batch, "gpu_name", return_value="Test GPU"), \
                mock.patch.object(retopo, "generate", side_effect=with_stand_in):
            facts = self.script.bodies["generate"](run, self.inputs)
        return run, commands, facts

    OUT_FLAG = "--out_dir"
    WRITES = "mesh_gen.obj"

    def test_generate_runs_upstreams_command_and_places_a_counted_glb_over_the_input(self):
        run, commands, facts = self.generated(min(self.LIMIT, 640))
        (command, cwd), = commands
        self.assertEqual(Path(cwd).name, "upstream")
        self.assertEqual(Path(command[command.index(self.IN_FLAG) + 1]).name, "mesh.obj")
        self.assertEqual((facts["peak_vram_bytes"], facts["gpu"]), (7, "Test GPU"))
        self.assertTrue(stages.glb_header(run.path("retopo.glb")))
        record = stages.read_json(run.path("retopology.json"))
        self.assertEqual(record["input"]["faces"], 50000)
        self.assertEqual(record["output"]["faces"], min(self.LIMIT, 640))
        self.assertTrue(record["output"]["face_limit"]["within"])
        # Unit-sized at the origin from upstream; back over the input here.
        self.assertEqual(record["output"]["placement"]["scale"], 8.0)
        self.assertEqual(record["output"]["bounds"], [[-4.0, 0.0, -4.0], [4.0, 8.0, 4.0]])
        self.assertIn("MESH", record["arguments"])
        # The cleanup's counts, before and after, travel with the product.
        cleanup = record["output"]["cleanup"]
        self.assertEqual(cleanup["before"]["faces"], min(self.LIMIT, 640))
        self.assertIn("watertight", cleanup["after"])
        with mock.patch.object(stages, "validate_glb", return_value={"geometry": {"vertices": 9, "faces": 12}}):
            self.assertEqual(self.script.validate(run)["cleanup"], cleanup)
        self.assertNotIn(str(self.root), " ".join(record["arguments"]))
        run, _commands, _facts = self.generated(min(self.LIMIT, 640), fit_to_input="false")
        kept = stages.read_json(run.path("retopology.json"))["output"]
        self.assertEqual(kept["bounds"], [[-0.5] * 3, [0.5] * 3])
        self.assertNotIn("placement", kept)

    IN_FLAG = "--input_path"

    def test_a_face_count_over_the_limit_is_refused_or_said(self):
        over = self.LIMIT + 1
        if self.HARD:
            with self.assertRaises(ValueError) as refused:
                self.generated(over)
            self.assertIn(str(self.LIMIT), str(refused.exception))
            self.assertFalse((self.out / "retopo.glb").exists())
        else:
            run, _commands, _facts = self.generated(over)
            self.assertFalse(stages.read_json(run.path("retopology.json"))["output"]["face_limit"]["within"])
        # The same check on the file read back.
        run = stages.Run(self.pinned(), self.out)
        report = {"header_ok": True, "geometry": {"vertices": 9, "faces": over}}
        with mock.patch.object(stages, "validate_glb", return_value=report):
            if self.HARD:
                with self.assertRaises(ValueError):
                    self.script.validate(run)
            else:
                self.assertFalse(self.script.validate(run)["face_limit"]["within"])
        with mock.patch.object(stages, "validate_glb", return_value={"geometry": {"vertices": 9, "faces": 12}}):
            self.assertEqual(self.script.validate(run)["face_limit"],
                             {"limit": self.LIMIT, "hard": self.HARD, "faces": 12, "within": True})

    def test_a_truncated_input_mesh_stops_before_upstream_runs(self):
        (self.inputs / "mesh.glb").write_bytes(b"glTF but not all of it")
        run = stages.Run(self.pinned(), self.out)
        with mock.patch.object(batch, "run_measured", side_effect=AssertionError("ran")), \
                self.assertRaises(ValueError):
            self.script.bodies["generate"](run, self.inputs)

