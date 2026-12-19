"""Tests the Hunyuan3D shape recipes share, mixed in before
recipe_cases.Runs. A recipe states its shape folder, checkpoint file and
package folder."""
from pathlib import Path
from unittest import mock

import hunyuan_shape
import stages


class Cases:
    SUBFOLDER = WEIGHTS = ROOT = None

    def test_it_refuses_until_the_territory_is_confirmed(self):
        self.assertEqual(self.recipe["params"]["eligible_territory"], "unconfirmed")
        with self.assertRaises(PermissionError) as refused:
            self.script.refuse(self.recipe)
        self.assertIn("South Korea", str(refused.exception))
        pinned = self.pinned()["recipe"]
        self.script.refuse(pinned)
        # Confirming the territory never makes the outputs releasable.
        with self.assertRaises(PermissionError):
            self.script.refuse(dict(pinned, output_use="releasable"))
        with self.assertRaises(PermissionError):
            self.script.refuse(dict(pinned, restriction=""))
        for bad in ({"steps": "0"}, {"octree_resolution": "4096"}, {"seed": "-1"}):
            with self.assertRaises(ValueError):
                self.script.refuse(self.pinned(**bad)["recipe"])

    def test_it_runs_in_its_own_environment_from_two_pinned_files(self):
        recipe = self.recipe
        self.assertEqual(self.MODULE.MODEL.root, self.ROOT)
        self.assertEqual(recipe["pins"]["subfolder"], self.SUBFOLDER)
        self.assertEqual(hunyuan_shape.files(recipe, self.MODULE.MODEL),
                         (f"{self.SUBFOLDER}/config.yaml", f"{self.SUBFOLDER}/{self.WEIGHTS}"))
        self.assertRegex(recipe["pins"]["weights_sha256"], r"^[0-9a-f]{64}$")
        # The image's own Python refuses pip installs: everything after
        # gpu and install runs on the recipe's environment.
        self.assertTrue(self.script.python("generate").endswith(str(Path("env") / "bin" / "python")))
        self.assertIn("validate", self.script.stages)
        wanted = hunyuan_shape.packages(recipe, getattr(self.MODULE, "MORE", ()))
        self.assertIn("opencv-python-headless==4.10.0.84", wanted)
        self.assertTrue(all("==" in line for line in wanted))
        fetched = []
        with mock.patch.object(hunyuan_shape.batch, "fetch_snapshot",
                               side_effect=lambda *a, **k: fetched.append(k["patterns"]) or str(self.root)), \
                mock.patch.object(hunyuan_shape.py_env, "check_digest", return_value={"sha256": "ok"}):
            hunyuan_shape.weights(recipe, self.MODULE.MODEL)
        self.assertEqual(fetched, [list(hunyuan_shape.files(recipe, self.MODULE.MODEL))])
        self.assertIn(stages.UNVERIFIED, recipe["pins"]["runtime"])
