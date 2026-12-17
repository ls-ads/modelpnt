import hashlib
import unittest
from plan import plan


class TestPlan(unittest.TestCase):
    def setUp(self):
        self.fields = dict(worker=b"print(1)", project="sample-project", region="us-central1",
                           manifest={"worker_sha256": hashlib.sha256(b"print(1)").hexdigest(),
                                     "payload_sha256": "b"*64},
                           identity="grip-worker@sample-project.iam.gserviceaccount.com",
                           inputs="sample-private-input", outputs="sample-private-output",
                           image="us-central1-docker.pkg.dev/sample-project/art/grip@sha256:" + "a"*64)

    def test_no_deploy_or_execution_side_effects(self):
        p = plan(**self.fields)
        self.assertTrue(p["dry_run"])
        self.assertEqual(p["tool"], "plan_job")
        args = p["arguments"]
        self.assertNotIn("confirm", args)
        self.assertEqual(args["name"], p["name"])
        self.assertEqual(args["inputs"], self.fields["inputs"])
        self.assertEqual(args["payload_sha256"], "b"*64)
        self.assertIn(p["name"], p["result"])
        with self.assertRaisesRegex(ValueError, "manifest"):
            plan(**(self.fields | {"worker": b"print(2)"}))

    def test_refuse_unpinned_or_unscoped_inputs(self):
        for key, value in (("worker", b""), ("worker", b"x"*8388609), ("region", "unknown"),
                           ("identity", "other@other-project.iam.gserviceaccount.com"),
                           ("image", "example:latest"), ("outputs", self.fields["inputs"]),
                           ("inputs", "bucket,readonly=false"), ("project", "--unrelated")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                plan(**(self.fields | {key: value}))


if __name__ == "__main__":
    unittest.main()
