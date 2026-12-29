"""Offline fixtures for the Colab side of the checkpoint transfer."""
import base64
import hashlib
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock

from gated import grant, stage


class TransferTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.expires = int(time.time()) + 1800
        self.link = f"https://us.aws.cdn.hf.co/file?Expires={self.expires}&Signature=example"
        self.pin = dict(revision="1"*40, bytes=4, sha256=hashlib.sha256(b"data").hexdigest(),
                        blobs={"config.json":hashlib.sha1(b"blob 2\0{}").hexdigest()})
        self.blobs = {"config.json": base64.b64encode(b"{}").decode()}
        self.connect = Mock()

    def reply(self, content=b"data", status=200, size=4):
        reply = self.connect.return_value.getresponse.return_value
        reply.status = status
        reply.getheader.return_value = size
        reply.read.side_effect = io.BytesIO(content).read

    def run_stage(self):
        stage(self.root, self.pin, self.blobs, self.link, self.connect)

    def test_verified(self):
        self.reply()
        self.run_stage()
        self.connect.assert_called_once_with("us.aws.cdn.hf.co", timeout=90)
        self.connect.return_value.request.assert_called_once_with(
            "GET", self.link.split(".co", 1)[1], headers={"Accept-Encoding": "identity"})
        self.connect.return_value.close.assert_called_once()
        folder = self.root/self.pin["revision"]
        self.assertEqual((folder/"model.safetensors").read_bytes(), b"data")
        self.assertEqual((folder/"config.json").read_bytes(), b"{}")
        with self.assertRaises(FileExistsError):
            self.run_stage()

    def test_reject_link(self):
        for item in ("http://us.aws.cdn.hf.co", "https://us.aws.cdn.hf.co.invalid",
                     "https://other@us.aws.cdn.hf.co", "https://us.aws.cdn.hf.co:8080"):
            with self.assertRaises(ValueError):
                grant(self.link.replace("https://us.aws.cdn.hf.co", item), time.time())
        for link in [self.link+"#fragment", self.link+"\n", self.link.split("&")[0],
                     self.link+"&Expires=12"]:
            with self.assertRaises(ValueError):
                grant(link, time.time())
        for now in (self.expires, self.expires-4000):
            with self.assertRaises(ValueError):
                grant(self.link, now)

    def test_incomplete_or_changed(self):
        for options in (dict(status=302),dict(status=403),dict(size=5),dict(content=b"bad"),
                        dict(content=b"data2"),dict(content=b"dAta")):
            self.reply(**options)
            with self.assertRaises(ValueError):
                self.run_stage()
            self.assertEqual(list(self.root.iterdir()), [])

    def test_bad_source(self):
        self.blobs["config.json"] = "W10="
        with self.assertRaises(ValueError):
            self.run_stage()
        self.blobs.clear()
        with self.assertRaises(ValueError):
            self.run_stage()
        self.connect.assert_not_called()

    def test_adapter_pin(self):
        import adapter
        pins = json.loads(Path("gated.json").read_text())
        pin, = [value for value in pins.values() if value["model"] == adapter.MODEL]
        self.assertEqual(pin["revision"], adapter.REVISION)
        self.assertEqual(pin["sha256"], adapter.WEIGHT)
        if hasattr(adapter, "BLOBS"):
            self.assertEqual(pin["blobs"], adapter.BLOBS)
        else:
            self.assertEqual(list(pin["blobs"]), ["config.json"])
            self.assertIn(pin["blobs"]["config.json"], Path("adapter.py").read_text())
