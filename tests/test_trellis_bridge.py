"""Verify the SSH handoff without a provider or a real SSH connection."""
from hashlib import sha256
import io
import json
from pathlib import Path
import socket
import sys
import time
import unittest
from unittest.mock import patch

from test_trellis_worker import pod, worker
from trellis_pilot import bridge, client, transport


class Bootstrap(unittest.TestCase):
    def test_modified_file_stops_before_bind(self):
        request = {"folder": str(Path(__file__).parent), "hashes": {Path(__file__).name: "0"*64}}
        with patch.object(sys, "stdin", io.StringIO(json.dumps(request))):
            with self.assertRaisesRegex(ValueError, "staged file mismatch"):
                bridge.main()

    @unittest.skipUnless(transport._openssl(), "requires OpenSSL")
    def test_private_bridge_uses_session_digest(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            info = dict(session_id=root.name, worker_https=True, resident=True, slots=1,
                        stop_at_unix=time.time()+120, work_dir=str(root), ssh_files=True,
                        entry="run.py", recipe={"name": "trellis2-512", "output_folder": "out"})
            path = root / "session.json"
            path.write_text(json.dumps(info), encoding="utf8")
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            request = dict(folder=temp, hashes={path.name: sha256(path.read_bytes()).hexdigest()},
                           port=port, recipe_digest="a"*64, location={})
            output = io.StringIO()

            def connected(*args):
                receipt = json.loads(output.getvalue())
                c = client.Client(port, port, **receipt)
                try:
                    status, _, data = c.request("GET", "/v1/session")
                    self.assertEqual(status, 200)
                    self.assertEqual(json.loads(data)["recipe_sha256"], request["recipe_digest"])
                finally:
                    c.close()

            modules = dict(pod_session=pod, transport=transport, worker=worker)
            with (patch.dict(sys.modules, modules), patch.object(sys, "path", sys.path.copy()),
                  patch.object(sys, "stdin", io.StringIO(json.dumps(request))),
                  patch.object(sys, "stdout", output), patch.object(sys, "prefix", str(root / "env")),
                  patch.object(bridge, "select", side_effect=connected) as wait):
                bridge.main()
                wait.assert_called_once()
