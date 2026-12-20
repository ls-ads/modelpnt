import json
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/trellis_pilot"))
import qualification as q


def triangle(indices, external=False):
    points = struct.pack("<9f", 0,0,0, 1,0,0, 0,1,0)
    data = points + bytes(indices)
    doc = {
        "buffers":[{"byteLength":len(data)}], "images":[{"uri":"test"} if external else {"bufferView":0}],
        "materials":[{}], "bufferViews":[{"buffer":0,"byteLength":36},
                                         {"buffer":0,"byteOffset":36,"byteLength":len(indices)}],
        "accessors":[{"bufferView":0,"type":"VEC3","componentType":5126,"count":3},
                     {"bufferView":1,"type":"SCALAR","componentType":5121,"count":len(indices)}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":0},"material":0,"indices":1}]}],
    }
    raw = json.dumps(doc).encode()
    return (struct.pack("<4sIII4s", b"glTF",2,28+len(data)+len(raw),len(raw),b"JSON") +
            raw + struct.pack("<I4s",len(data),b"BIN\0") + data)


class Benchmark(unittest.TestCase):
    def test_startup_does_not_call_transfer_time_boot_time(self):
        s = {"recipe":"trellis2-512","bucket":"private","ready_after_s":1100,
             "prepare":{"step":"ready","ready_after_s":300,"prepared":{"serving":{"load_s":79},
                        "stages":{"install":{"seconds":191},"weights":{"seconds":21}}}},
             "weight_transfers":{"native-pack.zip":{"source":"gcs","bytes":54000000,"elapsed_s":12}}}
        report = q.startup(s)
        self.assertEqual(report["transfers"]["native"]["MB_per_s"],4.5)
        self.assertNotIn("private",json.dumps(report))
        s["prepare"]["step"]="loading"
        with self.assertRaises(ValueError):
            q.startup(s)

    def test_boundaries_and_pinches(self):
        self.assertEqual(q.geometry(triangle([0,1,2]))["boundary_edges"],3)
        self.assertEqual(q.geometry(triangle([0,1,2]*3))["nonmanifold_edges"],3)

    def test_external_and_empty(self):
        for data in (triangle([0,1,2],True), triangle([0,0,1]), triangle([0,1,2])[:-1]):
            with self.assertRaises(ValueError):
                q.geometry(data)

    @patch.object(q, "receipt")
    def test_compare(self, read):
        read.return_value = dict(workload="test", sample_s=3, export_s=2, load_s=1, worker_s=8)
        result = q.compare(["a","b"],1800,0.80,1)
        self.assertEqual(result["estimated_usd_per_success"],0.20)
        self.assertEqual(result["failures"],1)
        read.side_effect = [{"workload":"a"},{"workload":"b"}]
        with self.assertRaisesRegex(ValueError,"incomparable"):
            q.compare(["a","b"])
