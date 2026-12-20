"""Render front and side silhouettes from geometry, with no source images."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tools.eval3d.evaluate import load, mask
from tools.trellis_accel.matrix import CASES


def draw(folder, inputs, report):
    ids = {json.loads(s)["index"]: json.loads(s)["job"] for s in
           (folder / "jobs.jsonl").read_text().splitlines()}
    canvas = Image.new("RGB", (1320, 1050), "#111b27")
    pen = ImageDraw.Draw(canvas)
    def text(x, y, label, size=24, color="#f2f7fb"):
        pen.text((x, y), label, fill=color, font=ImageFont.load_default(size))
    text(36, 24, "modelpnt    /    TRELLIS.2    /    shape comparison", 31)
    for x, label, color in [(36, "Overlap", "#68dbc4"), (244, "Missing", "#ffba60"),
                            (451, "Extra", "#ed7696")]:
        pen.rectangle((x, 84, x+17, 101), fill=color)
        text(x+29, 80, label, 22)
    text(790, 80, "Front and side projections, normalized scale", 21)
    for j, name in enumerate(["PyTorch", "ONNX", "TensorRT", "PyTorch repeat"]):
        text(172+285*j, 144, name)
    for i, case in enumerate(CASES):
        ref = load(inputs / (case+".ply"))[0]
        top = 190+207*i
        text(32, top+51, case.title())
        torch_seen = False
        for row in report["outputs"]:
            if row["case"] != case:
                continue
            runtime = row["backend"]
            col = {"torch": 3 if torch_seen else 0, "onnx": 1, "trt": 2}[runtime]
            torch_seen |= runtime == "torch"
            left = 162+285*col
            mesh, identity = load(folder / ids[row["index"]] / "candidate.glb")
            if identity["sha256"] != row["mesh"]["candidate"]["sha256"]:
                raise ValueError("wrong output")
            score = row["mesh"]["shape"]
            for k, axes in enumerate(((0, 1), (2, 1))):
                a = mask(mesh, np.array(score["axis_rotation"]), axes)
                b = mask(ref, np.eye(3), axes)
                pixels = np.empty((*a.shape, 3), dtype=np.uint8)
                pixels[:] = (25, 39, 55)
                pixels[a & b] = (104, 219, 196)
                pixels[b & ~a] = (255, 186, 96)
                pixels[a & ~b] = (237, 118, 150)
                panel = Image.fromarray(pixels[::-1]).resize((130, 130), Image.Resampling.BOX)
                canvas.paste(panel, (left+134*k, top))
            text(left+9, top+141, f"3-view IoU  {score['mean_iou']:.3f}", 21, "#d6e3ee")
    return canvas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "inputs", "report", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    draw(args.folder, args.inputs, json.loads(args.report.read_bytes())).save(args.output)
