"""python -B -m unittest discover -s recipes/hunyuanvideo-15-i2v"""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import driving_clip  # noqa: E402


def frame(left=20, top=24, width=24, height=16, side=64, background=255):
    """A dark box on a plain background."""
    image = np.full((side, side, 3), background, dtype=np.uint8)
    image[top:top + height, left:left + width] = (90, 60, 30)
    return image


class DrivingClipTest(unittest.TestCase):
    def test_the_driving_clip_is_ten_frames_a_second_and_at_most_sixty(self):
        # Upstream's default: 121 frames at 24 a second is five seconds.
        picked = driving_clip.driving_indices(121, 24.0)
        self.assertEqual(len(picked), 51)
        self.assertEqual(picked[:4], [0, 2, 5, 7])
        self.assertEqual(picked[-1], 120)
        # A longer clip is cut at sixty frames, never squeezed.
        long = driving_clip.driving_indices(400, 24.0)
        self.assertEqual((len(long), long[-1]), (60, 142))
        self.assertEqual(driving_clip.driving_indices(5, 10.0), [0, 1, 2, 3, 4])

    def test_a_white_border_counts_as_white_and_a_grey_one_does_not(self):
        steady = driving_clip.border_white([frame(), frame()])
        self.assertEqual((steady["first"], steady["last"], steady["lowest"]), (1.0, 1.0, 1.0))
        self.assertEqual(steady["mean_colour_last"], [255.0, 255.0, 255.0])
        fading = driving_clip.border_white([frame(), frame(background=250), frame(background=200)])
        self.assertEqual((fading["first"], fading["last"], fading["lowest_at_frame"]), (1.0, 0.0, 2))
        self.assertEqual(fading["frame_white_last"], 0.0)
        # A subject that reaches the edge takes its share of the band.
        touching = driving_clip.border_white([frame(left=0)])
        self.assertLess(touching["first"], 1.0)

    def test_a_still_subject_has_no_drift_and_a_pan_or_zoom_shows(self):
        still = driving_clip.camera([frame(), frame(), frame()])
        self.assertEqual((still["centre_drift_max"], still["size_ratio_highest"]), (0.0, 1.0))
        panned = driving_clip.camera([frame(), frame(left=28), frame(left=36)])
        self.assertEqual((panned["centre_drift_max"], panned["centre_drift_max_at_frame"]), (0.25, 2))
        self.assertEqual(panned["size_ratio_last"], 1.0)
        zoomed = driving_clip.camera([frame(), frame(left=14, top=20, width=36, height=24)])
        self.assertEqual(zoomed["size_ratio_highest"], 1.5)
        self.assertEqual(zoomed["centre_drift_max"], 0.0)
        empty = driving_clip.camera([frame(), np.full((64, 64, 3), 255, dtype=np.uint8)])
        self.assertFalse(empty["measured"])
        # A background that greys is still background: the box stays put.
        greyed = driving_clip.camera([frame(), frame(background=236), frame(background=215)])
        self.assertEqual((greyed["centre_drift_max"], greyed["size_ratio_highest"]), (0.0, 1.0))
        # One stray dark pixel in a corner is not the subject.
        speck = frame()
        speck[1, 1] = 0
        self.assertEqual(driving_clip.box(speck), driving_clip.box(frame()))

    def test_the_first_frame_is_held_to_the_image_it_came_from(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.png"
            Image.fromarray(frame()).save(source)
            same = driving_clip.first_frame(frame(), source)
            self.assertEqual((same["mean_absolute_difference"], same["psnr_db"], same["subject_overlap"]),
                             (0.0, None, 1.0))
            moved = driving_clip.first_frame(frame(left=32), source)
            self.assertGreater(moved["mean_absolute_difference"], 0)
            self.assertEqual(moved["subject_overlap"], 0.3333)
            # A larger source is brought to the frame's size first.
            Image.fromarray(frame()).resize((128, 128), Image.NEAREST).save(source)
            self.assertEqual(driving_clip.first_frame(frame(), source)["subject_overlap"], 1.0)
            report = driving_clip.fitness([frame(), frame()], source)
            self.assertEqual(sorted(report), ["border_white", "camera", "first_frame"])

    def test_the_source_must_be_square_and_a_cutout_is_put_on_white(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "in.png", Path(folder) / "out.png"
            Image.new("RGB", (64, 48), "white").save(source)
            with self.assertRaises(ValueError):
                driving_clip.prepare_source(source, target)
            cutout = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
            cutout.putpixel((16, 16), (200, 10, 10, 255))
            cutout.save(source)
            self.assertEqual(driving_clip.prepare_source(source, target), 32)
            with Image.open(target) as made:
                self.assertEqual(made.mode, "RGB")
                self.assertEqual((made.getpixel((0, 0)), made.getpixel((16, 16))), ((255, 255, 255), (200, 10, 10)))

    def test_previews_are_spread_from_the_first_frame_to_the_last(self):
        with tempfile.TemporaryDirectory() as folder:
            class Run:
                @staticmethod
                def path(name):
                    return Path(folder) / name

            kept = driving_clip.write_previews(Run, [frame()] * 10)
            self.assertEqual([item["frame"] for item in kept], [0, 3, 6, 9])
            self.assertEqual(len(list(Path(folder).glob("preview-*.png"))), driving_clip.PREVIEWS)


if __name__ == "__main__":
    unittest.main()
