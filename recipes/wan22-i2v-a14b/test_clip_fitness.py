"""python -B -m unittest discover -s recipes/wan22-i2v-a14b

The three driving-clip measurements, on frames small enough to check by
hand. Needs numpy, as the recipe's environment has; without it these
tests are skipped."""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
try:
    import numpy as np
    import clip_fitness
except ImportError:  # pragma: no cover
    np = None

SIDE = 100


def frame(left=40, top=30, width=20, height=40, ground=255):
    """A dark box on a plain background."""
    image = np.full((SIDE, SIDE, 3), ground, dtype=np.uint8)
    image[top:top + height, left:left + width] = 40
    return image


@unittest.skipIf(np is None, "numpy is not installed")
class ClipFitnessTest(unittest.TestCase):
    def test_a_still_subject_on_white_passes_all_three(self):
        frames = np.stack([frame()] * 5)
        found = clip_fitness.measure(frames, frame())
        self.assertEqual(found["background"]["band_white_share_lowest"], 1.0)
        self.assertEqual(found["background"]["band_mean_lowest"], 255.0)
        self.assertEqual(found["camera"]["box_first"], (40, 30, 60, 70))
        self.assertEqual(found["camera"]["centre_drift_highest"], 0.0)
        self.assertEqual(found["camera"]["box_width_ratio"], [1.0, 1.0])
        self.assertEqual(found["first_frame"], {"mean_abs_difference": 0.0, "psnr_db": None, "silhouette_iou": 1.0})
        verdicts = found["verdicts"]
        self.assertTrue(verdicts["background_stays_white"] and verdicts["camera_appears_fixed"]
                        and verdicts["starts_on_the_input"])

    def test_a_background_that_greys_is_seen_and_the_worst_frame_named(self):
        frames = np.stack([frame(), frame(), frame(ground=200), frame()])
        found = clip_fitness.measure(frames, frame())
        back = found["background"]
        self.assertEqual((back["worst_frame"], back["band_white_share_lowest"], back["band_mean_lowest"]),
                         (2, 0.0, 200.0))
        self.assertEqual(back["band_white_share_first"], 1.0)
        self.assertEqual(found["camera"]["band_change_highest"], 55.0)
        self.assertFalse(found["verdicts"]["background_stays_white"])
        # A grey frame is all subject: the camera cannot be called fixed.
        self.assertFalse(found["verdicts"]["camera_appears_fixed"])

    def test_a_pan_and_a_zoom_move_the_box(self):
        pan = np.stack([frame(left=40 + 2 * step) for step in range(6)])
        moved = clip_fitness.measure(pan, frame())["camera"]
        self.assertEqual(moved["centre_drift_highest"], 0.1)
        self.assertEqual(moved["centre_drift_last_xy"], [0.1, 0.0])
        self.assertEqual(moved["box_width_ratio"], [1.0, 1.0])
        self.assertFalse(clip_fitness.measure(pan, frame())["verdicts"]["camera_appears_fixed"])
        zoom = np.stack([frame(), frame(left=35, top=20, width=30, height=60)])
        grown = clip_fitness.measure(zoom, frame())
        self.assertEqual(grown["camera"]["box_width_ratio"], [1.0, 1.5])
        self.assertEqual(grown["camera"]["box_height_ratio"], [1.0, 1.5])
        self.assertEqual(grown["camera"]["centre_drift_highest"], 0.0)
        self.assertFalse(grown["verdicts"]["camera_appears_fixed"])
        # A subject that leaves, or reaches the edge, is counted.
        gone = np.stack([frame(), np.full((SIDE, SIDE, 3), 255, dtype=np.uint8), frame(left=0)])
        self.assertEqual(clip_fitness.camera(gone)["frames_without_subject"], 1)
        self.assertEqual(clip_fitness.camera(gone)["frames_touching_edge"], 1)

    def test_a_first_frame_that_is_not_the_input_is_seen(self):
        found = clip_fitness.measure(np.stack([frame(left=50)] * 2), frame())
        start = found["first_frame"]
        # Two boxes of 20 columns, 10 apart: they share 10 of 30.
        self.assertEqual(start["silhouette_iou"], round(1 / 3, 4))
        self.assertGreater(start["mean_abs_difference"], 10)
        self.assertFalse(found["verdicts"]["starts_on_the_input"])

    def test_a_few_stray_pixels_are_not_a_subject(self):
        # One dark pixel in a row of 400 is under the share that counts.
        speckled = np.full((400, 400, 3), 255, dtype=np.uint8)
        speckled[100:200, 150:250] = 40
        speckled[2, 2] = 0
        self.assertEqual(clip_fitness.box(speckled), (150, 100, 250, 200))
        self.assertIsNone(clip_fitness.box(np.full((SIDE, SIDE, 3), 255, dtype=np.uint8)))
        with self.assertRaises(ValueError):
            clip_fitness.measure(np.stack([frame()]), np.zeros((SIDE, SIDE + 1, 3), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
