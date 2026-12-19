"""python -B -m unittest discover -s recipes/ltx25-i2v"""
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import clip_check  # noqa: E402

SIDE = 200


def frame(left=70, top=80, width=60, height=40, ground=255):
    """A dark block on a plain ground."""
    picture = np.full((SIDE, SIDE, 3), ground, dtype=np.uint8)
    picture[top:top + height, left:left + width] = (90, 60, 30)
    return picture


class ClipCheckTest(unittest.TestCase):
    def test_a_still_clip_on_white_measures_as_one(self):
        found = clip_check.fitness([frame()] * 5, frame())
        self.assertEqual(found["background"]["border_white_share_min"], 1.0)
        self.assertEqual(found["background"]["border_level_min"], 1.0)
        camera = found["camera"]
        self.assertTrue(camera["measured"])
        self.assertEqual((camera["centroid_drift_max"], camera["box_scale_min"], camera["box_scale_max"]), (0, 1, 1))
        self.assertEqual(camera["frames_subject_at_edge"], 0)
        first = found["first_frame"]
        self.assertEqual((first["mean_abs_difference"], first["psnr_db"], first["silhouette_iou"]), (0, None, 1))

    def test_a_background_that_greys_is_seen_and_the_frame_is_named(self):
        clip = [frame(), frame(), frame(ground=200), frame(ground=250)]
        found = clip_check.background(clip)
        self.assertEqual(found["border_white_share_first"], 1.0)
        self.assertEqual(found["border_white_share_min"], 0.0)
        self.assertEqual(found["worst_frame"], 2)
        self.assertAlmostEqual(found["border_level_min"], 200 / 255, places=3)
        # 250 is still white enough: a codec's rounding is not a shadow.
        self.assertEqual(clip_check.background([frame(ground=250)])["border_white_share_min"], 1.0)

    def test_a_pan_moves_the_centroid_and_a_zoom_changes_the_box(self):
        pan = clip_check.camera([frame(left=70 + 4 * step) for step in range(6)])
        self.assertAlmostEqual(pan["centroid_drift_max"], 20 / SIDE, places=3)
        self.assertAlmostEqual(pan["box_centre_drift_max"], 20 / SIDE, places=3)
        self.assertEqual((pan["box_scale_min"], pan["box_scale_max"]), (1, 1))
        zoom = clip_check.camera([frame(), frame(left=55, top=70, width=90, height=60)])
        self.assertAlmostEqual(zoom["box_scale_max"], 1.5, places=2)
        self.assertEqual(zoom["centroid_drift_max"], 0)

    def test_a_subject_at_the_edge_or_gone_is_counted(self):
        found = clip_check.camera([frame(), frame(left=0), np.full((SIDE, SIDE, 3), 255, np.uint8)])
        self.assertEqual((found["frames_subject_at_edge"], found["frames_without_subject"]), (1, 1))
        empty = clip_check.camera([np.full((SIDE, SIDE, 3), 255, np.uint8)])
        self.assertFalse(empty["measured"])
        # A few stray pixels do not make a subject or move its box.
        speck = frame()
        speck[3, 3] = 0
        self.assertEqual(clip_check.box(clip_check.subject(speck)), clip_check.box(clip_check.subject(frame())))

    def test_the_first_frame_is_compared_with_the_image(self):
        moved = clip_check.first_frame(frame(left=100), frame())
        self.assertLess(moved["silhouette_iou"], 0.5)
        self.assertGreater(moved["mean_abs_difference"], 0.03)
        close = frame().astype(np.int16)
        close[..., 0] -= 2
        near = clip_check.first_frame(close.clip(0, 255).astype(np.uint8), frame())
        self.assertEqual(near["silhouette_iou"], 1)
        self.assertGreater(near["psnr_db"], 40)
        with self.assertRaises(ValueError):
            clip_check.first_frame(frame()[:100], frame())
        with self.assertRaises(ValueError):
            clip_check.fitness([], frame())

    def test_the_driving_clip_is_a_tenth_of_a_second_apart_and_at_most_sixty_frames(self):
        # Upstream's default clip: 121 frames at 24 a second.
        picked = clip_check.driving_frames(121, 24)
        self.assertEqual((len(picked), picked[0], picked[1], picked[-1]), (51, 0, 2, 120))
        self.assertEqual(picked, sorted(set(picked)))
        long = clip_check.driving_frames(241, 24)
        self.assertEqual((len(long), long[-1]), (60, 142))
        self.assertEqual(clip_check.driving_frames(5, 10), [0, 1, 2, 3, 4])
        with self.assertRaises(ValueError):
            clip_check.driving_frames(0, 24)
        self.assertEqual(clip_check.spread(121, 4), [0, 40, 80, 120])
        self.assertEqual(clip_check.spread(1, 4), [0])


if __name__ == "__main__":
    unittest.main()
