"""python -B -m unittest discover -s recipes/wan22-ti2v-5b"""
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import clip_check  # noqa: E402

SIDE = 200


def frame(left=70, top=60, width=60, height=80, ground=255, colour=(120, 80, 40)):
    """A coloured box on a plain ground."""
    picture = np.full((SIDE, SIDE, 3), ground, dtype=np.uint8)
    picture[top:top + height, left:left + width] = colour
    return picture


def clip(*frames):
    return np.stack(frames)


class BackgroundTest(unittest.TestCase):
    def test_a_white_ground_stays_white(self):
        found = clip_check.whiteness(clip(frame(), frame(left=72), frame()))
        self.assertEqual(found["border_white_share"], {"first": 1.0, "least": 1.0, "most": 1.0, "last": 1.0})
        self.assertTrue(found["border_stays_white"])
        self.assertEqual(found["border_px"], 8)
        # The subject is 60 by 80 of 200 by 200.
        self.assertEqual(found["not_white_share_of_frame"]["first"], 0.12)

    def test_a_ground_that_greys_or_gains_scenery_is_seen_and_the_frame_named(self):
        found = clip_check.whiteness(clip(frame(), frame(), frame(ground=200)))
        self.assertFalse(found["border_stays_white"])
        self.assertEqual((found["worst_frame"], found["border_white_share"]["least"]), (2, 0.0))
        self.assertLess(found["border_brightness"]["last"], 0.8)
        self.assertEqual(found["not_white_share_of_frame"]["most"], 1.0)
        # Compression's few levels off pure white are still white.
        self.assertTrue(clip_check.whiteness(clip(frame(ground=250), frame(ground=247)))["border_stays_white"])
        # A shadow under the subject leaves the border white and the
        # covered share larger.
        shadow = frame()
        shadow[140:150, 50:150] = 190
        found = clip_check.whiteness(clip(frame(), shadow))
        self.assertTrue(found["border_stays_white"])
        self.assertGreater(found["not_white_share_of_frame"]["most"], found["not_white_share_of_frame"]["first"])


class CameraTest(unittest.TestCase):
    def test_a_subject_moving_in_place_is_a_camera_that_holds(self):
        found = clip_check.camera(clip(frame(), frame(height=82), frame(left=71)))
        self.assertTrue(found["camera_holds"])
        self.assertEqual(found["box_first"], [70, 60, 130, 140])
        self.assertLess(found["centre_drift"]["most"], 0.01)
        self.assertEqual(found["frames_touching_edge"], 0)

    def test_a_pan_and_a_zoom_are_each_seen(self):
        pan = clip_check.camera(clip(frame(), frame(left=90), frame(left=110)))
        self.assertFalse(pan["camera_holds"])
        self.assertEqual(pan["centre_drift"], {"most": 0.2, "last": 0.2})
        self.assertEqual(pan["scale_change_most"], 0.0)
        zoom = clip_check.camera(clip(frame(), frame(left=55, top=40, width=90, height=120)))
        self.assertFalse(zoom["camera_holds"])
        self.assertEqual(zoom["scale"]["most"], 1.5)
        self.assertEqual(zoom["centre_drift"]["most"], 0.0)

    def test_a_speck_is_no_subject_and_an_empty_frame_is_said(self):
        speck = frame()
        speck[5, 5] = 0
        self.assertEqual(clip_check.camera(clip(speck))["box_first"], [70, 60, 130, 140])
        blank = np.full((SIDE, SIDE, 3), 255, dtype=np.uint8)
        self.assertFalse(clip_check.camera(clip(blank, frame()))["subject_found"])
        lost = clip_check.camera(clip(frame(), blank))
        self.assertEqual(lost["frames_without_subject"], 1)
        self.assertFalse(lost["camera_holds"])
        edge = clip_check.camera(clip(frame(), frame(left=140)))
        self.assertEqual(edge["frames_touching_edge"], 1)


class FirstFrameTest(unittest.TestCase):
    def test_the_same_picture_is_no_error_and_another_is_measured(self):
        same = clip_check.first_frame(frame(), frame())
        self.assertEqual((same["mean_abs_error"], same["psnr_db"], same["starts_on_the_input"]), (0.0, None, True))
        near = clip_check.first_frame(np.clip(frame().astype(int) - 2, 0, 255), frame())
        self.assertTrue(near["starts_on_the_input"])
        self.assertAlmostEqual(near["mean_abs_error"], 2 / 255, places=4)
        self.assertAlmostEqual(near["psnr_db"], 42.11, places=1)
        other = clip_check.first_frame(frame(left=20, top=20, width=150, height=150), frame())
        self.assertFalse(other["starts_on_the_input"])
        with self.assertRaises(ValueError):
            clip_check.first_frame(frame()[:100], frame())

    def test_all_three_make_one_answer(self):
        good = clip_check.fitness(clip(frame(), frame(height=82)), frame())
        self.assertTrue(good["fit_to_drive_a_rig"])
        self.assertEqual(sorted(good), ["background", "camera", "first_frame", "fit_to_drive_a_rig", "not_checked",
                                        "thresholds"])
        self.assertFalse(clip_check.fitness(clip(frame(), frame(left=110)), frame())["fit_to_drive_a_rig"])
        self.assertFalse(clip_check.fitness(clip(frame(), frame(ground=180)), frame())["fit_to_drive_a_rig"])
        self.assertFalse(clip_check.fitness(clip(frame(left=20), frame(left=20)), frame())["fit_to_drive_a_rig"])


class DrivingClipTest(unittest.TestCase):
    def test_upstreams_five_seconds_become_fifty_one_poses(self):
        kept, cut = clip_check.driving_indices(121, 24)
        self.assertEqual((len(kept), cut), (51, False))
        self.assertEqual(kept[:5], [0, 2, 5, 7, 10])
        self.assertEqual(kept[-1], 120)
        self.assertEqual(kept, sorted(set(kept)))

    def test_a_longer_clip_is_cut_at_sixty_and_a_short_one_kept_whole(self):
        kept, cut = clip_check.driving_indices(161, 24)
        self.assertEqual((len(kept), cut), (60, True))
        self.assertEqual(kept[-1], round(5.9 * 24))
        kept, cut = clip_check.driving_indices(17, 24)
        self.assertEqual((kept, cut), ([0, 2, 5, 7, 10, 12, 14], False))
        self.assertEqual(clip_check.driving_indices(30, 10), (list(range(30)), False))
        with self.assertRaises(ValueError):
            clip_check.driving_indices(0, 24)

    def test_previews_span_the_clip(self):
        self.assertEqual(clip_check.preview_indices(121), [0, 40, 80, 120])
        self.assertEqual(clip_check.preview_indices(2), [0, 1])
        self.assertEqual(clip_check.preview_indices(1), [0])


class PictureTest(unittest.TestCase):
    def test_a_transparent_ground_becomes_white_and_the_picture_the_frames_size(self):
        from PIL import Image

        cutout = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        cutout.paste((200, 30, 30, 255), (16, 16, 48, 48))
        made = clip_check.as_picture(cutout, 32)
        self.assertEqual((made.mode, made.size), ("RGB", (32, 32)))
        self.assertEqual(made.getpixel((1, 1)), (255, 255, 255))
        self.assertEqual(made.getpixel((16, 16)), (200, 30, 30))
        plain = Image.new("RGB", (32, 32), (10, 20, 30))
        self.assertEqual(clip_check.as_picture(plain, 32).getpixel((5, 5)), (10, 20, 30))


if __name__ == "__main__":
    unittest.main()
