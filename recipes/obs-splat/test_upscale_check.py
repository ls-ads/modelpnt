"""python -B -m unittest discover -s recipes/obs-splat"""
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import upscale_check  # noqa: E402


def picture(height=24, width=32, seed=0):
    """Smooth colour with one busy patch, so a window can be found."""
    rows, columns = np.mgrid[0:height, 0:width]
    frame = np.stack([rows * 4, columns * 3, rows + columns], axis=-1) % 200
    noise = np.random.default_rng(seed).integers(0, 255, (8, 8, 3))
    frame[12:20, 20:28] = noise
    return frame.astype(np.uint8)


def info(width, height, frames, fps, audio=None):
    return {"width": width, "height": height, "frames": frames, "fps": fps, "audio_codec": audio}


class UpscaleCheckTest(unittest.TestCase):
    def test_what_should_come_out(self):
        self.assertEqual(upscale_check.expected(81, 16.0, 1), (81, 16.0))
        self.assertEqual(upscale_check.expected(81, 16.0, 2), (161, 32.0))
        self.assertEqual(upscale_check.expected(30, 30.0, 8), (233, 240.0))
        self.assertEqual(upscale_check.picks(81), [0, 40, 80])
        self.assertEqual(upscale_check.picks(2), [0, 1])

    def test_averaging_down_undoes_a_plain_enlargement(self):
        small = picture()
        for scale in (2, 4):
            large = small.repeat(scale, axis=0).repeat(scale, axis=1)
            self.assertEqual(upscale_check.box_down(large, scale).shape, small.shape)
            self.assertEqual(upscale_check.difference(small, upscale_check.box_down(large, scale)), 0.0)
        with self.assertRaises(ValueError):
            upscale_check.difference(small, small[:, :-2])

    def test_a_broken_upscale_shows_as_a_number(self):
        small = picture()
        good = small.repeat(2, axis=0).repeat(2, axis=1)
        shifted = np.roll(good, 6, axis=1)
        tinted = np.clip(good.astype(int) + [40, 0, 0], 0, 255).astype(np.uint8)
        fine = upscale_check.round_trip([(0, 0, small, good), (5, 5, small, good)], 2)
        self.assertEqual((fine["worst"], fine["output_is_the_input_enlarged"]), (0.0, True))
        self.assertEqual([row["input_frame"] for row in fine["frames"]], [0, 5])
        # Bicubic is measured the same way, for something to compare with.
        self.assertGreater(fine["frames"][0]["bicubic"], 0.0)
        for broken in (shifted, tinted, np.zeros_like(good)):
            report = upscale_check.round_trip([(0, 0, small, good), (1, 1, small, broken)], 2)
            self.assertGreater(report["worst"], upscale_check.SAME_WITHIN_LEVELS)
            self.assertFalse(report["output_is_the_input_enlarged"])

    def test_the_file_is_held_to_the_size_length_and_rate_asked_for(self):
        before = info(624, 624, 81, 16.0)
        found = upscale_check.checks(before, info(1248, 1248, 81, 16.0), 2, 1)
        self.assertTrue(all(found[name] for name in (
            "size_is_input_times_scale", "frames_as_expected", "fps_as_expected", "frames_and_fps_unchanged",
            "no_audio")))
        self.assertEqual((found["expected_width"], found["expected_frames"], found["expected_fps"]), (1248, 81, 16.0))
        self.assertFalse(upscale_check.checks(before, info(1248, 1246, 81, 16.0), 2, 1)["size_is_input_times_scale"])
        short = upscale_check.checks(before, info(1248, 1248, 80, 16.0), 2, 1)
        self.assertFalse(short["frames_as_expected"] or short["frames_and_fps_unchanged"])
        self.assertFalse(upscale_check.checks(before, info(1248, 1248, 81, 30.0), 2, 1)["fps_as_expected"])
        self.assertFalse(upscale_check.checks(before, info(1248, 1248, 81, 16.0, "aac"), 2, 1)["no_audio"])
        # With frames added in time, "unchanged" is not a claim at all.
        doubled = upscale_check.checks(before, info(2496, 2496, 161, 32.0), 4, 2)
        self.assertTrue(doubled["frames_as_expected"] and doubled["fps_as_expected"])
        self.assertNotIn("frames_and_fps_unchanged", doubled)

    def test_the_detail_window_is_where_the_edges_are(self):
        frame = picture()
        left, top, right, bottom = upscale_check.detail_box(frame, 8)
        self.assertEqual((right - left, bottom - top), (8, 8))
        # It overlaps the busy patch at rows 12-20, columns 20-28.
        self.assertTrue(left < 28 and right > 20 and top < 20 and bottom > 12)
        # A window larger than the frame is the frame's shorter side.
        self.assertEqual(upscale_check.detail_box(frame, 100), (8, 0, 32, 24))
        self.assertEqual(upscale_check.detail_box(np.zeros((10, 10, 3)), 4), (0, 0, 4, 4))

    def test_the_pictures_put_bicubic_beside_the_model_on_one_crop(self):
        small = picture()
        made = small.repeat(2, axis=0).repeat(2, axis=1)
        self.assertEqual(upscale_check.bicubic(small, 2).shape, made.shape)
        (whole, crop, zoom), (detail, box, doubled) = upscale_check.comparisons(small, made, 2)
        self.assertEqual((crop, zoom), ([0, 0, 64, 48], 1))
        self.assertEqual(whole.shape, (48, 64 * 2 + upscale_check.GAP, 3))
        self.assertTrue((whole[:, 64 + upscale_check.GAP:] == made).all())
        self.assertTrue((whole[:, 64:64 + upscale_check.GAP] == 128).all())
        side = box[2] - box[0]
        self.assertEqual((side, box[3] - box[1], doubled), (16, 16, 2))
        self.assertEqual(detail.shape, (side * 2, side * 4 + upscale_check.GAP, 3))
        # The right half is the model's own pixels in that box, doubled.
        expected = made[box[1]:box[3], box[0]:box[2]].repeat(2, axis=0).repeat(2, axis=1)
        self.assertTrue((detail[:, side * 2 + upscale_check.GAP:] == expected).all())
        with self.assertRaises(ValueError):
            upscale_check.side_by_side(small, made)


if __name__ == "__main__":
    unittest.main()
