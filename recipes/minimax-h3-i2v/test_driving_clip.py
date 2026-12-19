"""python -B -m unittest discover -s recipes/minimax-h3-i2v"""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import driving_clip  # noqa: E402

SIDE = 64


def clip(frames=8, shift=0, grow=0, grey=0):
    """A dark square on white. Each frame it moves `shift` pixels right,
    grows by `grow` pixels a side, and the background darkens by `grey`."""
    video = np.full((frames, SIDE, SIDE, 3), 255, dtype=np.uint8)
    for index in range(frames):
        video[index] -= np.uint8(grey * index)
        left, half = 24 + shift * index, 8 + grow * index
        video[index, 32 - half:32 + half, left:left + 2 * half] = 40
    return video


class DrivingClipTest(unittest.TestCase):
    def test_the_model_makes_only_some_lengths_and_sizes(self):
        counts = driving_clip.frame_counts()
        self.assertEqual((counts[0], counts[1], counts[-1], len(counts)), (124, 141, 345, 14))
        self.assertTrue(all(count % 17 == 5 for count in counts))
        self.assertEqual(driving_clip.check_frames(124), 124)
        for wrong in (60, 107, 125, 362):
            with self.assertRaises(ValueError) as refused:
                driving_clip.check_frames(wrong)
            self.assertIn("124 to 345", str(refused.exception))
        self.assertEqual([driving_clip.check_side(side) for side in (256, 768, 992)], [256, 768, 992])
        for wrong in (224, 770, 1024):
            with self.assertRaises(ValueError):
                driving_clip.check_side(wrong)

    def test_the_shorter_clip_is_ten_frames_a_second_and_at_most_sixty(self):
        picked = driving_clip.driving_indices(124)
        self.assertEqual((picked[:4], picked[-1], len(picked)), ([0, 2, 5, 7], 122, 52))
        self.assertEqual(picked, sorted(set(picked)))
        long = driving_clip.driving_indices(345)
        self.assertEqual((len(long), long[-1]), (60, 142))
        self.assertEqual(driving_clip.driving_indices(1), [0])
        with self.assertRaises(ValueError):
            driving_clip.driving_indices(0)
        self.assertEqual(driving_clip.preview_indices(124), [0, 41, 82, 123])
        self.assertEqual(driving_clip.preview_indices(2), [0, 1])

    def test_frames_arrive_as_bytes_whatever_the_pipeline_returned(self):
        floats = np.linspace(0.0, 1.0, 2 * 4 * 4 * 3).reshape(2, 4, 4, 3)
        made = driving_clip.to_uint8(floats)
        self.assertEqual((made.dtype, made.shape, int(made.min()), int(made.max())), (np.uint8, (2, 4, 4, 3), 0, 255))
        same = clip(2)
        self.assertIs(driving_clip.to_uint8(same), same)
        self.assertEqual(driving_clip.to_uint8([frame for frame in same]).shape, same.shape)
        with self.assertRaises(ValueError):
            driving_clip.to_uint8(np.zeros((2, 4, 4)))
        with self.assertRaises(ValueError):
            driving_clip.to_uint8(np.full((1, 2, 2, 3), np.nan))

    def test_a_still_subject_on_white_measures_as_one(self):
        video = clip()
        found = driving_clip.fitness(video, video[0])
        self.assertEqual((found["background"]["white_share_min"], found["background"]["brightness_min"]), (1.0, 1.0))
        self.assertEqual((found["camera"]["centre_shift_max"], found["camera"]["size_change_max"]), (0.0, 0.0))
        self.assertEqual(found["camera"]["frames_touching_edge"], 0)
        self.assertEqual(found["first_frame"],
                         {"mean_abs_difference": 0.0, "psnr_db": None, "silhouette_iou": 1.0})
        self.assertFalse(found["judged"])

    def test_a_greying_background_a_pan_and_a_zoom_each_show(self):
        grey = driving_clip.border_whiteness(clip(grey=5))
        self.assertEqual((grey["white_share_first"], grey["white_share_min"], grey["least_white_frame"]), (1.0, 0.0, 5))
        self.assertLess(grey["brightness_min"], 0.9)
        pan = driving_clip.subject_drift(clip(shift=3))
        self.assertAlmostEqual(pan["centre_shift_max"], 21 / SIDE, places=3)
        self.assertEqual((pan["centre_shift_last"], pan["size_change_max"]), (pan["centre_shift_max"], 0.0))
        zoom = driving_clip.subject_drift(clip(frames=4, grow=2))
        self.assertAlmostEqual(zoom["size_change_max"], 0.75, places=3)
        self.assertLess(zoom["centre_shift_max"], 0.1)
        edge = driving_clip.subject_drift(clip(shift=4))
        self.assertGreater(edge["frames_touching_edge"], 0)
        blank = np.full((2, SIDE, SIDE, 3), 255, dtype=np.uint8)
        self.assertFalse(driving_clip.subject_drift(blank)["measured"])

    def test_a_first_frame_unlike_the_picture_shows(self):
        video = clip()
        other = clip(shift=3)[4]
        found = driving_clip.first_frame_match(video[0], other)
        self.assertGreater(found["mean_abs_difference"], 0.01)
        self.assertLess(found["silhouette_iou"], 0.2)
        self.assertLess(found["psnr_db"], 20)
        with self.assertRaises(ValueError):
            driving_clip.first_frame_match(video[0], other[:32])

    def test_the_picture_is_put_on_white_at_the_canvas_size_and_must_be_square(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as folder:
            cutout = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
            cutout.paste((200, 30, 30, 255), (32, 32, 64, 64))
            cutout.save(Path(folder) / "source.png")
            made = driving_clip.first_frame(Path(folder) / "source.png", SIDE)
            self.assertEqual((made.mode, made.size), ("RGB", (SIDE, SIDE)))
            self.assertEqual(made.getpixel((2, 2)), (255, 255, 255))
            self.assertEqual(made.getpixel((32, 32)), (200, 30, 30))
            Image.new("RGB", (96, 64), "white").save(Path(folder) / "wide.png")
            with self.assertRaises(ValueError) as refused:
                driving_clip.first_frame(Path(folder) / "wide.png", SIDE)
            self.assertIn("square", str(refused.exception))


if __name__ == "__main__":
    unittest.main()
