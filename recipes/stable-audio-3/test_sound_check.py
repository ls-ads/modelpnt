"""python -B -m unittest discover -s recipes/stable-audio-3"""
import math
from pathlib import Path
import sys
import tempfile
import unittest
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import sound_check  # noqa: E402

RATE = 44100


def tone(pitch, seconds=1.0, level=0.5, channels=2):
    """A sine as int16 samples of shape (frames, channels)."""
    time = np.arange(int(RATE * seconds)) / RATE
    wave_ = np.round(np.sin(2 * math.pi * pitch * time) * level * 32767).astype("<i2")
    return np.repeat(wave_[:, None], channels, axis=1)


def write(path, samples, rate=RATE, width=2):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as sink:
        sink.setnchannels(samples.shape[1])
        sink.setsampwidth(width)
        sink.setframerate(rate)
        sink.writeframes(samples.astype("<i2").tobytes() if width == 2 else bytes(len(samples) * samples.shape[1]))
    return Path(path)


class SoundCheckTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_a_tone_measures_as_what_it_is(self):
        found = sound_check.measure(write(self.root / "a.wav", tone(1000, seconds=2.0)))
        self.assertEqual((found["seconds"], found["sample_rate"], found["channels"], found["frames"]),
                         (2.0, RATE, 2, 2 * RATE))
        self.assertAlmostEqual(found["peak"], 0.5, places=3)
        self.assertAlmostEqual(found["peak_dbfs"], -6.02, places=1)
        # A sine's RMS is 3 dB under its peak.
        self.assertAlmostEqual(found["rms_dbfs"], -9.03, places=1)
        self.assertEqual((found["clipped_share"], found["active_share"]), (0.0, 1.0))
        self.assertLess(found["digital_silence_share"], 0.01)
        self.assertAlmostEqual(found["spectral_centroid_hz"], 1000, delta=30)
        self.assertLess(found["spectral_flatness"], 0.01)
        self.assertEqual(found["stereo_correlation"], 1.0)
        self.assertFalse(found["silent"] or found["wholly_clipped"])

    def test_noise_silence_and_clipping_are_told_apart(self):
        noise = np.random.default_rng(1).integers(-8000, 8000, size=(RATE, 2)).astype("<i2")
        found = sound_check.measure(write(self.root / "noise.wav", noise))
        self.assertGreater(found["spectral_flatness"], 0.5)
        self.assertLess(abs(found["stereo_correlation"]), 0.1)
        quiet = sound_check.measure(write(self.root / "quiet.wav", tone(440, level=0)))
        self.assertTrue(quiet["silent"])
        self.assertEqual((quiet["peak_dbfs"], quiet["rms_dbfs"], quiet["digital_silence_share"]), (None, None, 1.0))
        self.assertEqual((quiet["active_share"], quiet["stereo_correlation"]), (0.0, None))
        faint = sound_check.measure(write(self.root / "faint.wav", tone(440, level=0.0005)))
        self.assertTrue(faint["silent"])
        square = np.where(tone(100, level=1.0) >= 0, 32767, -32768).astype("<i2")
        loud = sound_check.measure(write(self.root / "loud.wav", square))
        self.assertEqual(loud["clipped_share"], 1.0)
        self.assertTrue(loud["wholly_clipped"] and not loud["silent"])
        # Half a second of sound in two seconds: a burst, not a drone.
        burst = np.concatenate([tone(440, seconds=0.5), tone(440, seconds=1.5, level=0)])
        found = sound_check.measure(write(self.root / "burst.wav", burst))
        self.assertAlmostEqual(found["active_share"], 0.25, places=2)
        self.assertAlmostEqual(found["digital_silence_share"], 0.75, delta=0.01)
        self.assertFalse(found["silent"])

    def test_a_file_that_is_not_what_this_recipe_writes_is_refused(self):
        with self.assertRaises(ValueError):
            sound_check.measure(write(self.root / "wide.wav", tone(440), width=3))
        with self.assertRaises(ValueError):
            sound_check.measure(write(self.root / "empty.wav", tone(440, seconds=0)))
        (self.root / "not.wav").write_bytes(b"not a wave file")
        with self.assertRaises((wave.Error, EOFError)):
            sound_check.measure(self.root / "not.wav")

    def test_the_overall_check_names_what_is_wrong(self):
        good = {"file": "01-1.wav", "silent": False, "wholly_clipped": False}
        self.assertTrue(sound_check.overall([good], ["a"])["ok"])
        self.assertFalse(sound_check.overall([], [])["ok"])
        bad = sound_check.overall([good, dict(good, file="02-1.wav", silent=True),
                                   dict(good, file="03-1.wav", wholly_clipped=True)], ["a", "b", "c"])
        self.assertEqual((bad["ok"], bad["silent"], bad["wholly_clipped"]), (False, ["02-1.wav"], ["03-1.wav"]))
        same = sound_check.overall([good, dict(good, file="02-1.wav")], ["a", "a"])
        self.assertEqual((same["ok"], same["distinct_files"]), (False, 1))
        self.assertIn("listens", same["not_checked"])

    def test_a_panel_puts_a_low_tone_low_and_a_high_tone_high(self):
        low = sound_check.panel(write(self.root / "low.wav", tone(100)))
        high = sound_check.panel(write(self.root / "high.wav", tone(8000)))
        self.assertEqual((low.shape, low.dtype), ((128, 256), np.uint8))
        # Row 0 is the top of the picture: the highest frequency.
        self.assertGreater(low.mean(axis=1).argmax(), high.mean(axis=1).argmax())
        self.assertGreater(high.max(), 200)
        silent = sound_check.panel(write(self.root / "none.wav", tone(100, level=0)))
        self.assertEqual(silent.max(), 0)
        # A sound shorter than one window is still drawn.
        self.assertEqual(sound_check.panel(write(self.root / "short.wav", tone(500, seconds=0.01))).shape, (128, 256))
        shades = sound_check.colour(np.array([[0, 255]], dtype=np.uint8))
        self.assertEqual((shades[0, 0].tolist(), shades[0, 1].tolist()), ([0, 0, 4], [252, 250, 190]))

    def test_the_sheet_holds_one_panel_a_sound(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow is in the recipe's environment, not here")
        paths = [write(self.root / f"{n:02d}-1.wav", tone(200 * n, seconds=0.3)) for n in range(1, 7)]
        drawn = sound_check.sheet(paths, self.root / "preview.png")
        self.assertEqual((drawn["panels"], drawn["columns"]), (6, 4))
        with Image.open(self.root / "preview.png") as page:
            self.assertEqual(page.size, (4 * 260 + 4, 2 * 146 + 4))
            # The two sounds of the first row are different pictures.
            first = page.crop((4, 18, 260, 146)).tobytes()
            second = page.crop((264, 18, 520, 146)).tobytes()
        self.assertNotEqual(first, second)
        one = sound_check.sheet(paths[:1], self.root / "one.png")
        self.assertEqual(one["columns"], 1)


if __name__ == "__main__":
    unittest.main()
