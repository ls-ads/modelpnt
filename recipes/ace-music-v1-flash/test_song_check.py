"""python -B -m unittest discover -s recipes/ace-music-v1-flash"""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import song_check  # noqa: E402

RATE = song_check.RATE


def both(signal):
    """One signal on two channels."""
    return np.stack([signal, signal], axis=1)


def noise(seconds=4, scale=0.1, seed=7):
    return np.random.default_rng(seed).normal(0, scale, (RATE * seconds, 2)).clip(-1, 1)


def pulsed(seconds=8, bpm=120):
    """A 220 Hz tone with a short loud burst on every beat."""
    time = np.arange(RATE * seconds) / RATE
    beat = 60 / bpm
    burst = np.exp(-((time % beat) / 0.03))
    return both(0.05 * np.sin(2 * np.pi * 220 * time) + 0.6 * burst * np.sin(2 * np.pi * 110 * time))


class LevelTest(unittest.TestCase):
    def test_a_tone_has_its_peak_its_rms_and_no_silence(self):
        time = np.arange(RATE * 2) / RATE
        report = song_check.measure(both(0.5 * np.sin(2 * np.pi * 440 * time)), RATE)
        self.assertEqual((report["sample_rate"], report["channels"], report["seconds"]), (RATE, 2, 2.0))
        level = report["level"]
        self.assertAlmostEqual(level["peak"], 0.5, places=3)
        self.assertAlmostEqual(level["peak_dbfs"], -6.02, places=1)
        self.assertAlmostEqual(level["rms_dbfs"], -9.03, places=1)
        self.assertEqual(level["channel_rms_dbfs"][0], level["channel_rms_dbfs"][1])
        self.assertLess(level["digital_silence_share"], 0.001)
        self.assertEqual(level["full_scale_share"], 0.0)
        self.assertEqual(report["stereo"]["correlation"], 1.0)
        found = song_check.checks(report, asked_seconds=2)
        self.assertTrue(all(found.values()), found)
        song_check.refuse(found)

    def test_silence_is_refused(self):
        report = song_check.measure(np.zeros((RATE, 2)), RATE)
        self.assertEqual(report["level"]["digital_silence_share"], 1.0)
        self.assertIsNone(report["level"]["rms_dbfs"])
        self.assertIsNone(report["spectrum"]["flatness"])
        found = song_check.checks(report)
        self.assertFalse(found["not_silent"])
        with self.assertRaises(RuntimeError) as refused:
            song_check.refuse(found)
        self.assertIn("not_silent", str(refused.exception))
        # Half a song of digital silence is no song either, and nor is a
        # whisper of noise under the floor.
        half = np.concatenate([np.zeros((RATE * 3, 2)), noise(2)])
        self.assertFalse(song_check.checks(song_check.measure(half, RATE))["not_silent"])
        self.assertFalse(song_check.checks(song_check.measure(noise(1, scale=1e-4), RATE))["not_silent"])

    def test_a_file_clipped_throughout_is_refused_and_a_loud_master_is_not(self):
        time = np.arange(RATE) / RATE
        square = both(np.sign(np.sin(2 * np.pi * 100 * time)))
        found = song_check.checks(song_check.measure(square, RATE))
        self.assertFalse(found["not_clipped_throughout"])
        with self.assertRaises(RuntimeError):
            song_check.refuse(found)
        loud = both(np.sin(2 * np.pi * 100 * time))
        report = song_check.measure(loud, RATE)
        self.assertGreater(report["level"]["full_scale_share"], 0)
        self.assertTrue(song_check.checks(report)["not_clipped_throughout"])

    def test_the_wrong_shape_of_file_is_refused(self):
        mono = song_check.measure(noise(1)[:, :1], RATE)
        self.assertFalse(song_check.checks(mono)["is_48_khz_stereo"])
        slow = song_check.measure(noise(1), 44100)
        self.assertFalse(song_check.checks(slow)["is_48_khz_stereo"])
        empty = song_check.measure(np.zeros((0, 2)), RATE)
        self.assertNotIn("level", empty)
        self.assertFalse(song_check.checks(empty)["has_samples"])
        broken = noise(1)
        broken[5, 0] = np.nan
        self.assertFalse(song_check.checks(song_check.measure(broken, RATE))["has_samples"])
        with self.assertRaises(ValueError):
            song_check.measure(np.zeros(RATE), RATE)

    def test_the_length_is_stated_and_never_a_reason_to_refuse(self):
        report = song_check.measure(noise(4), RATE)
        self.assertTrue(song_check.checks(report, asked_seconds=4)["length_within_10_percent_of_asked"])
        short = song_check.checks(report, asked_seconds=30)
        self.assertFalse(short["length_within_10_percent_of_asked"])
        song_check.refuse(short)
        self.assertNotIn("length_within_10_percent_of_asked", song_check.checks(report))


class ShapeTest(unittest.TestCase):
    def test_noise_is_flat_and_a_tone_is_not(self):
        hiss = song_check.spectrum(song_check.mono(noise()))
        self.assertGreater(hiss["flatness"], 0.4)
        self.assertGreater(hiss["share_above_4000_hz"], 0.7)
        time = np.arange(RATE * 4) / RATE
        tone = song_check.spectrum(0.3 * np.sin(2 * np.pi * 440 * time))
        self.assertLess(tone["flatness"], 0.01)
        self.assertAlmostEqual(tone["centroid_hz"], 440, delta=5)
        self.assertGreater(tone["share_250_to_4000_hz"], 0.99)

    def test_a_steady_pulse_is_found_and_noise_has_none(self):
        beat = song_check.movement(song_check.mono(pulsed(bpm=120)))
        # The estimate may sit on the tempo or on half of it.
        self.assertIn(round(beat["pulse_bpm"]), (60, 120))
        self.assertGreater(beat["pulse_strength"], 0.5)
        self.assertGreater(beat["envelope_spread_db"], 3)
        hiss = song_check.movement(song_check.mono(noise(8)))
        self.assertLess(hiss["pulse_strength"], 0.2)
        self.assertLess(hiss["envelope_spread_db"], 1)
        self.assertIsNone(song_check.movement(np.zeros(RATE))["pulse_bpm"])

    def test_unrelated_channels_are_told_from_one_signal_on_both(self):
        self.assertLess(abs(song_check.stereo(noise())["correlation"]), 0.05)
        self.assertEqual(song_check.stereo(both(noise()[:, 0]))["correlation"], 1.0)
        self.assertIsNone(song_check.stereo(np.zeros((10, 2)))["correlation"])

    def test_a_short_file_is_still_measured(self):
        report = song_check.measure(noise(1)[:1000], RATE)
        self.assertEqual(report["frames"], 1000)
        self.assertIsNotNone(report["spectrum"]["flatness"])


class PreviewTest(unittest.TestCase):
    def test_the_preview_is_a_picture_of_the_stated_size(self):
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib is in the recipe's environment, not here")
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "preview.png"
            drawn = song_check.preview(pulsed(seconds=3), RATE, target)
            self.assertEqual((drawn["file"], drawn["width"], drawn["height"]), ("preview.png", 1200, 675))
            self.assertEqual(target.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
