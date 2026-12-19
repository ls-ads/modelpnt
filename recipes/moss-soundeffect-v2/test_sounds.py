"""python -B -m unittest discover -s recipes/moss-soundeffect-v2"""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import sounds  # noqa: E402

RATE = 48000


def tone(hertz, seconds=1.0, level=0.5):
    return level * np.sin(2 * np.pi * hertz * np.arange(int(RATE * seconds)) / RATE)


class PromptFileTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "prompt.txt"

    def read(self, text, encoding="utf-8"):
        self.path.write_bytes(text.encode(encoding))
        return sounds.read_prompts(self.path)

    def test_each_line_that_is_not_empty_is_one_sound_in_order(self):
        self.assertEqual(self.read("a door\n\n  a shot  \r\n木门\n"), ["a door", "a shot", "木门"])
        # An editor's byte order mark is not part of the first line.
        self.assertEqual(self.read("\ufeffa door\n"), ["a door"])
        self.assertEqual(len(self.read("x\n" * sounds.MAX_LINES)), sounds.MAX_LINES)

    def test_a_file_upstream_could_not_take_is_refused_without_repeating_it(self):
        for text in ("", "\n \n", "x\n" * (sounds.MAX_LINES + 1), "secret line " + "y" * sounds.PROMPT_LIMIT,
                     "secret line \x07"):
            with self.assertRaises(ValueError, msg=repr(text[:20])) as refused:
                self.read(text)
            self.assertNotIn("secret", str(refused.exception))
        with self.assertRaises(ValueError):
            self.read("café", encoding="latin-1")

    def test_a_sound_is_named_for_its_line_and_take(self):
        self.assertEqual(sounds.names(2, 2), [(1, 1, "01-1.wav"), (1, 2, "01-2.wav"), (2, 1, "02-1.wav"),
                                              (2, 2, "02-2.wav")])
        self.assertEqual(sounds.names(32, 1)[-1], (32, 1, "32-1.wav"))


class MeasureTest(unittest.TestCase):
    def test_a_tone_has_its_length_peak_and_level(self):
        facts = sounds.measure(tone(440, seconds=2.0), RATE)
        self.assertEqual((facts["duration_s"], facts["sample_rate"], facts["channels"]), (2.0, RATE, 1))
        self.assertAlmostEqual(facts["peak_dbfs"], -6.02, places=1)
        # A sine's RMS is 3 dB under its peak.
        self.assertAlmostEqual(facts["rms_dbfs"], -9.03, places=1)
        self.assertEqual((facts["clipped_share"], facts["silent"], facts["wholly_clipped"]), (0.0, False, False))
        self.assertLess(facts["silence_share"], 0.01)

    def test_two_channels_are_measured_together(self):
        both = np.stack([tone(440), np.zeros(RATE)], axis=1)
        facts = sounds.measure(both, RATE)
        self.assertEqual((facts["channels"], facts["frames"]), (2, RATE))
        self.assertGreater(facts["silence_share"], 0.5)
        self.assertFalse(facts["silent"])

    def test_silence_and_clipping_are_named(self):
        quiet = sounds.measure(np.zeros(RATE), RATE)
        self.assertEqual((quiet["silent"], quiet["silence_share"], quiet["peak_dbfs"], quiet["rms_dbfs"]),
                         (True, 1.0, None, None))
        # Noise 80 dB down is not digital silence, and is silent all the same.
        self.assertTrue(sounds.measure(tone(440, level=1e-4), RATE)["silent"])
        square = sounds.measure(np.sign(tone(100)) + 0.0, RATE)
        self.assertTrue(square["wholly_clipped"])
        self.assertGreater(square["clipped_share"], 0.9)
        # A loud sound with flattened peaks is clipped a little, not wholly.
        loud = sounds.measure(np.clip(tone(100, level=1.2), -1, 1), RATE)
        self.assertGreater(loud["clipped_share"], 0.1)
        self.assertFalse(loud["wholly_clipped"])
        with self.assertRaises(ValueError):
            sounds.measure(np.zeros(0), RATE)

    def test_the_verdict_names_each_file_that_fails_and_why(self):
        good = sounds.measure(tone(440, seconds=5.0), RATE)
        self.assertTrue(sounds.verdict({"a.wav": good}, 5.0, RATE)["ok"])
        found = sounds.verdict({
            "a.wav": good, "b.wav": sounds.measure(np.zeros(RATE * 5), RATE),
            "c.wav": sounds.measure(np.sign(tone(100, seconds=5.0)) + 0.0, RATE),
            "d.wav": sounds.measure(tone(440, seconds=4.0), RATE),
            "e.wav": sounds.measure(tone(440, seconds=5.0)[::2], RATE // 2),
        }, 5.0, RATE)
        self.assertEqual((found["ok"], found["silent"], found["wholly_clipped"], found["wrong_length"],
                          found["wrong_rate"]), (False, ["b.wav"], ["c.wav"], ["d.wav"], ["e.wav"]))
        self.assertFalse(sounds.verdict({}, 5.0, RATE)["ok"])
        self.assertIn("nobody listened", found["note"])


class SheetTest(unittest.TestCase):
    def test_a_tone_is_a_line_at_its_pitch(self):
        picture = sounds.spectrogram(tone(1000, level=1.0), RATE, size=(64, 96))
        self.assertEqual(picture.shape, (96, 64))
        row = int(picture[:, 32].argmax())
        # Rows run from half the rate at the top down to 40 Hz.
        hertz = sounds.LOW_HZ * (RATE / 2 / sounds.LOW_HZ) ** ((95 - row) / 95)
        self.assertLess(abs(hertz - 1000), 80)
        # A full-scale tone reads full scale, less what falling between two
        # analysis bins costs.
        self.assertAlmostEqual(float(picture.max()), 1.0, delta=0.02)
        self.assertEqual(float(sounds.spectrogram(np.zeros(RATE), RATE, size=(64, 96)).max()), 0.0)

    def test_a_click_shorter_than_a_column_still_shows(self):
        samples = np.zeros(RATE * 30)
        samples[RATE * 10:RATE * 10 + 200] = 0.9
        picture = sounds.spectrogram(samples, RATE, size=(64, 32))
        self.assertGreater(float(picture[:, 21].max()), 0.5)
        self.assertEqual(float(picture[:, 40].max()), 0.0)
        # Shorter than one analysis window: padded, not refused.
        self.assertEqual(sounds.spectrogram(np.ones(100), RATE, size=(8, 8)).shape, (8, 8))

    def test_the_sheet_has_a_panel_for_every_sound(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "preview.png"
            panels = [(f"{n:02d}-1", np.stack([tone(200 * n)] * 2, axis=1), RATE) for n in range(1, 6)]
            made = sounds.sheet(panels, target)
            self.assertEqual((made["panels"], made["columns"], made["file"]), (5, 4, "preview.png"))
            with Image.open(target) as picture:
                self.assertEqual(picture.size, (made["width"], made["height"]))
                self.assertEqual(picture.size, (4 * 324 + 4, 2 * 178 + 4))
                # The first panel is not blank; the unused sixth place is.
                self.assertGreater(len(picture.crop((4, 18, 324, 178)).getcolors(100000)), 10)
                self.assertEqual(len(picture.crop((652, 196, 972, 356)).getcolors(100000)), 1)
            with self.assertRaises(ValueError):
                sounds.sheet([], target)


if __name__ == "__main__":
    unittest.main()
