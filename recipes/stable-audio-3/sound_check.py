"""Cheap measurements of generated sounds, and a picture of them.

Nothing here can hear. What it can tell is whether a file is a sound at
all: its length, rate and channels as the file itself states them, how
loud it is, how much of it is digital silence or sits at full scale, and
where its energy lies. And it draws every sound's spectrogram on one
sheet, so a person sees at a glance that the sounds differ from each
other and are not plain noise.

They are numbers for a person to read, not a verdict on whether a sound
is the one asked for. numpy only, and Pillow for the sheet; the files are
16-bit PCM WAV, read with the standard library.
"""
import math
from pathlib import Path
import wave

import numpy as np

FULL_SCALE = 32767
# A sound whose loudest sample is below this is silent for any use.
SILENT_DBFS = -60.0
# A sound with more than this share of its samples at full scale is
# clipped through and through, not a loud sound with a few clipped peaks.
CLIPPED_SHARE = 0.5
# The loudness envelope's window, and the level a window counts as sound.
WINDOW_S = 0.05
ACTIVE_DBFS = -50.0
FFT = 2048
HOP = 512
# The sheet: panels across, each panel's size, and its frequency range.
COLUMNS = 4
PANEL = (256, 128)
LABEL = 14
LOW_HZ, FLOOR_DB = 40.0, -90.0


def read_wav(path):
    """(rate, samples) with samples an int16 array of shape (frames,
    channels). Anything but 16-bit PCM is refused: this recipe wrote it."""
    with wave.open(str(path), "rb") as source:
        if source.getsampwidth() != 2 or source.getcomptype() != "NONE":
            raise ValueError(f"{Path(path).name} is not 16-bit PCM")
        channels, rate, frames = source.getnchannels(), source.getframerate(), source.getnframes()
        data = source.readframes(frames)
    samples = np.frombuffer(data, dtype="<i2").reshape(-1, channels)
    if len(samples) != frames:
        raise ValueError(f"{Path(path).name} states {frames} frames and holds {len(samples)}")
    return rate, samples


def decibels(value):
    """A level against full scale, or None for none at all."""
    return round(20 * math.log10(value), 2) if value > 0 else None


def spectrum(mono, rate):
    """Power in each frequency bin of each frame, shape (frames, bins),
    and the bins' frequencies. A sound shorter than one window is padded."""
    if len(mono) < FFT:
        mono = np.pad(mono, (0, FFT - len(mono)))
    count = 1 + (len(mono) - FFT) // HOP
    index = np.arange(FFT)[None, :] + HOP * np.arange(count)[:, None]
    power = np.abs(np.fft.rfft(mono[index] * np.hanning(FFT), axis=1)) ** 2
    return power, np.fft.rfftfreq(FFT, 1 / rate)


def measure(path):
    """What one sound file is, measured from its samples."""
    rate, samples = read_wav(path)
    frames, channels = samples.shape
    if not frames:
        raise ValueError(f"{Path(path).name} holds no samples")
    level = samples.astype(np.float64) / FULL_SCALE
    peak = float(np.abs(level).max())
    rms = float(np.sqrt(np.mean(level ** 2)))
    mono = level.mean(axis=1)
    window = max(1, int(rate * WINDOW_S))
    whole = len(mono) // window
    envelope = np.sqrt(np.mean(mono[:whole * window].reshape(whole, window) ** 2, axis=1)) if whole else np.array([rms])
    power, frequencies = spectrum(mono, rate)
    mean = power.mean(axis=0) + 1e-20
    found = {
        "file": Path(path).name, "bytes": Path(path).stat().st_size,
        "seconds": round(frames / rate, 4), "sample_rate": rate, "channels": channels, "frames": frames,
        "bits": 16,
        "peak": round(peak, 5), "peak_dbfs": decibels(peak), "rms_dbfs": decibels(rms),
        # Frames in which every channel is exactly zero.
        "digital_silence_share": round(float(np.mean(np.all(samples == 0, axis=1))), 5),
        # Samples at or beyond full scale, of all samples in all channels.
        "clipped_share": round(float(np.mean(np.abs(samples.astype(np.int32)) >= FULL_SCALE)), 5),
        "active_share": round(float(np.mean(envelope > 10 ** (ACTIVE_DBFS / 20))), 4),
        "spectral_centroid_hz": round(float((frequencies * mean).sum() / mean.sum()), 1),
        # 1 is white noise, towards 0 is a few pure tones.
        "spectral_flatness": round(float(np.exp(np.mean(np.log(mean))) / np.mean(mean)), 4),
    }
    if channels == 2:
        left, right = level[:, 0], level[:, 1]
        spread = float(np.sqrt(np.mean(left ** 2) * np.mean(right ** 2)))
        found["stereo_correlation"] = round(float(np.mean(left * right) / spread), 4) if spread > 0 else None
    found["silent"] = peak == 0 or found["peak_dbfs"] < SILENT_DBFS
    found["wholly_clipped"] = found["clipped_share"] > CLIPPED_SHARE
    return found


def overall(sounds, digests):
    """The checks that say a batch is not rubbish: no sound silent, none
    clipped through, and no two files the same bytes."""
    silent = [sound["file"] for sound in sounds if sound["silent"]]
    clipped = [sound["file"] for sound in sounds if sound["wholly_clipped"]]
    distinct = len(set(digests))
    return {
        "sounds": len(sounds), "silent": silent, "wholly_clipped": clipped, "distinct_files": distinct,
        "ok": bool(sounds) and not silent and not clipped and distinct == len(sounds),
        "thresholds": {"silent_below_peak_dbfs": SILENT_DBFS, "wholly_clipped_above_share": CLIPPED_SHARE},
        "not_checked": "whether any sound is the one its line describes: nothing here listens",
    }


def panel(path, size=PANEL):
    """One sound's spectrogram as a uint8 picture, time left to right and
    frequency bottom to top on a logarithmic scale from 40 Hz to half the
    rate. Brightness is level, from 90 dB below full scale up."""
    rate, samples = read_wav(path)
    mono = samples.astype(np.float64).mean(axis=1) / FULL_SCALE
    power, frequencies = spectrum(mono, rate)
    width, height = size
    edges = np.geomspace(LOW_HZ, rate / 2, height + 1)
    rows = np.empty((power.shape[0], height))
    for row in range(height):
        inside = (frequencies >= edges[row]) & (frequencies < edges[row + 1])
        if not inside.any():
            inside = np.zeros(len(frequencies), dtype=bool)
            inside[np.abs(frequencies - edges[row]).argmin()] = True
        rows[:, row] = power[:, inside].mean(axis=1)
    columns = np.linspace(0, power.shape[0], width + 1).astype(int)
    picture = np.empty((height, width))
    for column in range(width):
        last = max(columns[column + 1], columns[column] + 1)
        picture[:, column] = rows[columns[column]:last].max(axis=0)
    # A full-scale sine's bin holds (FFT / 4) squared with a Hann window.
    level = 10 * np.log10(picture / (FFT / 4) ** 2 + 1e-20)
    shade = np.clip((level - FLOOR_DB) / -FLOOR_DB, 0, 1)
    return (shade[::-1] * 255).astype(np.uint8)


def colour(shade):
    """Black through violet and orange to pale yellow, so quiet detail
    shows where grey would hide it."""
    stops = np.array([[0, 0, 4], [60, 15, 110], [180, 55, 85], [250, 150, 30], [252, 250, 190]], dtype=np.float64)
    place = shade.astype(np.float64) / 255 * (len(stops) - 1)
    low = np.minimum(place.astype(int), len(stops) - 2)
    part = (place - low)[..., None]
    return (stops[low] * (1 - part) + stops[low + 1] * part).astype(np.uint8)


def sheet(paths, target, columns=COLUMNS, size=PANEL):
    """Every sound's spectrogram on one PNG, each under its file name."""
    from PIL import Image, ImageDraw

    width, height = size
    rows = math.ceil(len(paths) / columns)
    across = min(columns, len(paths))
    page = Image.new("RGB", (across * (width + 4) + 4, rows * (height + LABEL + 4) + 4), (24, 24, 24))
    draw = ImageDraw.Draw(page)
    for place, path in enumerate(paths):
        left = 4 + (place % columns) * (width + 4)
        top = 4 + (place // columns) * (height + LABEL + 4)
        draw.text((left + 2, top + 1), Path(path).stem, fill=(235, 235, 235))
        page.paste(Image.fromarray(colour(panel(path, size))), (left, top + LABEL))
    page.save(target)
    return {"file": Path(target).name, "panels": len(paths), "columns": across, "panel_px": [width, height],
            "axes": "time left to right over the whole sound; 40 Hz to half the rate, logarithmic, low at the bottom; "
                    "brightness from 90 dB below full scale"}
