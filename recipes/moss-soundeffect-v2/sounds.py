"""What a batch of generated sounds is, apart from the model that made it:
the lines of the prompt file, the name of each sound, what can be measured
of a waveform without listening to it, and a sheet of spectrograms.

The measurements are numbers for a person to read. They can say a file is
silent, clipped or the wrong length; nothing here knows whether a sound is
the one that was asked for.

Standard library only at import, so the entry script can read the prompt
file on a runtime's own Python; numpy is imported by what measures, and
Pillow by what draws. Samples are floats in -1 to 1, as an array of frames
or of (frames, channels).
"""
import math
from pathlib import Path

MAX_LINES = 32
PROMPT_LIMIT = 400
# A sound that never rises above this is silent: 60 dB below full scale.
SILENT_PEAK = 10 ** (-60 / 20)
# A sample this close to full scale was most likely cut off there.
CLIP = 0.999
# A sound with this share of its samples at full scale is clipped through
# and through, not a loud sound with a few flattened peaks.
WHOLLY_CLIPPED = 0.5
# What the sheet shows: this many dB below full scale is black.
FLOOR_DB = -100.0
LOW_HZ = 40.0
WINDOW, HOP = 2048, 512
PANEL = (320, 160)
COLUMNS = 4
LABEL = 14


def read_prompts(path):
    """The descriptions, one per line, in the file's order. Empty lines
    are skipped and do not count. The text goes to the model and nowhere
    else: not a result, a log or a command line."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("prompt.txt must be UTF-8 text") from None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not 1 <= len(lines) <= MAX_LINES:
        raise ValueError(f"prompt.txt holds 1 to {MAX_LINES} lines, one sound each; this one has {len(lines)}")
    for number, line in enumerate(lines, 1):
        if len(line) > PROMPT_LIMIT or not line.isprintable():
            raise ValueError(f"line {number} of prompt.txt is not printable text of at most {PROMPT_LIMIT} characters")
    return lines


def names(lines, variations):
    """Every sound of a run as (line, take, file name), in order: 03-2.wav
    is the second take of the third line."""
    return [(line, take, f"{line:02d}-{take}.wav")
            for line in range(1, lines + 1) for take in range(1, variations + 1)]


def decibels(value):
    """A level against full scale, or None for no signal at all."""
    return round(20 * math.log10(value), 2) if value > 0 else None


def measure(samples, rate):
    """One sound, measured over every channel together."""
    import numpy as np

    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim == 1:
        samples = samples[:, None]
    frames, channels = samples.shape
    if not frames:
        raise ValueError("the sound has no samples")
    size = np.abs(samples)
    peak = float(size.max())
    clipped = float((size >= CLIP).mean())
    return {
        "duration_s": round(frames / rate, 4), "sample_rate": int(rate), "channels": int(channels),
        "frames": int(frames), "peak": round(peak, 6), "peak_dbfs": decibels(peak),
        "rms_dbfs": decibels(float(np.sqrt((samples ** 2).mean()))),
        "silence_share": round(float((samples == 0).mean()), 6), "clipped_share": round(clipped, 6),
        "silent": peak < SILENT_PEAK, "wholly_clipped": clipped >= WHOLLY_CLIPPED,
    }


def verdict(measured, seconds, rate):
    """The whole batch: which files are silent, clipped through or not the
    length and rate that were asked for. `measured` maps a file to what
    `measure` found. `ok` says none is any of those, and nothing more."""
    found = {
        "silent": sorted(name for name, facts in measured.items() if facts["silent"]),
        "wholly_clipped": sorted(name for name, facts in measured.items() if facts["wholly_clipped"]),
        "wrong_length": sorted(name for name, facts in measured.items() if abs(facts["duration_s"] - seconds) > 0.05),
        "wrong_rate": sorted(name for name, facts in measured.items() if facts["sample_rate"] != rate),
    }
    return dict(found, ok=bool(measured) and not any(found.values()),
                note="measured from the files; nobody listened, and nothing checks a sound against its line")


def spectrogram(samples, rate, size=PANEL):
    """A sound as a picture of levels: time left to right, pitch bottom to
    top on a logarithmic scale from 40 Hz to half the rate, and level as
    0 (100 dB below full scale, or less) to 1 (full scale). Channels are
    averaged. Returns an array of (height, width)."""
    import numpy as np

    width, height = size
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if len(samples) < WINDOW:
        samples = np.pad(samples, (0, WINDOW - len(samples)))
    starts = np.arange(0, len(samples) - WINDOW + 1, HOP)
    window = np.hanning(WINDOW)
    # A full-scale sine reads 0 dB: the window's sum is what it adds up to.
    scale = window.sum() / 2
    levels = np.empty((len(starts), WINDOW // 2 + 1))
    for index, start in enumerate(starts):
        levels[index] = np.abs(np.fft.rfft(samples[start:start + WINDOW] * window)) / scale
    loud = 20 * np.log10(np.maximum(levels, 1e-10))
    shade = np.clip((loud - FLOOR_DB) / -FLOOR_DB, 0, 1)
    # One row of the picture per pitch, and one column per stretch of time:
    # the loudest moment of the stretch, so a click is not stepped over.
    pitches = LOW_HZ * (rate / 2 / LOW_HZ) ** (np.arange(height) / (height - 1))
    bins = np.clip(np.round(pitches * WINDOW / rate).astype(int), 0, WINDOW // 2)
    edges = (np.arange(width + 1) * len(starts)) // width
    picture = np.empty((height, width))
    for column in range(width):
        first = min(edges[column], len(starts) - 1)
        picture[:, column] = shade[first:max(edges[column + 1], first + 1), bins].max(axis=0)
    return picture[::-1]


# Black through violet and orange to pale yellow, by level.
COLOURS = ((0, 0, 4), (60, 15, 110), (180, 55, 120), (250, 140, 40), (252, 253, 191))


def coloured(shade):
    """Levels of 0 to 1 as RGB bytes."""
    import numpy as np

    colours = np.array(COLOURS, dtype=np.float64)
    place = np.clip(shade, 0, 1) * (len(colours) - 1)
    low = np.minimum(place.astype(int), len(colours) - 2)
    part = (place - low)[..., None]
    return (colours[low] * (1 - part) + colours[low + 1] * part).astype(np.uint8)


def sheet(panels, target, size=PANEL, columns=COLUMNS):
    """One picture of every sound: `panels` is [(label, samples, rate)],
    drawn in rows of `columns`, each a spectrogram under its label."""
    from PIL import Image, ImageDraw

    if not panels:
        raise ValueError("there are no sounds to draw")
    width, height = size
    columns = min(columns, len(panels))
    rows = -(-len(panels) // columns)
    picture = Image.new("RGB", (columns * (width + 4) + 4, rows * (height + LABEL + 4) + 4), (24, 24, 24))
    draw = ImageDraw.Draw(picture)
    for index, (label, samples, rate) in enumerate(panels):
        left = 4 + (index % columns) * (width + 4)
        top = 4 + (index // columns) * (height + LABEL + 4)
        draw.text((left + 2, top + 1), label, fill=(230, 230, 230))
        picture.paste(Image.fromarray(coloured(spectrogram(samples, rate, size))), (left, top + LABEL))
    picture.save(target)
    return {"file": Path(target).name, "width": picture.width, "height": picture.height, "panels": len(panels),
            "columns": columns, "axes": "time left to right; pitch bottom to top, logarithmic, 40 Hz to half the "
            "sample rate; black is 100 dB below full scale or less, pale yellow is full scale"}
