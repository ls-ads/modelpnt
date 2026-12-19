"""Cheap measurements of a generated song, read back from the file.

Nothing here can listen. What can be measured, without any model:

    level      the peak and the RMS, the share of exact digital silence
               and the share of samples at full scale
    spectrum   how flat the spectrum is (white noise is flat, music is
               not), where its energy lies, and its centre
    envelope   how much the loudness moves over time, and whether it
               moves with a steady pulse
    stereo     how alike the two channels are

`refuse` stops a run whose file is silent, clipped throughout or not
the 48 kHz stereo it should be. Everything else is a number for a person
to read beside preview.png, not a verdict: a steady hum passes every
check here, and nothing knows whether the song is the one asked for.

numpy only. Samples are floats in -1..1 of shape (frames, channels).
"""
import numpy as np

RATE = 48000
CHANNELS = 2
# A sample counts as full scale from here: FLAC holds integers, so a
# clipped float lands on or one step below the largest one.
FULL_SCALE = 0.999
# Below this RMS a file is silence with noise in it.
SILENT_DBFS = -60.0
# Spectra are taken over windows of this many samples, half overlapped.
WINDOW = 4096
# The loudness envelope is one value for each of these.
ENVELOPE_S = 0.02
# A pulse is looked for between these tempos.
BPM_RANGE = (40, 240)


def decibels(value):
    """A level as dB relative to full scale; silence is None, not minus
    infinity, so the report stays JSON."""
    return round(20 * float(np.log10(value)), 2) if value > 0 else None


def mono(samples):
    return np.asarray(samples, dtype=np.float64).mean(axis=1)


def level(samples):
    """Peak, RMS, digital silence and full-scale samples."""
    samples = np.asarray(samples, dtype=np.float64)
    loud = np.abs(samples)
    rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0
    peak = float(loud.max()) if samples.size else 0.0
    return {
        "peak": round(peak, 6), "peak_dbfs": decibels(peak), "rms": round(rms, 6), "rms_dbfs": decibels(rms),
        "channel_rms_dbfs": [decibels(float(np.sqrt(np.mean(np.square(samples[:, c])))))
                             for c in range(samples.shape[1])],
        # A frame is digital silence when every channel is exactly zero.
        "digital_silence_share": round(float(np.mean(~loud.any(axis=1))), 6) if samples.size else 1.0,
        "full_scale_share": round(float(np.mean(loud >= FULL_SCALE)), 6) if samples.size else 0.0,
    }


def spectra(signal, window=WINDOW):
    """Power spectra of half-overlapped Hann windows, as (windows, bins)."""
    signal = np.asarray(signal, dtype=np.float64)
    if len(signal) < window:
        signal = np.pad(signal, (0, window - len(signal)))
    hop = window // 2
    count = 1 + (len(signal) - window) // hop
    index = np.arange(window)[None, :] + hop * np.arange(count)[:, None]
    return np.square(np.abs(np.fft.rfft(signal[index] * np.hanning(window), axis=1)))


def spectrum(signal, rate=RATE):
    """How flat the spectrum is and where its energy lies.

    Flatness is the geometric mean of a window's power spectrum over its
    arithmetic mean, between 20 Hz and 16 kHz: near 0.56 for white noise
    (a periodogram's own scatter keeps it under 1), far below for a tone
    or for music. The median over the windows that are not silent is
    reported, so a quiet intro does not set the figure."""
    power = spectra(signal)
    frequencies = np.fft.rfftfreq(WINDOW, 1 / rate)
    band = (frequencies >= 20) & (frequencies <= 16000)
    energy = power[:, band].sum(axis=1)
    heard = power[energy > energy.max() * 1e-6] if energy.max() > 0 else power[:0]
    if not len(heard):
        return {"flatness": None, "centroid_hz": None, "share_below_250_hz": None, "share_250_to_4000_hz": None,
                "share_above_4000_hz": None}
    inside = heard[:, band] + 1e-30
    flatness = np.exp(np.mean(np.log(inside), axis=1)) / np.mean(inside, axis=1)
    total = heard.sum(axis=0)
    whole = float(total.sum())
    return {
        "flatness": round(float(np.median(flatness)), 4),
        "centroid_hz": round(float((total * frequencies).sum() / whole), 1),
        "share_below_250_hz": round(float(total[frequencies < 250].sum() / whole), 4),
        "share_250_to_4000_hz": round(float(total[(frequencies >= 250) & (frequencies < 4000)].sum() / whole), 4),
        "share_above_4000_hz": round(float(total[frequencies >= 4000].sum() / whole), 4),
    }


def envelope(signal, rate=RATE):
    """The loudness of each 20 ms, as RMS values."""
    step = max(1, round(rate * ENVELOPE_S))
    count = len(signal) // step
    if not count:
        return np.zeros(0)
    blocks = np.asarray(signal[:count * step], dtype=np.float64).reshape(count, step)
    return np.sqrt(np.mean(np.square(blocks), axis=1))


def movement(signal, rate=RATE):
    """How the loudness moves: its spread in dB, and the steadiest pulse.

    The pulse is the lag, within a tempo range, at which the rises of the
    envelope best repeat. `pulse_strength` is that autocorrelation over
    the one at lag zero: near 0 for noise or a held tone, higher where
    something keeps time. It is an estimate of a pulse, and can sit on
    half or double the tempo a person would tap."""
    loud = envelope(signal, rate)
    if len(loud) < 4 or loud.max() <= 0:
        return {"envelope_spread_db": None, "pulse_bpm": None, "pulse_strength": None}
    heard = loud[loud > loud.max() * 1e-3]
    spread = float(np.std(20 * np.log10(heard))) if len(heard) else 0.0
    rises = np.maximum(np.diff(loud), 0)
    rises = rises - rises.mean()
    report = {"envelope_spread_db": round(spread, 2), "pulse_bpm": None, "pulse_strength": None}
    zero = float(np.dot(rises, rises))
    low = max(1, round(60 / BPM_RANGE[1] / ENVELOPE_S))
    high = min(len(rises) - 1, round(60 / BPM_RANGE[0] / ENVELOPE_S))
    if zero <= 0 or high <= low:
        return report
    lags = np.arange(low, high + 1)
    found = np.array([float(np.dot(rises[:-lag], rises[lag:])) for lag in lags]) / zero
    best = int(np.argmax(found))
    report.update(pulse_bpm=round(60 / (float(lags[best]) * ENVELOPE_S), 1),
                  pulse_strength=round(float(found[best]), 4))
    return report


def stereo(samples):
    """How alike the channels are: 1 is one signal on both, 0 unrelated."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.shape[1] < 2:
        return {"correlation": None}
    left, right = samples[:, 0], samples[:, 1]
    scale = float(np.sqrt(np.dot(left, left) * np.dot(right, right)))
    return {"correlation": round(float(np.dot(left, right)) / scale, 4) if scale > 0 else None}


def measure(samples, rate):
    """Every figure, for validation.json."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 2:
        raise ValueError("samples are (frames, channels)")
    signal = mono(samples) if len(samples) else np.zeros(0)
    report = {
        "sample_rate": int(rate), "channels": int(samples.shape[1]), "frames": int(len(samples)),
        "seconds": round(len(samples) / rate, 3), "finite": bool(np.isfinite(samples).all()),
    }
    if not report["finite"] or not len(samples):
        return report
    report.update(level=level(samples), spectrum=spectrum(signal, rate), envelope=movement(signal, rate),
                  stereo=stereo(samples))
    return report


def checks(report, asked_seconds=None):
    """What `refuse` holds a song to, each as true or false, and one that
    is only stated: whether the length is the one asked for."""
    held = report.get("level") or {}
    rms = held.get("rms_dbfs")
    found = {
        "is_48_khz_stereo": report["sample_rate"] == RATE and report["channels"] == CHANNELS,
        "has_samples": report["frames"] > 0 and report["finite"],
        "not_silent": rms is not None and rms > SILENT_DBFS and held.get("digital_silence_share", 1.0) < 0.5,
        # A few full-scale samples are a loud master; a tenth of them is a
        # square wave where a song should be.
        "not_clipped_throughout": held.get("full_scale_share", 1.0) < 0.1,
    }
    if asked_seconds is not None:
        found["length_within_10_percent_of_asked"] = abs(report["seconds"] - asked_seconds) <= 0.1 * asked_seconds
    return found


# The checks that end a run. The length is stated and not held: the
# language model may end a song before the length it was told.
HELD = ("is_48_khz_stereo", "has_samples", "not_silent", "not_clipped_throughout")


def refuse(found):
    """Stop a run whose file is not a song by the checks that can tell."""
    failed = [name for name in HELD if not found[name]]
    if failed:
        raise RuntimeError(f"the generated file fails {', '.join(failed)}: it is not kept as a song")


def preview(samples, rate, target, width=1200, height=675):
    """preview.png: the waveform of each channel over a spectrogram of
    their mean, on one time axis, so a person sees at a glance whether
    this is music (bands, beats, sections) or noise (an even haze).
    Drawn with matplotlib, off screen. Returns what was drawn."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot

    samples = np.asarray(samples, dtype=np.float64)
    seconds = len(samples) / rate
    # A waveform has more samples than the picture has columns: each
    # column shows the lowest and highest sample that falls in it.
    columns = min(len(samples), width * 2)
    edges = np.linspace(0, len(samples), columns + 1).astype(int)
    times = edges[:-1] / rate
    figure, axes = pyplot.subplots(
        samples.shape[1] + 1, 1, figsize=(width / 100, height / 100), dpi=100, sharex=True,
        gridspec_kw={"height_ratios": [1] * samples.shape[1] + [3]})
    for channel in range(samples.shape[1]):
        column = samples[:, channel]
        low = np.minimum.reduceat(column, edges[:-1])
        high = np.maximum.reduceat(column, edges[:-1])
        axes[channel].fill_between(times, low, high, color="#1f4e79", linewidth=0)
        axes[channel].set_ylim(-1, 1)
        axes[channel].set_yticks([-1, 0, 1])
        axes[channel].set_ylabel(("left", "right")[channel] if samples.shape[1] == 2 else f"ch {channel + 1}")
    power = spectra(mono(samples), 2048)
    shown = 10 * np.log10(power.T + 1e-12)
    top = float(shown.max())
    axes[-1].imshow(shown, origin="lower", aspect="auto", cmap="magma", vmin=top - 90, vmax=top,
                    extent=(0, seconds, 0, rate / 2000))
    axes[-1].set_ylabel("kHz")
    axes[-1].set_xlabel("seconds")
    axes[-1].set_xlim(0, seconds)
    figure.tight_layout()
    figure.savefig(target)
    pyplot.close(figure)
    return {"file": str(getattr(target, "name", target)), "width": width, "height": height,
            "shows": "each channel's waveform over a 90 dB spectrogram of their mean, 0 to 24 kHz"}
