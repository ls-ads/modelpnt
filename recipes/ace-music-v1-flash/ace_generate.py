"""One song from a description and lyrics, through upstream's own Python
pipeline. run.py starts this in the recipe's environment:

    python ace_generate.py settings.json

It is upstream's `python -m acemusic.generate` written out as the calls
that module makes, for three reasons. Upstream's command takes the
description and the lyrics as arguments, where a process list shows
them; here both are read from the caller's files. Upstream logs the
description as it starts; here every log line is held back if it repeats
any line of either text. And upstream keeps the song's inputs in its
session folder; here that folder is removed once the song is written.

settings.json names every path and choice. What happened is written to
the `report` path it names: lengths, seconds and the plan's numbers.
"""
import json
import os
from pathlib import Path
import shutil
import sys
import time

NEEDED = ("models", "target", "lm_backend", "prompt_file", "lyrics_file", "output", "report", "sessions", "seed",
          "seconds")
# A line of the caller's text shorter than this is not looked for in the
# log: `[Intro]` or `la la` would hold back lines that repeat nothing.
SHORTEST_SECRET = 8
# Upstream logs the first 80 characters of the description.
LOGGED_PREFIX = 80
# The plan's numbers, which the language model chooses. Its restatement
# of the description is the caller's text again and is left out.
PLAN_FIELDS = ("bpm", "keyscale", "timesignature", "language")


def read_settings(path):
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [name for name in NEEDED if name not in settings]
    if missing:
        raise ValueError(f"settings.json lacks {', '.join(missing)}")
    return settings


def fragments(*texts):
    """What must not be repeated in a log: every line of the caller's
    texts that is long enough to be theirs, whole and as upstream cuts it."""
    found = set()
    for text in texts:
        for line in text.splitlines():
            line = line.strip()
            if len(line) >= SHORTEST_SECRET:
                found.update((line, line[:LOGGED_PREFIX].strip()))
    return sorted(found, key=len, reverse=True)


def leaks(text, secrets):
    return any(secret in text for secret in secrets)


def scrubbed(lines, secrets):
    """Log lines with any that repeat the caller's text replaced by a
    count of how many were held back."""
    kept, held = [], 0
    for line in lines:
        if leaks(line, secrets):
            held += 1
        else:
            kept.append(line)
    if held:
        kept.append(f"[{held} log line(s) held back: they repeated the description or the lyrics]")
    return kept


def worker_arguments(settings):
    """Upstream's own model arguments, as its command line would parse them."""
    return ["--models", settings["models"], "--backend", "pytorch", "--lm-backend", settings["lm_backend"],
            "--target", settings["target"]]


def summary(events, options):
    """The run's numbers from upstream's own events: what each stage of
    the language model took, the DiT and the decoder, and the plan."""
    stages, plan, dit, decoder, windows = {}, {}, 0.0, 0.0, 0
    for event in events:
        kind = event.get("event")
        if kind == "stage_end" and event.get("tokens") is not None:
            # The plan is sampled in more than one pass (measured: two);
            # a stage's passes are added up.
            stage = stages.setdefault(event.get("stage", ""), {"tokens": 0, "seconds": 0.0, "passes": 0})
            stage.update(tokens=stage["tokens"] + event["tokens"], passes=stage["passes"] + 1,
                         seconds=round(stage["seconds"] + float(event.get("seconds") or 0.0), 3),
                         ended=str(event.get("reason", ""))[:40])
        elif kind == "metadata":
            metadata = event.get("metadata") or {}
            plan = {name: metadata[name] for name in PLAN_FIELDS if isinstance(metadata.get(name), (int, float, str))}
            seconds = (event.get("condition") or {}).get("duration_seconds")
            if isinstance(seconds, (int, float)):
                plan["duration_seconds"] = seconds
        elif kind == "dit":
            dit += float(event.get("seconds") or 0.0)
            windows += 1
        elif kind == "decoder":
            decoder += float(event.get("seconds") or 0.0)
    return {"language_model": stages, "plan": plan, "dit_s": round(dit, 3), "decoder_s": round(decoder, 3),
            "windows": windows, "sampler": options.get("sampler"), "steps": options.get("steps")}


def read_texts(settings):
    """The description and the lyrics, from the caller's files."""
    return tuple(Path(settings[name]).read_text(encoding="utf-8").strip() for name in ("prompt_file", "lyrics_file"))


def generate(settings, caption, lyrics, secrets):
    import argparse

    from loguru import logger

    from acemusic.audio_output import committed_pcm, write_audio
    from acemusic.backend import add_model_arguments, worker_commands
    from acemusic.lm.contract import is_instrumental_lyric, prepare_user_prompt
    from acemusic.options import validate_options
    from acemusic.pipeline import Pipeline
    from acemusic.session import Session
    from acemusic.timeline import SAMPLE_RATE

    # Upstream's own log lines, to this process's stderr, without any that
    # repeat the caller's text. Its `configure` is not called: that sink
    # has no such filter.
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} | {level: <7} | {message}", colorize=False,
               backtrace=False, diagnose=False, filter=lambda record: not leaks(record["message"], secrets))
    # Refused here, where upstream would cut a long text without a word.
    prepare_user_prompt(caption, lyrics, strict=True)
    options = validate_options(dict(
        caption=caption, lyrics=lyrics, seed=settings["seed"], duration=settings["seconds"],
        # As upstream's own command line: no score first, the fixed
        # window, no guidance, and windows rendered as the tokens arrive.
        abc=False, music=True, score=None, cfg_scale=1, fixed_window=True, streaming=True))
    parser = argparse.ArgumentParser()
    add_model_arguments(parser)
    arguments = parser.parse_args(worker_arguments(settings))
    root = Path(settings["sessions"])
    root.mkdir(parents=True, exist_ok=True)
    session = Session(root, options)
    logs = session.directory / "logs"
    # Upstream compiles the audio decoder with torch.compile by default:
    # about a minute, to save half a second a window, and by its own word
    # not sample-identical. One song is not worth it; the plain network runs.
    os.environ["ACEMUSIC_COMPILE"] = "0"
    started = time.perf_counter()
    # Quiet: the model processes write to their own log files, which are
    # shown below with the same lines held back.
    pipeline = Pipeline(worker_commands(arguments), logs, quiet=True)
    try:
        pipeline.run(session)
    finally:
        pipeline.close()
        for log in sorted(logs.glob("*.log")):
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
            print(f"--- {log.name}", file=sys.stderr)
            print("\n".join(scrubbed(lines, secrets)), file=sys.stderr, flush=True)
    finished = time.perf_counter()
    try:
        if session.status != "complete":
            # Upstream's message may quote the text it was given.
            message = next((str(e.get("message", "")) for e in reversed(session.events) if e["event"] == "error"), "")
            raise RuntimeError(f"generation {session.status}: " + "; ".join(scrubbed([message], secrets)))
        audio = committed_pcm(session.pcm)
        if not len(audio):
            raise RuntimeError("upstream finished without any audio")
        # Upstream's own listening master: one gain to -16 LUFS, its
        # soft clip, then 24-bit FLAC at 48 kHz.
        gain = write_audio(audio, settings["output"], "flac")
        report = summary(session.events, session.options)
        report.update(
            samples=int(len(audio)), sample_rate=SAMPLE_RATE, seconds=round(len(audio) / SAMPLE_RATE, 3),
            music_tokens=len(session.state["music_tokens"]), gain=round(float(gain), 6),
            instrumental=bool(is_instrumental_lyric(lyrics)), seed=options["seed"],
            asked_seconds=options["duration"],
            # From starting the model processes to the last window: it
            # includes loading the three models.
            song_s=round(finished - started, 3))
        del audio
    finally:
        # The session holds the description and lyrics; nothing of it is
        # an output.
        shutil.rmtree(session.directory, ignore_errors=True)
    return report


def main(argv=None):
    words = sys.argv[1:] if argv is None else argv
    if len(words) != 1:
        raise SystemExit("usage: ace_generate.py settings.json")
    settings = read_settings(words[0])
    caption, lyrics = read_texts(settings)
    secrets = fragments(caption, lyrics)
    try:
        report = generate(settings, caption, lyrics, secrets)
    except Exception:
        # An error of upstream's may quote the text it was given: the
        # traceback is shown under the same rule as the log.
        import traceback

        print("\n".join(scrubbed(traceback.format_exc().splitlines(), secrets)), file=sys.stderr, flush=True)
        return 1
    Path(settings["report"]).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
