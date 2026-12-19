"""Upstream's own command line, with the report it prints kept in a file.

    obs_upscale.py --report report.json upscale -i frames -o out ...

Everything after `--report PATH` goes to `obssplat` unchanged, and what it
prints is printed. `obssplat upscale` and `obssplat info --json` end by
printing one JSON object; that object is also written to PATH, so the
recipe can record upstream's own timing and memory figures without
parsing a log. `--check` imports what the command imports and stops.

Standard library only at import: the tests read this file without the
model's packages.
"""
import contextlib
import io
import json
from pathlib import Path
import sys


def split(argv):
    """(report path or None, the words for upstream)."""
    if len(argv) >= 2 and argv[0] == "--report":
        return argv[1], list(argv[2:])
    return None, list(argv)


def last_object(text):
    """The JSON object a printed text ends with, or None. Upstream prints
    it indented, so it starts at the last line that is a lone `{`."""
    lines = text.splitlines()
    for start in range(len(lines) - 1, -1, -1):
        if lines[start] == "{":
            try:
                value = json.loads("\n".join(lines[start:]))
            except ValueError:
                return None
            return value if isinstance(value, dict) else None
    return None


def check():
    """Import what `obssplat upscale` imports, and say which versions."""
    from importlib import metadata

    import torch
    import torchvision

    import obssplat.cli  # noqa: F401
    print(json.dumps({"obs-splat": metadata.version("obs-splat"), "torch": torch.__version__,
                      "torchvision": torchvision.__version__}))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv == ["--check"]:
        return check()
    report, words = split(argv)
    from obssplat.cli import main as upstream

    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            code = upstream(words)
    finally:
        # Whatever upstream printed is printed, also when it raised.
        sys.stdout.write(printed.getvalue())
        sys.stdout.flush()
    found = last_object(printed.getvalue())
    if report and found is not None:
        Path(report).write_text(json.dumps(found, indent=1, sort_keys=True), encoding="utf-8")
    return int(code or 0)


if __name__ == "__main__":
    sys.exit(main())
