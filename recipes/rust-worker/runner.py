"""Worker runner: takes task manifests from a Cloud Storage queue and runs fixed recipes.

The recipes are three cargo runs and two that work on the snapshot's GLB files with a pinned,
checksummed Blender on the CPU: `render-glb` renders them to PNG, `decimate-glb` lowers
their triangle count. On a VM provisioned as an exec host there is one more, `run-command`:
a command line sent by an agent on the person's machine, run in a working tree synced file
by file, with named output folders sent back.

Runs on a persistent Debian 12 VM with Python 3.11 and nothing from pip. It opens no
port. Only `run-command` carries a command, and only an exec host accepts it, as its own
instance metadata says; every other argv is built here from validated values.
Storage, the process launcher, the clock and the host are passed in, so the tests run the
whole loop against in-memory stand-ins.
"""
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

PROTOCOL = 1
RUNNER_VERSION = "1"
POLL_S = 5
CANCEL_S = 5
LOG_S = 10          # the protocol asks for 15 s at most
HEARTBEAT_S = 30
TICK_S = 1
RUNNER_CHECK_S = 60     # how often an idle runner reads its pin, to make way for a new runner
MAX_MANIFEST = 64 * 1024
MAX_LOG_UPLOAD = 16 * 1024 * 1024
MAX_UNPACKED = 8 * 1024 ** 3
MAX_MEMBERS = 200_000
MAX_TIMEOUT_S = 24 * 3600

TASK_ID = re.compile(r"t-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}")
WORKSPACE = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
WORKER = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
PREFIX = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_./-]{0,199}")
BUCKET = re.compile(r"[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]")
SHA256 = re.compile(r"[0-9a-f]{64}")
# Stricter than the protocol by one rule: no leading dash, so a name can never be read as an option.
NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,63}")
PROFILE = re.compile(r"[a-z][a-z0-9-]{0,31}")
TEST_ARG = re.compile(r"[A-Za-z0-9_:=.,-]{1,80}")
TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")

TARGETS = ("x86_64-unknown-linux-gnu", "x86_64-pc-windows-gnu")
RESERVED_TARGET = "x86_64-pc-windows-msvc"
RECIPES = {
    "rust-build": {"packages", "bin", "profile", "target", "features", "jobs"},
    "rust-test": {"packages", "profile", "features", "jobs", "test_args"},
    "rust-clippy": {"packages", "features", "jobs"},
    "render-glb": {"views", "size", "samples", "wireframe"},
    "decimate-glb": {"faces", "percent"},
    "run-command": {"command", "outputs", "platform", "blender"},
}
# The exec-host profile: set in the VM's instance metadata when modelpnt provisions it.
# A runner that cannot read it is not an exec host, so a command line is refused.
EXEC_PROFILE = "exec-host"
COMMAND_RECIPE = "run-command"
MAX_ARGS, MAX_ARG_CHARS, MAX_OUTPUTS = 64, 4096, 16
MAX_TREE_BYTES = 32 * 1024 * 1024
MAX_TREE_FILES = 100_000
MAX_OUTPUT_FILES = 20_000
MAX_OUTPUT_BYTES = 50 * 1024 ** 3
# How a refusal begins when a synced file is gone; modelpnt then checks every file again.
MISSING = "a synced file is missing from the bucket"
# A command runs as this user, which cannot reach the metadata server and so cannot get the
# VM's service-account token, and cannot read the runner's files. startup.sh makes the user,
# the firewall rule and these helpers, the only things the runner may run through sudo.
COMMAND_USER = "mpcmd"
COMMAND_GROUP = "mpwork"        # the command user and the runner's user share it
RUN_AS_COMMAND_USER = "/usr/local/sbin/mp-run-command"
STOP_COMMAND_USER = "/usr/local/sbin/mp-command-stop"
RECLAIM = "/usr/local/sbin/mp-work-reclaim"
# What the command user must and must not reach, checked as that user before its first command.
# The metadata server is also the VM's DNS resolver, so a rule that blocked too much would leave
# every command without names (cargo: "Could not resolve host"): both halves are checked.
PROBE_NAME = "storage.googleapis.com"   # a public name any working host resolves
PROBE_DNS_S = 5
PROBE_READY, PROBE_NO_DNS = 3, 4        # exit codes; 0 means the metadata server answered


def command_probe(dns_s=PROBE_DNS_S):
    """A script that exits 0 if it can connect to the metadata server, 4 if it cannot but cannot
    look up a public name either within `dns_s` seconds, and 3 when it can do only the lookup.
    The lookup runs in a thread because the resolver's own timeouts can add up to many seconds."""
    return ("import socket, sys, threading\n"
            "try:\n socket.create_connection(('169.254.169.254', 80), 3).close()\n sys.exit(0)\n"
            "except OSError:\n pass\n"
            "found = []\n"
            "def look():\n"
            " try:\n"
            f"  found.append(socket.getaddrinfo({PROBE_NAME!r}, 443, proto=socket.IPPROTO_TCP))\n"
            " except OSError:\n"
            "  pass\n"
            "t = threading.Thread(target=look, daemon=True)\n"
            f"t.start()\nt.join({float(dns_s)!r})\n"
            f"sys.exit({PROBE_READY} if found else {PROBE_NO_DNS})\n")
# Mesa's software Vulkan driver, so wgpu and Vulkan programs draw on the CPU.
LAVAPIPE_ICD = "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
# An exec host is called many times an hour: after a task it looks at its queue every
# second for a while, then every POLL_S as before. A listing costs a fraction of a cent.
HOT_POLL_S = 1
HOT_FOR_S = 600
SUBCOMMAND = {"rust-build": "build", "rust-test": "test", "rust-clippy": "clippy"}
# render-glb: (lowest, highest, default) of each whole-number param.
RENDER_RANGES = {"views": (1, 8, 4), "size": (256, 2048, 1024), "samples": (1, 256, 32)}
# decimate-glb: (lowest, highest) of its target, which is exactly one of the two.
DECIMATE_RANGES = {"faces": (100, 1_000_000), "percent": (1, 99)}
MAX_GLB_FILES = 64

# Blender is fetched once per version, by the runner itself, and kept in a folder of its own
# under /work/_blender. Blender writes different bytes from one version to the next, so an
# asset is rebuilt with the version it was built with: a run-command task may name one.
# Each SHA-256 is the one Blender publishes beside the archive (blender-<version>.sha256),
# read on two mirrors and found the same. modelpnt reads this table from its own copy of this
# file to refuse an unknown version before queueing: keep it one `"version": "sha256",` a line.
BLENDER_DEFAULT = "4.5.18"
BLENDER_VERSIONS = {
    "4.5.18": "1109ac2261edee8d1074283ddefc6f150a7590e1d6c73ac00144ce64cc81ffad",
    "5.3.0": "dacb8264197a3f7fda6001285a5a506fc97ee943881261c2c3bd63c882f22e05",
}
# The official host comes first; its mirrors serve the same bytes, which the pin checks.
BLENDER_HOSTS = ("https://download.blender.org",
                 "https://ftp.nluug.nl/pub/graphics/blender",
                 "https://mirrors.ocf.berkeley.edu/blender")


def blender_folder(version):
    """The folder Blender's Linux archive unpacks to, kept under its own version's name."""
    return f"blender-{version}-linux-x64"


def blender_urls(version):
    """Where a version's archive is, on each host, in the folder of its series (Blender5.3)."""
    series = ".".join(version.split(".")[:2])
    return tuple(f"{host}/release/Blender{series}/{blender_folder(version)}.tar.xz" for host in BLENDER_HOSTS)
# The scripts Blender runs travel beside runner.py in the bucket. They are pinned here, so a
# runner pinned by mp-runner-sha256 pins its scripts too. test_runner.py checks the pins.
RENDER_SCRIPT = "render_glb.py"
RENDER_SCRIPT_SHA256 = "c653ab69cdbaf67fe17b0f921caffcb7a4508e491aa0b5fc45acfef34e04eecb"
DECIMATE_SCRIPT = "decimate_glb.py"
DECIMATE_SCRIPT_SHA256 = "e15c7f1b5e41fff3c39e8a99e648eb628d21087df574f3f6c9f3a795a4d1e46a"
GLB_SCRIPTS = {"render-glb": (RENDER_SCRIPT, RENDER_SCRIPT_SHA256),
               "decimate-glb": (DECIMATE_SCRIPT, DECIMATE_SCRIPT_SHA256)}
IMAGE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,100}\.png")
MANIFEST_KEYS = {"protocol", "task_id", "workspace", "recipe", "source_sha256", "params",
                 "timeout_s", "submitted_at", "owner", "files_at"}
# Where a run-command task's synced files are. Absent: under this runner's own prefix, at
# PREFIX/sync/files/<sha256>, as modelpnt stored them before. "bucket": at sync/files/<sha256>
# at the top of the bucket, one copy shared by every exec host the bucket serves, so a second
# host with the same tree is sent nothing but the tree's list. A runner older than this field
# refuses a manifest that has it ("unknown manifest field"), rather than look in the wrong place.
FILES_AT_BUCKET = "bucket"
# Cargo keeps these four profiles in a directory with a different name.
PROFILE_DIR = {"dev": "debug", "test": "debug", "release": "release", "bench": "release"}


class Refusal(Exception):
    """The task will not be run. The message is the reason published in result.json."""


class StorageError(Exception):
    """A storage call failed. The message holds an operation and a status code, never a body."""


def log(message):
    print(message, file=sys.stderr, flush=True)


def stamp(seconds):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


# ---------------------------------------------------------------- manifest

def _is_int(value):
    return type(value) is int


def _names(params, key, required=False):
    value = params.get(key)
    if value is None:
        if required:
            raise Refusal(f"param {key} is required")
        return []
    if (not isinstance(value, list) or len(value) > 64 or len(set(map(str, value))) != len(value)
            or not all(isinstance(x, str) and NAME.fullmatch(x) for x in value)):
        raise Refusal(f"param {key} must be a list of unique names")
    if required and not value:
        raise Refusal(f"param {key} must not be empty")
    return list(value)


def validate_params(recipe, params):
    """Return the normalised params of a known recipe, or raise Refusal."""
    if recipe not in RECIPES:
        raise Refusal(f"unknown recipe {str(recipe)[:64]!r}" if isinstance(recipe, str)
                      else "recipe must be a string")
    if not isinstance(params, dict):
        raise Refusal("params must be an object")
    unknown = sorted(set(params) - RECIPES[recipe])
    if unknown:
        raise Refusal(f"unknown param {unknown[0][:64]!r} for {recipe}")
    if recipe == "render-glb":
        return validate_render(params)
    if recipe == "decimate-glb":
        return validate_decimate(params)
    if recipe == COMMAND_RECIPE:
        return validate_command(params)
    # A null optional param means "not given": typed submitters often write absent fields that way.
    clean = {"packages": _names(params, "packages", required=True),
             "features": _names(params, "features")}
    jobs = params.get("jobs")
    if jobs is not None and not (_is_int(jobs) and 0 <= jobs <= 256):
        raise Refusal("param jobs must be an integer from 0 to 256")
    clean["jobs"] = jobs or 0
    binary = params.get("bin")
    if binary is not None and not (isinstance(binary, str) and NAME.fullmatch(binary)):
        raise Refusal("param bin must be a name")
    clean["bin"] = binary
    profile = params.get("profile")
    if profile is not None and not (isinstance(profile, str) and PROFILE.fullmatch(profile)):
        raise Refusal("param profile must be dev, release or a profile name")
    clean["profile"] = profile
    target = params.get("target")
    if target == RESERVED_TARGET:
        raise Refusal(f"target {RESERVED_TARGET} is reserved: the owner has not accepted the "
                      "Microsoft SDK licence terms; use x86_64-pc-windows-gnu")
    if target is not None and target not in TARGETS:
        raise Refusal("param target must be one of " + ", ".join(TARGETS))
    clean["target"] = target or TARGETS[0]
    args = params.get("test_args")
    if args is None:
        args = []
    if (not isinstance(args, list) or len(args) > 32
            or not all(isinstance(x, str) and TEST_ARG.fullmatch(x) for x in args)):
        raise Refusal("param test_args must be a list of plain test arguments")
    clean["test_args"] = list(args)
    return clean


def safe_relative(path):
    """A relative path inside the tree: plain parts, forward slashes, no `..`."""
    return (isinstance(path, str) and 0 < len(path) <= 400 and not path.startswith("/")
            and "\\" not in path and ":" not in path
            and not any(ord(c) < 32 or ord(c) == 127 for c in path)
            and all(part not in ("", ".", "..") for part in path.split("/")))


def host_platform():
    """`<system>-<machine>`, such as linux-x86_64: where a run's outputs were made."""
    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    return f"{platform.system().lower()}-{machine}"


def validate_command(params):
    """run-command's params: the command as a list of words (no shell), output folders and
    the platform the run must happen on."""
    command = params.get("command")
    if (not isinstance(command, list) or not 1 <= len(command) <= MAX_ARGS
            or not all(isinstance(w, str) and 0 < len(w) <= MAX_ARG_CHARS
                       and not any(ord(c) < 32 or ord(c) == 127 for c in w) for w in command)
            or command[0].startswith("-") or "=" in command[0]):
        raise Refusal(f"param command must be a program and its arguments, 1 to {MAX_ARGS} words")
    wanted = params.get("platform")
    if wanted is not None and (not isinstance(wanted, str) or len(wanted) > 40
                               or not re.fullmatch(r"[a-z0-9_]+-[a-z0-9_-]+", wanted)):
        raise Refusal("param platform must be a system and a machine, such as linux-x86_64")
    outputs = params.get("outputs")
    if outputs is None:
        outputs = []
    if (not isinstance(outputs, list) or len(outputs) > MAX_OUTPUTS
            or not all(safe_relative(o) for o in outputs)):
        raise Refusal(f"param outputs must be up to {MAX_OUTPUTS} relative folders")
    checked = {"command": list(command), "outputs": list(outputs)}
    if wanted is not None:
        checked["platform"] = wanted
    blender = params.get("blender")
    if blender is not None:
        if blender not in BLENDER_VERSIONS:
            raise Refusal("param blender must be a Blender version this runner knows: "
                          + ", ".join(sorted(BLENDER_VERSIONS)))
        checked["blender"] = blender
    return checked


def parse_tree(data, digest):
    """The tree modelpnt synced: [(parts, path, sha256, bytes, executable)], every entry checked."""
    if len(data) > MAX_TREE_BYTES:
        raise Refusal("the synced tree's list is too large")
    if hashlib.sha256(data).hexdigest() != digest:
        raise Refusal("the synced tree does not match source_sha256")
    try:
        files = json.loads(data.decode("utf-8")).get("files")
    except (UnicodeDecodeError, ValueError, AttributeError, RecursionError):
        raise Refusal("the synced tree is not valid JSON") from None
    if not isinstance(files, list) or len(files) > MAX_TREE_FILES:
        raise Refusal("the synced tree lists too many files")
    entries, seen, folders = [], set(), set()
    for item in files:
        if not (isinstance(item, list) and len(item) == 4 and safe_relative(item[0])
                and isinstance(item[1], str) and SHA256.fullmatch(item[1])
                and _is_int(item[2]) and item[2] >= 0 and isinstance(item[3], bool)):
            raise Refusal("the synced tree has an entry that is not a safe file")
        parts = item[0].split("/")
        if item[0] in seen:
            raise Refusal("the synced tree names a file twice")
        seen.add(item[0])
        folders.update("/".join(parts[:i]) for i in range(1, len(parts)))
        entries.append((parts, item[0], item[1], item[2], item[3]))
    if seen & folders:
        raise Refusal("the synced tree names one path as both a file and a folder")
    return entries


def validate_render(params):
    """render-glb's params: three bounded whole numbers and one flag, each with a default."""
    clean = {}
    for key, (low, high, default) in RENDER_RANGES.items():
        value = params.get(key)
        if value is not None and not (_is_int(value) and low <= value <= high):
            raise Refusal(f"param {key} must be an integer from {low} to {high}")
        clean[key] = default if value is None else value
    wireframe = params.get("wireframe")
    if wireframe is not None and not isinstance(wireframe, bool):
        raise Refusal("param wireframe must be true or false")
    clean["wireframe"] = bool(wireframe)
    return clean


def validate_decimate(params):
    """decimate-glb's params: one bounded whole-number target, `faces` or `percent`."""
    clean = {}
    for key, (low, high) in DECIMATE_RANGES.items():
        value = params.get(key)
        if value is None:
            continue
        if not (_is_int(value) and low <= value <= high):
            raise Refusal(f"param {key} must be an integer from {low} to {high}")
        clean[key] = value
    if len(clean) != 1:
        raise Refusal("decimate-glb takes exactly one of the params faces and percent")
    return clean


def decimate_argv(blender, script, source, out_dir, name, params):
    """Blender's whole command line for one file, built as `render_argv` builds its own."""
    (mode, value), = params.items()
    return [str(blender), "-b", "--factory-startup", "-noaudio", "--python-exit-code", "3",
            "--python", str(script), "--", str(source), str(out_dir), name, mode, str(value)]


def render_argv(blender, script, source, out_dir, name, params):
    """Blender's whole command line for one file. Nothing in it comes from the snapshot:
    the file is copied in as `source` first and `name` is made by `artifact_stems`."""
    return [str(blender), "-b", "--factory-startup", "-noaudio", "--python-exit-code", "3",
            "--python", str(script), "--", str(source), str(out_dir), name,
            str(params["views"]), str(params["size"]), str(params["samples"]),
            "1" if params["wireframe"] else "0"]


def find_glbs(src):
    """Every regular .glb file under the source tree, as sorted relative paths."""
    found = sorted(path.relative_to(src).as_posix() for path in src.rglob("*")
                   if path.suffix.lower() == ".glb" and path.is_file() and not path.is_symlink())
    if not found:
        raise Refusal("the snapshot holds no .glb file")
    if len(found) > MAX_GLB_FILES:
        raise Refusal(f"the snapshot holds more than {MAX_GLB_FILES} .glb files")
    return found


def artifact_stems(relatives):
    """A plain, distinct artifact stem for each file: its path without the extension, with
    anything but letters, digits, `_` and `-` turned into `-`."""
    stems, taken = [], set()
    for relative in relatives:
        stem = re.sub(r"[^A-Za-z0-9_-]+", "-", relative[:-4]).strip("-")[:60] or "model"
        if not re.match(r"[A-Za-z0-9_]", stem):
            stem = "m" + stem
        candidate, number = stem, 2
        while candidate.lower() in taken:
            candidate, number = f"{stem}-{number}", number + 1
        taken.add(candidate.lower())
        stems.append(candidate)
    return stems


class RenderSetupError(Exception):
    """Blender or its script could not be made ready. The task fails; the reason goes in its log."""


def seal(root):
    """Leave `root` readable and runnable by every user and writable by its owner only.

    The runner installs Blender; a command, which runs as another user, may run it but must
    never change what a later command or render runs. The runner's umask on an exec host lets
    its group write, so the modes are set here rather than trusted. Links are left as they are.
    """
    for folder, _, files in os.walk(root):
        os.chmod(folder, 0o755)
        for name in files:
            path = os.path.join(folder, name)
            if not os.path.islink(path):
                os.chmod(path, os.lstat(path).st_mode & 0o755)


def ensure_blender(home, fetch, unpack, note, version=BLENDER_DEFAULT):
    """A pinned Blender's executable, fetched, checked and unpacked on its first use only.

    The archive is unpacked into a staging folder and moved into place only once it is whole
    and sealed, then marked done: a wrong SHA-256, a failed download or a failed unpack leaves
    no folder, no marker and no archive behind, and the next use starts again.
    """
    pin = BLENDER_VERSIONS.get(version)
    if pin is None:
        raise RenderSetupError(f"Blender {version} is not a version this runner knows")
    folder = home / blender_folder(version)
    binary = folder / "blender"
    marker = home / f".blender-{version}.ok"
    if marker.is_file() and binary.is_file():
        return binary
    home.mkdir(parents=True, exist_ok=True)
    os.chmod(home, 0o755)
    archive = home / f".{blender_folder(version)}.tar.xz.part"
    staging = home / f".staging-{version}"
    try:
        for url in blender_urls(version):
            host = urllib.parse.urlsplit(url).hostname
            note(f"fetching Blender {version} from {host}")
            if fetch(url, archive) and file_sha256(archive) == pin:
                break
            note(f"{host} did not give the pinned archive")
        else:
            raise RenderSetupError(f"Blender {version} could not be fetched with its pinned SHA-256")
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(mode=0o700)
        unpack(archive, staging)
        unpacked = staging / folder.name
        if not (unpacked / "blender").is_file():
            raise RenderSetupError("the Blender archive did not hold the expected executable")
        seal(unpacked)
        shutil.rmtree(folder, ignore_errors=True)
        os.replace(unpacked, folder)
        marker.write_text(pin + "\n", encoding="utf-8")
        os.chmod(marker, 0o644)
    finally:
        archive.unlink(missing_ok=True)
        shutil.rmtree(staging, ignore_errors=True)
    return binary


def parse_manifest(data, task_id):
    """Check every field of a manifest. `task_id` is the one in the object name."""
    if len(data) > MAX_MANIFEST:
        raise Refusal("manifest is too large")
    try:
        obj = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise Refusal("manifest is not valid JSON") from None
    if not isinstance(obj, dict):
        raise Refusal("manifest must be an object")
    unknown = sorted(set(obj) - MANIFEST_KEYS)
    if unknown:
        raise Refusal(f"unknown manifest field {unknown[0][:64]!r}")
    if not _is_int(obj.get("protocol")) or obj["protocol"] != PROTOCOL:
        raise Refusal(f"protocol must be {PROTOCOL}")
    if obj.get("task_id") != task_id:
        raise Refusal("task_id does not match the queue object name")
    workspace = obj.get("workspace")
    if not isinstance(workspace, str) or not WORKSPACE.fullmatch(workspace):
        raise Refusal("workspace name is not valid")
    digest = obj.get("source_sha256")
    if not isinstance(digest, str) or not SHA256.fullmatch(digest):
        raise Refusal("source_sha256 must be 64 lowercase hex digits")
    timeout = obj.get("timeout_s")
    if not _is_int(timeout) or not 1 <= timeout <= MAX_TIMEOUT_S:
        raise Refusal(f"timeout_s must be an integer from 1 to {MAX_TIMEOUT_S}")
    params = validate_params(obj.get("recipe"), obj.get("params"))
    files_at = obj.get("files_at")
    if files_at is not None and files_at != FILES_AT_BUCKET:
        raise Refusal(f"files_at must be {FILES_AT_BUCKET!r} when given")
    return {"task_id": task_id, "workspace": workspace, "recipe": obj["recipe"],
            "source_sha256": digest, "timeout_s": timeout, "params": params, "files_at": files_at}


def build_argv(recipe, params):
    """The whole command line of a recipe. Values are joined to their flag with `=`."""
    argv = ["cargo", SUBCOMMAND[recipe], "--locked"]
    argv += [f"--package={name}" for name in params["packages"]]
    if recipe == "rust-build":
        if params["bin"]:
            argv.append(f"--bin={params['bin']}")
        argv.append(f"--target={params['target']}")
    if recipe == "rust-clippy":
        argv.append("--all-targets")
    if recipe == "rust-test":
        # Every suite runs: one failing crate must not hide the results of the others.
        argv.append("--no-fail-fast")
    if recipe != "rust-clippy" and params["profile"]:
        argv.append(f"--profile={params['profile']}")
    if params["features"]:
        argv.append("--features=" + ",".join(params["features"]))
    if params["jobs"]:
        argv.append(f"--jobs={params['jobs']}")
    if recipe == "rust-clippy":
        argv += ["--", "-D", "warnings"]
    elif recipe == "rust-test" and params["test_args"]:
        argv += ["--"] + params["test_args"]
    return argv


def binary_candidates(params):
    """(artifact name, path under the target directory, must exist) for a rust-build."""
    suffix = ".exe" if params["target"] == "x86_64-pc-windows-gnu" else ""
    profile = params["profile"] or "dev"
    folder = f"{params['target']}/{PROFILE_DIR.get(profile, profile)}"
    if params["bin"]:
        return [(params["bin"] + suffix, f"{folder}/{params['bin']}{suffix}", True)]
    # Without `bin`, a package's default binary carries the package name. Libraries have none.
    return [(name + suffix, f"{folder}/{name}{suffix}", False) for name in params["packages"]]


# ---------------------------------------------------------------- source snapshot

def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_parts(name):
    if (not name or name.startswith("/") or "\\" in name or ":" in name or "\0" in name):
        raise Refusal("source snapshot has an unsafe path")
    parts = [part for part in name.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise Refusal("source snapshot has an unsafe path")
    return parts


def unpack_snapshot(archive, dest):
    """Unpack a gzip tar of plain files and folders into the empty folder `dest`.

    Every member is checked before anything is written. Links and device nodes are refused
    rather than skipped: a snapshot holding one was not made by modelpnt.
    """
    try:
        with tarfile.open(archive, "r:gz") as tar:
            members = []
            total = 0
            for member in tar:
                if len(members) >= MAX_MEMBERS:
                    raise Refusal("source snapshot has too many files")
                parts = _safe_parts(member.name)
                if not (member.isreg() or member.isdir()):
                    raise Refusal("source snapshot holds a link or a special file")
                total += member.size if member.isreg() else 0
                if total > MAX_UNPACKED:
                    raise Refusal("source snapshot is too large when unpacked")
                members.append((member, parts))
            for member, parts in members:
                path = dest.joinpath(*parts)
                if member.isdir():
                    path.mkdir(parents=True, exist_ok=True)
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, open(path, "wb") as out:
                    shutil.copyfileobj(source, out)
                os.chmod(path, 0o755 if member.mode & 0o100 else 0o644)
    except (tarfile.TarError, EOFError, gzip.BadGzipFile, zlib.error):
        raise Refusal("source snapshot is not a readable gzip tar") from None


def sync_tree(fresh, dest):
    """Make `dest` hold exactly the files of `fresh`, touching only what differs.

    Cargo decides what to rebuild from the times of sources and of the folders its build
    scripts watch. Replacing the whole tree makes all of it look new, so every workspace
    crate would be rebuilt by every task. Here an unchanged file is left alone, a changed or
    new one is written, and a file the snapshot no longer has is deleted. Returns how many
    files were written and deleted.
    """
    dest.mkdir(parents=True, exist_ok=True)
    wanted = set()
    written = 0
    for path in sorted(fresh.rglob("*")):
        relative = path.relative_to(fresh)
        target = dest / relative
        if path.is_dir():
            if target.is_symlink() or (target.exists() and not target.is_dir()):
                target.unlink()
            target.mkdir(parents=True, exist_ok=True)
            wanted.add(relative)
            continue
        wanted.add(relative)
        same = (target.is_file() and not target.is_symlink()
                and target.stat().st_size == path.stat().st_size
                and file_sha256(target) == file_sha256(path))
        if same:
            continue
        # A changed file is overwritten, not deleted and remade: removing an entry would
        # change the folder's own time, and build scripts watch folders.
        if target.is_symlink():
            target.unlink()
        elif target.is_dir():
            shutil.rmtree(target)
        shutil.copyfile(path, target)
        os.chmod(target, 0o755 if path.stat().st_mode & 0o100 else 0o644)
        written += 1
    deleted = 0
    # Deepest first, so a folder is empty by the time it is reached.
    for path in sorted(dest.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        if path.relative_to(dest) in wanted:
            continue
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)
            deleted += 1
    return written, deleted


# ---------------------------------------------------------------- cargo test output

_SUITE = re.compile(r"^\s*(Running|Doc-tests) (.+)$")
_OUTCOME = re.compile(r"^test (.+?) \.\.\. (FAILED|failed)\b")
_TOTALS = re.compile(r"^test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored;")


def summarize_tests(text):
    """Totals over every test binary and doc-test run in a `cargo test` log."""
    summary = {"suites": 0, "passed": 0, "failed": 0, "ignored": 0, "failures": []}
    suite = ""
    for line in text.splitlines():
        found = _SUITE.match(line)
        if found:
            suite = found.group(2).split(" (")[0].strip()
            continue
        found = _OUTCOME.match(line)
        if found:
            name = found.group(1).split(" - should panic")[0]
            entry = f"{suite}: {name}" if suite else name
            if entry not in summary["failures"]:
                summary["failures"].append(entry)
            continue
        found = _TOTALS.match(line)
        if found:
            summary["suites"] += 1
            for key, count in zip(("passed", "failed", "ignored"), found.groups()):
                summary[key] += int(count)
    return summary


def tool_version(output):
    found = re.search(r"\b(\d+\.\d+\.\d+[0-9A-Za-z.+-]*)", output or "")
    return found.group(1) if found else None


def sccache_counts(output):
    """(hits, misses) from `sccache --show-stats --stats-format=json`; zeros if unreadable."""
    def total(node):
        if isinstance(node, dict):
            node = node.get("counts", node)
            return sum(v for v in node.values() if _is_int(v)) if isinstance(node, dict) else 0
        return node if _is_int(node) else 0
    try:
        stats = json.loads(output)["stats"]
        return total(stats.get("cache_hits")), total(stats.get("cache_misses"))
    except (ValueError, KeyError, TypeError, AttributeError):
        return 0, 0


# ---------------------------------------------------------------- the runner

class Config:
    def __init__(self, bucket, worker, prefix="mp", idle_shutdown_s=900, work_dir="/work",
                 profile=None):
        if not isinstance(bucket, str) or not BUCKET.fullmatch(bucket):
            raise ValueError("mp-bucket is missing or not a bucket name")
        if not isinstance(worker, str) or not WORKER.fullmatch(worker):
            raise ValueError("mp-worker is missing or not a worker name")
        prefix = (prefix or "mp").strip("/")
        if not PREFIX.fullmatch(prefix) or ".." in prefix or "//" in prefix:
            raise ValueError("mp-prefix is not valid")
        idle = int(idle_shutdown_s)
        if idle < 0:
            raise ValueError("mp-idle-shutdown-s must not be negative")
        self.bucket, self.worker, self.prefix = bucket, worker, prefix
        self.idle_shutdown_s = idle      # 0 keeps the VM running
        self.work_dir = Path(work_dir)
        self.exec_host = profile == EXEC_PROFILE


class Runner:
    """One task at a time. `tick` is one pass of the loop, so tests can step it."""

    def __init__(self, config, storage, launcher, clock, host):
        self.config, self.storage, self.launcher = config, storage, launcher
        self.clock, self.host = clock, host
        self.work = config.work_dir
        self.tmp = self.work / "_tmp"
        self.current = None
        self.idle_since = clock.now()
        self.command_user_ready = False  # seen only when a command is about to run
        self.next_heartbeat = 0.0
        self.next_runner_check = 0.0
        self.stopping = False

    # Shared folders start with "_", which no workspace name can, so they never collide.
    def cargo_home(self):
        return self.work / "_cargo"

    def key(self, *parts):
        return "/".join((self.config.prefix,) + parts)

    def file_key(self, task, sha):
        """Where a synced or output file is stored by its hash: shared at the top of the bucket
        when the manifest says so, else under this runner's prefix."""
        if task.get("files_at") == FILES_AT_BUCKET:
            return "/".join(("sync", "files", sha))
        return self.key("sync", "files", sha)

    def put_json(self, key, value):
        data = json.dumps(value, indent=1, sort_keys=True).encode() + b"\n"
        self.storage.put(key, data, "application/json")

    def soft(self, call, *args):
        """Run a storage call whose failure must not end a running task."""
        try:
            return call(*args)
        except StorageError as error:
            log(f"runner: {error}")
            return None

    # ------------------------------------------------------------ heartbeat

    def heartbeat(self, force=False):
        now = self.clock.now()
        if not force and now < self.next_heartbeat:
            return
        self.next_heartbeat = now + HEARTBEAT_S
        state = "stopping" if self.stopping else "running" if self.current else "idle"
        self.soft(self.put_json, self.key("workers", self.config.worker, "heartbeat.json"), {
            "protocol": PROTOCOL, "worker": self.config.worker, "updated_at": stamp(now),
            "state": state, "task_id": self.current,
            "idle_since": None if self.current else stamp(self.idle_since),
            "runner_version": RUNNER_VERSION,
            "recipes": sorted(r for r in RECIPES if r != COMMAND_RECIPE or self.config.exec_host),
            "blender_versions": sorted(BLENDER_VERSIONS),
            "machine_type": self.host.machine_type(), "vcpus": self.host.vcpus(),
            "disk_free_gb": self.host.disk_free_gb(self.work)})

    # ------------------------------------------------------------ loop

    def run_forever(self):
        self.soft(self.mark_interrupted)
        self.idle_since = self.clock.now()
        while not self.tick():
            pass

    def tick(self):
        """Run one task or wait one poll. True once the VM has been told to power off."""
        self.heartbeat()
        try:
            claimed = self.claim_next()
        except StorageError as error:
            # A queue that cannot be read is not work: the idle clock keeps running.
            log(f"runner: {error}")
            claimed = None
        if claimed:
            task_id, data = claimed
            self.current = task_id
            self.heartbeat(force=True)
            try:
                self.run_task(task_id, data)
            except StorageError as error:
                log(f"runner: task {task_id} lost to storage: {error}")
            finally:
                self.current = None
                self.idle_since = self.clock.now()
                self.heartbeat(force=True)
            return False
        idle = self.config.idle_shutdown_s
        quiet = self.clock.now() - self.idle_since
        if idle and quiet >= idle:
            self.stopping = True
            self.heartbeat(force=True)
            log("runner: idle period over, powering off")
            self.host.shutdown()
            return True
        if idle and self.runner_replaced():
            # A new runner is fetched only at boot. Between tasks, and only then, the host
            # powers off as it would when idle, and takes the new runner at its next start.
            self.stopping = True
            self.heartbeat(force=True)
            log("runner: the metadata pins another runner, powering off between tasks to take it")
            self.host.shutdown()
            return True
        hot = self.config.exec_host and quiet < HOT_FOR_S
        self.clock.sleep(HOT_POLL_S if hot else POLL_S)
        return False

    def runner_replaced(self):
        """Whether the metadata now pins a runner other than this one, looked at once a minute.
        Nothing pinned, or a pin or hash that cannot be read, is not a replacement."""
        now = self.clock.now()
        if now < self.next_runner_check:
            return False
        self.next_runner_check = now + RUNNER_CHECK_S
        pin, own = self.host.runner_pin(), self.host.runner_sha256()
        return bool(pin and own) and SHA256.fullmatch(pin) is not None and pin != own

    def task_ids(self, folder):
        base = self.key(folder, self.config.worker) + "/"
        found = []
        for name in self.storage.list(base):
            leaf = name[len(base):]
            if leaf.endswith(".json") and TASK_ID.fullmatch(leaf[:-5]):
                found.append(leaf[:-5])
            else:
                log("runner: ignoring an object that is not a task manifest")
        return found

    def claim_next(self):
        """Claim the oldest waiting manifest. Returns (task_id, manifest bytes) or None."""
        waiting = []
        for task_id in self.task_ids("queue"):
            data = self.storage.get(self.key("queue", self.config.worker, task_id + ".json"))
            if data is None:
                continue
            when = ""           # an unreadable manifest sorts first and is refused at once
            try:
                value = json.loads(data.decode("utf-8")).get("submitted_at")
                if isinstance(value, str) and TIMESTAMP.fullmatch(value):
                    when = value
            except (UnicodeDecodeError, ValueError, AttributeError, RecursionError):
                pass
            waiting.append((when, task_id))
        for _, task_id in sorted(waiting):
            source = self.key("queue", self.config.worker, task_id + ".json")
            dest = self.key("claimed", self.config.worker, task_id + ".json")
            if not self.storage.copy(source, dest, if_generation_match=0):
                continue        # already claimed: skip it, as the protocol says
            self.storage.delete(source)
            # Use the bytes that were claimed, not the ones read before the claim.
            data = self.storage.get(dest)
            if data is not None:
                return task_id, data
        return None

    def mark_interrupted(self):
        """A claimed manifest with no result means the VM stopped mid-task. It is not rerun."""
        for task_id in self.task_ids("claimed"):
            if self.storage.exists(self.key("tasks", task_id, "result.json")):
                continue
            now = self.clock.now()
            task = {"task_id": task_id, "recipe": None, "source_sha256": None, "raw_params": None}
            started = None
            try:
                data = self.storage.get(self.key("claimed", self.config.worker, task_id + ".json"))
                manifest = json.loads(data.decode("utf-8"))
                task.update(recipe=manifest.get("recipe"), raw_params=manifest.get("params"),
                            source_sha256=manifest.get("source_sha256"))
                status = json.loads(self.storage.get(self.key("tasks", task_id, "status.json")))
                if status.get("state") == "running":
                    started = status.get("started_at")
            except (AttributeError, UnicodeDecodeError, ValueError, TypeError):
                pass
            started = started if isinstance(started, str) else stamp(now)
            log(f"runner: marking {task_id} interrupted")
            self.publish(task, "interrupted", None, started, now, None)

    # ------------------------------------------------------------ one task

    def status(self, task_id, state, step, started, log_bytes):
        self.put_json(self.key("tasks", task_id, "status.json"), {
            "protocol": PROTOCOL, "task_id": task_id, "state": state,
            "worker": self.config.worker, "step": step, "started_at": started,
            "updated_at": stamp(self.clock.now()), "log_bytes": log_bytes})

    def publish(self, task, state, exit_code, started, finished, duration, *, toolchain=None,
                cache=None, artifacts=(), refusal=None, log_bytes=0):
        """result.json, then the final status.json. Nothing is written for a task after this."""
        task_id = task["task_id"]
        self.put_json(self.key("tasks", task_id, "result.json"), {
            "protocol": PROTOCOL, "task_id": task_id, "state": state, "exit_code": exit_code,
            "worker": self.config.worker, "machine_type": self.host.machine_type(),
            "source_sha256": task.get("source_sha256"), "recipe": task.get("recipe"),
            "params": task.get("raw_params"), "started_at": started,
            "finished_at": stamp(finished), "duration_s": duration,
            "toolchain": toolchain or {"rustc": None, "cargo": None},
            "cache": cache or {"target_dir_warm": False, "sccache_hits": 0, "sccache_misses": 0},
            "artifacts": list(artifacts), "refusal": refusal})
        self.status(task_id, state, "done", started, log_bytes)

    def upload_log(self, task_id, path):
        size = path.stat().st_size if path.exists() else 0
        data = b""
        if size:
            with open(path, "rb") as handle:
                if size > MAX_LOG_UPLOAD:
                    handle.seek(size - MAX_LOG_UPLOAD)
                    data = b"[runner] earlier output is not shown\n"
                data += handle.read()
        self.storage.put(self.key("tasks", task_id, "log.txt"), data, "text/plain; charset=utf-8")
        return size

    def note(self, path, message):
        with open(path, "ab") as handle:
            handle.write(f"[runner] {message}\n".encode())

    def child_env(self, workspace, sccache):
        """The whole environment of a recipe. Nothing is inherited from the runner."""
        home = self.cargo_home()
        env = {"PATH": f"{home / 'bin'}{os.pathsep}/usr/local/bin{os.pathsep}/usr/bin{os.pathsep}/bin",
               "HOME": os.environ.get("HOME", str(self.work)), "LANG": "C.UTF-8",
               "CARGO_HOME": str(home), "RUSTUP_HOME": str(self.work / "_rustup"),
               "CARGO_TARGET_DIR": str(self.work / workspace / "target"),
               "CARGO_TERM_COLOR": "never", "TMPDIR": str(self.tmp)}
        if sccache:
            env["RUSTC_WRAPPER"] = sccache
            env["SCCACHE_DIR"] = str(self.work / "_sccache")
        return env

    def fetch_source(self, task, src):
        """Download, verify and unpack the snapshot, replacing the workspace's source tree."""
        archive = self.tmp / (task["task_id"] + ".tar.gz")
        fresh = src.with_name("src.new")
        try:
            key = self.key("source", task["source_sha256"] + ".tar.gz")
            if not self.storage.download(key, archive):
                raise Refusal("source snapshot is not in the bucket")
            if file_sha256(archive) != task["source_sha256"]:
                raise Refusal("source snapshot does not match source_sha256")
            shutil.rmtree(fresh, ignore_errors=True)
            fresh.mkdir(parents=True)
            unpack_snapshot(archive, fresh)
            sync_tree(fresh, src)
        finally:
            archive.unlink(missing_ok=True)
            shutil.rmtree(fresh, ignore_errors=True)

    def run_task(self, task_id, data):
        began = self.clock.now()
        started = stamp(began)
        self.tmp.mkdir(parents=True, exist_ok=True)
        log_path = self.tmp / (task_id + ".log")
        log_path.write_bytes(b"")
        task = {"task_id": task_id, "recipe": None, "source_sha256": None, "raw_params": None}
        outcome = {"state": "failed", "exit_code": None}
        extra = {}
        try:
            try:
                raw = json.loads(data.decode("utf-8"))
                if isinstance(raw, dict):
                    # Echoed in result.json only when they are plain strings or an object.
                    task["recipe"] = raw["recipe"] if isinstance(raw.get("recipe"), str) else None
                    task["raw_params"] = raw["params"] if isinstance(raw.get("params"), dict) else None
                    digest = raw.get("source_sha256")
                    task["source_sha256"] = digest if isinstance(digest, str) else None
            except (UnicodeDecodeError, ValueError, RecursionError):
                pass
            try:
                manifest = parse_manifest(data, task_id)
                if manifest["recipe"] == COMMAND_RECIPE:
                    if not self.config.exec_host:
                        raise Refusal("run-command runs only on a VM provisioned as an exec host")
                    wanted, here = manifest["params"].get("platform"), self.host.platform()
                    if wanted is not None and wanted != here:
                        raise Refusal(f"this host is {here}, and the run asked for {wanted}")
                    self.command_ready(log_path)
                    self.status(task_id, "running", "sync tree", started, 0)
                    src = self.work / manifest["workspace"] / "tree"
                    self.host.reclaim(src)
                    written, deleted = self.apply_tree(manifest, src)
                    self.host.reclaim(src)
                    self.note(log_path, f"synced tree: {written} files written, {deleted} deleted")
                else:
                    self.status(task_id, "running", "fetch source", started, 0)
                    src = self.work / manifest["workspace"] / "src"
                    self.fetch_source(manifest, src)
                outcome, extra = self.execute(manifest, src, log_path, started)
            except Refusal as refusal:
                log(f"runner: refused {task_id}: {refusal}")
                self.note(log_path, f"refused: {refusal}")
                outcome = {"state": "refused", "exit_code": None}
                extra = {"refusal": str(refusal)}
            except StorageError:
                raise
            except Exception as error:      # the task must still end with a result
                log(f"runner: {task_id} failed inside the runner: {type(error).__name__}")
                self.note(log_path, f"runner error: {type(error).__name__}")
            size = self.upload_log(task_id, log_path)
            finished = self.clock.now()
            self.publish(task, outcome["state"], outcome["exit_code"], started, finished,
                         round(finished - began, 1), log_bytes=size, **extra)
            log(f"runner: {task_id} {outcome['state']}")
        finally:
            log_path.unlink(missing_ok=True)

    def supervise(self, process, task_id, step, started, log_path, deadline):
        """Wait for one recipe process while keeping status, log and heartbeat fresh.

        Returns (state, exit_code). State is None when the process ended by itself, else
        `timed_out` or `cancelled`, after the process has been stopped.
        """
        cancel_key = self.key("tasks", task_id, "cancel")
        now = self.clock.now()
        next_cancel, next_log = now + CANCEL_S, now + LOG_S
        while True:
            exit_code = process.poll()
            now = self.clock.now()
            if exit_code is not None:
                return None, exit_code
            if now >= deadline:
                process.terminate()
                self.note(log_path, f"stopped after timeout_s={self.timeout_s}")
                return "timed_out", None
            if now >= next_cancel and self.soft(self.storage.exists, cancel_key):
                process.terminate()
                self.note(log_path, "stopped by a cancel request")
                return "cancelled", None
            if now >= next_cancel:
                next_cancel = now + CANCEL_S
            if now >= next_log:
                next_log = now + LOG_S
                size = self.soft(self.upload_log, task_id, log_path) or 0
                self.soft(self.status, task_id, "running", step, started, size)
            self.heartbeat()
            self.clock.sleep(TICK_S)

    def execute(self, manifest, src, log_path, started):
        self.timeout_s = manifest["timeout_s"]
        if manifest["recipe"] == COMMAND_RECIPE:
            return self.execute_command(manifest, src, log_path, started)
        if manifest["recipe"] in GLB_SCRIPTS:
            return self.execute_glb(manifest, src, log_path, started)
        task_id, recipe, params = manifest["task_id"], manifest["recipe"], manifest["params"]
        target_dir = self.work / manifest["workspace"] / "target"
        warm = target_dir.is_dir() and any(target_dir.iterdir())
        target_dir.mkdir(parents=True, exist_ok=True)
        sccache = self.host.sccache_path()
        env = self.child_env(manifest["workspace"], sccache)
        toolchain = {name: tool_version(self.launcher.capture([name, "--version"], src, env)[1])
                     for name in ("rustc", "cargo")}
        if sccache:
            self.launcher.capture([sccache, "--zero-stats"], src, env)
        argv = build_argv(recipe, params)
        step = " ".join(argv[:2])
        cancel_key = self.key("tasks", task_id, "cancel")
        state, exit_code = None, None
        if self.storage.exists(cancel_key):
            state = "cancelled"
            self.note(log_path, "cancelled before the recipe started")
        else:
            self.status(task_id, "running", step, started, 0)
            process = self.launcher.start(argv, src, env, log_path)
            deadline = self.clock.now() + manifest["timeout_s"]
            state, exit_code = self.supervise(process, task_id, step, started, log_path, deadline)
            if state is None:
                state = "passed" if exit_code == 0 else "failed"
        artifacts = []
        if state in ("passed", "failed") and recipe == "rust-test":
            text = log_path.read_text(encoding="utf-8", errors="replace")
            summary = dict(summarize_tests(text), protocol=PROTOCOL, task_id=task_id)
            report = self.tmp / (task_id + ".tests.json")
            report.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            try:
                artifacts.append(self.upload_artifact(task_id, "tests.json", report))
            finally:
                report.unlink(missing_ok=True)
        if state == "passed" and recipe == "rust-build":
            for name, relative, required in binary_candidates(params):
                path = target_dir / relative
                if path.is_file():
                    artifacts.append(self.upload_artifact(task_id, name, path))
                elif required:
                    state = "failed"
                    self.note(log_path, f"cargo passed but the binary {name} was not produced")
        hits, misses = 0, 0
        if sccache:
            stats = self.launcher.capture([sccache, "--show-stats", "--stats-format=json"], src, env)
            hits, misses = sccache_counts(stats[1])
        if state in ("cancelled", "timed_out"):
            exit_code = None
        return ({"state": state, "exit_code": exit_code},
                {"toolchain": toolchain, "artifacts": artifacts,
                 "cache": {"target_dir_warm": warm, "sccache_hits": hits, "sccache_misses": misses}})

    def upload_artifact(self, task_id, name, path):
        digest = file_sha256(path)
        self.storage.upload(self.key("tasks", task_id, "artifacts", name), path)
        return {"name": name, "sha256": digest, "bytes": path.stat().st_size}

    # ------------------------------------------------------------ run-command

    def tree_state(self, workspace):
        """What the last applied tree held, kept beside the tree, never inside it."""
        return self.work / workspace / ".mp-tree.json"

    def applied(self, workspace):
        try:
            state = json.loads(self.tree_state(workspace).read_text(encoding="utf-8"))
            return {path: tuple(value) for path, value in state["files"].items()}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def apply_tree(self, task, dest):
        """Make `dest` hold the synced tree, writing only the files that differ from the last tree
        applied and deleting only files that tree held and this one does not. Files a build made
        are left alone. A changed file is rewritten in place, with this VM's clock, so cargo sees
        it as new and its folder's own time does not move.

        A dirty mark is set while applying: after a crash every file is checked by hash once.
        """
        workspace, digest = task["workspace"], task["source_sha256"]
        data = self.storage.get(self.key("sync", "trees", digest + ".json"))
        if data is None:
            raise Refusal(f"{MISSING}: the tree itself")
        entries = parse_tree(data, digest)
        dest.mkdir(parents=True, exist_ok=True)
        dirty = self.work / workspace / ".mp-tree.dirty"
        before = self.applied(workspace)
        check_all = before is None or dirty.exists()
        before = before or {}
        dirty.touch()
        written = deleted = 0
        for parts, path, sha, size, executable in entries:
            target = dest.joinpath(*parts)
            self.no_link_on_the_way(dest, parts)
            plain = target.is_file() and not target.is_symlink()
            if plain and target.stat().st_size == size:
                if not check_all and before.get(path) == (sha, executable):
                    continue
                if check_all and file_sha256(target) == sha:
                    os.chmod(target, self.file_mode(executable))
                    continue
            fresh = self.tmp / (task["task_id"] + ".file")
            try:
                if not self.storage.download(self.file_key(task, sha), fresh):
                    raise Refusal(f"{MISSING}: {path[:200]}")
                if file_sha256(fresh) != sha:
                    raise Refusal(f"a synced file does not match its hash: {path[:200]}")
                if target.is_dir() and not target.is_symlink():
                    shutil.rmtree(target)
                elif target.is_symlink() or (target.exists() and not target.is_file()):
                    target.unlink()
                target.parent.mkdir(parents=True, exist_ok=True)
                with open(fresh, "rb") as source, open(target, "wb") as out:
                    shutil.copyfileobj(source, out, 1024 * 1024)
                os.chmod(target, self.file_mode(executable))
                written += 1
            finally:
                fresh.unlink(missing_ok=True)
        wanted = {path for _, path, _, _, _ in entries}
        for path in sorted(set(before) - wanted):
            target = dest.joinpath(*path.split("/"))
            if target.is_symlink() or target.is_file():
                target.unlink()
                deleted += 1
        files = {path: [sha, executable] for _, path, sha, _, executable in entries}
        self.tree_state(workspace).write_text(json.dumps({"tree": digest, "files": files}),
                                              encoding="utf-8")
        dirty.unlink(missing_ok=True)
        return written, deleted

    def file_mode(self, executable):
        """On an exec host the tree is shared with the command user's group, which may rewrite
        a file it holds, such as a lock file an asset build updates."""
        shared = 0o775 if executable else 0o664
        return shared if self.config.exec_host else shared & ~0o022

    @staticmethod
    def no_link_on_the_way(dest, parts):
        """A folder a build replaced by a link must not carry a synced file out of the tree."""
        here = dest
        for part in parts[:-1]:
            here = here / part
            if here.is_symlink():
                raise Refusal("a link on the host stands where the synced tree has a folder")

    @staticmethod
    def as_command_user(argv, env):
        """argv that runs `argv` as the command user with exactly `env`, through the one helper
        sudo lets the runner use for it. sudo clears the runner's environment and the helper
        starts the command with `env -i`, so nothing of the runner's reaches it."""
        return (["sudo", "-n", RUN_AS_COMMAND_USER]
                + [f"{key}={value}" for key, value in sorted(env.items())] + list(argv))

    def command_ready(self, log_path):
        """Fail closed: a command runs only after its user has been seen unable to reach the
        metadata server and able to look up a public name. Once seen, that holds for this runner;
        until then every command looks again, so a resolver slow at boot does not stick."""
        if self.command_user_ready:
            return
        probe = self.as_command_user(["python3", "-I", "-c", command_probe()], {"PATH": "/usr/bin:/bin"})
        code = self.launcher.capture(probe, self.work, None)[0]
        if code == PROBE_READY:
            self.command_user_ready = True
            return
        if code == PROBE_NO_DNS:
            raise Refusal(f"this host's command user cannot look up names (DNS: {PROBE_NAME} did not resolve "
                          f"within {PROBE_DNS_S} s), so no command runs: a build could fetch nothing. The "
                          "metadata server is also the VM's DNS resolver, and the firewall rule in the "
                          "startup script must let DNS through to it")
        raise Refusal("this host's command user can reach the metadata server, so no command runs: "
                      "the startup script did not finish setting the host up")

    def command_env(self, workspace, task_id, blender, named=False):
        """The command's whole environment: the cargo one with the command user's own home,
        cargo home and temporary folder, Blender on PATH, software Vulkan. A command that named
        its Blender version also gets that Blender's path in BLENDER."""
        env = self.child_env(workspace, None)
        own = self.work / "_cmd"
        env.update({"HOME": str(own / "home"), "CARGO_HOME": str(own / "cargo"), "TMPDIR": str(own / "tmp"),
                    # The rustup proxies stay the runner's, read-only to the command user.
                    "PATH": f"{self.cargo_home() / 'bin'}{os.pathsep}/usr/local/bin{os.pathsep}/usr/bin"
                            f"{os.pathsep}/bin"})
        if blender:
            env["PATH"] = f"{blender.parent}{os.pathsep}{env['PATH']}"
            if named:
                env["BLENDER"] = str(blender)
        env["VK_ICD_FILENAMES"] = LAVAPIPE_ICD
        env["MODELPNT_TASK_ID"] = task_id
        return env

    def clear_outputs(self, workspace, tree, outputs):
        """Files left in an output folder by an earlier run would come back as this run's, so
        they go first. A file the synced tree itself holds there is kept."""
        synced = set((self.applied(workspace) or {}).keys())
        for folder in outputs:
            base = tree.joinpath(*folder.split("/"))
            if base.is_symlink() or not base.is_dir():
                continue
            for path in sorted(base.rglob("*"), key=lambda item: len(item.parts), reverse=True):
                if path.relative_to(tree).as_posix() in synced:
                    continue
                if path.is_symlink() or path.is_file():
                    path.unlink()

    def collect_outputs(self, task, tree, outputs, log_path, blender=None):
        """Send the output folders' files, each stored once by its hash, and list them with
        where they were made: the platform and the Blender version the command had."""
        files, total, truncated = [], 0, False
        root = tree.resolve()
        for folder in outputs:
            base = tree.joinpath(*folder.split("/"))
            if base.is_symlink() or not base.is_dir():
                self.note(log_path, f"output folder {folder} was not made")
                continue
            for path in sorted(base.rglob("*")):
                if path.is_symlink() or not path.is_file() or root not in path.resolve().parents:
                    continue
                size = path.stat().st_size
                if len(files) >= MAX_OUTPUT_FILES or total + size > MAX_OUTPUT_BYTES:
                    truncated = True
                    break
                digest = file_sha256(path)
                key = self.file_key(task, digest)
                if not self.storage.exists(key):
                    self.storage.upload(key, path)
                files.append([path.relative_to(tree).as_posix(), digest, size])
                total += size
        if truncated:
            self.note(log_path, f"outputs cut at {len(files)} files: the rest stayed on the host")
        task_id = task["task_id"]
        listing = {"protocol": PROTOCOL, "task_id": task_id, "platform": self.host.platform(),
                   "blender": blender, "files": files, "truncated": truncated}
        if task.get("files_at"):
            listing["files_at"] = task["files_at"]
        report = self.tmp / (task_id + ".outputs.json")
        report.write_text(json.dumps(listing) + "\n", encoding="utf-8")
        try:
            return self.upload_artifact(task_id, "outputs.json", report)
        finally:
            report.unlink(missing_ok=True)

    def execute_command(self, manifest, tree, log_path, started):
        task_id, params = manifest["task_id"], manifest["params"]
        toolchain = {"rustc": None, "cargo": None, "blender": None, "platform": self.host.platform()}
        if self.storage.exists(self.key("tasks", task_id, "cancel")):
            self.note(log_path, "cancelled before the command started")
            return {"state": "cancelled", "exit_code": None}, {"toolchain": toolchain}
        # Blender is fetched once per version and kept; a command that does not use it is not
        # held up later. Without a version named, the default is offered if it can be had. A
        # version named is part of what the run makes, so without it the run is refused.
        # The runner fetches and installs it, as itself: the command user only ever runs it.
        named = params.get("blender")
        version = named or BLENDER_DEFAULT
        blender = None
        self.status(task_id, "running", "blender", started, 0)
        try:
            blender = self.host.blender(self.work / "_blender", lambda message: self.note(log_path, message),
                                        version)
        except RenderSetupError as error:
            if named:
                raise Refusal(f"Blender {named} could not be installed: {error}") from None
            self.note(log_path, f"Blender is not available: {error}")
        env = self.command_env(manifest["workspace"], task_id, blender, named is not None)
        for name in ("rustc", "cargo"):
            version_text = self.launcher.capture(self.as_command_user([name, "--version"], env), tree, None)[1]
            toolchain[name] = tool_version(version_text)
        if blender:
            toolchain["blender"] = version
            self.note(log_path, f"Blender {version} is on PATH")
        self.clear_outputs(manifest["workspace"], tree, params["outputs"])
        # cargo's target folder is written by the command user and kept warm between runs.
        self.host.share(self.work / manifest["workspace"] / "target")
        self.status(task_id, "running", "command", started, 0)
        try:
            process = self.launcher.start(self.as_command_user(params["command"], env), tree, None, log_path)
        except OSError:
            self.note(log_path, "the command's program could not be started")
            return {"state": "failed", "exit_code": None}, {"toolchain": toolchain}
        deadline = self.clock.now() + manifest["timeout_s"]
        try:
            state, exit_code = self.supervise(process, task_id, "command", started, log_path, deadline)
        finally:
            # Nothing the command started outlives it, and the runner owns the tree again.
            self.host.stop_command_user()
            self.host.reclaim(tree)
        if state is None:
            state = "passed" if exit_code == 0 else "failed"
        artifacts = []
        if params["outputs"]:
            artifacts.append(self.collect_outputs(manifest, tree, params["outputs"], log_path,
                                                  toolchain["blender"]))
        return {"state": state, "exit_code": exit_code}, {"toolchain": toolchain, "artifacts": artifacts}

    # ------------------------------------------------------------ render-glb, decimate-glb

    def render_env(self):
        """Blender's whole environment. Nothing is inherited from the runner."""
        return {"PATH": f"/usr/local/bin{os.pathsep}/usr/bin{os.pathsep}/bin",
                "HOME": os.environ.get("HOME", str(self.work)), "LANG": "C.UTF-8",
                "TMPDIR": str(self.tmp)}

    def glb_script(self, home, recipe):
        """A recipe's Blender script from beside runner.py in the bucket, checked against its pin."""
        name, pin = GLB_SCRIPTS[recipe]
        path = home / name
        home.mkdir(parents=True, exist_ok=True)
        if not self.storage.download(self.key("runner", name), path):
            raise RenderSetupError(f"{name} is not in the bucket beside runner.py")
        if file_sha256(path) != pin:
            path.unlink(missing_ok=True)
            raise RenderSetupError(f"{name} in the bucket does not match the runner's pin")
        return path

    def missing_libraries(self, blender, env):
        _, output = self.launcher.capture(["ldd", str(blender)], blender.parent, env)
        return sorted({line.split()[0] for line in output.splitlines() if "not found" in line})

    def execute_glb(self, manifest, src, log_path, started):
        """One Blender run per .glb file. A file that fails fails the task; what the other
        files gave is still uploaded, with a report naming every file."""
        task_id, params = manifest["task_id"], manifest["params"]
        decimating = manifest["recipe"] == "decimate-glb"
        verb, make_argv = ("decimate", decimate_argv) if decimating else ("render", render_argv)
        files = find_glbs(src)
        toolchain = {"rustc": None, "cargo": None, "blender": None}
        failed = ({"state": "failed", "exit_code": None}, {"toolchain": toolchain})
        if self.storage.exists(self.key("tasks", task_id, "cancel")):
            self.note(log_path, "cancelled before the recipe started")
            return {"state": "cancelled", "exit_code": None}, {"toolchain": toolchain}
        self.status(task_id, "running", "fetch blender", started, 0)
        home, env = self.work / "_blender", self.render_env()
        try:
            blender = self.host.blender(home, lambda message: self.note(log_path, message))
            script = self.glb_script(home, manifest["recipe"])
        except RenderSetupError as error:
            self.note(log_path, str(error))
            return failed
        code, output = self.launcher.capture([str(blender), "--version"], blender.parent, env)
        toolchain["blender"] = tool_version(output)
        if code != 0:
            missing = self.missing_libraries(blender, env)
            self.note(log_path, "Blender does not start" + (
                "; missing system libraries: " + ", ".join(missing) if missing else ""))
            return failed
        out_root = self.tmp / (task_id + ".render")
        shutil.rmtree(out_root, ignore_errors=True)
        deadline = self.clock.now() + manifest["timeout_s"]
        entries, artifacts, state = [], [], None
        try:
            for index, (relative, stem) in enumerate(zip(files, artifact_stems(files)), 1):
                folder = out_root / stem
                folder.mkdir(parents=True)
                source = folder / "source.glb"
                shutil.copyfile(src / relative, source)
                step = f"{verb} {index}/{len(files)}"
                self.status(task_id, "running", step, started, 0)
                self.note(log_path, f"{step}: {relative}")
                process = self.launcher.start(make_argv(blender, script, source, folder, stem, params),
                                              folder, env, log_path)
                state, exit_code = self.supervise(process, task_id, step, started, log_path, deadline)
                entry = {"source": relative, "name": stem, "exit_code": exit_code,
                         "facts": read_facts(folder / "facts.json")}
                # Only files named after this one are taken, whatever else Blender left there.
                made = ([folder / (stem + ".glb")] if decimating else
                        [image for image in sorted(folder.glob("*.png"))
                         if IMAGE_NAME.fullmatch(image.name) and image.name.startswith(stem + "-")])
                made = [path for path in made if path.is_file() and path.stat().st_size]
                for path in made:
                    artifacts.append(self.upload_artifact(task_id, path.name, path))
                if decimating:
                    # A file that lost something is still uploaded, marked failed, to be looked at.
                    entry["output"] = made[0].name if made else None
                else:
                    entry["images"] = [path.name for path in made]
                entry["state"] = "passed" if exit_code == 0 and made else "failed"
                entries.append(entry)
                if state:
                    break
        finally:
            shutil.rmtree(out_root, ignore_errors=True)
        exit_code = None
        if state is None:
            bad = [entry for entry in entries if entry["state"] != "passed"]
            state = "failed" if bad else "passed"
            exit_code = (bad[0]["exit_code"] or 1) if bad else 0
        report = {"protocol": PROTOCOL, "task_id": task_id, "blender": toolchain["blender"],
                  "params": params, "files": entries}
        path = self.tmp / (task_id + f".{verb}.json")
        path.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        try:
            artifacts.append(self.upload_artifact(task_id, f"{verb}.json", path))
        finally:
            path.unlink(missing_ok=True)
        return {"state": state, "exit_code": exit_code}, {"toolchain": toolchain, "artifacts": artifacts}


def read_facts(path):
    """What the render script measured in one file, if it wrote anything readable."""
    try:
        if path.stat().st_size > 64 * 1024:
            return None
        facts = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return facts if isinstance(facts, dict) else None


# ---------------------------------------------------------------- real collaborators

METADATA = "http://metadata.google.internal/computeMetadata/v1/"
API = "https://storage.googleapis.com/"


def metadata(path, default=None):
    request = urllib.request.Request(METADATA + path, headers={"Metadata-Flavor": "Google"})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.read().decode("utf-8").strip()
    except (urllib.error.URLError, OSError):
        return default


class GcsStorage:
    """Cloud Storage JSON API with the VM's service-account token. The token is never logged."""

    def __init__(self, bucket, clock=time):
        self.bucket = urllib.parse.quote(bucket, safe="")
        self.clock = clock
        self.token, self.expires = None, 0.0

    def _token(self):
        if not self.token or self.clock.time() >= self.expires:
            raw = metadata("instance/service-accounts/default/token")
            try:
                parsed = json.loads(raw)
                self.token = parsed["access_token"]
                self.expires = self.clock.time() + max(0, int(parsed["expires_in"]) - 120)
            except (TypeError, ValueError, KeyError):
                raise StorageError("no token from the metadata server") from None
        return self.token

    def _object(self, name):
        return f"{API}storage/v1/b/{self.bucket}/o/{urllib.parse.quote(name, safe='')}"

    def _call(self, what, method, url, body=None, content_type=None, sink=None, missing=None,
              length=None):
        """One request with retries. 404 and 412 return `missing`; other failures raise."""
        for attempt in range(4):
            headers = {"Authorization": "Bearer " + self._token()}
            if content_type:
                headers["Content-Type"] = content_type
            data = body
            if isinstance(body, Path):
                data = open(body, "rb")
                headers["Content-Length"] = str(length)
            elif body is None and method == "POST":
                headers["Content-Length"] = "0"
            code = 0
            try:
                request = urllib.request.Request(url, data=data, method=method, headers=headers)
                with urllib.request.urlopen(request, timeout=120) as response:
                    if sink is None:
                        return response.read()
                    with open(sink, "wb") as out:
                        shutil.copyfileobj(response, out)
                    return True
            except urllib.error.HTTPError as error:
                code = error.code
                error.close()
                if code in (404, 412):
                    return missing
                if code == 401:
                    self.token = None
            except (urllib.error.URLError, OSError):
                pass
            finally:
                if isinstance(body, Path):
                    data.close()
            if code and code not in (401, 408, 429) and code < 500:
                break
            self.clock.sleep(2 ** attempt)
        raise StorageError(f"storage {what} failed with status {code or 'network'}")

    def list(self, prefix):
        names, page = [], None
        while True:
            query = {"prefix": prefix, "fields": "items(name),nextPageToken"}
            if page:
                query["pageToken"] = page
            url = f"{API}storage/v1/b/{self.bucket}/o?{urllib.parse.urlencode(query)}"
            reply = json.loads(self._call("list", "GET", url))
            names += [item["name"] for item in reply.get("items", [])]
            page = reply.get("nextPageToken")
            if not page:
                return names

    def get(self, name):
        return self._call("get", "GET", self._object(name) + "?alt=media")

    def exists(self, name):
        return self._call("stat", "GET", self._object(name) + "?fields=name") is not None

    def download(self, name, path):
        return bool(self._call("download", "GET", self._object(name) + "?alt=media", sink=path))

    def _upload_url(self, name):
        query = urllib.parse.urlencode({"uploadType": "media", "name": name})
        return f"{API}upload/storage/v1/b/{self.bucket}/o?{query}"

    def put(self, name, data, content_type):
        self._call("put", "POST", self._upload_url(name), body=data, content_type=content_type)

    def upload(self, name, path):
        path = Path(path)
        self._call("upload", "POST", self._upload_url(name), body=path,
                   content_type="application/octet-stream", length=path.stat().st_size)

    def copy(self, source, dest, if_generation_match=None):
        url = (f"{self._object(source)}/copyTo/b/{self.bucket}/o/"
               f"{urllib.parse.quote(dest, safe='')}")
        if if_generation_match is not None:
            url += f"?ifGenerationMatch={int(if_generation_match)}"
        return self._call("copy", "POST", url, missing=False) is not False

    def delete(self, name):
        self._call("delete", "DELETE", self._object(name))


class Process:
    """A recipe in its own process group, so every compiler under it stops with it."""

    def __init__(self, popen, sink):
        self.popen, self.sink = popen, sink

    def poll(self):
        code = self.popen.poll()
        if code is not None:
            self.sink.close()
        return code

    def _signal(self, number):
        try:
            if hasattr(os, "killpg"):       # Linux, where the runner really runs
                os.killpg(self.popen.pid, number)
            else:
                self.popen.terminate()
        except OSError:
            pass

    def terminate(self, grace=10):
        self._signal(signal.SIGTERM)
        try:
            self.popen.wait(grace)
        except subprocess.TimeoutExpired:
            self._signal(getattr(signal, "SIGKILL", signal.SIGTERM))
            self.popen.wait()
        self.sink.close()


class Launcher:
    def start(self, argv, cwd, env, log_path):
        sink = open(log_path, "ab")
        popen = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=sink,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        return Process(popen, sink)

    def capture(self, argv, cwd, env):
        """(exit code, output) of a short tool call such as `rustc --version`."""
        try:
            done = subprocess.run(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, timeout=60,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            return done.returncode, done.stdout.decode("utf-8", errors="replace")
        except (OSError, subprocess.TimeoutExpired):
            return 1, ""


def fetch_url(url, path):
    """Download a public file. False on any failure; the caller checks the bytes by hash."""
    request = urllib.request.Request(url, headers={"User-Agent": f"modelpnt-worker/{RUNNER_VERSION}"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(path, "wb") as out:
            shutil.copyfileobj(response, out, 1024 * 1024)
        return True
    except (urllib.error.URLError, OSError):
        return False


def unpack_xz(archive, dest):
    """Blender's archive holds library links, so it is unpacked by tar, after its hash matched."""
    try:
        subprocess.run(["tar", "-xJf", str(archive), "-C", str(dest), "--no-same-owner"],
                       check=True, stdin=subprocess.DEVNULL, timeout=1800)
    except (OSError, subprocess.SubprocessError):
        raise RenderSetupError("the Blender archive could not be unpacked") from None


class Clock:
    now = staticmethod(time.time)
    sleep = staticmethod(time.sleep)


class Host:
    def __init__(self):
        self.machine = (metadata("instance/machine-type", "") or "").rsplit("/", 1)[-1] or None
        try:
            self.own_sha256 = file_sha256(__file__)
        except OSError:
            self.own_sha256 = None

    def machine_type(self):
        return self.machine

    def vcpus(self):
        return os.cpu_count()

    def disk_free_gb(self, path):
        try:
            return shutil.disk_usage(path).free // 1024 ** 3
        except OSError:
            return None

    def sccache_path(self):
        for path in ("/usr/local/bin/sccache", "/usr/bin/sccache"):
            if os.access(path, os.X_OK):
                return path
        return None

    def blender(self, home, note, version=BLENDER_DEFAULT):
        return ensure_blender(home, fetch_url, unpack_xz, note, version)

    def runner_pin(self):
        """The runner SHA-256 the instance metadata pins now; it can change while this runs."""
        return metadata("instance/attributes/mp-runner-sha256")

    def runner_sha256(self):
        """The SHA-256 of the runner running here, read once: the file is replaced only at boot."""
        return self.own_sha256

    def shutdown(self):
        # The sudoers rule installed by startup.sh allows exactly this command.
        subprocess.run(["sudo", "-n", "/sbin/shutdown", "-h", "now"], check=False)

    def platform(self):
        return host_platform()

    def stop_command_user(self):
        """Kill every process of the command user: one command at a time, so all of them are
        the last command's, daemons it left included."""
        subprocess.run(["sudo", "-n", STOP_COMMAND_USER], check=False, stdin=subprocess.DEVNULL, timeout=60)

    def share(self, path):
        """A folder the runner owns and the command user's group may write, keeping that group
        on what is made inside it."""
        import grp      # Linux only, like the hosts this runs on
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        os.chown(path, -1, grp.getgrnam(COMMAND_GROUP).gr_gid)
        os.chmod(path, 0o2775)

    def reclaim(self, path):
        """Give the runner back what the command user made or changed under `path`, so the next
        sync can rewrite it whatever modes the command set."""
        if Path(path).exists():
            subprocess.run(["sudo", "-n", RECLAIM, str(path)], check=False, stdin=subprocess.DEVNULL,
                           timeout=600)


def load_config(environ=os.environ, attribute=None):
    """Instance metadata attributes, each overridden by its environment variable if set."""
    attribute = attribute or (lambda name: metadata("instance/attributes/" + name))

    def setting(name, default=None):
        value = environ.get(name.upper().replace("-", "_"))
        return value if value else (attribute(name) or default)
    worker = setting("mp-worker") or metadata("instance/name")
    # The profile is read from instance metadata only: what the VM was provisioned as.
    return Config(setting("mp-bucket"), worker, setting("mp-prefix", "mp"),
                  setting("mp-idle-shutdown-s", "900"), environ.get("MP_WORK_DIR", "/work"),
                  attribute("mp-profile"))


def main():
    try:
        config = load_config()
    except ValueError as error:
        log(f"runner: {error}")
        return 2
    log(f"runner: version {RUNNER_VERSION}, worker {config.worker}, prefix {config.prefix}")
    if config.exec_host:
        # What the runner writes in a shared folder stays writable by the command user's group.
        os.umask(0o002)
    Runner(config, GcsStorage(config.bucket), Launcher(), Clock(), Host()).run_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
