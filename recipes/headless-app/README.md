# headless-app

Runs your own Linux program on a rented GPU for a bounded time and brings back what it did: its log, the files it wrote, and what the card did meanwhile. It was made to playtest a game build without a display, and knows nothing about any one program.

## Inputs

- `app.tar.gz`: the program and every file it reads at run time, as they sit beside it (for a game: the binary, its asset folders). Plain files and folders only; links are refused. Executable bits are kept.
- `run.json`: how to start it.

```json
{"command": ["./my-game", "--headless", "--frames", "1800", "--shot", "shots/end.png"],
 "timeout_s": 900,
 "collect": ["shots/*.png", "stats.json"],
 "env": {"RUST_LOG": "info"}}
```

`command` runs in the unpacked folder with no shell. `timeout_s` is cut short if the Pod's own stop time would come first, leaving two minutes to upload. `collect` patterns are relative to that folder. `env` is optional.

## Several runs on one Pod

A capture of one to three minutes costs more in Pod start-up than in running. Give `runs` instead of one command and they are executed one after another on the same Pod, in the same unpacked folder:

```json
{"runs": [
  {"name": "low",  "command": ["./my-game", "--headless", "--quality", "low",  "--shot", "shots/low.png"],
   "timeout_s": 300, "collect": ["shots/low.png", "stats-low.json"]},
  {"name": "high", "command": ["./my-game", "--headless", "--quality", "high", "--shot", "shots/high.png"],
   "timeout_s": 300, "collect": ["shots/high.png"], "env": {"RUST_LOG": "info"}}
]}
```

- Each run has `name`, `command` and `timeout_s`, and optionally `collect` and `env`, with the same rules as the single form. A name is letters, digits, `.`, `_` and `-`, at most 64 characters, and is used once. There are 1 to 64 runs. `runs` and a top-level `command` are not mixed.
- Each run writes `runs/NAME/app.log`, `runs/NAME/gpu-samples.csv` and `runs/NAME/report.json`, and its collected files go under `files/NAME/`. Each is its own stage, `run-NAME`, so its files are uploaded when it ends.
- A run that exits non-zero, times out or cannot start does not stop the next. One that cannot start (its program is not in the archive, say) has `exit_code: null` and an `error`.
- The folder is not reset between runs: a later run sees the files an earlier one wrote. Give each run its own output names, or a later `collect` pattern can match an earlier run's file.
- `report.json` has `runs`, one entry for each with `exit_code`, `timed_out`, `wall_s`, the GPU peaks, `adapter`, `on_nvidia_gpu`, `frames`, `fps`, `collected` and `result`; and overall `result` (`passed` only when every run exited 0 in its time), `passed`, `failed`, `not_started`, `timed_out` and `wall_s`. The batch ends `finished` when the result is `passed` and `failed` otherwise.
- Time: the runs share the batch's `max_run_s`. Each is cut at the batch's hard stop less two minutes for uploading (`allowed_s` in its entry says what it was given), and a run with under ten seconds left is not started: `not_started: true`, counted as failed. Choose `max_run_s` as the sum of the timeouts plus about three minutes for the Pod to start, the graphics stage and the uploads.

## A data archive uploaded once

When most of the program's bytes are data that rarely changes, keep them out of `app.tar.gz`. Pack them as `data.tar.gz`, stage that once under a prefix of its own, and name it in each `run.json` by that prefix and its SHA-256:

```json
{"command": ["./my-game", "--headless"], "timeout_s": 300,
 "shared": {"data.tar.gz": {"prefix": "playtest/data-3f2a9c1e04b7",
                            "sha256": "3f2a9c1e04b7...the whole 64 hex digits"}}}
```

- The archive is read from `PREFIX/inputs/data.tar.gz` in the run's own bucket, in place: it is not copied into the run's prefix, and any number of runs under other prefixes read the same object. `shared` works with either form of `run.json`.
- It is unpacked first and `app.tar.gz` over it, into the same folder, so lay both out as the program expects to find them. Where both hold a file, the app's wins. The same rules apply to it: plain files and folders, no links, nothing that leaves the folder.
- The SHA-256 is required and is checked twice: by the launcher when the file arrives, which ends the run before the program starts if the bytes are others or the object is missing, and by the recipe before unpacking. `result.json` records it under `revisions`, and `status.json` lists what was fetched under `storage.shared`.
- New data is a new archive under a new prefix. Putting the first digits of the hash in the prefix, as above, keeps that true by construction; nothing but the hash check enforces it.
- What `shared` can name is narrow on purpose: only `data.tar.gz`, only by a prefix of plain names in the same bucket, and always the object `PREFIX/inputs/data.tar.gz`. It cannot reach another run's outputs, another bucket or a path with `..`. The recipe allows it with `shared_from = run.json`; a recipe without that line reads its own prefix only.

`modelpnt input send` carries at most 64 MiB. A larger archive goes to the same place by a direct copy, once:

```sh
sha256sum data.tar.gz
gcloud storage cp data.tar.gz gs://BUCKET/playtest/data-3f2a9c1e04b7/inputs/data.tar.gz
```

Not done here: `batch plan` does not read `run.json`, so it does not tell you beforehand that the archive is missing or has another hash. The run finds out in its first seconds and ends `failed` with the reason, at the cost of a Pod start.

## Stages

| Stage | Does | Writes |
| --- | --- | --- |
| `gpu` | `nvidia-smi` | `gpu.txt` |
| `graphics` | installs the Vulkan loader, `vulkan-tools` and the libraries a wgpu program links (xkbcommon, Wayland client, ALSA, udev); writes the NVIDIA Vulkan manifest if the driver's `libGLX_nvidia` is there without one; runs `vulkaninfo --summary`; if no NVIDIA device is listed, tries the EGL manifest and a newer loader (below). Only if all fail does it install Mesa's software Vulkan (lavapipe), so the program still runs, and it says so | `graphics.json`, `vulkaninfo.txt` |
| `run` | unpacks `data.tar.gz` if `run.json` names one, then `app.tar.gz`; the command, to its end or the timeout; `nvidia-smi` sampled every `sample_s` | `app.log`, `gpu-samples.csv` |
| `collect` | copies the matched files under `files/`; reads the log | `report.json` |

With `runs` the last two rows are `unpack`, one `run-NAME` for each run (writing `runs/NAME/` and `files/NAME/`) and `collect`, which writes `report.json` from the runs' entries.

`report.json` holds the exit code, whether it timed out, wall time, the adapter the program logged (Bevy and wgpu log `AdapterInfo`), whether that adapter is the NVIDIA card or software, peak and mean GPU use, peak GPU memory, frames and fps where the log has a frame-time summary or an `N fps` line, and `result`. The run counts as failed when the program exits non-zero or times out; its evidence is uploaded either way.

The program has to log its adapter for this to be known. A Bevy program does so at info level from its renderer, so a quieter log setting hides it: `"env": {"RUST_LOG": "bevy_render::renderer=info"}` lets that one line through. Colour codes in the log are ignored.

A collected file keeps its whole relative path: `shots/plain/a.png` from run `NAME` is stored as `files/NAME/shots/plain/a.png`.

`on_nvidia_gpu` answers one question: what did the program draw with? It is read from the adapter the program logged and from nothing else, and `on_nvidia_gpu_basis` says so.

| `on_nvidia_gpu` | Means |
| --- | --- |
| `true` | the program logged an NVIDIA adapter that is not a software one |
| `false` | the program logged some other adapter, such as `llvmpipe`: it drew on the CPU |
| `null` | the program logged no adapter: it ended before drawing, or does not log one. Not known |

Whether the card could be reached at all is a different fact, in `vulkan` (`nvidia_listed`, `repaired_by`, `fallback`), copied from `graphics.json`. `loader_errors` repeats the Vulkan loader's errors only when the card was not reached; after a repair that worked they are history, and stay in `graphics.json` under `attempts`. Earlier versions wrote `on_nvidia_gpu: false` and the first attempt's loader errors for a program that exited at once on a refused flag, on a Pod where `graphics.json` said the EGL repair had worked: `report.json` read as if the card had been missed. With `runs`, the overall `on_nvidia_gpu` is `true` when every run that logged an adapter drew on the card, and `null` when no run logged one.

A rerun under the same prefix with the same inputs runs the program again on the new Pod and writes its own report. Use a new prefix for a new build, so one build's files are not mixed with another's.

`[batch] graphics = true` asks RunPod's container toolkit for the driver's graphics libraries as well as its compute ones (`NVIDIA_DRIVER_CAPABILITIES=all` on the Pod).

## What live runs found (2026-12-19)

On RunPod's image the NVIDIA container toolkit mounts the driver's graphics libraries and its own `nvidia_icd.json`, which names `libGLX_nvidia.so.0`. Without an X server that entry point does not start: the loader reports `Could not get 'vkCreateInstance' via 'vk_icdGetInstanceProcAddr' for ICD libGLX_nvidia.so.0` and `Found no drivers`. This was seen on three Pods, two Community RTX 3070 and one Secure RTX 2000 Ada, with drivers 595.99 and 595.112. The game then drew on lavapipe at 2.5 fps, with GPU use at 0%.

The graphics stage now repairs that. It writes a manifest naming `libEGL_nvidia.so.0`, NVIDIA's display-less entry point, plus GLVND's EGL vendor file if missing. It offers that manifest alone through `VK_DRIVER_FILES`, and the program is started with the same variables. On a Community RTX 3070 the game then drew on the card: adapter `NVIDIA GeForce RTX 3070` (Vulkan, DiscreteGpu), 1680 measured frames at 84.5 fps (11.8 ms mean), GPU use up to 57% (mean 20%), 1.3 GB of GPU memory, 28 s wall. If the EGL manifest fails, the stage tries the newest Vulkan loader from Ubuntu's archive, alone and with the EGL manifest. Only then does it fall back to lavapipe. Every attempt and the loader's errors are kept in `graphics.json` and `report.json` (`loader_errors`).

OpenGL (`WGPU_BACKEND=gl`) is not a way round it for a build like this one: the build tried had no OpenGL backend compiled in.

## What a matrix costs (2026-12-19)

A stand-in program (a script that reads a 3 MiB data file, writes a JSON file and a PNG, and in one run works the card for 8 s) was run as a matrix of four, one of them made to exit 3, on a Community RTX 3070 at 0.13 USD an hour. The data archive was staged once and read by two run prefixes with different `app.tar.gz`, then by a rerun of the second; the object in the bucket kept its one generation throughout.

| | First prefix | Second prefix | Rerun of the second |
| --- | --- | --- | --- |
| Request to the launcher starting (Pod created, booted, SSH) | 44 s | 39 s | 38 s |
| Launcher start to outputs stored | 35 s | 37 s | 35 s |
| of which the graphics stage | 10.7 s | 10.9 s | 9.3 s |
| of which the four runs | 14.4 s | 14.3 s | 14.6 s |
| Request to end | 79 s | 76 s | 73 s |

So about a minute of each Pod was not the program, and it was paid once for four runs. All three ended `failed`, as they should with one run exiting 3; the other three runs passed each time and every run's files arrived. These hosts already held the image; a host that does not pulls several GB first. One further attempt did not start: RunPod answered 404 for the new Pod, modelpnt terminated it and said so, and the same call a minute later ran.

## Two things reported from live use

These are reports from runs, not guarantees.

- Community Cloud Pods have sometimes stalled before SSH answered, where a Secure Cloud Pod asked for next started at once. A batch run waits up to 20 minutes for its Pod and then terminates it. To ask for Secure Cloud only, add `--secure` to `batch plan` and `batch run` (`"secure": true` on `plan_batch` and `run_batch`); the plan shows the price, which is higher. The four Community Pods above each answered within 45 s.
- `input send` (`send_input`) refuses a file over 64 MiB. Copy a larger one straight to `gs://BUCKET/PREFIX/inputs/NAME` with `gcloud storage cp`, as above.

## Run it

See [playtest a build on a GPU](../../docs/agents.md#playtest-a-build-on-a-gpu).
