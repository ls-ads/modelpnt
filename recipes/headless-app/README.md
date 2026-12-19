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

## Stages

| Stage | Does | Writes |
| --- | --- | --- |
| `gpu` | `nvidia-smi` | `gpu.txt` |
| `graphics` | installs the Vulkan loader, `vulkan-tools` and the libraries a wgpu program links (xkbcommon, Wayland client, ALSA, udev); writes the NVIDIA Vulkan manifest if the driver's `libGLX_nvidia` is there without one; runs `vulkaninfo --summary`; if no NVIDIA device is listed, tries the EGL manifest and a newer loader (below). Only if all fail does it install Mesa's software Vulkan (lavapipe), so the program still runs, and it says so | `graphics.json`, `vulkaninfo.txt` |
| `run` | the command, to its end or the timeout; `nvidia-smi` sampled every `sample_s` | `app.log`, `gpu-samples.csv` |
| `collect` | copies the matched files under `files/`; reads the log | `report.json` |

`report.json` holds the exit code, whether it timed out, wall time, the adapter the program logged (Bevy and wgpu log `AdapterInfo`), whether that adapter is the NVIDIA card or software, peak and mean GPU use, peak GPU memory, and frames and fps where the log has a frame-time summary or an `N fps` line. The run counts as failed when the program exits non-zero or times out; its evidence is uploaded either way.

`[batch] graphics = true` asks RunPod's container toolkit for the driver's graphics libraries as well as its compute ones (`NVIDIA_DRIVER_CAPABILITIES=all` on the Pod).

## What live runs found (2026-12-19)

On RunPod's image the NVIDIA container toolkit mounts the driver's graphics libraries and its own `nvidia_icd.json`, which names `libGLX_nvidia.so.0`. Without an X server that entry point does not start: the loader reports `Could not get 'vkCreateInstance' via 'vk_icdGetInstanceProcAddr' for ICD libGLX_nvidia.so.0` and `Found no drivers`. This was seen on three Pods, two Community RTX 3070 and one Secure RTX 2000 Ada, with drivers 595.99 and 595.112. The game then drew on lavapipe at 2.5 fps, with GPU use at 0%.

The graphics stage now repairs that. It writes a manifest naming `libEGL_nvidia.so.0`, NVIDIA's display-less entry point, plus GLVND's EGL vendor file if missing. It offers that manifest alone through `VK_DRIVER_FILES`, and the program is started with the same variables. On a Community RTX 3070 the game then drew on the card: adapter `NVIDIA GeForce RTX 3070` (Vulkan, DiscreteGpu), 1680 measured frames at 84.5 fps (11.8 ms mean), GPU use up to 57% (mean 20%), 1.3 GB of GPU memory, 28 s wall. If the EGL manifest fails, the stage tries the newest Vulkan loader from Ubuntu's archive, alone and with the EGL manifest. Only then does it fall back to lavapipe. Every attempt and the loader's errors are kept in `graphics.json` and `report.json` (`loader_errors`).

OpenGL (`WGPU_BACKEND=gl`) is not a way round it for a build like this one: the build tried had no OpenGL backend compiled in.

## Run it

See [playtest a build on a GPU](../../docs/agents.md#playtest-a-build-on-a-gpu).
