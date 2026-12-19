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
| `graphics` | installs the Vulkan loader, `vulkan-tools` and the libraries a wgpu program links (xkbcommon, Wayland client, ALSA, udev); writes the NVIDIA Vulkan manifest if the driver's `libGLX_nvidia` is there without one; runs `vulkaninfo --summary`. Only if no NVIDIA device is listed does it install Mesa's software Vulkan (lavapipe), so the program still runs, and it says so | `graphics.json`, `vulkaninfo.txt` |
| `run` | the command, to its end or the timeout; `nvidia-smi` sampled every `sample_s` | `app.log`, `gpu-samples.csv` |
| `collect` | copies the matched files under `files/`; reads the log | `report.json` |

`report.json` holds the exit code, whether it timed out, wall time, the adapter the program logged (Bevy and wgpu log `AdapterInfo`), whether that adapter is the NVIDIA card or software, peak and mean GPU use, peak GPU memory, and frames and fps where the log has a frame-time summary or an `N fps` line. The run counts as failed when the program exits non-zero or times out; its evidence is uploaded either way.

`[batch] graphics = true` asks RunPod's container toolkit for the driver's graphics libraries as well as its compute ones (`NVIDIA_DRIVER_CAPABILITIES=all` on the Pod).

## What live runs found (2026-12-19)

A Bevy game build ran to its end on three Pods (two Community RTX 3070, one Secure RTX 2000 Ada) and wrote its screenshots and frame statistics. On none of them did Vulkan list the NVIDIA card. The container had the driver's graphics side (`NVIDIA_DRIVER_CAPABILITIES` with `graphics` and `display`, `libGLX_nvidia` and every library beside it at the driver's version, the toolkit's own `nvidia_icd.json`, `/dev/dri` and `/dev/nvidia-modeset`), yet the loader (Ubuntu 24.04's, 1.3.275) reported `Could not get 'vkCreateInstance' via 'vk_icdGetInstanceProcAddr' for ICD libGLX_nvidia.so.0` against drivers 595.99 and 595.112. The game therefore drew on lavapipe: 1680 measured frames at 2.5 fps, GPU use 0%. Untried: a newer Vulkan loader, or an image built for graphics, which `batch` cannot choose today (its image is fixed).

## Run it

See [playtest a build on a GPU](../../docs/agents.md#playtest-a-build-on-a-gpu).
