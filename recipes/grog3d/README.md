# GROG3D on RunPod

**This recipe has not run live.** It plans a single scene reconstruction on a 48 GB or larger GPU. The [README](https://github.com/facebookresearch/grog3d/blob/0522624e62ed656937bc6124c1ad338ef4ed14f0/README.md) reports A40 testing and the [model card](https://huggingface.co/facebook/grog3d/blob/cd266d849fcde16b141d33b156cf7b60841634c9/README.md) also says 48 GB. The [usage guide](https://github.com/facebookresearch/grog3d/blob/0522624e62ed656937bc6124c1ad338ef4ed14f0/docs/USAGE.md) specifies 80 GB. Actual peak VRAM for two textured views is **UNVERIFIED**.

## Plan a pair

```sh
modelpnt batch plan --recipe recipes/grog3d/recipe.ini --bucket BUCKET --prefix art/grog3d-01 --max-run-s 3600
```

Planning checks placement and price without fetching inputs or renting a Pod. Before a run, put two same-size PNGs at `inputs/view-0.png` and `inputs/view-1.png` under the prefix. The first camera defines the output frame (OpenCV axes, scale estimated by VGGT-Omega). Use views of a static scene with overlapping detail. No poses are needed.

The [upstream CLI](https://github.com/facebookresearch/grog3d/blob/0522624e62ed656937bc6124c1ad338ef4ed14f0/grog3d/inference/run.py) accepts one or more equal-size RGB images, including directories expanded in filename order. The recipe defaults to two. Add consecutive `view-N.png` entries to both `inputs` and `takes` for more views. The default command is equivalent to

```sh
grog3d view-0.png view-1.png --out made --weights SNAPSHOT --seed 0 --texture --bake-kernels trellis2-cuda
```

The recipe packs `single.ply`, `single_repaired.ply`, `run.json` and the textured `single_textured.glb` into `scene.tar`. It omits intermediate `single_texture/piece_*.npz` files. Set `texture = false` to skip baking and omit the GLB. Upstream also supports tiled meshes with `--chunks N`. This recipe uses one cube. The separate `result.json` records provenance, timings and sampled GPU memory.

## Build and weights

RunPod can select an A40, RTX A6000, L40S, RTX 6000 Ada or 80 GB A100. The build targets compute capability 8.x and reserves 120 GB of container disk. It uses the standard batch image and builds from source. Boot, compilation and weight downloads all count against the time limit.

The isolated environment follows upstream's `environment.yml` and `install.sh`. See [recipe.ini](recipe.ini) for versions and archive hashes. The recipe uses uv, CUDA 12.8 redistributables, headers from torch's CUDA wheels and Eigen 3.4.0. It compiles flash-attn for sm_80, builds the five vendored packages and installs GROG3D editable. Headless OpenCV supplies cv2 for VGGT-Omega.

The weights stage anonymously fetches about 25 GB at the pinned public revision and verifies nine large files by SHA-256. Generation runs with the Hub offline. [Weight lookup](https://github.com/facebookresearch/grog3d/blob/0522624e62ed656937bc6124c1ad338ef4ed14f0/grog3d/inference/weights.py) uses the explicit snapshot directory, including the DINOv3 subfolder. Without `--weights`, upstream checks `GROG3D_WEIGHTS` then `~/.cache/grog3d`.

**UNVERIFIED** items include the Python patch and remaining packages resolved at install time, native compilation on the batch image, actual output files, peak VRAM and elapsed time. The model card's 223 seconds is for textured inference with the fast bake on an H100. It excludes setup and does not predict a cold RunPod run.

The [FAIR Noncommercial Research License](https://github.com/facebookresearch/grog3d/blob/0522624e62ed656937bc6124c1ad338ef4ed14f0/LICENSE) limits use to non-commercial research. Keep that restriction with results. See the model card for component licences including DINOv3 and the source tree for nvdiffrast's NVIDIA terms.

Run offline checks with `python -B -m unittest discover -s recipes/grog3d`.
