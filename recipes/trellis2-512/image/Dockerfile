# syntax=docker/dockerfile:1
#
# The trellis2-512 environment, built ahead of a run.
#
# This runs the recipe's own install stage (recipes/batch_common/prebuilt.py,
# which calls the stage's body in run.py) in the folder a RunPod run on this
# image works in, and leaves a marker there naming the recipe and every pin
# it was built from. Every version comes from recipe.ini: none is written
# here. A run uses the environment only when that marker matches the recipe
# it is given; see prebuilt.py.
#
# Not in this image: weights (some are gated and may not be passed on), a
# Hugging Face key or any other secret, and anything about who built it.
#
# Built by .github/workflows/recipe-images.yml, by hand only, from the
# repository's root so the recipe and its shared files are both in the
# context. The same by hand, on a machine with room for it (README.md):
#
#     docker build -f recipes/trellis2-512/image/Dockerfile -t trellis2-512-env .
#
# The base is the image every RunPod batch run starts on (IMAGE in
# src/batches.rs; a test holds the two lines equal), by digest. It is the
# image the install stage has been seen to build on, it has the SSH start
# script and the Python with torch that the launcher and the GPU check run
# on, and a host that already holds it pulls one more layer and no more.
FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404@sha256:0a360022e8de4375af99430f84e8b38951acc397252163a37ceac7204d01be35

ARG RECIPE=trellis2-512
ARG SRC=/opt/modelpnt/src/recipes
# Where a run on this image works: PREBUILT_ROOT in src/batches.rs and the
# recipe's name. The environment's own paths are fixed when it is built, so
# it is built where it will be used.
ARG WORK=/opt/modelpnt/prebuilt/${RECIPE}

# The recipe, its entry script and the files it names under `support`, laid
# out as in the repository so the recipe's relative paths hold.
COPY recipes/${RECIPE}/recipe.ini recipes/${RECIPE}/run.py ${SRC}/${RECIPE}/
COPY recipes/batch_common/stages.py recipes/batch_common/pinned_env.py \
     recipes/batch_common/trellis_env.py recipes/batch_common/many.py \
     recipes/batch_common/prebuilt.py recipes/batch_common/mesh_pieces.py \
     ${SRC}/batch_common/

# What a build machine must be told that a Pod finds out for itself:
#
# TORCH_CUDA_ARCH_LIST  torch asks the machine's own card which GPU
#     architectures to compile the native extensions for, and a build
#     machine has none. These are the cards a 24 GB run can land on: RTX
#     6000 (7.5), A100 (8.0), RTX 3090 and the A-series (8.6), RTX 4090 and
#     L4 (8.9), H100 (9.0).
# FORCE_CUDA  for an extension whose setup asks torch whether a card is
#     present before it compiles its CUDA part: there is none here.
# LIBRARY_PATH  nvdiffrec links against the driver's libcuda, which a Pod
#     is given by its host. The toolkit the install stage unpacks carries
#     NVIDIA's stub of it for exactly this.
#
# All three are recorded in the marker, with the repository commit the
# build was started from (MODELPNT_SOURCE_COMMIT, which the workflow
# passes). That commit is part of the step, so a build from another commit
# builds the step again rather than taking a cached one that would claim
# it: builds are by hand and rare, and the marker should be true.
#
# pip's download cache, the flash-attn wheel, the toolkit archives and uv's
# own copy are removed in the same layer: a run does not read them, and
# they are not part of what the stage reports it built.
ARG TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6 8.9 9.0"
ARG MODELPNT_SOURCE_COMMIT=""
RUN set -eu; \
    mkdir -p "${WORK}"; cd "${WORK}"; \
    export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" FORCE_CUDA=1 \
           LIBRARY_PATH="${WORK}/cuda/lib/stubs" \
           MODELPNT_SOURCE_COMMIT="${MODELPNT_SOURCE_COMMIT}" \
           PIP_NO_CACHE_DIR=1 UV_NO_CACHE=1; \
    python3 "${SRC}/batch_common/prebuilt.py" build "${SRC}/${RECIPE}/recipe.ini"; \
    rm -rf wheels archives uv-tool /root/.cache /tmp/*; \
    test -s .modelpnt-prebuilt.json; \
    du -sh "${WORK}"

LABEL org.opencontainers.image.title="modelpnt prebuilt environment: ${RECIPE}" \
      org.opencontainers.image.description="The Python environment the ${RECIPE} batch recipe's install stage builds, without weights." \
      modelpnt.recipe="${RECIPE}" \
      modelpnt.prebuilt.work="${WORK}"
