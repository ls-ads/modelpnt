"""MDM (Human Motion Diffusion Model): one line of text to one humanoid
motion. Not implemented.

modelpnt starts this as a batch recipe, and it refuses: recipe.ini is a
complete description of the model, its licence and what it depends on,
and no inference path has been written. The `momask` recipe generates
motion from text today, as BVH and without SMPL files.

Upstream's command, for whoever writes the stages:

    python -m sample.generate --model_path ./save/MODEL/model.pt
        --input_text prompts.txt --motion_length SECONDS
"""
import sys

import batch

WHY = ("upstream documents a Python 3.7 and torch 1.7.1 conda environment that predates current images, loads "
       "SMPL files it takes from an unofficial Google Drive archive this project will not fetch, and needs "
       "HumanML3D files even to sample from text. Which of those the pinned commit runs without was not "
       "established, and the stages cannot be written credibly until it is")

SCRIPT = batch.Stub(__doc__, WHY)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())
