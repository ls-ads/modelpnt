"""WHAM: one video of one person to that person's world-grounded motion.
Not implemented.

modelpnt starts this as a batch recipe, and it refuses: recipe.ini is a
complete description of the model, its licence and what it depends on,
and no inference path has been written. The `gvhmr` recipe does the same
job today, on a current torch.

Upstream's command, for whoever writes the stages:

    python demo.py --video VIDEO --output_pth OUT --save_pkl
        [--estimate_local_only]
"""
import sys

import batch

WHY = ("upstream documents a conda environment (Python 3.9, torch 1.11.0 for CUDA 11.3, mmcv 1.3.9 and a DPVO "
       "compiled with gcc 9) that this project's environment builder cannot reproduce credibly without running "
       "it, and its fetch script asks for the person's SMPL site password, which modelpnt never handles")

SCRIPT = batch.Stub(__doc__, WHY)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())
