"""EdgeRunner: one dense mesh to one artist-style mesh. Not implemented yet.

modelpnt starts this inside a Colab runtime (`colab run --recipe`), and it
refuses: recipe.ini is a complete description of the model and its
licence, and there is nothing to run it with. NVIDIA has released the
training and inference code and no pretrained checkpoint.
"""
import sys

import batch

WHY = ("upstream has released no pretrained checkpoint, and infer.py cannot run without the "
       "ArAE.safetensors its README's command names")

SCRIPT = batch.Stub(__doc__, WHY)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())
