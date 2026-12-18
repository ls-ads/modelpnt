"""Dust Research v1: one image to a vertex-coloured GLB. Not implemented.

modelpnt starts this inside a Colab runtime (`colab run --recipe`), and it
refuses: recipe.ini is a complete description of the model, its licence and
its gates, and no inference path has been written.
"""
import sys

import batch

WHY = ("upstream has no one-shot command: it is a ComfyUI workflow template (dust_image_to_glb), and "
       "running it headless needs that template in ComfyUI's API form, which was not read from upstream")

SCRIPT = batch.Stub(__doc__, WHY)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())
