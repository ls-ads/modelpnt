"""H3 Image-to-Splat: one image to a Gaussian splat. Not implemented yet.

modelpnt starts this inside a Colab runtime (`colab run --recipe`), and it
refuses: recipe.ini is a complete description of the model, its licence and
its gates, and no inference path has been written.
"""
import sys

import batch

WHY = ("upstream has no one-shot command: it is a ComfyUI workflow, and running it headless needs that "
       "workflow in ComfyUI's API form, which was not read from upstream")

SCRIPT = batch.Stub(__doc__, WHY)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())
