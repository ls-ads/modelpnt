"""VGGT: views of a scene to cameras, depth and point maps. Not implemented yet.

modelpnt starts this inside a Colab runtime (`colab run --recipe`), and it
refuses: recipe.ini is a complete description of the model, its licence and
its gates, and no inference path has been written.
"""
import sys

import batch

WHY = ("the model card gives a README example rather than a command, and that example was not read")

SCRIPT = batch.Stub(__doc__, WHY)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())
