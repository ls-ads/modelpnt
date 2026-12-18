"""LingBot-Map: frames to a point cloud and camera poses. Not implemented yet.

modelpnt starts this inside a Colab runtime (`colab run --recipe`), and it
refuses: recipe.ini is a complete description of the model, its licence and
its gates, and no inference path has been written.
"""
import sys

import batch

WHY = ("the model card's command is a demo with its arguments elided, and whether it writes its point "
       "cloud and poses to files was not read")

SCRIPT = batch.Stub(__doc__, WHY)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())
