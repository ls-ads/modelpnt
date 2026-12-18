"""FLiTo: one image to a splat and an SDF mesh. Not implemented.

modelpnt starts this inside a Colab runtime (`colab run --recipe`), and it
refuses: recipe.ini is a complete description of the model, its licence and
its gates, and no inference path has been written.
"""
import sys

import batch

WHY = ("upstream has no one-shot command, only a server demo, and how to start that server, call it once "
       "and stop it was not read from upstream and cannot be written credibly without it")

SCRIPT = batch.Stub(__doc__, WHY)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())
