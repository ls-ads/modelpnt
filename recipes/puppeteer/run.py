"""Puppeteer: a static mesh to a rig, and a video-guided animation of it.
Not implemented.

modelpnt starts this as a batch recipe, and it refuses: recipe.ini is a
complete description of the model, its licence and what it depends on,
and no inference path has been written. The `unirig` and `skintokens`
recipes rig a mesh today.
"""
import sys

import batch

WHY = ("upstream's rigging is two programs in two folders with their own checkpoints, forked submodules and "
       "third-party Michelangelo and PartField weights; it reads OBJ, writes a text rig that a third script "
       "turns into FBX with Blender, and its animation half needs a guidance video from a video model. None of "
       "that has been run, and it cannot be written credibly from the README alone")

SCRIPT = batch.Stub(__doc__, WHY)
main = SCRIPT.main

if __name__ == "__main__":
    sys.exit(main())
