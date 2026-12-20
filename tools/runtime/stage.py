"""Copy reviewed modelpnt sources into a fresh private assembly before sealing."""

import argparse
from pathlib import Path
from shutil import copyfile

REPO = Path(__file__).resolve().parents[2]
SOURCES = {
    "supervisor/launcher.py": "src/colab_launcher.py",
    "supervisor/modelpnt_session.py": "src/colab_session.py",
    "supervisor/pod_session.py": "src/pod_session.py",
    **{"scripts/" + name: "recipes/trellis2-512/" + name
       for name in ("recipe.ini", "run.py", "trellis_pack.py")},
    **{"scripts/" + name + ".py": "recipes/batch_common/" + name + ".py"
       for name in ("many", "mesh_pieces", "pinned_env", "prebuilt", "stages", "trellis_env")},
}


def stage(root):
    for name in ("supervisor", "scripts"):
        (root / name).mkdir()
    for dest, src in SOURCES.items():
        copyfile(REPO / src, root / dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    stage(parser.parse_args().root)
