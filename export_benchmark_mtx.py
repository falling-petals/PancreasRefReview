"""Export the shared-coordinate benchmark matrix for R."""

import argparse
from pathlib import Path

from scipy.io import mmwrite
from scipy.sparse import load_npz

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
args = parser.parse_args()
completed = args.directory / "expression.mtx"
if not completed.exists():
    partial = args.directory / "expression.mtx.part"
    with partial.open("wb") as out:
        mmwrite(out, load_npz(args.directory / "expression.npz"), symmetry="general")
    partial.replace(completed)
print(f"{completed}: {completed.stat().st_size} bytes")
