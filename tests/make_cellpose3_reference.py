"""Make tests/data/cellpose3_reference.npz with REAL Cellpose 3.1.1.3.

Run in an environment with Cellpose 3.1.1.3 installed (not IBIF napari's copy):

    python -m venv cp3 && cp3/bin/pip install "cellpose==3.1.1.3"
    cp3/bin/python tests/make_cellpose3_reference.py

tests/test_cellpose3_port.py then checks that ibif_napari._cellpose3 gives the same results.
"""
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from _cellpose3_cases import run_cases  # noqa: E402

if __name__ == "__main__":
    if version("cellpose") != "3.1.1.3":
        sys.exit(f"needs cellpose 3.1.1.3, found {version('cellpose')}")
    with tempfile.TemporaryDirectory() as folder:
        out = run_cases("cellpose", folder)
    out["torch_version"] = np.array(__import__("torch").__version__)
    out["numpy_version"] = np.array(np.__version__)
    dst = HERE / "data" / "cellpose3_reference.npz"
    dst.parent.mkdir(exist_ok=True)
    np.savez_compressed(dst, **out)
    print(f"wrote {dst} ({dst.stat().st_size / 1e3:.0f} kB):",
          {k: int(v.max()) for k, v in out.items() if k.endswith("_masks")})
