"""Run Cellpose 3 work with whichever Cellpose 3 this Python has, for VV-CP3-01...05.

The checks run the same cases twice: in this process, where Cellpose 4 is installed and
Cellpose 3's models run on IBIF napari's built-in copy (`ibif_napari._cellpose3`), and in
another Python environment with real Cellpose 3.1.1.3 and IBIF napari (installed with
--no-deps), named by the environment variable IBIF_VV_CELLPOSE3_PYTHON. Both use the same
IBIF napari code (`_cellpose.segment`, `get_restorer`), so the only difference is whose
Cellpose 3 code runs.

    python -m ibif_napari.vv.cellpose3_reference <job folder>

reads cases.json and inputs.npz there and writes results.npz and results.json.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PYTHON_ENV = "IBIF_VV_CELLPOSE3_PYTHON"
VERSION = "3.1.1.3"


def run_case(case, inputs):
    """One case -> (result array, seconds). Kinds:

    * segment: `_cellpose.segment` on inputs[case["image"]] (and "nuclei");
    * model_file: the same, with the built-in model's weight file given as a custom model;
    * diameter: Cellpose 3's automatic diameter of a 2D image, from its size model;
    * restore: a restoration model on a 2D image, in the network's 0-1 units.
    """
    from .. import _cellpose

    kind, model = case["kind"], case["model"]
    image = inputs[case["image"]]
    if kind == "restore":
        for _ in _cellpose.ensure_restoration_weights(model):
            pass
        restorer = _cellpose.get_restorer(model, False)
        t0 = time.perf_counter()
        out = np.asarray(restorer.eval(image.astype(np.float32), channels=None, diameter=case.get("diameter")))
        return out[..., 0], time.perf_counter() - t0  # (Y, X, 1); larger than the image when upsampled
    for _ in _cellpose.ensure_weights(model):
        pass
    if kind == "diameter":
        m = _cellpose.get_model(model, False)
        t0 = time.perf_counter()
        diam, _ = m.sz.eval(image, channels=[0, 0])
        return np.array([float(np.ravel(diam)[0])]), time.perf_counter() - t0
    name = model
    if kind == "model_file":
        name = str(_cellpose.models_dir() / _cellpose.CP3_FILES[model][0])
    nuclei = inputs[case["nuclei"]] if case.get("nuclei") else None
    _cellpose.get_model(name, False)  # loading is not timed
    t0 = time.perf_counter()
    labels = _cellpose.segment(image, nuclei, model=name, gpu=False, do_3D=case.get("do_3D", True),
                               anisotropy=case.get("anisotropy"), diameter=case.get("diameter"),
                               stitch_threshold=case.get("stitch_threshold", 0.0))
    return labels, time.perf_counter() - t0


def run_cases(cases, inputs):
    """{case id: array}, {case id: seconds}, and the Cellpose version that ran them."""
    from .. import _cellpose

    out, seconds = {}, {}
    for case in cases:
        out[case["id"]], seconds[case["id"]] = run_case(case, inputs)
    return out, seconds, _cellpose.engine("cyto3")


def available():
    """(True, "") when the reference environment is set and has Cellpose 3.1.1.3."""
    python = os.environ.get(PYTHON_ENV, "")
    if not python:
        return False, (f"no Cellpose {VERSION} environment ({PYTHON_ENV} is not set): "
                       "create one with cellpose==3.1.1.3 and IBIF napari (pip install --no-deps)")
    if not Path(python).exists():
        return False, f"{PYTHON_ENV}: {python} does not exist"
    code = ("import ibif_napari.vv.cellpose3_reference; from importlib.metadata import version; "
            "print(version('cellpose'))")
    probe = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=300)
    if probe.returncode:
        return False, f"the Cellpose 3 environment does not work: {probe.stderr.strip()[-300:]}"
    found = probe.stdout.strip()
    if found != VERSION:
        return False, f"the Cellpose 3 environment has Cellpose {found}, not {VERSION}"
    return True, ""


def run_reference(cases, inputs, folder, timeout=5400, python=None):
    """The cases on real Cellpose 3, in the environment of IBIF_VV_CELLPOSE3_PYTHON (or in a
    new process of another `python`: this one's, for a fair comparison of speed)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    np.savez_compressed(folder / "inputs.npz", **inputs)
    done = subprocess.run([python or os.environ[PYTHON_ENV], "-m", "ibif_napari.vv.cellpose3_reference", str(folder)],
                          capture_output=True, text=True, timeout=timeout)
    if done.returncode:
        raise RuntimeError(f"the Cellpose 3 run failed:\n{done.stderr[-2000:]}")
    results = dict(np.load(folder / "results.npz"))
    info = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    return results, info["seconds"], info["engine"]


def main(argv=None):
    folder = Path((argv or sys.argv[1:])[0])
    cases = json.loads((folder / "cases.json").read_text(encoding="utf-8"))
    inputs = dict(np.load(folder / "inputs.npz"))
    out, seconds, engine = run_cases(cases, inputs)
    np.savez_compressed(folder / "results.npz", **out)
    (folder / "results.json").write_text(json.dumps({"seconds": seconds, "engine": engine}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
