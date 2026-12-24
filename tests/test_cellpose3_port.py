"""IBIF napari's copy of Cellpose 3.1.1.3 (ibif_napari._cellpose3) gives the same results as
real Cellpose 3.1.1.3, whose results are saved in tests/data/cellpose3_reference.npz
(made by tests/make_cellpose3_reference.py). Needs PyTorch; skipped without it."""
import ast
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
PACKAGE = HERE.parent / "src" / "ibif_napari" / "_cellpose3"
REFERENCE = HERE / "data" / "cellpose3_reference.npz"
sys.path.insert(0, str(HERE))


def test_copy_never_imports_the_installed_cellpose():
    """An absolute `cellpose` import would load the installed Cellpose 4 instead."""
    for path in PACKAGE.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                names = [node.module or ""]
            else:
                continue
            assert not any(n == "cellpose" or n.startswith("cellpose.") for n in names), path.name


def test_package_has_its_licence_and_loads_nothing_until_asked():
    assert "Howard Hughes Medical Institute" in (PACKAGE / "LICENSE").read_text(encoding="utf-8")
    assert (PACKAGE / "VENDORED.md").exists()
    code = ("import sys, ibif_napari._cellpose3 as cp3; "
            "print(cp3.CELLPOSE_VERSION, 'torch' in sys.modules, 'ibif_napari._cellpose3.models' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["3.1.1.3", "False", "False"]


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    pytest.importorskip("torch")
    for module in ("numba", "cv2", "fastremap", "fill_voids"):
        pytest.importorskip(module)
    from _cellpose3_cases import run_cases

    return run_cases("ibif_napari._cellpose3", tmp_path_factory.mktemp("cp3"))


@pytest.fixture(scope="module")
def reference():
    return dict(np.load(REFERENCE))


@pytest.mark.parametrize("case", ["2d", "stitch", "3d"])
def test_masks_match_real_cellpose3(results, reference, case):
    got, want = results[f"{case}_masks"], reference[f"{case}_masks"]
    assert got.shape == want.shape
    assert want.max() > 0, "the reference should have objects"
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("key", ["2d_dP", "2d_prob", "stitch_dP", "stitch_prob", "3d_dP", "3d_prob", "restored"])
def test_flows_and_restoration_match_real_cellpose3(results, reference, key):
    for part in ("sum", "abs", "at"):
        np.testing.assert_allclose(results[f"{key}_{part}"], reference[f"{key}_{part}"], rtol=1e-5, atol=1e-5,
                                   err_msg=f"{key}_{part}")


def test_restored_shape(results, reference):
    np.testing.assert_array_equal(results["restored_shape"], reference["restored_shape"])


def test_reference_is_small():
    assert REFERENCE.stat().st_size < 200_000
    assert zipfile.is_zipfile(REFERENCE)
