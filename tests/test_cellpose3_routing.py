"""With real Cellpose 4 installed, Cellpose 3's models and model files run through IBIF
napari's copy of Cellpose 3 (ibif_napari._cellpose3), and Cellpose 4's through Cellpose 4.
Needs Cellpose 4 and PyTorch (the CI job cellpose3-copy); skipped without them."""
import sys
from pathlib import Path

import numpy as np
import pytest

from ibif_napari import _cellpose

pytest.importorskip("torch")
pytest.importorskip("numba")
if (_cellpose.cellpose_major() or 0) < 4:
    pytest.skip("needs Cellpose 4", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).parent))
from _cellpose3_cases import images, weights  # noqa: E402


@pytest.fixture
def cp3_file(tmp_path, monkeypatch):
    """A Cellpose 3 model file (the network of tests/_cellpose3_cases.py) and a fresh cache."""
    from ibif_napari._cellpose3 import resnet_torch

    path = tmp_path / "my_cp3_cells"
    weights(resnet_torch.CPnet([2, 32, 64, 128, 256], 3, 3), seed=3, scale=0.12).save_model(str(path))
    monkeypatch.setattr(_cellpose, "_models", {})
    return str(path)


def test_the_copy_can_run_here():
    assert _cellpose.cellpose3_copy_available()
    names = _cellpose.builtin_models()
    assert names[0] == _cellpose.default_model() and names[-4:] == ["cyto3", "nuclei", "cyto2", "cyto"]


def test_model_files_are_told_apart_by_their_weights(cp3_file, tmp_path):
    import torch

    cp4 = tmp_path / "my_cp4_cells"
    torch.save({"W2": torch.zeros(2), "encoder.patch_embed.proj.weight": torch.zeros(1)}, cp4)
    assert _cellpose.uses_cellpose3(cp3_file)
    assert not _cellpose.uses_cellpose3(str(cp4))
    assert not _cellpose.uses_cellpose3(_cellpose.default_model())
    assert _cellpose.engine(cp3_file) == "Cellpose 3.1.1.3 (built into IBIF napari)"
    assert _cellpose.engine("cpsam_v2").startswith("Cellpose 4.")


def test_a_cellpose3_model_file_segments_with_the_copy_next_to_cellpose4(cp3_file):
    from ibif_napari._cellpose3 import models as cp3_models

    _, stack = images()
    labels = _cellpose.segment(stack, model=cp3_file, do_3D=True, cellprob_threshold=-6,
                               flow_threshold=0.0, min_size=-1, diameter=30)
    assert type(_cellpose.get_model(cp3_file)) is cp3_models.CellposeModel
    assert "cellpose.models" in sys.modules  # Cellpose 4 is loaded too, in the same process
    assert labels.shape == stack.shape and labels.dtype == np.uint16
    assert labels.max() > 0
    # per plane with a nuclear channel: Cellpose 3's channels=[1, 2]
    labels2 = _cellpose.segment(stack, stack, model=cp3_file, do_3D=False, stitch_threshold=0.2,
                                cellprob_threshold=-6, flow_threshold=0.0, diameter=30)
    assert labels2.shape == stack.shape
