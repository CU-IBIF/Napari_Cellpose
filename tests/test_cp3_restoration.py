"""Processing -> Cellpose 3 restoration: Cellpose 3's denoise / deblur / upsample / one-click
networks, plane by plane (ibif_napari._processing.cp3_restoration)."""
import functools
import http.server
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from ibif_napari import _cellpose, _processing
from ibif_napari._processing import cp3_restoration as R

PARAMS = {"task": "denoise", "trained_on": "cells (cyto3)", "diameter": 0.0, "rescale_back": True, "gpu": False}


class FakeRestorer:
    """Like Cellpose 3's DenoiseModel.eval on a 2D plane: (Y, X, 1) in 0-1 units, enlarged
    by `ratio` when upsampling."""

    def __init__(self, ratio=1):
        self.ratio, self.calls = ratio, []

    def eval(self, x, channels=None, diameter=None):
        self.calls.append((x.shape, diameter))
        low, high = np.percentile(x, (1, 99))
        out = (x - low) / (high - low)
        out = np.kron(out, np.ones((self.ratio, self.ratio))) if self.ratio > 1 else out
        return out[..., None].astype(np.float32)


@pytest.fixture
def fake(monkeypatch):
    restorer = FakeRestorer()
    monkeypatch.setattr(_cellpose, "cellpose3_available", lambda: True)
    monkeypatch.setattr(_cellpose, "ensure_restoration_weights", lambda name: iter(()))
    monkeypatch.setattr(_cellpose, "get_restorer", lambda name, gpu=False: restorer)
    monkeypatch.setattr(_cellpose, "gpu_available", lambda: False)
    monkeypatch.setattr(_cellpose, "engine", lambda name: "Cellpose 3.1.1.3 (built into IBIF napari)")
    return restorer


def _stack():
    rng = np.random.default_rng(0)
    data = (rng.random((2, 3, 16, 20)) * 1000 + 100).astype(np.uint16)  # TZYX
    return _processing.Stack({"GFP": data, "DAPI": data[..., ::-1].copy()}, "TZYX", {"Z": 1.0, "Y": .2, "X": .2})


def test_step_is_in_the_library_and_names_its_models():
    spec = _processing.get(R.KEY)
    assert spec.available and spec.category == "Restoration" and spec.title == "Cellpose 3 restoration"
    assert R.model_name(PARAMS) == "denoise_cyto3"
    assert R.model_name({**PARAMS, "task": "one-click (denoise, deblur, upsample)", "trained_on": "nuclei"}) \
        == "oneclick_nuclei"
    with pytest.raises(ValueError):
        _cellpose.restoration_model("sharpen", "cyto3")


def test_every_plane_of_every_channel_is_restored_back_in_its_range(fake):
    stack = _stack()
    pipe = _processing.Pipeline()
    pipe.add(R.KEY, {"diameter": 25.0})
    result = pipe.run(stack)
    out = result.stack
    assert out.shape == stack.shape and out.axes == "TZYX" and set(out.channels) == {"GFP", "DAPI"}
    assert len(fake.calls) == 2 * 3 * 2 and all(c == ((16, 20), 25.0) for c in fake.calls)
    plane, restored = stack.channels["GFP"][1, 2].astype(np.float32), out.channels["GFP"][1, 2]
    np.testing.assert_allclose(restored, plane, rtol=1e-4)  # the fake changes nothing but the units
    step = result.steps[0]
    assert "Restored by a neural network" in step["summary"] and "'denoise_cyto3'" in step["summary"]
    assert step["records"][0]["model"] == "denoise_cyto3" and step["records"][0]["planes"] == 6


def test_normalised_units_on_request_and_upsampled_planes_come_back_to_size(fake):
    stack = _stack()
    out, records, summary = R.restore_stack(stack, {**PARAMS, "rescale_back": False}, None)
    assert 0 <= np.percentile(out.channels["GFP"], 50) <= 1 and "normalised units" in summary
    fake.ratio = 2
    out, _, _ = R.restore_stack(stack, {**PARAMS, "task": "upsample", "diameter": 15.0}, None)
    assert out.shape == stack.shape and out.channels["GFP"].dtype == np.float32


def test_a_2d_image_and_a_missing_cellpose(fake, monkeypatch):
    img = _processing.Stack({"BF": np.arange(400, dtype=np.float32).reshape(20, 20)}, "YX")
    out, _, _ = R.restore_stack(img, PARAMS, None)
    assert out.shape == (20, 20)
    monkeypatch.setattr(_cellpose, "cellpose3_available", lambda: False)
    with pytest.raises(ValueError, match="needs Cellpose"):
        R.restore_stack(img, PARAMS, None)


def test_measuring_and_methods_know_a_restored_image():
    from ibif_napari import _measure
    from ibif_napari.protocol.methods import _sentence

    class Layer:
        metadata = {"ibif_processing": [{"key": R.KEY, "title": R.TITLE}]}

    assert _measure.restored_by_network(Layer()) == [R.TITLE]
    refs = set()
    _sentence({"step": "processing", "settings": {"steps": [{"key": R.KEY, "title": R.TITLE}]}}, refs)
    assert "cellpose3" in refs


def test_restoration_weights_download_from_cellpose_org(tmp_path, monkeypatch):
    site = tmp_path / "site"
    site.mkdir()
    (site / "deblur_nuclei").write_bytes(b"w" * 5000)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site))
    handler.log_message = lambda *a: None
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        monkeypatch.setattr(_cellpose, "CP3_URL", f"http://127.0.0.1:{httpd.server_address[1]}/")
        monkeypatch.setenv("CELLPOSE_LOCAL_MODELS_PATH", str(tmp_path / "models"))
        for var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
            monkeypatch.delenv(var, raising=False)
        messages = list(_cellpose.ensure_restoration_weights("deblur_nuclei"))
        assert messages and (tmp_path / "models" / "deblur_nuclei").read_bytes() == b"w" * 5000
        assert list(_cellpose.ensure_restoration_weights("deblur_nuclei")) == []
    finally:
        httpd.shutdown()


# ---- real Cellpose 3 code (the copy next to Cellpose 4), with stand-in weights ---------------

def test_restoration_runs_on_the_copy_next_to_cellpose4(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("numba")
    if not _cellpose.cellpose3_copy_available():
        pytest.skip("needs Cellpose 4")
    sys.path.insert(0, str(Path(__file__).parent))
    from _cellpose3_cases import weights

    from ibif_napari._cellpose3 import denoise, resnet_torch

    monkeypatch.setenv("CELLPOSE_LOCAL_MODELS_PATH", str(tmp_path))
    monkeypatch.setattr(_cellpose, "_restorers", {})
    weights(resnet_torch.CPnet([1, 32, 64, 128, 256], 1, 3), seed=1).save_model(str(tmp_path / "denoise_cyto3"))
    stack = _stack()
    pipe = _processing.Pipeline()
    pipe.add(R.KEY, {"rescale_back": False})
    out = pipe.run(stack).stack
    assert out.shape == stack.shape
    direct = denoise.DenoiseModel(gpu=False, pretrained_model=str(tmp_path / "denoise_cyto3"), nchan=1)
    want = np.asarray(direct.eval(stack.channels["DAPI"][1, 0].astype(np.float32), channels=None))[..., 0]
    np.testing.assert_allclose(out.channels["DAPI"][1, 0], want, rtol=1e-5, atol=1e-6)
