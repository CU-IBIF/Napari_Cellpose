"""Noise2Void denoising: hiding pixels, training, tiles, the Processing step in 2D and 3D,
saving a network and using it again, and that a server cannot be asked to save one."""
import io

import numpy as np
import pytest

from ibif_napari import _processing
from ibif_napari._processing import Pipeline, Stack, denoising

torch = pytest.importorskip("torch")
from ibif_napari._restoration import models, n2v  # noqa: E402


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("IBIF_NAPARI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("IBIF_NAPARI_RESTORATION_MODELS", raising=False)


def scene(shape, seed=0, noise=0.3):
    """Smooth blobs, and the same with independent noise."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    clean = gaussian_filter(rng.normal(size=shape), (0,) * (len(shape) - 3) + (2,) * min(3, len(shape)))
    clean = 100 + 50 * clean / clean.std()
    return clean.astype(np.float32), (clean + rng.normal(0, 50 * noise * 3, shape)).astype(np.float32)


def rms(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def run(stack, **params):
    return Pipeline.from_dict({"steps": [{"key": "n2v_denoising", "params": {"gpu": False, **params}}]}).run(stack)


def test_hidden_pixels_do_not_show_their_own_value():
    x = torch.zeros(2, 1, 32, 32)
    x[0, 0, 10, 10] = 1000.0
    out, mask = n2v.hide(x, share=1.0)
    assert mask.all() and out.max() == 0  # the median of the neighbours, never the pixel itself
    y = torch.rand(1, 1, 3, 16, 16)
    out, mask = n2v.hide(y, share=0.05, generator=torch.Generator().manual_seed(0))
    assert 0 < mask.sum() < y.numel() / 4 and torch.equal(out[~mask], y[~mask])


@pytest.mark.parametrize("dims, shape", [(2, (90, 77)), (3, (5, 70, 61))])
def test_tiles_give_the_whole_images_result(dims, shape):
    image = scene(shape)[1]
    model, history = n2v.train([image], dims, steps=3, width=4)
    whole = n2v.predict(model, image, tile=0)
    assert whole.shape == shape and whole.dtype == np.float32 and len(history) == 1
    assert np.allclose(n2v.predict(model, image, tile=30), whole, atol=1e-2 * image.std())
    again, _ = n2v.train([image], dims, steps=3, width=4)
    assert np.array_equal(n2v.predict(again, image, tile=0), whole)  # same seed, same network


def test_denoises_2d_and_keeps_the_shape():
    clean, noisy = scene((2, 3, 64, 80))
    result = run(Stack({"GFP": noisy}, "TZYX"), steps=120)
    out = result.stack.channels["GFP"]
    assert out.shape == noisy.shape and rms(out, clean) < 0.6 * rms(noisy, clean)
    row = result.steps[0]["records"][0]
    assert row["mode"] == "2D" and row["images trained on"] == 6
    assert "neural network" in result.steps[0]["summary"]


def test_denoises_3d():
    clean, noisy = scene((8, 48, 48))
    out = run(Stack({"GFP": noisy}, "ZYX"), steps=60, mode=denoising.STACKS).stack.channels["GFP"]
    assert rms(out, clean) < 0.7 * rms(noisy, clean)
    with pytest.raises(ValueError, match="needs a Z stack"):
        run(Stack({"GFP": noisy}, "TYX"), mode=denoising.STACKS)
    with pytest.raises(ValueError, match="at least 4 planes"):
        run(Stack({"GFP": noisy[:3]}, "ZYX"), mode=denoising.STACKS)


def test_a_saved_network_is_offered_and_gives_the_same_result():
    noisy = scene((2, 48, 48))[1]
    stack = Stack({"s GFP": noisy, "s DAPI": noisy * 2}, "TYX", {"Y": 0.5, "X": 0.5})
    first = run(stack, steps=50, save_as="my cells")
    assert [r["saved as"] for r in first.steps[0]["records"]] == ["my cells s GFP", "my cells s DAPI"]
    options = _processing.get("n2v_denoising").params[0].options
    assert options == (denoising.TRAIN, "my cells s DAPI", "my cells s GFP")
    assert "my cells s GFP" not in _processing.get("dl_deconvolution").params[0].options
    only = Stack({"s GFP": noisy}, "TYX")
    again = run(only, model="my cells s GFP")
    assert np.array_equal(again.stack.channels["s GFP"], first.stack.channels["s GFP"])
    card = models.get("my cells s GFP").card
    assert card["architecture"]["name"] == "N2V" and card["training"]["steps"] == 50
    with pytest.raises(ValueError, match="already a model"):
        run(stack, steps=50, save_as="my cells")
    with pytest.raises(ValueError, match="cannot be a model name"):
        run(only, steps=50, save_as="../elsewhere")


def test_cancel_stops_the_training():
    def stop(fraction, message):
        if "training" in message:
            raise _processing.Cancelled()

    pipe = Pipeline.from_dict({"steps": [{"key": "n2v_denoising", "params": {"gpu": False, "save_as": "x"}}]})
    with pytest.raises(_processing.Cancelled):
        pipe.run(Stack({"GFP": scene((2, 32, 32))[1]}, "TYX"), stop)
    assert not models.available("N2V")


def test_a_server_does_not_save_networks():
    from ibif_napari._processing import remote
    from ibif_napari._process import wait
    from ibif_napari._remote import RemoteError, RemoteProcess

    stack = Stack({"GFP": np.zeros((2, 32, 32), np.float32)}, "TYX")
    pipe = Pipeline.from_dict({"steps": [{"key": "n2v_denoising", "params": {"save_as": "x"}}]})
    with np.load(io.BytesIO(remote.encode_request(stack, pipe))) as z:
        with pytest.raises(ValueError, match="this computer only"):
            remote.check_request(dict(z), 1e9)
    with pytest.raises(RemoteError, match="this computer only"):  # said before connecting
        wait(RemoteProcess("http://127.0.0.1:9", "none", name="s").process(stack, pipe))


def test_flat_images_are_refused():
    with pytest.raises(ValueError, match="empty"):
        run(Stack({"GFP": np.ones((2, 32, 32), np.float32)}, "TYX"))


def test_measurement_warns_and_methods_cite():
    from types import SimpleNamespace

    from ibif_napari import _measure
    from ibif_napari.protocol import methods

    layer = SimpleNamespace(metadata={"ibif_processing": [{"key": "n2v_denoising", "title": denoising.TITLE}]})
    assert _measure.restored_by_network(layer) == [denoising.TITLE]
    refs = set()
    methods._sentence({"step": "processing", "settings": {"steps": layer.metadata["ibif_processing"]}}, refs)
    assert "noise2void" in refs


def test_panel_edits_the_name(request):
    pytest.importorskip("napari")
    qtbot = request.getfixturevalue("qtbot")
    from napari.components import ViewerModel

    from ibif_napari._processing_widget import ProcessingWidget

    w = ProcessingWidget(ViewerModel())
    qtbot.addWidget(w)
    w.add_step("n2v_denoising")
    w.editor("save_as").setText("my cells")
    assert w.pipeline.steps[0].params["save_as"] == "my cells"
