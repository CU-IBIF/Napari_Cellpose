"""Illumination correction (BaSiC): the port against BaSiCPy, the Processing step on every kind
of stack, reusing a field, the Z decay, the panel, and server runs."""
from pathlib import Path

import numpy as np
import pytest

from ibif_napari import _processing
from ibif_napari._processing import Pipeline, Stack, _basic
from ibif_napari._processing import illumination as I

REFERENCE = Path(__file__).with_name("data") / "basicpy_reference.npz"


def field(shape=(256, 320), depth=0.9):
    y, x = [(np.arange(s) + 0.5) / s for s in shape]
    f = 1 - depth * ((y[:, None] - 0.42) ** 2 + (x[None] - 0.58) ** 2)
    return (f / f.mean()).astype(np.float32)


def cells(n, shape=(256, 320), seed=0, background=150.0):
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    out = np.zeros((n, *shape), np.float32)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    for im in out:
        for _ in range(25):
            y, x, r = rng.uniform(0, shape[0]), rng.uniform(0, shape[1]), rng.uniform(5, 8)
            im[(yy - y) ** 2 + (xx - x) ** 2 < r * r] = rng.uniform(300, 900)
        im[:] = gaussian_filter(im, 1) + background
    return out


def run(stack, **params):
    return Pipeline([_processing.PipelineStep("illumination", params)]).run(stack)


def error(got, truth):
    r = got / truth
    return float(np.sqrt(np.mean((r / r.mean() - 1) ** 2)))


@pytest.mark.parametrize("dark", [0, 1])
def test_the_fit_equals_basicpy(dark):
    """Made with BaSiCPy 2.0.0 (PyTorch 2.16, CPU), default settings, get_darkfield off / on."""
    with np.load(REFERENCE) as z:
        flat, d = _basic.fit(z["images"], darkfield=bool(dark))
        assert np.abs(flat - z[f"flat{dark}"]).max() < 1e-5
        assert np.abs(d - z[f"dark{dark}"]).max() < 1e-2  # intensity units, of about 200


def test_shading_is_removed_per_channel_and_the_offset_kept():
    truth, fa, fb = cells(12), field(), field(depth=0.4)[:, ::-1]
    stack = Stack({"A": (truth * fa + 100).astype(np.uint16), "B": truth * fb + 100}, "TYX", {"Y": 0.5, "X": 0.5})
    result = run(stack, offset=100)
    for name, f in (("A", fa), ("B", fb)):
        out = result.stack.channels[name]
        assert out.shape == truth.shape and out.dtype == np.float32
        assert error(np.ones_like(f), f) > 0.04 and error(out - 100, truth) < 0.02
    rows = result.steps[0]["records"]
    assert [r["channel"] for r in rows] == ["A", "B"] and rows[0]["images used"] == 12
    assert "A field" in result.steps[0]["summary"]


@pytest.mark.parametrize("axes, lead", [("ZYX", (12,)), ("TZYX", (3, 4)), ("PTZYX", (2, 2, 3)), ("TPYX", (6, 2))])
def test_every_kind_of_stack(axes, lead):
    truth = cells(12).reshape(*lead, 256, 320)
    out = run(Stack({"A": truth * field()}, axes)).stack
    assert out.axes == axes and error(out.channels["A"], truth) < 0.02


def test_even_images_stay_as_they_are():
    truth = cells(12)
    assert error(run(Stack({"A": truth}, "TYX")).stack.channels["A"], truth) < 0.02


def test_each_position_on_its_own():
    truth = np.stack([cells(10, seed=1), cells(10, seed=2)])
    shaded = truth * np.stack([field(), field()[::-1]])[:, None]
    stack = Stack({"A": shaded}, "PTYX")
    alone = run(stack, estimate_from=I.EACH)
    together = run(stack)
    assert error(alone.stack.channels["A"], truth) < 0.02 < error(together.stack.channels["A"], truth)
    assert [r["P"] for r in alone.steps[0]["records"]] == [0, 1]
    assert "A P1 field" in alone.steps[0]["summary"]


def test_one_image_needs_a_field_found_before():
    truth = cells(12)
    first = run(Stack({"day1 GFP": truth * field()}, "TYX"))
    single = Stack({"day2 GFP": cells(1, seed=9)[0] * field()}, "YX")
    with pytest.raises(ValueError, match="at least 3 images"):
        run(single)
    fields = I.fields_of({"ibif_processing": first.steps})
    assert list(fields) == ["day1 GFP"]
    pipe = Pipeline([_processing.PipelineStep("illumination", {"field": fields})])
    again = Pipeline.from_json(pipe.to_json()).run(single)  # through a saved pipeline
    assert error(again.stack.channels["day2 GFP"], cells(1, seed=9)[0]) < 0.02
    assert again.steps[0]["records"][0]["field from"] == "day1 GFP"
    with pytest.raises(ValueError, match="no channel that matches"):
        run(Stack({"day2 DAPI": truth[0]}, "YX"), field=fields)
    with pytest.raises(ValueError, match="not valid"):
        run(Stack({"day1 GFP": truth[0]}, "YX"), field={"day1 GFP": {"flat": [[0, 1], [1, 1]]}})
    # The kept grid gives exactly the correction of the run that estimated it.
    same = run(Stack({"day1 GFP": truth * field()}, "TYX"), field=fields)
    assert np.array_equal(same.stack.channels["day1 GFP"], first.stack.channels["day1 GFP"])


def test_z_decay():
    rng = np.random.default_rng(0)
    truth = np.stack([cells(12, seed=s) for s in (1, 2)])  # T, Z, Y, X
    dim = np.exp(-0.05 * 2.0 * np.arange(12))[:, None, None]
    noisy = rng.poisson(truth * dim).astype(np.float32)
    stack = Stack({"A": noisy}, "TZYX", {"Z": 2.0, "Y": 0.5, "X": 0.5})
    result = run(stack, flatfield=False, z_decay=True)
    decay = result.steps[0]["records"][0]["Z decay (1/µm)"]
    assert decay[0] == pytest.approx(0.05, abs=0.006)
    out = result.stack.channels["A"]
    assert np.allclose(out[:, 0], noisy[:, 0])  # the bright end keeps its brightness
    planes = out.mean((0, 2, 3)) / truth.mean((0, 2, 3))
    assert planes.max() / planes.min() < 1.15
    noise = Stack({"A": rng.normal(100, 5, (6, 64, 64))}, "ZYX", {"Z": 1.0})
    quiet = run(noise, flatfield=False, z_decay=True)
    assert np.allclose(quiet.stack.channels["A"], noise.channels["A"], rtol=1e-5)
    assert "too little signal" in quiet.steps[0]["summary"]
    with pytest.raises(ValueError, match="needs a Z stack"):
        run(Stack({"A": truth[0]}, "TYX"), z_decay=True)


def test_what_cannot_run_says_why():
    with pytest.raises(ValueError, match="tick at least one"):
        run(Stack({"A": cells(4)}, "TYX"), flatfield=False)
    with pytest.raises(ValueError, match="at least 3 images"):
        run(Stack({"A": np.zeros((5, 64, 64))}, "TYX"))


def test_grids_are_read_back_at_any_size():
    line = np.linspace(0.5, 1.5, 32)[None].repeat(32, 0)
    big = I.expand(line, (100, 640))
    x = (np.arange(640) + 0.5) / 640 * 32 - 0.5
    assert np.allclose(big, np.interp(x, [-1, 32], [0.5 - 1 / 31, 1.5 + 1 / 31])[None], atol=1e-5)


# ---- the panel -----------------------------------------------------------------------------------

def test_panel_shows_and_reuses_the_field(qtbot):
    from napari.components import ViewerModel
    from qtpy.QtCore import Qt

    from ibif_napari._processing_widget import ProcessingWidget

    v = ViewerModel()
    truth = cells(8)
    v.add_image(truth * field(), name="a GFP", metadata={"ibif_axes": "TYX"}, scale=(1, 0.5, 0.5))
    v.add_image(truth[0] * field(), name="b GFP", metadata={"ibif_axes": "YX"}, scale=(0.5, 0.5))
    w = ProcessingWidget(v)
    qtbot.addWidget(w)
    assert not w.fields_box.isVisibleTo(w)
    w.check_channels(["a GFP"])
    w.add_step("illumination")
    assert "Estimated" in w.editor("field").label.text()
    w.run()
    qtbot.waitUntil(lambda: w._worker is None, timeout=30000)
    assert w.fields_box.isVisibleTo(w) and "a GFP field" in w.status.text()
    shown = w.show_field()
    assert shown.data.shape == truth.shape[-2:] and error(shown.data, field()) < 0.02
    w.reuse_field()
    assert len(w.pipeline) == 1 and "Given for a GFP" in w.editor("field").label.text()
    for i in range(w.channels.count()):
        w.channels.item(i).setCheckState(Qt.Checked if w.channels.item(i).text() == "b GFP" else Qt.Unchecked)
    w.run()
    qtbot.waitUntil(lambda: w._worker is None, timeout=30000)
    assert error(v.layers["b GFP [processed]"].data, truth[0]) < 0.02
    w.editor("field").clear()
    assert w.pipeline.steps[0].params["field"] == {}


def test_methods_text_cites_basic():
    from ibif_napari.protocol import methods

    refs = set()
    text = methods._sentence({"step": "processing", "settings": {"steps": [
        {"key": "illumination", "title": I.TITLE}]}}, refs)
    assert "Illumination correction" in text and "basic" in refs
