"""Click to segment: where it looks, what it keeps ready, the tab, and the record."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage as ndi

from ibif_napari import _clicks

MODEL = _clicks.DEFAULT_MODEL


def _stack():
    """Two bright objects in 5 planes of 60 x 80: one on planes 1-3 with a hole on plane 2, one on
    every plane."""
    data = np.zeros((5, 60, 80), np.uint16)
    data[1:4, 10:20, 10:25] = 1000
    data[2, 14:16, 14:17] = 0
    data[:, 35:50, 40:60] = 1000
    return data


class Network:
    """Finds the bright area that was clicked on; a click elsewhere on it takes its half away."""

    def __init__(self):
        self.encoded = []

    def encode(self, image):
        self.encoded.append(image)
        return image

    def decode(self, image, points, labels, shape):
        assert image.shape == tuple(shape)
        parts = ndi.label(image > 0.5)[0]
        found = np.zeros(shape, bool)
        for (x, y), on in zip(np.rint(points).astype(int), labels):
            if on:
                found |= (parts == parts[y, x]) & (parts > 0)
            else:
                found[:, x:] = False
        return np.where(found, 1.0, -1.0), 0.9

    def follow(self, planes, shape, prompts, patience=2):
        fetch, count = planes
        stack = np.stack([fetch(z) for z in range(count)])
        parts = ndi.label(stack > 0.5)[0]
        z, (points, _) = next((z, p) for z, p in prompts.items() if 1 in p[1])
        x, y = np.rint(points[0]).astype(int)
        for i in range(count):
            yield i, np.where(parts[i] == parts[z, y, x], 1.0, -1.0)


@pytest.fixture
def network(monkeypatch):
    net = Network()
    monkeypatch.setattr(_clicks, "get_model", lambda name=MODEL, gpu=False: net)
    monkeypatch.setattr(_clicks, "_ready", type(_clicks._ready)())
    monkeypatch.setattr(_clicks, "_stack", {})
    monkeypatch.setattr(_clicks, "_following", None)
    return net


class Process:
    """Runs the module here, as its process would."""

    def __init__(self):
        self.loaded, self.asked = set(), []

    def load(self, name, gpu=False):
        self.loaded.add((name, gpu))
        yield f"Loading {name}…"

    def call(self, op, *args, **kwargs):
        yield None
        if op == "info":
            return {"device": "CPU"}
        self.asked.append((args[0], kwargs))
        return _clicks.segment(*args, **kwargs)

    def cancel(self):
        pass


# ---- the module ---------------------------------------------------------------------------------

def test_the_area_looked_at():
    assert _clicks.view_window((500, 700), [[10, 10]]) == ((0, 500), (0, 700))
    window = _clicks.view_window((5000, 5000), [[1000, 2000]])
    assert all(b - a == 768 for a, b in window)
    assert _clicks.view_window((5000, 5000), [[1010, 1990]]) == window  # near each other: the same one
    for y, x in ((0, 0), (4999, 4999), (511, 512), (2600, 77)):  # never closer to its side than the rim
        for (a, b), at in zip(_clicks.view_window((5000, 5000), [[y, x]]), (y, x)):
            assert b - a == 768 and (at - a >= 128 or a == 0) and (b - at > 128 or b == 5000)
    wide = _clicks.view_window((5000, 5000), [[1000, 2000], [1000, 3000]])
    assert wide[1][0] <= 2000 and wide[1][1] > 3000 and wide[0] == window[0]
    assert _clicks.view_window((5000, 5000), [[1000, 2000]], view=1536)[0][1] - \
        _clicks.view_window((5000, 5000), [[1000, 2000]], view=1536)[0][0] == 1536


def test_an_object_that_runs_out_of_the_area():
    mask = np.zeros((10, 10), bool)
    mask[4:, 4] = True
    assert _clicks.touches_edge(mask, ((0, 10), (0, 10)), (20, 20))
    assert not _clicks.touches_edge(mask, ((10, 20), (0, 10)), (20, 20))  # that is the image's own side


def test_tidy_keeps_what_was_clicked_and_fills_holes():
    mask = np.zeros((20, 20), bool)
    mask[2:10, 2:10] = True
    mask[4:6, 4:6] = False
    mask[15, 15] = True
    out = _clicks.tidy(mask, [[3, 3]], [1])
    assert out[2:10, 2:10].all() and out.sum() == 64
    assert not _clicks.tidy(mask, [[3, 3], [4, 4]], [1, 0])[4:6, 4:6].any()  # the hole is not the object
    assert _clicks.tidy(mask, [[12, 12]], [1]).sum() == 64  # a click beside it: the largest part
    assert not _clicks.tidy(np.zeros((4, 4), bool), [[1, 1]], [1]).any()


def test_an_image_is_prepared_once(network, monkeypatch):
    image = _stack()[2]
    ask = dict(points=[[12, 12]], labels=[1])
    assert _clicks.plane("a", **ask) is None and not network.encoded
    mask, sure = _clicks.plane("a", image=image, **ask)
    assert mask.sum() == 150 and sure == 0.9  # with its hole filled
    assert _clicks.plane("a", points=[[40, 50]], labels=[1])[0].sum() == 300 and len(network.encoded) == 1
    assert network.encoded[0].min() == 0 and network.encoded[0].max() == 1
    monkeypatch.setattr(_clicks, "KEEP", 1)
    _clicks.plane("b", image=image, **ask)
    assert _clicks.plane("a", **ask) is None  # the oldest makes way


def test_a_stack_is_followed(network):
    ask = dict(clicks={2: ([[12, 12]], [1])})
    assert _clicks.stack("s", **ask) is None and _clicks.stack("s", data=_stack(), **ask)
    found = {}
    while (one := _clicks.following()) is not None:
        found[one[0]] = one[1]
    assert [int(found[z].sum()) for z in range(5)] == [0, 150, 150, 150, 0]
    assert _clicks.stack("s", **ask) and len(list(iter(_clicks.following, None))) == 5 and len(network.encoded) == 5


def test_unknown_models_are_refused():
    with pytest.raises(ValueError, match="hvit_t_cells"):
        _clicks.check_model("vit_h")


def test_the_real_network_runs_without_its_weights():
    """`sam2` 1.1.0 with random weights: shapes, both ways through a stack, and corrections."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("sam2")
    from hydra import compose
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from ibif_napari import _click_predictor

    config = _clicks.MODELS[MODEL].config
    cfg = compose(config_name=config)
    OmegaConf.resolve(cfg)
    torch.manual_seed(0)
    net = _click_predictor.build(config, instantiate(cfg.model, _recursive_=True).state_dict(), "cpu")
    image = np.random.default_rng(0).random((30, 50), np.float32)
    ready = net.encode(image)
    scores, sure = net.decode(ready, [[20, 10], [3, 3]], [1, 0], image.shape)
    assert scores.shape == image.shape and 0 <= sure <= 1
    planes = (lambda z: ready, 4)
    seen = [z for z, s in net.follow(planes, image.shape, {1: ([[20, 10]], [1])}, patience=9) if s.shape == image.shape]
    assert seen == [1, 2, 3, 1, 0]
    corrected = net.follow(planes, image.shape, {1: ([[20, 10], [22, 10]], [1, 1]), 3: ([[3, 3]], [0])}, patience=9)
    assert len(list(corrected)) == 10  # followed, corrected, followed again
    with pytest.raises(ValueError, match="at least one plane"):
        list(net.follow(planes, image.shape, {1: ([[20, 10]], [0])}))


# ---- the Segmentation tab ---------------------------------------------------------------------

napari = pytest.importorskip("napari")


@pytest.fixture
def tab(qtbot, monkeypatch, network):
    from napari.components import ViewerModel

    from ibif_napari import _record
    from ibif_napari._clicks_widget import ClicksWidget

    process = Process()
    monkeypatch.setattr(_clicks, "get_process", lambda: process)
    monkeypatch.setattr(_clicks, "available", lambda: (True, ""))
    monkeypatch.setattr(_clicks, "is_downloaded", lambda name=MODEL: True)
    v = ViewerModel()
    _record.track(v)
    v.add_image(np.stack([_stack(), _stack()]), name="DAPI", scale=(1, 2.0, 0.5, 0.5), translate=(0, 10, 5, 5),
                metadata={"ibif_axes": "TZYX"})
    w = ClicksWidget(v)
    qtbot.addWidget(w)
    w.start_btn.setChecked(True)
    return w, v, process


def _click(w, qtbot, *at, on=True):
    w.click(at, on=on)
    _wait(w, qtbot)


def _wait(w, qtbot):
    qtbot.waitUntil(lambda: w._worker is None and not w._again, timeout=20000)


def test_tab_outlines_corrects_and_adds(tab, qtbot, network):
    w, v, process = tab
    assert not w.add_btn.isEnabled() and v.layers.selection.active is w.points
    _click(w, qtbot, 1, 2, 12, 12)
    assert "150 pixels on 1 plane" in w.status.text() and w.preview.data.sum() == 150
    world = np.argwhere(w.preview.data)[0] * w.preview.scale + w.preview.translate  # over the object
    assert tuple(world) == (1, 14, 10, 10)
    _click(w, qtbot, 1, 2, 12, 14, on=False)
    assert w.preview.data.sum() == 40 and len(w.points.data) == 2 and len(network.encoded) == 1
    w.undo_click()
    _wait(w, qtbot)
    assert w.preview.data.sum() == 150
    assert w.add_object() == 1
    layer = v.layers["DAPI clicked"]
    assert layer.data.shape == (2, 5, 60, 80) and layer.data.sum() == 150 and (layer.data[1, 2, 10:20, 10:25] == 1).all()
    assert tuple(layer.scale) == (1, 2.0, 0.5, 0.5) and layer.metadata["ibif_axes"] == "TZYX"
    assert not w.clicks and not w.preview.data.any() and w.target.currentText() == "DAPI clicked"
    _click(w, qtbot, 1, 2, 40, 50)
    assert w.add_object() == 2 and (layer.data == 2).sum() == 300
    layer.undo()
    assert (layer.data == 2).sum() == 0 and (layer.data == 1).sum() == 150
    w.start_btn.setChecked(False)
    assert {l.name for l in v.layers} == {"DAPI", "DAPI clicked"}


def test_tab_follows_through_z(tab, qtbot):
    w, v, process = tab
    _click(w, qtbot, 0, 2, 12, 12)
    w.follow()
    _wait(w, qtbot)
    assert "450 pixels on 3 planes" in w.status.text()
    _click(w, qtbot, 0, 1, 12, 12, on=False)  # once followed, a correction follows again
    assert [a for a, _ in process.asked if a != "next"] == ["plane", "plane", "stack", "stack", "stack"]
    w.add_object()
    data = v.layers["DAPI clicked"].data
    assert data[0].any(axis=(1, 2)).tolist() == [False, True, True, True, False] and not data[1].any()


def test_tab_adds_to_an_existing_segmentation(tab, qtbot):
    """A segmentation of one time point, cropped, that misses an object and overlaps it."""
    from ibif_napari._clicks_widget import TAKE

    w, v, _ = tab
    cells = np.zeros((5, 55, 70), np.uint8)  # starts at pixel (5, 10) of the image
    cells[2, 5:8, 0:15] = 7
    v.add_labels(cells, name="cells", scale=(2.0, 0.5, 0.5), translate=(10, 7.5, 10), metadata={"ibif_axes": "ZYX"})
    w.target.setCurrentText("cells")
    _click(w, qtbot, 0, 2, 12, 12)
    assert w.add_object() == 8 and "shared 45 pixels" in w.status.text()
    assert (cells == 7).sum() == 45 and (cells == 8).sum() == 105 and cells[2, 8:15, 0:15].min() == 8
    _click(w, qtbot, 0, 2, 12, 12)
    assert w.add_object() is None and "already cover all" in w.status.text() and w.clicks
    w.meets.setCurrentText(TAKE)
    assert w.add_object() == 9 and (cells == 9).sum() == 150


def test_tab_says_what_cannot_be_done(tab, qtbot):
    w, v, _ = tab
    w.click((0, 2, 12, 12), on=False)
    assert "Click on the object first" in w.status.text() and not w.clicks
    w.click((0, 2, 100, 12))
    assert "outside" in w.status.text() and not w.clicks
    _click(w, qtbot, 0, 2, 12, 12)
    w.click((1, 2, 12, 12))
    assert "another time point" in w.status.text() and len(w.clicks) == 1
    v.add_labels(np.zeros((60, 80), int), name="flat", scale=(0.5, 0.5))
    v.add_labels(np.zeros((5, 60, 80), int), name="coarse", scale=(2, 1, 1))
    for name, why in (("flat", "no Z planes"), ("coarse", "different pixel sizes")):
        w.target.setCurrentText(name)
        assert w.add_object() is None and why in w.status.text()
    v.layers.remove(w.points)  # deleting the clicks layer stops
    assert not w.start_btn.isChecked() and w.preview is None and "object being clicked" not in v.layers


def test_tab_mouse(tab, qtbot):
    """A click is a press and release in place; a drag moves the image; Shift marks what is not the object."""
    w, v, _ = tab

    def mouse(to, modifiers=()):
        event = SimpleNamespace(button=1, pos=(0, 0), type="mouse_press", modifiers=modifiers,
                                position=(0, 2 * 2 + 10, 12 * 0.5 + 5, 15 * 0.5 + 5))
        steps = w._on_mouse(w.points, event)
        next(steps)
        event.type, event.pos = "mouse_move", to
        next(steps)
        event.type = "mouse_release"
        assert next(steps, None) is None
        _wait(w, qtbot)

    mouse((30, 0))
    assert not w.clicks
    mouse((1, 1))
    mouse((0, 0), ["Shift"])
    assert [c["on"] for c in w.clicks] == [True, False] and w.clicks[0]["at"] == (0, 2, 12.0, 15.0)


def test_tab_2d_image(tab, qtbot):
    w, v, _ = tab
    v.add_image(_stack()[2], name="flat")
    w.image.setCurrentText("flat")
    assert w.start_btn.isChecked() and w.points.ndim == 2 and w.follow_btn.isHidden()
    _click(w, qtbot, 40, 50)
    assert w.add_object() == 1 and v.layers["flat clicked"].data.sum() == 300


def test_tab_without_sam2(qtbot, monkeypatch):
    from napari.components import ViewerModel

    from ibif_napari._clicks_widget import ClicksWidget

    monkeypatch.setattr(_clicks, "available", lambda: (False, 'pip install "ibif-napari[clicks]"'))
    w = ClicksWidget(ViewerModel())
    qtbot.addWidget(w)
    assert not w.start_btn.isEnabled() and "ibif-napari[clicks]" in w.status.text()


def test_clicked_objects_are_recorded(tab, qtbot, tmp_path):
    from ibif_napari import _record
    from ibif_napari.protocol.make import make_protocol
    from ibif_napari.protocol.methods import methods_text

    w, v, _ = tab
    for at in ((0, 2, 12, 12), (0, 2, 40, 50)):
        _click(w, qtbot, *at)
        w.add_object()
    v.add_labels(np.zeros((2, 5, 60, 80), np.uint16), name="cells", scale=(1, 2.0, 0.5, 0.5), translate=(0, 10, 5, 5))
    w.target.setCurrentText("cells")
    _click(w, qtbot, 0, 2, 12, 12)
    w.add_object()
    w.start_btn.setChecked(False)
    record = _record.record_of(v)
    entries = [e for e in record.entries if e["step"] != "session.started"]
    assert [e["step"] for e in entries] == ["layer.added", "segment.clicks", "layer.added", "segment.clicks"]
    assert entries[1]["settings"] == {"model": MODEL, "objects": 2} and entries[1]["outputs"][0]["name"] == "DAPI clicked"
    assert entries[3]["settings"]["objects"] == 1 and entries[3]["inputs"]["labels"]["name"] == "cells"
    text = methods_text(record.entries)
    assert "2 objects were outlined in *DAPI* by clicking on them" in text and "(*DAPI clicked*)" in text
    assert "1 object was outlined in *DAPI*" in text and "added to *cells*" in text and "Segment Anything for Micro" in text
    with pytest.raises(ValueError, match="cannot be repeated by a protocol"):
        make_protocol(record.entries, [entries[1]["outputs"][0]["id"]])


def test_download_is_checked(monkeypatch, tmp_path):
    import hashlib
    from dataclasses import replace

    monkeypatch.setenv("IBIF_NAPARI_HOME", str(tmp_path))
    good = tmp_path / "published.pt"
    good.write_bytes(b"weights")
    model = replace(_clicks.MODELS[MODEL], url=good.as_uri(), size=7, sha256=hashlib.sha256(b"weights").hexdigest())
    monkeypatch.setitem(_clicks.MODELS, MODEL, model)
    assert _clicks.download(report=lambda m: None) == [] and _clicks.model_file(MODEL).read_bytes() == b"weights"
    _clicks.model_file(MODEL).unlink()
    monkeypatch.setitem(_clicks.MODELS, MODEL, replace(model, sha256="0" * 64))
    assert _clicks.download(report=lambda m: None) == [MODEL] and not _clicks.is_downloaded()
