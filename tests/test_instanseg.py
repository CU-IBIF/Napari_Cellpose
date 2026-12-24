"""InstanSeg: the module (channels, pairing, stitching, sizes), its step, and the tab."""
import io
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage as ndi

from ibif_napari import _instanseg, steps

CELLS, NUCLEI = "fluorescence_nuclei_and_cells", "single_channel_nuclei"


def _channels(depth=None):
    """Two cells: (nuclear stain, cytoplasm stain), 2D or a stack of `depth` planes."""
    yy, xx = np.indices((40, 40))
    nuc, cyto = np.zeros((40, 40), np.uint16), np.zeros((40, 40), np.uint16)
    for cy, cx in ((10, 10), (27, 28)):
        r2 = (yy - cy) ** 2 + (xx - cx) ** 2
        nuc[r2 <= 9] = 1000
        cyto[r2 <= 49] = 1000
    out = np.stack([nuc, cyto])
    return out if depth is None else np.repeat(out[:, None], depth, axis=1)


@pytest.fixture
def stand_in(monkeypatch):
    """Models that 'find' the bright connected areas: nuclei in the first channel, cells in the
    last. The cells are numbered the other way round, to test that they are paired."""
    calls = []

    def get_model(name, gpu=False):
        return SimpleNamespace(name=name, instanseg=SimpleNamespace(pixel_size=0.5, cells_and_nuclei=name == CELLS))

    def predict(model, plane, pixel_size, target, thresholds):
        calls.append(SimpleNamespace(model=model.name, shape=plane.shape, pixel_size=pixel_size, target=target,
                                     thresholds=thresholds))
        nuclei, cells = ndi.label(plane[0] > 0.5)[0], ndi.label(plane[-1] > 0.5)[0]
        cells = np.where(cells > 0, cells.max() + 1 - cells, 0)
        if model.name == NUCLEI:
            return np.stack([nuclei])
        return np.stack({"all_outputs": [nuclei, cells], "nuclei": [nuclei], "cells": [cells]}[target])

    monkeypatch.setattr(_instanseg, "get_model", get_model)
    monkeypatch.setattr(_instanseg, "_predict", predict)
    return calls


def _same_numbers(nuclei, cells):
    return bool(nuclei.any()) and (nuclei[nuclei > 0] == cells[nuclei > 0]).all()


def test_cells_and_nuclei_share_their_numbers(stand_in):
    out = _instanseg.segment(_channels(), pixel_size=0.25, seed_threshold=0.6)
    assert out["labels"].dtype == np.uint32 and set(np.unique(out["labels"])) == {0, 1, 2}
    assert _same_numbers(out["nuclei"], out["labels"]) and len(np.unique(out["nuclei"])) == 3
    (call,) = stand_in
    assert call.shape == (2, 40, 40) and call.pixel_size == 0.25 and call.target == "all_outputs"
    assert call.thresholds == {"seed_threshold": 0.6}  # the other one is left to the model


def test_stack_is_stitched_with_its_nuclei(stand_in):
    out = _instanseg.segment(_channels(4), pixel_size=0.5)
    assert out["labels"].shape == out["nuclei"].shape == (4, 40, 40) and len(stand_in) == 4
    assert out["labels"].max() == 2 and _same_numbers(out["nuclei"], out["labels"])
    assert _instanseg.segment(_channels(4), pixel_size=0.5, stitch_threshold=0)["labels"].max() == 8


def test_nuclear_channel_is_segmented_alone(stand_in):
    """On planes without a nucleus the cell gets none, and the nuclei come from the nuclear
    channel by the nuclei model; every nucleus still has its cell's number."""
    nuc, cyto = _channels(5)
    nuc[[0, 4]] = 0
    out = _instanseg.segment(np.stack([cyto]), nuc, pixel_size=0.5)
    assert out["labels"].max() == 2 and _same_numbers(out["nuclei"], out["labels"])
    assert not out["nuclei"][[0, 4]].any() and out["labels"][[0, 4]].any()
    assert {(c.model, c.target) for c in stand_in} == {(CELLS, "cells"), (NUCLEI, "all_outputs")}
    with pytest.raises(ValueError, match="same shape"):
        _instanseg.segment(np.stack([cyto]), nuc[0], pixel_size=0.5)


def test_one_kind_of_object(stand_in):
    for find in ("cells", "nuclei"):
        out = _instanseg.segment(_channels(), pixel_size=0.5, find=find)
        assert out["nuclei"] is None and out["labels"].max() == 2 and stand_in[-1].target == find
    out = _instanseg.segment(_channels()[:1], pixel_size=0.5, model=NUCLEI)  # "both" from a nuclei model
    assert out["nuclei"] is None and out["labels"].max() == 2


def test_what_cannot_run_is_refused(stand_in):
    with pytest.raises(ValueError, match="takes one channel"):
        _instanseg.segment(_channels(), pixel_size=0.5, model=NUCLEI)
    with pytest.raises(ValueError, match="finds nuclei only"):
        _instanseg.segment(_channels()[:1], pixel_size=0.5, model=NUCLEI, find="cells")
    for size in (None, 0, float("nan")):
        with pytest.raises(ValueError, match="pixel size"):
            _instanseg.segment(_channels(), pixel_size=size)
    with pytest.raises(ValueError, match="expected channels"):
        _instanseg.segment(np.zeros((8, 8)), pixel_size=0.5)
    with pytest.raises(ValueError, match="neither an InstanSeg model"):
        _instanseg.check_model("cyto3")


def test_a_wrong_pixel_size_is_refused_before_it_fills_the_memory():
    model = SimpleNamespace(instanseg=SimpleNamespace(pixel_size=0.5))
    with pytest.raises(ValueError, match="check the Pixel size"):
        _instanseg._predict(model, np.zeros((1, 2000, 2000), np.float32), 50.0, "all_outputs", {})


def test_pairing():
    cells = np.zeros((6, 12), int)
    cells[:, :4], cells[:, 5:8] = 3, 1
    nuclei = np.zeros_like(cells)
    nuclei[1:3, 1:3] = 1  # in cell 3
    nuclei[4, 1:3] = 2  # a second nucleus of cell 3
    nuclei[2, 4:8] = 3  # mostly in cell 1
    nuclei[2:4, 10:12] = 4  # in no cell: its own cell
    nuc, out = _instanseg._pair(nuclei, cells)
    assert set(nuc[nuclei == 1]) == set(nuc[nuclei == 2]) == {3} and set(nuc[nuclei == 3]) == {1}
    (new,) = set(nuc[nuclei == 4])
    assert new not in (1, 3) and (out[nuclei == 4] == new).all() and (out[cells > 0] == cells[cells > 0]).all()


def test_small_cells_go_with_their_nuclei():
    cells = np.zeros((10, 10), np.uint32)
    cells[0, :2], cells[4:9, 4:9] = 1, 5
    nuclei = np.where(cells == 1, 1, 0).astype(np.uint32)
    nuclei[6, 6] = 5  # a small nucleus of a cell that stays
    labels, nuc = _instanseg._finish([cells, nuclei], min_size=5)
    assert set(np.unique(labels)) == {0, 1} and set(np.unique(nuc)) == {0, 1} and nuc[6, 6] == 1


def test_needs_a_pytorch_that_reads_its_models(monkeypatch):
    monkeypatch.setattr(_instanseg, "find_spec", lambda name: object())
    monkeypatch.setattr(_instanseg, "_torch_version", lambda: (2, 15))
    assert _instanseg.available() == (True, "")
    monkeypatch.setattr(_instanseg, "_torch_version", lambda: (2, 16))
    ok, why = _instanseg.available()
    assert not ok and "torch<2.16" in why
    monkeypatch.setattr(_instanseg, "find_spec", lambda name: None)
    assert "ibif-napari[instanseg]" in _instanseg.available()[1]


def test_download(monkeypatch, tmp_path):
    import urllib.request

    monkeypatch.setenv("IBIF_NAPARI_HOME", str(tmp_path))
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("model/instanseg.pt", b"weights")
        z.writestr("model/rdf.yaml", b"")
    urls = []
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: urls.append(url) or io.BytesIO(archive.getvalue()))
    assert _instanseg.download(report=lambda line: None) == []
    for name in _instanseg.builtin_models():
        assert _instanseg.is_downloaded(name) and _instanseg.model_file(name).read_bytes() == b"weights"
        assert tmp_path in _instanseg.model_file(name).parents
    assert len(urls) == 2 and _instanseg.download() == [] and len(urls) == 2  # once

    def offline(url, timeout):
        raise OSError("no internet")

    monkeypatch.setenv("IBIF_NAPARI_HOME", str(tmp_path / "other"))
    monkeypatch.setattr(urllib.request, "urlopen", offline)
    lines = []
    assert _instanseg.download([CELLS], lines.append) == [CELLS] and "no internet" in lines[-1]
    assert not list(tmp_path.rglob("*.part"))


@pytest.mark.skipif(not (_instanseg.available()[0] and _instanseg.is_downloaded(CELLS)),
                    reason="InstanSeg or its models not installed")
def test_real_instanseg():
    """The real library and model, small and tiled, on smooth cells."""
    yy, xx = np.indices((128, 128))
    nuc, cyto = np.zeros((128, 128)), np.zeros((128, 128))
    for cy, cx in ((35, 35), (35, 90), (90, 60)):
        r2 = (yy - cy) ** 2 + (xx - cx) ** 2
        nuc += r2 <= 64
        cyto += (r2 <= 324) & (r2 > 64)
    image = np.stack([ndi.gaussian_filter(c, 1.5) * 1000 for c in (nuc, cyto)])
    whole = _instanseg.segment(image, pixel_size=0.5, min_size=15)
    assert whole["labels"].max() == 3 and _same_numbers(whole["nuclei"], whole["labels"])


# ---- the step, in a protocol ------------------------------------------------------------------

class FakeProcess:
    """InstanSeg's process, running the stand-in here."""

    local = True

    def __init__(self):
        self.calls, self.loaded, self.cancelled = [], [], False

    def load(self, name, gpu=False):
        self.loaded.append((name, gpu))
        yield f"Loading InstanSeg model '{name}'…"

    def call(self, op, images=None, nuclei=None, **params):
        yield None
        if op == "info":
            return {"device": "CPU", "torch": "2.15"}
        self.calls.append((images.shape, None if nuclei is None else nuclei.shape, params))
        return _instanseg.segment(images, nuclei, **params)

    def cancel(self):
        self.cancelled = True


def test_step_uses_the_voxel_size_and_drops_cells_outside_the_region(stand_in):
    step, process = steps.get("segment.instanseg"), FakeProcess()
    ctx = steps.Context(spacing=(2.0, 0.3, 0.3), backend=process)
    nuc, cyto = _channels(3)
    out = step.call({"channels": {"DAPI": nuc, "actin": cyto}}, {}, ctx)
    assert set(out) == {"labels", "nuclei"} and stand_in[-1].pixel_size == 0.3
    step.call({"channels": [nuc, cyto]}, {"pixel_size": 0.65}, ctx)
    assert stand_in[-1].pixel_size == 0.65
    mask = np.zeros((40, 40), bool)
    mask[:20, :20] = True
    out = step.call({"channels": [nuc, cyto], "mask": mask}, {}, ctx)
    kept = set(np.unique(out["labels"])) - {0}
    assert len(kept) == 1 and set(np.unique(out["nuclei"])) - {0} == kept
    assert "nuclei" not in step.call({"channels": [nuc]}, {"find": "cells"}, ctx)
    with pytest.raises(ValueError, match="pixel size"):
        step.call({"channels": [nuc]}, {}, steps.Context(backend=process))


def test_protocol_runs_a_step_of_channels_only(stand_in, monkeypatch):
    """The step has no single-image input: its first channel sets the axes and size."""
    from ibif_napari.protocol import runner
    from ibif_napari.protocol.format import Protocol

    process = FakeProcess()
    monkeypatch.setattr(_instanseg, "get_process", lambda: process)
    spec = steps.get("segment.instanseg")
    assert runner._backend(spec, {}) is process
    step = {"id": "s1", "key": spec.key, "params": {}, "inputs": {"channels": ["DAPI", "actin"]}}
    protocol = Protocol(name="p", steps=[step], inputs={"DAPI": {}, "actin": {}}, keep=["s1"])
    nuc, cyto = _channels()
    values = {n: runner.Value(np.stack([c, c]), "TYX", "image", n) for n, c in (("DAPI", nuc), ("actin", cyto))}
    out = runner._run_step(protocol, step, values, {"Y": 0.4, "X": 0.4}, {}, lambda m: None, lambda: False, "s1")
    assert out["labels"].data.shape == out["nuclei"].data.shape == (2, 40, 40)
    assert stand_in[-1].pixel_size == 0.4


def test_methods_text():
    from ibif_napari.protocol.methods import methods_text

    entry = {"step": "segment.instanseg", "status": "finished", "inputs": {"channels": [{"id": 1, "name": "DAPI"},
             {"id": 2, "name": "CD45"}], "nuclei": {"id": 1, "name": "DAPI"}},
             "outputs": [{"id": 3, "name": "cells"}, {"id": 4, "name": "nuclei"}],
             "settings": steps.get("segment.instanseg").check_params({"seed_threshold": 0.6})}
    text = methods_text([entry])
    assert "Whole cells and their nuclei (*cells*, *nuclei*) were segmented in *DAPI*, *CD45* with InstanSeg" in text
    assert "nuclei in *DAPI* alone" in text and "detection threshold 0.6" in text and "Goldsborough" in text


# ---- the Segmentation tab ---------------------------------------------------------------------

napari = pytest.importorskip("napari")


@pytest.fixture
def tab(qtbot, monkeypatch, stand_in):
    from napari.components import ViewerModel

    from ibif_napari import _cellpose
    from ibif_napari._instanseg_widget import InstanSegWidget

    process = FakeProcess()
    monkeypatch.setattr(_instanseg, "get_process", lambda: process)
    monkeypatch.setattr(_instanseg, "available", lambda: (True, ""))
    monkeypatch.setenv(_cellpose.PRELOAD_ENV, "0")  # no download in the background
    v = ViewerModel()
    for name, data in zip(("DAPI", "actin"), _channels(3)):
        v.add_image(np.stack([data, data]), name=name, scale=(1, 2.0, 0.25, 0.25), metadata={"ibif_axes": "TZYX"})
    w = InstanSegWidget(v)
    qtbot.addWidget(w)
    return w, v, process


def _run(w, qtbot):
    w.run()
    qtbot.waitUntil(lambda: w._worker is None, timeout=20000)


def test_tab_adds_cells_and_nuclei(tab, qtbot):
    w, v, process = tab
    assert w.image.selected() == ["DAPI"] and w.nuclear.isEnabled() and "0.25 µm" in w.note.text()
    w.image.set_selected(["DAPI", "actin"])
    w.nuclear.setCurrentText("DAPI")
    w.scope.setCurrentText("Every time point / position")
    _run(w, qtbot)
    cells, nuclei = v.layers["DAPI instanseg cells all"], v.layers["DAPI instanseg nuclei all"]
    assert cells.data.shape == nuclei.data.shape == (2, 3, 40, 40) and _same_numbers(nuclei.data, cells.data)
    assert tuple(cells.scale) == (1, 2.0, 0.25, 0.25)
    shape, nuclear, params = process.calls[0]
    assert shape == (2, 3, 40, 40) and nuclear == (3, 40, 40) and params["pixel_size"] == 0.25
    a, b = (l.metadata[steps.RECORD_KEY] for l in (cells, nuclei))
    assert a["run"] == b["run"] and a["inputs"] == {"channels": ["DAPI", "actin"], "nuclei": "DAPI"}
    assert "4 objects" in w.status.text() and "ran on CPU" in w.status.text()


def test_tab_current_time_point_and_z_range(tab, qtbot):
    w, v, process = tab
    w.find.setCurrentText("Nuclei")
    assert not w.nuclear.isEnabled()
    w.z_first.setValue(1)
    _run(w, qtbot)
    out = v.layers["DAPI instanseg nuclei T0"]
    assert out.data.shape == (2, 40, 40) and out.translate[0] == 2.0
    assert process.calls[0][2]["find"] == "nuclei"


def test_tab_nuclei_model_takes_one_channel(tab):
    w, v, process = tab
    w.model.setCurrentText(NUCLEI)
    assert not w.find.isEnabled() and w.params()["find"] == "nuclei"
    w.image.set_selected(["DAPI", "actin"])
    assert w.run() is None and "takes one channel" in w.status.text()
    w.image.set_selected([])
    assert w.run() is None and "Tick at least one channel" in w.status.text()
    w.image.set_selected(["DAPI"])
    w.model.setEditText("nothing.pt")
    assert w.run() is None and "nor a model file" in w.status.text()


def test_tab_says_when_the_pixel_size_is_missing_and_shapes_differ(tab):
    w, v, _ = tab
    v.add_image(np.zeros((8, 8)), name="plain")
    w.image.set_selected(["plain"])
    assert "set it here" in w.note.text()
    w.pixel_size.setValue(0.5)
    assert "set it here" not in w.note.text() and w.params()["pixel_size"] == 0.5
    w.image.set_selected(["DAPI", "plain"])
    assert w.run() is None and "same shape" in w.status.text()


def test_tab_without_instanseg(qtbot, monkeypatch):
    from napari.components import ViewerModel

    from ibif_napari._instanseg_widget import InstanSegWidget

    monkeypatch.setattr(_instanseg, "available", lambda: (False, "InstanSeg is not installed"))
    w = InstanSegWidget(ViewerModel())
    qtbot.addWidget(w)
    assert not w.run_btn.isEnabled() and "not installed" in w.status.text()
