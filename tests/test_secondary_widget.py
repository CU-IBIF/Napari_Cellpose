import numpy as np
import pytest

pytest.importorskip("napari")

from napari.components import ViewerModel  # noqa: E402
from qtpy.QtCore import Qt  # noqa: E402

from ibif_napari._reader import layer_data  # noqa: E402
from ibif_napari._secondary_widget import (  # noqa: E402
    CELLS,
    EXPAND,
    RIM,
    RING,
    STRUCTURES,
    SecondaryWidget,
    aligned_image,
)


def make_viewer():
    """T=2, Z=3 stack with a membrane channel and a nuclear channel, and nuclei labels
    for both time points cropped to a region (as Cellpose region results are)."""
    v = ViewerModel()
    t, z, y, x = 2, 3, 40, 60
    membrane = np.zeros((t, z, y, x), np.float32)
    membrane[:, :, 10:31, 5:46] = 0.3
    membrane[:, :, 10, 5:46] = membrane[:, :, 30, 5:46] = 1.0
    membrane[:, :, 10:31, 5] = membrane[:, :, 10:31, 45] = membrane[:, :, 10:31, 24] = 1.0
    data = np.stack([membrane, membrane * 0], axis=2)  # T Z C Y X
    (ld,) = layer_data(data, {"T": t, "Z": z, "C": 2, "Y": y, "X": x}, ["Membrane", "DAPI"], [610, 450],
                       (2.0, 0.5, 0.5), None, "s", "s")
    v._add_layer_from_data(*ld)
    nuclei = np.zeros((t, z, 30, 50), np.uint16)  # region: Y 5..35, X 0..50
    yy, xx = np.indices((30, 50))
    for label, cx in ((1, 15), (2, 33)):
        nuclei[:, :, ((yy - 15) ** 2 + (xx - cx) ** 2) <= 16] = label
    v.add_labels(nuclei, name="nuclei", scale=(1, 2, 0.5, 0.5), translate=(0, 0, 2.5, 0),
                 metadata={"ibif_axes": "TZYX", "ibif_voxel_um": {"Z": 2, "Y": 0.5, "X": 0.5}})
    return v


def run(w, qtbot):
    w.run()
    qtbot.waitUntil(lambda: w._worker is None, timeout=30000)


def test_aligned_image_follows_the_crop(qapp):
    v = make_viewer()
    img = aligned_image(v, v.layers["s Membrane"], v.layers["nuclei"], (1,))
    assert img.shape == (3, 30, 50)
    assert np.array_equal(img, v.layers["s Membrane"].data[1, :, 5:35, 0:50])
    other = v.add_image(np.zeros((3, 40, 60)), scale=(1, 1, 1))
    with pytest.raises(ValueError, match="different pixel sizes"):
        aligned_image(v, other, v.layers["nuclei"], (0,))


def test_panel_expand_ring_rim(qtbot):
    v = make_viewer()
    w = SecondaryWidget(v)
    qtbot.addWidget(w)
    assert w.primary.currentText() == "nuclei"
    assert w.distance.suffix() == " µm"
    assert w.distance.isVisibleTo(w) and not w.channels.isVisibleTo(w)

    w.method.setCurrentText(EXPAND)
    w.distance.setValue(1.5)  # 3 px
    run(w, qtbot)
    out = v.layers["nuclei expanded 1.5 µm"]
    assert out.data.shape == (2, 3, 30, 50) and list(out.translate) == [0, 0, 2.5, 0]
    assert out.data[1, 1, 15, 8] == 1 and out.data[1, 1, 15, 7] == 0  # edge at x=11, +3 px
    assert out.metadata["ibif_step"]["key"] == "secondary.expand"
    assert out.metadata["ibif_step"]["settings"] == {"distance": 1.5}
    assert out.metadata["ibif_step"]["inputs"] == {"objects": "nuclei"}

    w.method.setCurrentText(RING)
    w.gap.setValue(0.5)
    w.width.setValue(1.0)
    run(w, qtbot)
    ring = v.layers["nuclei ring 0.5+1 µm"].data
    assert not ring[v.layers["nuclei"].data > 0].any() and ring[0, 0, 15, 8] == 1

    w.method.setCurrentText(RIM)
    run(w, qtbot)
    rim = v.layers["nuclei rim 1 µm"].data
    assert rim[0, 0, 15, 11] == 1 and rim[0, 0, 15, 15] == 0
    assert "objects" in w.status.text()


def test_panel_whole_cells_from_nuclei(qtbot):
    v = make_viewer()
    w = SecondaryWidget(v)
    qtbot.addWidget(w)
    w.method.setCurrentText(CELLS)
    assert w.channels.isVisibleTo(w) and not w.distance.isVisibleTo(w)
    w.run()
    assert "Tick the channel" in w.status.text()

    item = w.channels.findItems("s Membrane", Qt.MatchExactly)[0]
    item.setCheckState(Qt.Checked)
    w.factor.setValue(0.5)
    w.smooth.setValue(0)
    run(w, qtbot)
    cells = v.layers["nuclei cells"].data
    assert cells.shape == (2, 3, 30, 50) and set(np.unique(cells)) == {0, 1, 2}
    # Region row 15 = image row 20: the membrane at image x=24 splits the two cells.
    assert cells[0, 1, 15, 22] == 1 and cells[0, 1, 15, 27] == 2
    assert cells[1, 2, 7, 8] == 1  # a far corner of cell 1 (image row 12), at the 2nd time point
    cyto = v.layers["nuclei cytoplasm"].data
    assert not cyto[v.layers["nuclei"].data > 0].any() and cyto[0, 0, 15, 8] == 1
    assert "Foreground threshold" in w.status.text()
    assert v.layers["nuclei cells"].metadata["ibif_seeds"] == "nuclei"


def test_panel_structures_inside_each_object(qtbot):
    from ibif_napari._measure import measure_layer

    v = make_viewer()
    spots = np.zeros((2, 3, 40, 60), np.float32)  # same grid as the stack (image coordinates)
    spots[:, :, 19:21, 13:15] = spots[:, :, 19:21, 16:18] = 1.0  # 2 spots in nucleus 1 (x=15)
    spots[:, :, 19:21, 33:35] = 1.0  # 1 in nucleus 2 (x=33)
    spots[:, :, 3:5, 3:5] = 1.0  # 1 outside the nuclei
    v.add_image(spots, name="Spots", scale=(1, 2, 0.5, 0.5))
    w = SecondaryWidget(v)
    qtbot.addWidget(w)
    w.method.setCurrentText(STRUCTURES)
    assert w.structure.isVisibleTo(w) and w.size.isVisibleTo(w) and not w.kind.isVisibleTo(w)
    assert not w.max_distance.isVisibleTo(w) and w.min_size.suffix() == " µm³"
    w.run()
    assert "Tick the channel(s) that show the structures" in w.status.text()
    w.channels.findItems("Spots", Qt.MatchExactly)[0].setCheckState(Qt.Checked)
    w.threshold.setCurrentText("None (whole image)")
    w.run()
    assert "Choose a threshold" in w.status.text()
    w.threshold.setCurrentText("Otsu")
    w.structure.setCurrentText("Regions (organelles, any brighter area)")
    assert not w.size.isVisibleTo(w)
    w.smooth.setValue(0)
    run(w, qtbot)
    layer = v.layers["nuclei regions"]
    found = layer.data
    assert found.shape == (2, 3, 30, 50) and set(np.unique(found)) == {0, 1, 2}
    nuclei = v.layers["nuclei"].data
    assert (found[found > 0] == nuclei[found > 0]).all()  # each structure has its nucleus's number
    assert found[1, 2, 14, 13] == 1 and found[1, 2, 14, 33] == 2  # region row 14 = image row 19
    assert layer.metadata["ibif_inclusions"] and layer.metadata["ibif_seeds"] == "nuclei"
    assert "6 inclusions in 2 of 2 objects" in w.status.text()  # 3 per time point
    table = measure_layer(v, layer)
    assert list(table["inclusions"]) == [2, 1, 2, 1]  # per time point: 2 spots in nucleus 1, 1 in 2
    assert "inclusions" not in measure_layer(v, v.layers["nuclei"]).columns
    # The same inclusions numbered one by one, each linked to its nucleus.
    single = v.layers["nuclei regions inclusions"]
    assert layer.metadata["ibif_inclusion_layer"] == single.name
    assert single.metadata["ibif_inclusion_ids"] and not single.metadata.get("ibif_inclusions")
    assert [len(np.unique(single.data[t])) - 1 for t in range(2)] == [3, 3]
    assert ((single.data > 0) == (found > 0)).all()
    per = measure_layer(v, single)
    assert list(per.columns[:3]) == ["T", "label", "parent"] and "inclusions" not in per.columns
    assert sorted(per[per["T"] == 0]["parent"]) == [1, 1, 2]


class FakeCellposeProcess:
    """Stands in for the Cellpose process: 'finds' the connected bright areas. `hold`
    keeps a call waiting until cancelled."""

    local = True

    def __init__(self, hold=False):
        self.calls, self.loaded, self.hold, self.cancelled = [], [], hold, False
        self.images = []

    def load(self, name, gpu=False):
        self.loaded.append((name, gpu))
        yield f"Loading Cellpose model '{name}'…"

    def call(self, op, image, nuclei=None, **params):
        from scipy import ndimage as ndi

        from ibif_napari._process import Cancelled

        self.calls.append((op, image.shape, params))
        self.images.append(np.array(image))
        while self.hold:
            if self.cancelled:
                raise Cancelled()
            yield None
        return ndi.label(image > 0.5)[0].astype(np.uint16)

    def cancel(self):
        self.cancelled = True


def _spots_viewer():
    v = make_viewer()
    spots = np.zeros((2, 3, 40, 60), np.float32)
    spots[:, 1, 19:21, 13:15] = spots[:, 1, 19:21, 16:18] = 1.0  # 2 spots in nucleus 1 (x=15)
    spots[:, 1, 19:21, 33:35] = 1.0  # 1 in nucleus 2 (x=33)
    spots[:, 1, 6:8, 3:5] = 1.0  # 1 outside the nuclei
    v.add_image(spots, name="Spots", scale=(1, 2, 0.5, 0.5))
    return v


def _use_cellpose(w):
    w.method.setCurrentText(STRUCTURES)
    w.structure.setCurrentText("Spots (vesicles, puncta, nucleoli)")
    w.channels.findItems("Spots", Qt.MatchExactly)[0].setCheckState(Qt.Checked)


def test_spots_by_cellpose_unavailable(qtbot, monkeypatch):
    from ibif_napari import _cellpose_widget
    from ibif_napari._secondary_widget import CELLPOSE, INTENSITY_WATERSHED, SPOT_METHODS

    monkeypatch.setattr(_cellpose_widget, "cellpose_backend",
                        lambda viewer: (None, "Cellpose is not installed on this computer."))
    w = SecondaryWidget(_spots_viewer())
    qtbot.addWidget(w)
    _use_cellpose(w)
    assert w.finder.isVisibleTo(w) and w.finder.currentText() == INTENSITY_WATERSHED  # the default
    item = w.finder.model().item(SPOT_METHODS.index(CELLPOSE))
    assert not item.isEnabled() and "not installed" in item.toolTip()
    w.structure.setCurrentText("Regions (organelles, any brighter area)")
    assert w.finder.isVisibleTo(w)  # Intensity + watershed, Cellpose or StarDist
    assert not item.isEnabled() and "not installed" in item.toolTip()


def test_spots_by_cellpose(qtbot, monkeypatch):
    from ibif_napari import _cellpose_widget
    from ibif_napari._cellpose_widget import CellposeBackend
    from ibif_napari._measure import measure_layer
    from ibif_napari._secondary_widget import CELLPOSE

    process = FakeCellposeProcess()
    backend = CellposeBackend(process, "Facility GPU", "cpsam", False, True)
    monkeypatch.setattr(_cellpose_widget, "cellpose_backend", lambda viewer: (backend, None))
    v = _spots_viewer()
    w = SecondaryWidget(v)
    qtbot.addWidget(w)
    _use_cellpose(w)
    w.finder.setCurrentText(CELLPOSE)
    assert "model 'cpsam' on Facility GPU" in w.cellpose_info.text()
    for hidden in (w.threshold, w.split, w.smooth, w.per_object, w.dark):
        assert not hidden.isVisibleTo(w)
    for shown in (w.size, w.cellprob, w.max_outside, w.min_size):
        assert shown.isVisibleTo(w)
    assert w._rows[w.size].text() == "Spot diameter"
    w.size.setValue(1.0)
    w.cellprob.setValue(-1.0)
    assert w.cp_mode.isVisibleTo(w)  # the objects are 3D
    w._messages = []
    from qtpy.QtWidgets import QLabel

    original = QLabel.setText
    w.status.setText = lambda text: (w._messages.append(text), original(w.status, text))[1]
    run(w, qtbot)
    assert process.loaded == [("cpsam", False)]
    op, shape, params = process.calls[0]
    assert op == "segment" and len(process.calls) == 2  # one per time point
    assert shape[0] == 3 and shape[1] < 30  # Z kept; cropped to the nuclei
    # A stack: per plane and stitched by default (no stretching of Z by the anisotropy).
    assert params["diameter"] == pytest.approx(2.0) and not params["do_3D"] and params["anisotropy"] is None
    assert params["stitch_threshold"] > 0
    # Cellpose is shown only the nuclei: the spot outside them is never in its image.
    assert np.sum(process.images[0] > 0.5) == 3 * 4  # the 3 spots in the nuclei (2 x 2 px, one plane)
    assert "Cellpose on 2 objects" in " ".join(w._messages)
    assert params["cellprob_threshold"] == -1.0 and params["model"] == "cpsam"
    layer, single = v.layers["nuclei spots"], v.layers["nuclei spots inclusions"]
    assert layer.metadata["ibif_found_by"] == "Cellpose, model 'cpsam' on Facility GPU"
    assert [len(np.unique(single.data[t])) - 1 for t in range(2)] == [3, 3]  # the spot outside: dropped
    assert list(measure_layer(v, layer)["inclusions"]) == [2, 1, 2, 1]
    assert "Found by Cellpose" in w.status.text()


def test_spots_by_cellpose_cancel(qtbot, monkeypatch):
    from ibif_napari import _cellpose_widget
    from ibif_napari._cellpose_widget import CellposeBackend
    from ibif_napari._secondary_widget import CELLPOSE

    process = FakeCellposeProcess(hold=True)
    monkeypatch.setattr(_cellpose_widget, "cellpose_backend",
                        lambda viewer: (CellposeBackend(process, "This computer", "cpsam", False, False), None))
    monkeypatch.setattr(_cellpose_widget._cellpose, "ensure_weights", lambda name: iter(()))
    v = _spots_viewer()
    w = SecondaryWidget(v)
    qtbot.addWidget(w)
    _use_cellpose(w)
    w.finder.setCurrentText(CELLPOSE)
    n = len(v.layers)
    w.run()
    qtbot.waitUntil(lambda: bool(process.calls), timeout=10000)
    assert w.run_btn.text() == "Cancel"
    w.run()  # Cancel
    qtbot.waitUntil(lambda: w._worker is None, timeout=10000)
    assert process.cancelled and len(v.layers) == n and w.status.text() == "Cancelled."
    assert w.run_btn.text() == "Make objects"


def test_cellpose_backend_without_the_cellpose_tab(monkeypatch):
    from napari.components import ViewerModel

    from ibif_napari import _cellpose_widget

    monkeypatch.setattr(_cellpose_widget._cellpose, "cellpose_major", lambda: None)
    backend, why = _cellpose_widget.cellpose_backend(ViewerModel())
    assert backend is None and "not installed" in why


def test_spots_by_cellpose_true_3d(qtbot, monkeypatch):
    from ibif_napari import _cellpose_widget
    from ibif_napari._cellpose_widget import CellposeBackend
    from ibif_napari._secondary_widget import CELLPOSE

    process = FakeCellposeProcess()
    monkeypatch.setattr(_cellpose_widget, "cellpose_backend",
                        lambda viewer: (CellposeBackend(process, "GPU", "cpsam", False, True), None))
    v = _spots_viewer()
    w = SecondaryWidget(v)
    qtbot.addWidget(w)
    _use_cellpose(w)
    w.finder.setCurrentText(CELLPOSE)
    w.cp_mode.setCurrentText("True 3D")
    run(w, qtbot)
    params = process.calls[0][2]
    assert params["do_3D"] and params["anisotropy"] == 4 and params["stitch_threshold"] == 0
    assert params["diameter"] == pytest.approx(2.0)  # enlarged to the spot diameter (the default)
    w.cp_scaling.setCurrentText("No rescaling (faster)")
    w._messages = []
    from qtpy.QtWidgets import QLabel

    original = QLabel.setText
    w.status.setText = lambda text: (w._messages.append(text), original(w.status, text))[1]
    run(w, qtbot)
    assert process.calls[-1][2]["diameter"] == 30.0  # Cellpose's 30 / diameter = 1: not enlarged
    assert any("not rescaled" in m for m in w._messages)
    assert [len(np.unique(v.layers["nuclei spots inclusions"].data[t])) - 1 for t in range(2)] == [3, 3]


def test_regions_by_stardist(qtbot, monkeypatch):
    """StarDist finds round regions (e.g. nucleoli) inside the objects: it is shown only the
    objects, like Cellpose, and runs in its own process."""
    from ibif_napari import _stardist
    from ibif_napari._secondary_widget import STARDIST

    process = FakeCellposeProcess()
    monkeypatch.setattr(_stardist, "get_process", lambda: process)
    monkeypatch.setattr(_stardist, "available", lambda: (True, ""))
    v = _spots_viewer()
    w = SecondaryWidget(v)
    qtbot.addWidget(w)
    _use_cellpose(w)
    w.structure.setCurrentText("Regions (organelles, any brighter area)")
    w.finder.setCurrentText(STARDIST)
    assert w.stardist_info.isVisibleTo(w) and w.cp_mode.isVisibleTo(w) and not w.cp_scaling.isVisibleTo(w)
    assert "Model '2D_versatile_fluo'" in w.stardist_info.text() and "Segmentation → StarDist" in w.stardist_info.text()
    assert w._rows[w.size].text() == "Object diameter" and w._rows[w.cp_mode].text() == "StarDist in 3D"
    w.size.setValue(1.0)
    run(w, qtbot)
    assert process.loaded == [("2D_versatile_fluo", False)]
    params = process.calls[0][2]
    assert params["model"] == "2D_versatile_fluo" and params["mode"] == "planes"
    assert np.sum(process.images[0] > 0.5) == 3 * 4  # only the spots in the nuclei were shown
    single = v.layers["nuclei regions inclusions"]
    assert [len(np.unique(single.data[t])) - 1 for t in range(2)] == [3, 3]
    assert v.layers["nuclei regions"].metadata["ibif_found_by"] == "StarDist model '2D_versatile_fluo' on this computer"
    # A 2D model cannot run in true 3D.
    w.cp_mode.setCurrentText("True 3D")
    w.run()
    assert "2D model" in w.status.text() and w._worker is None


def test_stardist_unavailable_is_greyed(qtbot, monkeypatch):
    from ibif_napari import _stardist
    from ibif_napari._secondary_widget import SPOT_METHODS, STARDIST

    monkeypatch.setattr(_stardist, "available", lambda: (False, 'StarDist is not installed: pip install "ibif-napari[stardist]"'))
    w = SecondaryWidget(_spots_viewer())
    qtbot.addWidget(w)
    _use_cellpose(w)
    item = w.finder.model().item(SPOT_METHODS.index(STARDIST))
    assert not item.isEnabled() and "not installed" in item.toolTip()


def test_panel_logic_operators(qtbot):
    from ibif_napari._secondary_widget import LOGIC, NUMBERINGS

    v = make_viewer()
    nuclei = v.layers["nuclei"]
    w = SecondaryWidget(v)
    qtbot.addWidget(w)
    w.method.setCurrentText(EXPAND)
    w.distance.setValue(1.5)
    run(w, qtbot)
    w.primary.setCurrentText("nuclei expanded 1.5 µm")
    w.method.setCurrentText(LOGIC)
    assert w.operation.isVisibleTo(w) and w.second.isVisibleTo(w) and not w.distance.isVisibleTo(w)
    assert not w.min_overlap.isVisibleTo(w)
    w.second.setCurrentText("nuclei")

    # Cells NOT nuclei: the band around each nucleus, numbered like the cells.
    w.operation.setCurrentText("NOT: first without the second")
    run(w, qtbot)
    band = v.layers["nuclei expanded 1.5 µm NOT nuclei"]
    assert band.data.shape == nuclei.data.shape and list(band.translate) == list(nuclei.translate)
    assert not band.data[nuclei.data > 0].any() and set(np.unique(band.data)) == {0, 1, 2}
    assert band.metadata["ibif_seeds"] == "nuclei expanded 1.5 µm"
    assert band.metadata["ibif_logic"]["operator"] == "not"
    assert "2 objects" in w.status.text()

    # Related layers: OR keeps the shared numbers (the expanded nuclei again).
    w.operation.setCurrentText("OR: where either is")
    run(w, qtbot)
    either = v.layers["nuclei expanded 1.5 µm OR nuclei"]
    assert np.array_equal(either.data, v.layers["nuclei expanded 1.5 µm"].data)
    assert either.metadata["ibif_logic"]["numbering"] == "shared"

    # Whole objects, new numbering: new primary objects, linked to neither layer.
    w.level.setCurrentText("Whole objects (keep or drop each)")
    assert w.min_overlap.isVisibleTo(w)
    w.operation.setCurrentText("AND: where both are")
    w.numbering.setCurrentText(next(k for k, val in NUMBERINGS.items() if val == "new"))
    run(w, qtbot)
    new = v.layers["nuclei expanded 1.5 µm AND nuclei (whole objects)"]
    assert "ibif_seeds" not in new.metadata and "primary" in w.status.text()
    assert [len(np.unique(new.data[t])) - 1 for t in range(2)] == [2, 2]

    # Layers on different grids cannot be combined.
    v.add_labels(np.zeros((2, 3, 40, 60), np.uint16), name="other", scale=(1, 2, 0.5, 0.5))
    w.second.setCurrentText("other")
    w.run()
    assert "same grid" in w.status.text() and w._worker is None


def test_regions_by_cellpose_use_the_segmentation_tab_model(qtbot, monkeypatch):
    """Cellpose finds regions as well as spots, with the model of Segmentation → Cellpose
    (any model there, e.g. one trained on organelles)."""
    from ibif_napari import _cellpose_widget
    from ibif_napari._cellpose_widget import CellposeBackend
    from ibif_napari._secondary_widget import CELLPOSE, SPOT_METHODS

    process = FakeCellposeProcess()
    backend = CellposeBackend(process, "This computer", "/models/my_organelles", False, False)
    monkeypatch.setattr(_cellpose_widget, "cellpose_backend", lambda viewer: (backend, None))
    monkeypatch.setattr(_cellpose_widget._cellpose, "ensure_weights", lambda name: iter(()))
    v = _spots_viewer()
    w = SecondaryWidget(v)
    qtbot.addWidget(w)
    _use_cellpose(w)
    w.structure.setCurrentText("Regions (organelles, any brighter area)")
    assert w.finder.model().item(SPOT_METHODS.index(CELLPOSE)).isEnabled()
    w.finder.setCurrentText(CELLPOSE)
    assert w.finder.currentText() == CELLPOSE and "my_organelles" in w.cellpose_info.text()
    run(w, qtbot)
    assert process.loaded == [("/models/my_organelles", False)]
    assert process.calls[0][2]["model"] == "/models/my_organelles"
    single = v.layers["nuclei regions inclusions"]
    assert [len(np.unique(single.data[t])) - 1 for t in range(2)] == [3, 3]


def _cells_viewer():
    """make_viewer, plus a channel with three bright cells: one around each nucleus and
    one with no nucleus."""
    v = make_viewer()
    cells = np.zeros((2, 3, 40, 60), np.float32)
    cells[:, :, 12:29, 7:24] = 1.0  # around nucleus 1 (image Y 20, X 15)
    cells[:, :, 12:29, 26:42] = 1.0  # around nucleus 2 (image Y 20, X 33)
    cells[:, :, 31:35, 44:49] = 1.0  # no nucleus
    v.add_image(cells, name="Cells", scale=(1, 2, 0.5, 0.5))
    return v


def _use_cells(w):
    w.method.setCurrentText(CELLS)
    w.channels.findItems("Cells", Qt.MatchExactly)[0].setCheckState(Qt.Checked)


def test_whole_cells_by_cellpose_with_the_segmentation_tab_settings(qtbot, monkeypatch):
    """Whole cells from seeds by Cellpose: the Segmentation → Cellpose tab's model and
    settings run on the cell channel; each cell takes the number of its nucleus."""
    from ibif_napari import _cellpose_widget
    from ibif_napari._cellpose_widget import CellposeBackend
    from ibif_napari._secondary_widget import CELLPOSE

    process = FakeCellposeProcess()
    backend = CellposeBackend(process, "Facility GPU", "cyto3", False, True)
    monkeypatch.setattr(_cellpose_widget, "cellpose_backend", lambda viewer: (backend, None))
    tab = dict(model="cyto3", gpu=True, do_3D=False, anisotropy=1.0, diameter=40.0, flow_threshold=0.6,
               cellprob_threshold=-1.0, stitch_threshold=0.3, min_size=15)
    monkeypatch.setattr(_cellpose_widget, "cellpose_settings", lambda viewer: dict(tab))
    v = _cells_viewer()
    w = SecondaryWidget(v)
    qtbot.addWidget(w)
    _use_cells(w)
    assert w.finder.isVisibleTo(w) and w._rows[w.finder].text() == "Cells by"
    w.finder.setCurrentText(CELLPOSE)
    for hidden in (w.kind, w.threshold, w.smooth, w.max_distance, w.cellprob, w.cp_mode, w.size):
        assert not hidden.isVisibleTo(w)
    for shown in (w.cellpose_info, w.seed_cover, w.add_cytoplasm, w.channels):
        assert shown.isVisibleTo(w)
    run(w, qtbot)
    assert process.loaded == [("cyto3", False)]
    op, shape, params = process.calls[0]
    assert op == "segment" and len(process.calls) == 2 and shape == (3, 30, 50)  # aligned to the nuclei
    assert params["model"] == "cyto3" and params["diameter"] == 40.0 and params["flow_threshold"] == 0.6
    assert params["cellprob_threshold"] == -1.0 and not params["do_3D"] and not params["gpu"]
    assert params["anisotropy"] == 4.0  # from the nuclei's voxel size (2 / 0.5)
    cells = v.layers["nuclei cells"]
    assert sorted(np.unique(cells.data[0])) == [0, 1, 2]  # the cell with no nucleus is dropped
    assert cells.data[0, 1, 15, 15] == 1 and cells.data[0, 1, 15, 33] == 2
    assert cells.metadata["ibif_found_by"] == "Cellpose, model 'cyto3' on Facility GPU"
    assert cells.metadata["ibif_step"]["key"] == "secondary.cells_deep"
    cyto = v.layers["nuclei cytoplasm"]
    assert cyto.data[0, 1, 15, 15] == 0 and cyto.data[0, 1, 9, 10] == 1
    assert "Found by Cellpose" in w.status.text()


def test_whole_cells_by_stardist_use_the_segmentation_tab_model(qtbot, monkeypatch):
    from ibif_napari import _stardist, _stardist_widget
    from ibif_napari._secondary_widget import STARDIST

    process = FakeCellposeProcess()
    monkeypatch.setattr(_stardist, "get_process", lambda: process)
    monkeypatch.setattr(_stardist, "available", lambda: (True, ""))
    monkeypatch.setattr(_stardist_widget, "stardist_model", lambda viewer: "2D_paper_dsb2018")
    v = _cells_viewer()
    w = SecondaryWidget(v)
    qtbot.addWidget(w)
    _use_cells(w)
    w.finder.setCurrentText(STARDIST)
    assert "2D_paper_dsb2018" in w.stardist_info.text()
    run(w, qtbot)
    assert process.loaded == [("2D_paper_dsb2018", False)]
    params = process.calls[0][2]
    assert params["model"] == "2D_paper_dsb2018" and params["mode"] == "planes"
    assert sorted(np.unique(v.layers["nuclei cells"].data[1])) == [0, 1, 2]


def test_stardist_model_follows_the_segmentation_tab(qtbot):
    from ibif_napari._stardist_widget import StarDistWidget, stardist_model, stardist_settings

    v = make_viewer()
    assert stardist_model(v) == "2D_versatile_fluo"  # no tab: StarDist's default
    tab = StarDistWidget(v)
    qtbot.addWidget(tab)
    tab.model.setEditText("/models/my_nucleoli")
    tab.prob.setValue(0.7)
    assert stardist_model(v) == "/models/my_nucleoli"
    got = stardist_settings(v, (2.0, 0.5, 0.5))
    assert got["model"] == "/models/my_nucleoli" and got["prob_thresh"] == 0.7 and got["anisotropy"] == 4.0
    w = SecondaryWidget(v)
    qtbot.addWidget(w)
    w._update()
    assert "my_nucleoli" in w.stardist_info.text() or "not installed" in w.stardist_info.text()
