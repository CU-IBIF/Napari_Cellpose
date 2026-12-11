"""Segmenting the sum of several channels (Segmentation tabs: Image, Sum channels)."""
import numpy as np
import pytest

from ibif_napari import _channels


def test_sum_type_is_wide_enough():
    assert _channels.sum_dtype([np.uint8, np.uint8]) == np.float32
    assert _channels.sum_dtype([np.uint16, np.int16, np.float32]) == np.float32
    assert _channels.sum_dtype([np.uint16, np.uint32]) == np.float64
    assert _channels.sum_dtype([np.float64, np.uint8]) == np.float64
    with pytest.raises(TypeError):
        _channels.sum_dtype([np.complex64])


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16, np.float32])
def test_sum_does_not_overflow(dtype):
    info = np.iinfo(dtype) if np.dtype(dtype).kind in "iu" else np.finfo(np.float16)
    a = np.full((2, 3, 4), info.max, dtype)
    b = np.full((2, 3, 4), info.max, dtype)
    c = np.arange(24, dtype=dtype).reshape(2, 3, 4)
    total = _channels.sum_arrays([a, b, c])
    expected = a.astype(np.float64) + b + c
    assert total.dtype == np.float32
    assert np.array_equal(np.asarray(total), expected)  # exact, not wrapped round


def test_sum_is_lazy_and_checks_shapes():
    import dask.array as da

    a = da.ones((5, 4, 6), dtype=np.uint16, chunks=(1, 4, 6))
    total = _channels.sum_arrays([a, np.ones((5, 4, 6), np.uint16)])
    assert isinstance(total, da.Array)
    assert np.asarray(total[2]).tolist() == np.full((4, 6), 2.0).tolist()
    with pytest.raises(ValueError, match="same shape"):
        _channels.sum_arrays([np.zeros((4, 6)), np.zeros((4, 5))])
    assert _channels.shape_problem(["a", "b"], [(4, 6), (4, 6)]) is None


# ---- the panels ---------------------------------------------------------------------------


@pytest.fixture
def viewer(qapp, monkeypatch):
    pytest.importorskip("napari")
    from napari.components import ViewerModel

    from ibif_napari import _cellpose
    from ibif_napari._reader import layer_data

    monkeypatch.setenv(_cellpose.PRELOAD_ENV, "0")
    v = ViewerModel()
    rng = np.random.default_rng(0)
    data = rng.integers(60000, 65535, (2, 3, 4, 2, 8, 8), dtype=np.uint16)  # T P Z C Y X, near full scale
    sizes = {"T": 2, "P": 3, "Z": 4, "C": 2, "Y": 8, "X": 8}
    (ld,) = layer_data(data, sizes, ["DAPI", "GFP"], [450, 520], (2.0, 0.5, 0.5), 10.0, "s", "s")
    v._add_layer_from_data(*ld)
    return v


def test_picker_single_and_sum(viewer, qtbot):
    from qtpy.QtCore import Qt

    from ibif_napari._channel_picker import ImagePicker, resolve_image

    p = ImagePicker()
    qtbot.addWidget(p)
    seen = []
    p.currentTextChanged.connect(seen.append)
    p.set_names(["s DAPI", "s GFP"])
    assert not p.is_sum() and p.currentText() == "s DAPI" and p.selected() == ["s DAPI"]
    p.setCurrentText("s GFP")
    assert p.selected() == ["s GFP"] and seen[-1] == "s GFP"
    layer, why = resolve_image(viewer, p)
    assert layer is viewer.layers["s GFP"] and why is None  # one channel: the layer itself, as before

    p.sum.setChecked(True)  # starts from the channel chosen so far
    assert p.list.isVisibleTo(p) and p.selected() == ["s GFP"]
    p.set_selected(["s DAPI", "s GFP"])
    assert p.is_sum() and p.selected() == ["s DAPI", "s GFP"] and p.currentText() == "s DAPI"
    p.set_names(["s DAPI", "s GFP", "other"])  # a layer added: the ticks stay
    assert p.selected() == ["s DAPI", "s GFP"]
    assert p.description() == "s DAPI + s GFP"

    layer, why = resolve_image(viewer, p)
    assert layer.name == "s DAPI + s GFP (sum)" and why is None
    assert layer.metadata["ibif_axes"] == viewer.layers["s DAPI"].metadata["ibif_axes"]
    assert list(layer.scale) == list(viewer.layers["s DAPI"].scale)
    a, b = (np.asarray(viewer.layers[n].data, np.float64) for n in ("s DAPI", "s GFP"))
    assert np.array_equal(np.asarray(layer.data), a + b)
    again, _ = resolve_image(viewer, p)
    assert again is layer  # made once

    p.sum.setChecked(False)
    assert p.selected() == ["s DAPI"]
    p.sum.setChecked(True)
    for i in range(p.list.count()):
        p.list.item(i).setCheckState(Qt.Unchecked)
    assert resolve_image(viewer, p) == (None, "Tick the channels to sum first.")


def test_cellpose_segments_the_sum(viewer, qtbot, monkeypatch):
    from ibif_napari import _cellpose
    from ibif_napari import _cellpose_widget as cellpose_widget
    from ibif_napari._cellpose_widget import CellposeWidget

    monkeypatch.setattr(_cellpose, "ensure_weights", lambda name: iter(()))
    monkeypatch.setattr(_cellpose, "default_model", lambda: "cpsam_v2")
    got = {}

    class FakeProcess:
        def load(self, name, gpu=False):
            yield f"Loading Cellpose model '{name}'"

        def call(self, op, vol, nuc=None, **params):
            yield None
            got["vol"] = vol
            out = np.zeros(vol.shape, dtype=np.uint16)
            out[:, :2, :2] = 1
            return out

        def cancel(self):
            pass

    monkeypatch.setattr(cellpose_widget, "get_process", lambda: FakeProcess())
    w = CellposeWidget(viewer)
    qtbot.addWidget(w)
    w.image.set_selected(["s DAPI", "s GFP"])
    assert w.anisotropy.value() == pytest.approx(4.0)  # from the first ticked channel
    viewer.dims.set_current_step(0, 1)
    viewer.dims.set_current_step(1, 2)
    w.run()
    qtbot.waitUntil(lambda: any("cellpose" in l.name for l in viewer.layers), timeout=10000)
    labels = next(l for l in viewer.layers if "cellpose" in l.name)
    assert labels.name == "s DAPI + s GFP (sum) cellpose T1 P2"
    expected = (viewer.layers["s DAPI"].data[1, 2].astype(np.float64) + viewer.layers["s GFP"].data[1, 2])
    assert got["vol"].dtype == np.float32 and got["vol"].max() > 65535  # summed, not wrapped round
    assert np.array_equal(got["vol"], expected)
    record = labels.metadata["ibif_step"]
    assert record["inputs"]["image"] == "s DAPI + s GFP (sum)"


def test_classic_and_stardist_tabs_have_the_picker(viewer, qtbot):
    from ibif_napari._channel_picker import ImagePicker
    from ibif_napari._classic_widget import ClassicWidget
    from ibif_napari._stardist_widget import StarDistWidget

    for cls in (ClassicWidget, StarDistWidget):
        w = cls(viewer)
        qtbot.addWidget(w)
        assert isinstance(w.image, ImagePicker) and w.image.names()[:2] == ["s DAPI", "s GFP"]
    w = ClassicWidget(viewer)
    qtbot.addWidget(w)
    w.image.set_selected(["s DAPI", "s GFP"])
    req = w._prepare()
    assert req["layer"].name == "s DAPI + s GFP (sum)" and req["axes"] == "TPZYX"


def test_the_record_says_which_channels_were_summed(viewer, qtbot):
    from ibif_napari import _record
    from ibif_napari._channel_picker import ImagePicker, resolve_image
    from ibif_napari.protocol.methods import methods_text

    _record.track(viewer)
    p = ImagePicker()
    qtbot.addWidget(p)
    p.set_names(["s DAPI", "s GFP"])
    p.set_selected(["s DAPI", "s GFP"])
    layer, _ = resolve_image(viewer, p)
    entry = _record.record_of(viewer).entries[-1]
    assert entry["step"] == "channels.summed" and entry["title"] == "Summed channels"
    assert [i["name"] for i in entry["inputs"]["images"]] == ["s DAPI", "s GFP"]
    assert entry["settings"] == {"dtype": "float32"}
    text = methods_text(_record.record_of(viewer).entries, references=False)
    assert "*s DAPI + s GFP (sum)* was made by adding the channels *s DAPI*, *s GFP* pixel by pixel" in text
