"""StarDist: the module (models, modes, stitching, sizes) and the Segmentation tab."""
import json

import numpy as np
import pytest
from scipy import ndimage as ndi

from ibif_napari import _stardist


def _blobs(shape=(5, 40, 40)):
    image = np.zeros(shape, np.float32)
    yy, xx = np.indices(shape[-2:])
    for cy, cx in ((10, 10), (25, 28)):
        image[..., (yy - cy) ** 2 + (xx - cx) ** 2 <= 16] = 1.0
    return image


class StandIn:
    """A model that 'finds' the bright connected areas, to test what is around it."""

    def __init__(self, dims):
        self.dims = dims
        self.calls = []

    def predict_instances(self, image, **kwargs):
        self.calls.append((image.shape, kwargs))
        return ndi.label(image > 0.5)[0], {}


@pytest.fixture
def stand_in(monkeypatch):
    def use(dims):
        model = StandIn(dims)
        monkeypatch.setattr(_stardist, "get_model", lambda name, gpu=False: model)
        monkeypatch.setattr(_stardist, "model_dims", lambda name: dims)
        return model
    return use


def test_models_and_their_dimensions(tmp_path):
    assert _stardist.model_dims("2D_versatile_fluo") == 2 and _stardist.model_dims("3D_demo") == 3
    assert "2D_versatile_fluo" in _stardist.builtin_models()
    folder = tmp_path / "my3d"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"n_dim": 3}))
    with pytest.raises(ValueError, match="no trained weights"):
        _stardist.model_dims(str(folder))
    (folder / "weights_best.h5").write_bytes(b"")
    assert _stardist.model_dims(str(folder)) == 3
    with pytest.raises(ValueError, match="neither a StarDist pretrained model nor a model folder"):
        _stardist.model_dims(str(tmp_path / "nothing"))


def test_stack_per_plane_is_stitched(stand_in):
    model = stand_in(2)
    labels = _stardist.segment(_blobs(), mode="planes", prob_thresh=0.6, scale=1.5, min_size=1)
    assert labels.dtype == np.uint32 and labels.shape == (5, 40, 40)
    assert set(np.unique(labels)) == {0, 1, 2}  # one number per blob through every plane
    assert len(model.calls) == 5 and model.calls[0][0] == (40, 40)
    assert model.calls[0][1]["prob_thresh"] == 0.6 and model.calls[0][1]["scale"] == 1.5
    assert "nms_thresh" not in model.calls[0][1]  # 0 = the model's own
    unstitched = _stardist.segment(_blobs(), mode="planes", stitch_threshold=0)
    assert unstitched.max() == 10


def test_true_3d_scales_z_by_the_anisotropy(stand_in):
    model = stand_in(3)
    labels = _stardist.segment(_blobs(), mode="3d", anisotropy=4.0)
    assert labels.max() == 2 and model.calls[0][0] == (5, 40, 40)
    assert model.calls[0][1]["scale"] == (4.0, 1.0, 1.0)  # a model trained on cubic voxels
    model.config = type("C", (), {"anisotropy": (4, 1, 1)})()
    _stardist.segment(_blobs(), mode="3d", anisotropy=4.0)
    assert "scale" not in model.calls[-1][1]  # trained on this anisotropy: no rescaling


def test_wrong_model_for_the_image(stand_in):
    stand_in(3)
    with pytest.raises(ValueError, match="3D model; this image is 2D"):
        _stardist.segment(_blobs()[0])
    with pytest.raises(ValueError, match="choose True 3D"):
        _stardist.segment(_blobs(), mode="planes")
    stand_in(2)
    with pytest.raises(ValueError, match="2D model: choose a 3D model"):
        _stardist.segment(_blobs(), mode="3d")
    with pytest.raises(ValueError, match="unknown mode"):
        _stardist.segment(_blobs(), mode="4d")


def test_small_objects_are_removed(stand_in):
    stand_in(2)
    image = _blobs()[0]
    image[0, 0] = 1.0  # a 1-pixel speck
    assert _stardist.segment(image, min_size=5).max() == 2


@pytest.mark.skipif(not _stardist.available()[0], reason="StarDist not installed")
def test_real_stardist_with_a_local_model(tmp_path):
    """The real library, end to end, on a small untrained model saved as a folder."""
    from stardist.models import Config2D, StarDist2D

    model = StarDist2D(Config2D(n_rays=8, grid=(2, 2), n_channel_in=1), name="tiny", basedir=str(tmp_path))
    model.keras_model.save_weights(str(tmp_path / "tiny" / "weights_best.weights.h5"))  # as Keras 3 names it
    labels = _stardist.segment(np.random.rand(3, 32, 32), model=str(tmp_path / "tiny"), mode="planes")
    assert labels.shape == (3, 32, 32) and labels.dtype == np.uint32


# ---- the Segmentation tab ---------------------------------------------------------------------

napari = pytest.importorskip("napari")


class FakeProcess:
    local = True

    def __init__(self):
        self.calls, self.loaded, self.cancelled = [], [], False

    def load(self, name, gpu=False):
        self.loaded.append(name)
        yield f"Loading StarDist model '{name}'…"

    def call(self, op, image=None, nuclei=None, **params):
        if op == "info":
            yield None
            return {"device": "CPU", "tensorflow": "2.99"}
        self.calls.append((image.shape, params))
        yield None
        return ndi.label(image > 0.5)[0].astype(np.uint32)

    def cancel(self):
        self.cancelled = True


@pytest.fixture
def tab(qtbot, monkeypatch):
    from napari.components import ViewerModel

    from ibif_napari._stardist_widget import StarDistWidget

    from ibif_napari import _cellpose

    process = FakeProcess()
    monkeypatch.setattr(_stardist, "get_process", lambda: process)
    monkeypatch.setattr(_stardist, "available", lambda: (True, ""))
    # No background download of the default model (--no-preload): these tests count loads,
    # and on a computer without the model (CI) it would add one.
    monkeypatch.setenv(_cellpose.PRELOAD_ENV, "0")
    v = ViewerModel()
    data = np.stack([_blobs(), _blobs()])  # T Z Y X
    v.add_image(data, name="DAPI", scale=(1, 2.0, 0.5, 0.5), metadata={"ibif_axes": "TZYX"})
    w = StarDistWidget(v)
    qtbot.addWidget(w)
    return w, v, process


def test_tab_segments_per_plane_and_every_time_point(tab, qtbot):
    w, v, process = tab
    assert w.mode.isEnabled() and w.run_btn.isEnabled()
    w.scope.setCurrentText("Every time point / position")
    w.run()
    qtbot.waitUntil(lambda: w._worker is None, timeout=20000)
    out = v.layers["DAPI stardist all"]
    assert out.data.shape == (2, 5, 40, 40) and out.data[0].max() == 2
    assert out.metadata["ibif_segmentation"] == "stardist" and out.metadata["ibif_stardist"]["mode"] == "planes"
    shape, params = process.calls[0]
    assert shape == (5, 40, 40) and params["model"] == "2D_versatile_fluo" and params["anisotropy"] == 4.0
    assert process.loaded == ["2D_versatile_fluo"]
    assert w.device == "CPU" and "StarDist ran on CPU" in w.status.text()


def test_tab_refuses_a_2d_model_in_true_3d(tab):
    w, v, process = tab
    w.mode.setCurrentText("True 3D (3D model)")
    assert w.run() is None and "2D model" in w.status.text() and not process.calls
    w.mode.setCurrentText("2D model per plane, stitched")
    w.model.setEditText("3D_demo")
    assert w.run() is None and "3D model" in w.status.text()


def test_tab_without_stardist(qtbot, monkeypatch):
    from napari.components import ViewerModel

    from ibif_napari._stardist_widget import StarDistWidget

    monkeypatch.setattr(_stardist, "available", lambda: (False, 'StarDist is not installed: pip install "ibif-napari[stardist]"'))
    w = StarDistWidget(ViewerModel())
    qtbot.addWidget(w)
    assert not w.run_btn.isEnabled() and "not installed" in w.status.text()


def test_download_command(monkeypatch, capsys, tmp_path):
    from ibif_napari import launcher

    monkeypatch.setenv("KERAS_HOME", str(tmp_path))
    loaded = []
    monkeypatch.setattr(_stardist, "available", lambda: (True, ""))
    monkeypatch.setattr(_stardist, "get_model", lambda name, gpu=False: loaded.append(name))
    assert launcher.main(["--download-stardist-models"]) == 0
    assert loaded == ["2D_versatile_fluo"]
    out = capsys.readouterr().out
    assert "python_2D_versatile_fluo.zip" in out and str(tmp_path / "models" / "StarDist2D" / "2D_versatile_fluo") in out
    assert launcher.main(["--download-stardist-models", "all"]) == 0
    assert loaded[1:] == _stardist.builtin_models()
    assert _stardist.cache_folder("3D_demo") == tmp_path / "models" / "StarDist3D" / "3D_demo"

    def offline(name, gpu=False):
        raise OSError("no internet")

    monkeypatch.setattr(_stardist, "get_model", offline)
    assert launcher.main(["--download-stardist-models", "2D_versatile_he", "nope"]) == 1
    captured = capsys.readouterr()
    assert "failed: no internet" in captured.out and "not a pretrained StarDist model" in captured.out
    assert "section 7.7" in captured.err
    monkeypatch.setattr(_stardist, "available", lambda: (False, "StarDist is not installed"))
    assert launcher.main(["--download-stardist-models"]) == 1


def test_default_model_is_fetched_when_missing(qtbot, monkeypatch, tmp_path):
    """With StarDist installed, its default model is downloaded in the background when it is
    not on the computer yet; not when it is, nor with --no-preload."""
    from napari.components import ViewerModel

    from ibif_napari import _cellpose
    from ibif_napari._stardist_widget import StarDistWidget

    process = FakeProcess()
    monkeypatch.setenv("KERAS_HOME", str(tmp_path))
    monkeypatch.setenv(_cellpose.PRELOAD_ENV, "")
    monkeypatch.setattr(_stardist, "get_process", lambda: process)
    monkeypatch.setattr(_stardist, "available", lambda: (True, ""))
    w = StarDistWidget(ViewerModel())
    qtbot.addWidget(w)
    assert w._download_worker is not None
    qtbot.waitUntil(lambda: "is downloaded" in w.status.text(), timeout=10000)
    assert "ready on CPU" in w.status.text() and "No GPU found" in w.status.text()
    assert process.loaded == ["2D_versatile_fluo"]
    # Already downloaded: nothing to do.
    folder = tmp_path / "models" / "StarDist2D" / "2D_versatile_fluo" / "2D_versatile_fluo_extracted"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    (folder / "weights_best.h5").write_bytes(b"")
    assert _stardist.is_downloaded()
    w2 = StarDistWidget(ViewerModel())
    qtbot.addWidget(w2)
    assert w2._download_worker is None and process.loaded == ["2D_versatile_fluo"]
    # --no-preload
    import shutil

    shutil.rmtree(tmp_path / "models")
    monkeypatch.setenv(_cellpose.PRELOAD_ENV, "0")
    w3 = StarDistWidget(ViewerModel())
    qtbot.addWidget(w3)
    assert w3._download_worker is None


def test_download_models_includes_stardist(monkeypatch, capsys):
    from ibif_napari import _cellpose, launcher

    monkeypatch.setattr(_cellpose, "builtin_models", lambda: ["cpsam"])
    monkeypatch.setattr(_cellpose, "load_model", lambda name, gpu=False: iter([f"Cellpose {name} ready"]))
    monkeypatch.setattr(_cellpose, "cellpose3_missing", lambda names=None: [])  # no internet in tests
    fetched = []
    monkeypatch.setattr(_stardist, "available", lambda: (True, ""))
    monkeypatch.setattr(_stardist, "download", lambda names=None, report=print: fetched.append(names) or [])
    assert launcher.main(["--download-models"]) == 0
    assert fetched == [None] and "Cellpose cpsam ready" in capsys.readouterr().out  # None = the default model
    monkeypatch.setattr(_stardist, "available", lambda: (False, "not installed"))
    fetched.clear()
    assert launcher.main(["--download-models"]) == 0 and fetched == []


# ---- pretrained models on Windows, where csbdeep's link to the unpacked model fails ----------

class FakeCls:
    def __init__(self, config, name=None, basedir=None):
        self.name, self.basedir = name, basedir

    pretrained_calls = 0
    fail_with = None

    @classmethod
    def from_pretrained(cls, name):
        cls.pretrained_calls += 1
        root = _stardist.cache_folder(name)
        folder = root / f"{name}_extracted"  # download and unpack, as csbdeep does
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.json").write_text("{}")
        (folder / "weights_best.h5").write_bytes(b"")
        if cls.fail_with:
            raise cls.fail_with  # then the link to it fails
        return cls(None, name=name, basedir=str(root))


def test_pretrained_model_loads_although_windows_refuses_the_link(monkeypatch, tmp_path):
    monkeypatch.setenv("KERAS_HOME", str(tmp_path))
    FakeCls.pretrained_calls = 0
    FakeCls.fail_with = OSError(1314, "A required privilege is not held by the client")
    model = _stardist._load_pretrained(FakeCls, "2D_versatile_fluo")
    folder = tmp_path / "models" / "StarDist2D" / "2D_versatile_fluo" / "2D_versatile_fluo_extracted"
    assert (model.name, model.basedir) == (folder.name, str(folder.parent))
    assert _stardist.is_downloaded("2D_versatile_fluo")
    # Next time the unpacked folder is used directly: no download, no link.
    model = _stardist._load_pretrained(FakeCls, "2D_versatile_fluo")
    assert FakeCls.pretrained_calls == 1 and model.name == folder.name
    # A real download failure (no folder unpacked) is still reported.
    FakeCls.fail_with = OSError("no internet")
    monkeypatch.setattr(FakeCls, "from_pretrained", classmethod(lambda cls, name: (_ for _ in ()).throw(OSError("no internet"))))
    with pytest.raises(OSError, match="no internet"):
        _stardist._load_pretrained(FakeCls, "2D_versatile_he")


@pytest.mark.skipif(not _stardist.available()[0], reason="StarDist not installed")
def test_device_info():
    info = _stardist.info()
    assert info["device"] == "CPU" or info["device"].startswith("GPU") and info["tensorflow"]
