import numpy as np
import pytest

from ibif_napari import _cellpose


class FakeModel:
    def __init__(self):
        self.calls = []

    def eval(self, x, **kwargs):
        self.calls.append((x.shape, kwargs))
        z_axis = kwargs["z_axis"]
        ch = kwargs["channel_axis"]
        shape = [s for i, s in enumerate(x.shape) if i != ch]
        masks = np.zeros(shape, dtype=np.int32)
        masks[..., :2, :2] = 1
        return masks, None, None


@pytest.fixture(params=[3, 4])
def fake(monkeypatch, request):
    model = FakeModel()
    monkeypatch.setattr(_cellpose, "cellpose_major", lambda: request.param)
    monkeypatch.setattr(_cellpose, "get_model", lambda name, gpu: model)
    model.major = request.param
    return model


def test_3d_with_nuclei_stacks_channels(fake):
    img = np.zeros((4, 16, 16))
    masks = _cellpose.segment(img, img, do_3D=True, anisotropy=3.0)
    assert masks.shape == img.shape
    assert masks.dtype == np.uint16
    shape, kw = fake.calls[0]
    assert shape == (4, 2, 16, 16)
    assert kw["channel_axis"] == 1 and kw["z_axis"] == 0
    assert kw["do_3D"] is True and kw["anisotropy"] == 3.0
    assert kw["stitch_threshold"] == 0.0
    if fake.major == 3:
        assert kw["channels"] == [1, 2]
    else:
        assert "channels" not in kw


def test_stitch_mode(fake):
    img = np.zeros((4, 16, 16))
    _cellpose.segment(img, do_3D=False, stitch_threshold=0.25)
    _, kw = fake.calls[0]
    assert kw["do_3D"] is False and kw["stitch_threshold"] == 0.25
    assert kw["channel_axis"] is None


def test_2d_image(fake):
    masks = _cellpose.segment(np.zeros((16, 16)), anisotropy=2.0)
    assert masks.shape == (16, 16)
    _, kw = fake.calls[0]
    assert kw["z_axis"] is None and kw["do_3D"] is False and kw["anisotropy"] is None


class FakeSize:
    """Cellpose 3's size model: 2D images only (a Z stack made it fail, issue in 0.48.3)."""
    diam_mean = 30.0

    def __init__(self):
        self.planes = []

    def eval(self, x, channels=None, channel_axis=None, **kwargs):
        plane = x if channel_axis is None else np.moveaxis(x, channel_axis, 0)[0]
        assert plane.ndim == 2, "Cellpose 3's size model was given more than one plane"
        self.planes.append(float(plane.mean()))
        return np.array([10.0 + plane.mean()]), None


@pytest.mark.parametrize("do_3D", [False, True])
@pytest.mark.parametrize("with_nuclei", [False, True])
def test_cellpose3_estimates_the_diameter_of_a_z_stack_on_planes(monkeypatch, do_3D, with_nuclei):
    model = FakeModel()
    model.sz = FakeSize()
    monkeypatch.setattr(_cellpose, "cellpose_major", lambda: 3)
    monkeypatch.setattr(_cellpose, "get_model", lambda name, gpu: model)
    img = np.stack([np.full((8, 8), v, float) for v in (0, 1, 5, 2, 4, 0)])  # brightest: 5, 4, 2
    _cellpose.segment(img, img.copy() if with_nuclei else None, do_3D=do_3D, stitch_threshold=0.3)
    assert sorted(model.sz.planes) == [2.0, 4.0, 5.0]  # one 2D plane at a time
    _, kw = model.calls[0]
    assert kw["diameter"] == 14.0  # the median of the planes' estimates
    # a diameter given is used as is; a 2D image is left to Cellpose 3's own estimate
    _cellpose.segment(img, do_3D=do_3D, diameter=25)
    _cellpose.segment(img[2])
    assert model.calls[1][1]["diameter"] == 25 and model.calls[2][1]["diameter"] == 0


def test_bad_shapes(fake):
    with pytest.raises(ValueError):
        _cellpose.segment(np.zeros((2, 2, 2, 2)))
    with pytest.raises(ValueError):
        _cellpose.segment(np.zeros((2, 4, 4)), np.zeros((3, 4, 4)))


@pytest.fixture
def fake_cp4(monkeypatch, tmp_path):
    """A stand-in `cellpose.models` (Cellpose 4) whose weights come from a local folder."""
    import sys
    import types

    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / "cpsam_v2").write_bytes(b"w" * 3_000_000)
    created = []

    class CellposeModel:
        def __init__(self, gpu=False, pretrained_model="cpsam_v2", use_bfloat16=True):
            created.append(dict(gpu=gpu, pretrained_model=pretrained_model, bf16=use_bfloat16))

    mod = types.SimpleNamespace(
        MODEL_DIR=tmp_path / "models",
        MODEL_NAMES=["cpsam_v2", "cpsam"],
        _MODEL_URL=remote.as_uri() + "/",
        CellposeModel=CellposeModel,
    )
    pkg = types.ModuleType("cellpose")
    pkg.models = mod
    monkeypatch.setitem(sys.modules, "cellpose", pkg)
    monkeypatch.setitem(sys.modules, "cellpose.models", mod)
    monkeypatch.setattr(_cellpose, "cellpose_major", lambda: 4)
    monkeypatch.setattr(_cellpose, "cellpose3_copy_available", lambda: False)
    monkeypatch.setattr(_cellpose, "_models", {})
    mod.created = created
    return mod


def test_cellpose3_models_are_listed_after_cellpose4s_when_the_copy_can_run(fake_cp4, monkeypatch):
    monkeypatch.setattr(_cellpose, "cellpose3_copy_available", lambda: True)
    assert _cellpose.builtin_models() == ["cpsam_v2", "cpsam", "cyto3", "nuclei", "cyto2", "cyto"]
    assert _cellpose.default_model() == "cpsam_v2"
    assert all(_cellpose.uses_cellpose3(n) for n in ("cyto3", "nuclei", "tissuenet_cp3"))
    assert not _cellpose.uses_cellpose3("cpsam_v2")


def test_load_model_downloads_then_loads_on_cpu_in_float32(fake_cp4):
    assert _cellpose.builtin_models() == ["cpsam_v2", "cpsam"]
    gen = _cellpose.load_model("cpsam_v2", gpu=False)
    messages = []
    try:
        while True:
            messages.append(next(gen))
    except StopIteration as stop:
        model = stop.value
    assert (fake_cp4.MODEL_DIR / "cpsam_v2").stat().st_size == 3_000_000
    assert not list(fake_cp4.MODEL_DIR.glob("*.part"))
    assert any("Downloading" in m or "Connecting" in m for m in messages)
    assert messages[-1].startswith("Loading Cellpose model")
    assert fake_cp4.created == [dict(gpu=False, pretrained_model="cpsam_v2", bf16=False)]

    # Already downloaded and loaded: nothing to report, same model object.
    assert list(_cellpose.load_model("cpsam_v2")) == []
    assert _cellpose.get_model("cpsam_v2") is model


def test_stalled_download_raises_instead_of_hanging(fake_cp4, monkeypatch):
    import socket
    import threading

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    conns = []
    threading.Thread(target=lambda: conns.append(server.accept()), daemon=True).start()
    fake_cp4._MODEL_URL = f"http://127.0.0.1:{server.getsockname()[1]}/"
    monkeypatch.setattr(_cellpose, "DOWNLOAD_TIMEOUT_S", 1)
    try:
        with pytest.raises(RuntimeError, match="could not download"):
            list(_cellpose.ensure_weights("cpsam"))
    finally:
        server.close()
    assert not (fake_cp4.MODEL_DIR / "cpsam").exists()
    assert not list(fake_cp4.MODEL_DIR.glob("*.part"))
    assert not _cellpose._download_lock.locked()


def test_cpdino_models_hidden_without_dinov3(fake_cp4, monkeypatch):
    import importlib.util

    fake_cp4.MODEL_NAMES = ["cpsam_v2", "cpdino", "cpdino-vitb", "cpsam"]
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n == "dinov3" else real(n, *a))
    assert _cellpose.builtin_models() == ["cpsam_v2", "cpsam"]
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: object() if n == "dinov3" else real(n, *a))
    assert _cellpose.builtin_models() == ["cpsam_v2", "cpdino", "cpdino-vitb", "cpsam"]


def test_a_model_of_the_other_cellpose_version_is_refused(monkeypatch, tmp_path):
    """Cellpose loads its default model, with only a warning, when given a name it does not
    know (Cellpose 4 'cyto3' -> cpsam_v2): such a name is refused with the reason."""
    monkeypatch.setattr(_cellpose, "_user_models", lambda: ["my_cells"])
    monkeypatch.setattr(_cellpose, "cellpose_major", lambda: 4)
    monkeypatch.setattr(_cellpose, "cellpose3_copy_available", lambda: False)  # e.g. numba missing
    monkeypatch.setattr(_cellpose, "builtin_models", lambda: ["cpsam_v2", "cpsam"])
    with pytest.raises(ValueError, match="'cyto3' is a Cellpose 3 model; this computer has Cellpose 4"):
        _cellpose.check_model("cyto3")
    with pytest.raises(ValueError, match="not a Cellpose 4 model"):
        _cellpose.check_model("cpsam_v9")
    for ok in ("cpsam", "my_cells", str(tmp_path)):  # built-in, Cellpose's own list, a file
        _cellpose.check_model(ok)
    with pytest.raises(ValueError, match="Cellpose 3 model"):
        _cellpose.get_model("nuclei")  # refused before Cellpose is asked
    monkeypatch.setattr(_cellpose, "cellpose_major", lambda: 3)
    monkeypatch.setattr(_cellpose, "builtin_models", lambda: ["cyto3", "nuclei", "cyto2", "cyto"])
    with pytest.raises(ValueError, match="'cpsam_v2' is a Cellpose 4 model; this computer has Cellpose 3"):
        _cellpose.check_model("cpsam_v2")
    _cellpose.check_model("cyto3")
    monkeypatch.setattr(_cellpose, "cellpose_major", lambda: None)
    _cellpose.check_model("anything")  # no Cellpose here: a server decides


def test_cellpose3_models_are_accepted_next_to_cellpose4_by_the_copy(monkeypatch):
    monkeypatch.setattr(_cellpose, "_user_models", lambda: [])
    monkeypatch.setattr(_cellpose, "cellpose_major", lambda: 4)
    monkeypatch.setattr(_cellpose, "cellpose3_copy_available", lambda: True)
    monkeypatch.setattr(_cellpose, "builtin_models", lambda: ["cpsam_v2", "cpsam", "cyto3", "nuclei", "cyto2", "cyto"])
    for ok in ("cyto3", "nuclei", "tissuenet_cp3", "bact_phase_cp3"):  # listed, and typed in
        _cellpose.check_model(ok)
    with pytest.raises(ValueError, match="'cyto2_omni' is a Cellpose 3 model that IBIF napari's built-in"):
        _cellpose.check_model("cyto2_omni")
    with pytest.raises(ValueError, match="not a Cellpose 4 model"):
        _cellpose.check_model("cyto9")


# ---- Cellpose 3's models, downloaded for an environment with Cellpose 3 ----------------------

@pytest.fixture
def cellpose_org(tmp_path, monkeypatch):
    """A stand-in for www.cellpose.org/models serving every Cellpose 3 file, and an empty
    Cellpose model folder."""
    import functools
    import http.server
    import threading

    site = tmp_path / "site"
    site.mkdir()
    for files in _cellpose.CP3_FILES.values():
        for f in files:
            (site / f).write_bytes(f.encode() * 100)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site))
    handler.log_message = lambda *a: None
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setattr(_cellpose, "CP3_URL", f"http://127.0.0.1:{httpd.server_address[1]}/")
    monkeypatch.setenv("CELLPOSE_LOCAL_MODELS_PATH", str(tmp_path / "models"))
    for var in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.delenv(var, raising=False)
    yield site, tmp_path / "models"
    httpd.shutdown()


def test_cellpose3_models_download_into_cellposes_folder(cellpose_org):
    from ibif_napari._process import wait

    site, models = cellpose_org
    assert _cellpose.models_dir() == models and _cellpose.cellpose3_missing() == ["cyto3", "nuclei", "cyto2", "cyto"]
    done = wait(_cellpose.download_cellpose3(["nuclei"]))
    assert done == ["nuclei"] and (models / "nucleitorch_0").read_bytes() == (site / "nucleitorch_0").read_bytes()
    assert (models / "size_nucleitorch_0.npy").exists() and _cellpose.cellpose3_missing() == ["cyto3", "cyto2", "cyto"]
    assert wait(_cellpose.download_cellpose3()) == ["cyto3", "cyto2", "cyto"]
    assert _cellpose.cellpose3_missing() == [] and wait(_cellpose.download_cellpose3()) == []  # nothing to do
    assert not list(models.glob("*.part"))
    (site / "cytotorch_0").unlink()
    (models / "cytotorch_0").unlink()
    with pytest.raises(RuntimeError, match="could not download Cellpose model 'cyto'"):
        wait(_cellpose.download_cellpose3(["cyto"]))
    assert not (models / "cytotorch_0").exists() and not list(models.glob("*.part"))  # nothing half-written


def test_cellpose3_model_weights_download_when_first_loaded_next_to_cellpose4(cellpose_org, monkeypatch):
    """With Cellpose 4, the copy of Cellpose 3 gets cyto3/nuclei/... through IBIF napari's
    downloader (a timeout and progress messages), not Cellpose 3's own (no timeout)."""
    site, folder = cellpose_org
    monkeypatch.setattr(_cellpose, "cellpose_major", lambda: 4)
    monkeypatch.setattr(_cellpose, "cellpose3_copy_available", lambda: True)
    messages = list(_cellpose.ensure_weights("nuclei"))
    assert any("Downloading Cellpose model 'nuclei'" in m or "Connecting" in m for m in messages)
    assert sorted(p.name for p in folder.iterdir()) == ["nucleitorch_0", "size_nucleitorch_0.npy"]
    assert list(_cellpose.ensure_weights("nuclei")) == []  # already there


def test_download_models_command_fetches_cellpose3(cellpose_org, monkeypatch, capsys):
    from ibif_napari import _stardist, launcher

    _, models = cellpose_org
    monkeypatch.setattr(_cellpose, "builtin_models", lambda: ["cpsam_v2"])
    monkeypatch.setattr(_cellpose, "load_model", lambda name, gpu=False: iter([f"Cellpose {name} ready"]))
    monkeypatch.setattr(_stardist, "available", lambda: (False, ""))
    assert launcher.main(["--download-models", "--no-cellpose3"]) == 0
    assert not models.exists() or not any(models.iterdir())
    assert launcher.main(["--download-models"]) == 0
    out = capsys.readouterr().out
    assert "Cellpose 3's models (cyto3, nuclei, cyto2, cyto;" in out and str(models) in out
    assert _cellpose.cellpose3_missing() == []
    assert launcher.main(["--download-models"]) == 0  # already there: not mentioned again
    assert "Cellpose 3's models" not in capsys.readouterr().out


def test_cellpose3_environment_fetches_its_models_at_start(cellpose_org, qtbot, monkeypatch):
    pytest.importorskip("napari")
    from napari.components import ViewerModel

    from ibif_napari import _cellpose_widget

    monkeypatch.setenv(_cellpose.PRELOAD_ENV, "")
    monkeypatch.setattr(_cellpose_widget.CellposeWidget, "preload_model", lambda self, name=None: None)
    monkeypatch.setattr(_cellpose, "gpu_available", lambda: False)
    monkeypatch.setattr(_cellpose, "cellpose_major", lambda: 4)
    w4 = _cellpose_widget.CellposeWidget(ViewerModel())
    qtbot.addWidget(w4)
    assert getattr(w4, "_cp3_worker", None) is None  # Cellpose 4 cannot use them: not at start
    monkeypatch.setattr(_cellpose, "cellpose_major", lambda: 3)
    w = _cellpose_widget.CellposeWidget(ViewerModel())
    qtbot.addWidget(w)
    qtbot.waitUntil(lambda: not _cellpose.cellpose3_missing(), timeout=20000)


def test_methods_cite_cellpose3_for_cyto3():
    from ibif_napari.protocol.methods import REFERENCES, _sentence

    refs = set()
    _sentence({"step": "segment.cellpose", "settings": {"model": "cyto3"}}, refs)
    assert refs == {"cellpose", "cellpose3"} and "Cellpose3: one-click image restoration" in REFERENCES["cellpose3"]
    refs = set()
    _sentence({"step": "segment.cellpose", "settings": {"model": "cpsam_v2"}}, refs)
    assert refs == {"cellpose", "cellpose4"}


def test_methods_say_when_a_model_ran_on_cellpose3():
    """Next to Cellpose 4, the software versions list Cellpose 4: the sentence must say 3."""
    from ibif_napari.protocol.methods import _sentence

    def text(step, **settings):
        refs = set()
        return _sentence({"step": step, "settings": settings}, refs), refs

    assert "with Cellpose 3 (model nuclei)" in text("segment.cellpose", model="nuclei")[0]
    assert "with Cellpose (model cpsam_v2)" in text("segment.cellpose", model="cpsam_v2")[0]
    for step in ("secondary.cells_deep", "secondary.structures_deep"):
        said, refs = text(step, finder="cellpose", engine={"model": "cyto3"})
        assert "by Cellpose 3 (model cyto3)" in said and refs == {"cellpose", "cellpose3"}
        said, refs = text(step, finder="stardist", engine={"model": "2D_versatile_fluo"})
        assert "by StarDist (model 2D_versatile_fluo)" in said and refs == {"stardist"}
