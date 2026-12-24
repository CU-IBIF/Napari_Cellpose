"""Training a deconvolution network from a recipe: checks, a short run, your own volumes, a
measured PSF, the command line, a server, and the window. Runs are far too short to be good."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from ibif_napari import _restoration as R  # noqa: E402
from ibif_napari._processing import Cancelled, Pipeline, Stack  # noqa: E402
from ibif_napari._processing import rln_training as T  # noqa: E402

RECIPE = {"name": "my 40x", "voxel_z": 0.3, "voxel_xy": 0.1, "wavelength": 520.0, "steps": 20}


@pytest.fixture(autouse=True)
def quick(tmp_path, monkeypatch):
    monkeypatch.setenv("IBIF_NAPARI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("IBIF_NAPARI_RESTORATION_MODELS", raising=False)
    monkeypatch.setattr(T, "POOL", 8)
    monkeypatch.setattr(T, "POOL_SHAPE", (16, 32, 32))
    monkeypatch.setattr(T, "CROP", (16, 32, 32))
    monkeypatch.setattr(T, "SCORED", 1)


def test_recipes_are_checked():
    assert T.check_recipe(RECIPE)["photons_max"] == 500
    for change, why in (({"name": ""}, "model name"), ({"name": "../x"}, "model name"), ({"evil": 1}, "unknown"),
                        ({"wavelength": 0.0}, "wavelength"), ({"photons_min": 900.0}, "brighter"),
                        ({"steps": 10**9}, "above"), ({"objective": "50x"}, "not one of")):
        with pytest.raises(ValueError, match=why):
            T.check_recipe({**RECIPE, **change})


def test_a_trained_model_is_used_by_the_step():
    weights, card = T.train_model(RECIPE, gpu=False)
    again, _ = T.train_model(RECIPE, gpu=False)
    assert all(np.array_equal(weights[k], again[k]) for k in weights)  # same seed, same model
    assert card["microscope"]["voxel_size_um"] == [0.3, 0.1, 0.1] and card["training"]["steps"] == 20
    assert set(card["validation"]["held_out"]) == {"raw", "richardson-lucy", "model"}
    assert "Richardson–Lucy" in T.verdict(card)
    T.save_model(weights, card)
    with pytest.raises(ValueError, match="already a model"):
        T.save_model(weights, card)
    image = np.random.default_rng(0).random((16, 40, 40)).astype(np.float32)
    out = Pipeline.from_dict({"steps": [{"key": "dl_deconvolution", "params": {"model": "my 40x", "gpu": False}}]}).run(
        Stack({"A": image}, "ZYX", {"Z": 0.3, "Y": 0.1, "X": 0.1}, emission={"A": 520.0}))
    assert out.stack.channels["A"].shape == image.shape and out.steps[0]["records"][0]["warnings"] == ""


def test_your_own_volumes_and_beads():
    data = np.random.default_rng(0).poisson(5, (2, 20, 50, 60)).astype(np.uint16)
    data[1, 5:15, 10:40, 10:40] += 100
    volumes = T.volumes_of(data, "TZYX", n=4)
    assert volumes.shape == (4, 16, 32, 32) and volumes.max() > 90
    psf = R.beads.pack(R.psf.compute((0.2, 0.08, 0.08), R.psf.Optics(emission=520), shape=(15, 31, 31)),
                       (0.2, 0.08, 0.08))
    recipe = {**RECIPE, "measured_psf": {"*": psf}}
    _, card = T.train_model(recipe, volumes, gpu=False)
    assert card["microscope"]["psf"] == "measured from beads" and "4 volumes" in card["training"]["data"]
    with pytest.raises(ValueError, match="too small"):
        T.volumes_of(np.zeros((4, 64, 64)), "ZYX")
    with pytest.raises(ValueError, match="Z stacks"):
        T.volumes_of(np.zeros((4, 64, 64)), "TYX")


def test_cancel():
    def stop(fraction, message=""):
        if "step" in message:
            raise Cancelled()

    with pytest.raises(Cancelled):
        T.train_model(RECIPE, gpu=False, progress=stop)


def test_command_line(tmp_path, capsys):
    assert T.main(["--template"]) == 0
    recipe = {**json.loads(capsys.readouterr().out), **RECIPE}
    file = tmp_path / "recipe.json"
    file.write_text(json.dumps(recipe), encoding="utf-8")
    assert T.main([str(file), "--cpu", "--out", str(tmp_path / "models")]) == 0
    assert "Saved" in capsys.readouterr().out and (tmp_path / "models" / "my_40x.npz").exists()
    assert R.models.read_card(tmp_path / "models" / "my_40x.npz")["name"] == "my 40x"
    assert T.main([str(file), "--cpu", "--out", str(tmp_path / "models")]) == 1
    assert "already there" in capsys.readouterr().err
    file.write_text("{}", encoding="utf-8")
    assert T.main([str(file)]) == 1


def test_requests_are_checked():
    import io

    with np.load(io.BytesIO(T.encode_request(RECIPE, np.zeros((2, 16, 32, 32))))) as z:
        arrays = dict(z)
    recipe, volumes = T.check_request(arrays)
    assert recipe["name"] == "my 40x" and volumes.shape == (2, 16, 32, 32)
    for bad in (np.zeros((2, 16, 32)), np.zeros((2, 16, 32, 999)), np.full((1, 16, 32, 32), np.nan)):
        with pytest.raises(ValueError, match="volumes"):
            T.check_request({**arrays, "volumes": bad})
    with pytest.raises(ValueError, match="JSON"):
        T.check_request({"training": np.zeros(3, np.uint8)})


def test_training_on_a_server(tmp_path, monkeypatch):
    """Through a real server; the training itself is replaced in the server's process."""
    import threading

    from ibif_napari._process import wait
    from ibif_napari._remote import RemoteError, RemoteProcess
    from ibif_napari._server import CellposeServer, Users, make_http_server

    users = Users(tmp_path / "users.json")
    token = users.add("alice")
    app = CellposeServer(users, backend="_fake_cellpose", gpu=False, model_names=lambda: ["cpsam_v2"],
                         prepare=lambda name: iter(()))
    httpd = make_http_server(app, "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    calls, threads = [], []

    def call(op, *args, **kwargs):  # what the worker process would do, here and quickly
        calls.append(op)
        threads.append(torch.get_num_threads())  # each thread has its own setting
        yield None
        return T.run_payload(*args, **kwargs)

    monkeypatch.setattr(app.process, "call", call)
    try:
        c = RemoteProcess(f"http://127.0.0.1:{httpd.server_address[1]}", token, name="server")
        weights, card = wait(c.train(RECIPE), timeout=120)
        assert calls == ["train_rln"] and card["name"] == "my 40x"
        mine = torch.get_num_threads()
        torch.set_num_threads(threads[0])  # sums round differently on another number of threads
        try:
            here, _ = T.train_model(RECIPE, gpu=False)
        finally:
            torch.set_num_threads(mine)
        assert all(np.array_equal(weights[k], here[k]) for k in here)
        monkeypatch.setattr(c, "status", lambda: {"server": "ibif-napari-server"})
        with pytest.raises(RemoteError, match="cannot train"):
            wait(c.train(RECIPE))
    finally:
        httpd.shutdown()
        httpd.server_close()
        app.close()


def test_the_window_trains_and_chooses_the_model(request, tmp_path):
    pytest.importorskip("napari")
    qtbot = request.getfixturevalue("qtbot")
    from napari.components import ViewerModel

    from ibif_napari._processing_widget import ProcessingWidget

    v = ViewerModel()
    v.add_image(np.random.default_rng(0).random((16, 40, 40)).astype(np.float32), name="GFP", scale=(0.3, 0.1, 0.1),
                metadata={"ibif_axes": "ZYX", "ibif_emission_nm": 525.0})
    w = ProcessingWidget(v)
    qtbot.addWidget(w)
    w.add_step("dl_deconvolution")
    assert w.train_btn.isVisibleTo(w)
    d = w.open_training()
    qtbot.addWidget(d)
    assert d.train() is None and "model name" in d.status.text()
    d.images.setCurrentText("GFP")
    assert d.recipe["voxel_z"] == 0.3 and d.recipe["wavelength"] == 525.0
    d.editor("name").setText("mine")
    d.editor("steps").setValue(20)
    d.save_recipe(tmp_path / "r.json")
    d.open_recipe(tmp_path / "r.json")
    assert d.recipe["name"] == "mine"
    d.train()
    qtbot.waitUntil(lambda: d._worker is None, timeout=90000)
    assert d.status.text().startswith("Saved mine") and w.pipeline.steps[0].params["model"] == "mine"
    assert w.editor("model").currentText() == "mine"
