"""Cellpose from another Python environment on this computer (e.g. Cellpose 3 next to
Cellpose 4): the settings, starting and stopping its server, and the Cellpose tab."""
import json
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

from ibif_napari import _environments as E
from ibif_napari._process import Cancelled, wait

TESTS = Path(__file__).resolve().parent


def fake_python(folder, answer):
    """An 'environment' whose bin/python prints `answer` (what the version probe reads)."""
    exe = Path(folder) / "bin" / "python"
    exe.parent.mkdir(parents=True)
    exe.write_text(f"#!/bin/sh\necho '{json.dumps(answer)}'\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return exe


@pytest.fixture
def models(tmp_path):
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "fake").write_text("weights")
    return folder


class StandInSession(E.EnvironmentSession):
    """This environment's own Python, with the stand-in Cellpose of the tests."""

    models_dir = None

    def __init__(self, environment, **kw):
        super().__init__(environment, extra_env={"IBIF_NAPARI_SERVER_BACKEND": "_fake_cellpose",
                                                 "PYTHONPATH": str(TESTS)},
                         server_args=["--models-dir", self.models_dir, "--preload", "fake", "--device", "cpu"], **kw)


def test_settings_and_finding_python(tmp_path):
    path = tmp_path / "environments.json"
    assert E.load_environments(path) == []
    envs = [E.Environment("Cellpose 3", "/envs/cp3/bin/python")]
    E.save_environments(envs, path)
    assert E.load_environments(path) == envs and envs[0].label == "Cellpose 3 (environment)"
    exe = fake_python(tmp_path / "cp3", {})
    assert E.python_of(tmp_path / "cp3") == exe and E.python_of(exe) == exe
    with pytest.raises(ValueError, match="no Python in"):
        E.python_of(tmp_path)


@pytest.mark.skipif(sys.platform.startswith("win"), reason="a shell script stands in for python")
def test_probe_says_what_is_missing(tmp_path):
    ok = fake_python(tmp_path / "ok", {"ibif_napari": "0.48.3", "cellpose": "3.1.1.3", "torch": "2.5"})
    assert E.probe(ok)["cellpose"] == "3.1.1.3"
    no_ibif = fake_python(tmp_path / "a", {"ibif_napari": None, "cellpose": "3.1.1.3", "torch": None})
    with pytest.raises(ValueError, match="IBIF napari is not installed"):
        E.probe(no_ibif)
    no_cp = fake_python(tmp_path / "b", {"ibif_napari": "0.48.3", "cellpose": None, "torch": None})
    with pytest.raises(ValueError, match="Cellpose is not installed"):
        E.probe(no_cp)
    with pytest.raises(ValueError, match="cannot run"):
        E.probe(tmp_path / "nothing" / "python")


def test_session_starts_segments_and_stops(models):
    StandInSession.models_dir = models
    session = StandInSession(E.Environment("Test env", sys.executable))
    process = wait(session.start(), timeout=120)
    assert [m for m in process.load("fake") if m][-1] == "Model ready on CPU"
    labels = wait(process.call("segment", np.zeros((3, 8, 8), np.float32), model="fake"), timeout=60)
    assert labels.max() == 2
    assert process.url.startswith("http://127.0.0.1:")  # this computer only
    pid = int(session.job_id.split()[1])
    folder = session._dir
    session.stop()
    assert not folder.exists()  # the token went with it
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_session_that_fails_to_start_says_why(models):
    session = E.EnvironmentSession(E.Environment("Broken", sys.executable), server_args=["--no-such-option"])
    with pytest.raises(RuntimeError, match="(?s)stopped while starting:.*no-such-option"):
        wait(session.start(), timeout=120)
    session.stop()


def test_cancel_while_starting(models):
    session = E.EnvironmentSession(E.Environment("Slow", sys.executable))
    gen = session.start()
    next(gen)
    session.stop()
    with pytest.raises(Cancelled):
        while True:
            next(gen)


# ---- the Cellpose tab -------------------------------------------------------------------------

napari = pytest.importorskip("napari")


@pytest.fixture
def tab(qtbot, monkeypatch, tmp_path, models):
    from napari.components import ViewerModel

    from ibif_napari import _cellpose
    from ibif_napari import _cellpose_widget as cw

    monkeypatch.setenv(_cellpose.PRELOAD_ENV, "0")
    monkeypatch.setattr(E, "CONFIG", tmp_path / "environments.json")
    monkeypatch.setattr(cw, "load_servers", lambda: [])
    monkeypatch.setattr("ibif_napari._cluster.load_profiles", lambda path=None: [])
    StandInSession.models_dir = models
    monkeypatch.setattr(E, "EnvironmentSession", StandInSession)
    E.save_environments([E.Environment("Cellpose 3", sys.executable)])
    v = ViewerModel()
    v.add_image(np.random.rand(3, 16, 16).astype(np.float32), name="DAPI", scale=(2, 0.5, 0.5),
                metadata={"ibif_axes": "ZYX"})
    w = cw.CellposeWidget(v)
    qtbot.addWidget(w)
    yield w, v
    w._stop_sessions()


def test_tab_lists_starts_uses_and_stops_an_environment(tab, qtbot):
    from ibif_napari._cellpose_widget import remote_targets

    w, v = tab
    names = [w.run_on.itemText(i) for i in range(w.run_on.count())]
    assert names == ["This computer", "Cellpose 3 (environment)"]
    w._set_models(["cpsam_v2", "cpsam"])  # this computer's Cellpose 4 models, which the other lacks
    w.model.setCurrentText("cpsam_v2")
    w.run_on.setCurrentText("Cellpose 3 (environment)")  # starts it: no Connect needed
    qtbot.waitUntil(lambda: "Cellpose 3 (environment)" in w._sessions, timeout=60000)
    # The start-up worker's finished signal follows its result: wait for it, or it can reach
    # this tab's widgets after they are deleted (in a later test).
    qtbot.waitUntil(lambda: w._connect_worker is None, timeout=20000)
    qtbot.waitUntil(lambda: "Model 'fake' ready" in w.status.text() or "ready" in w.status.text(), timeout=30000)
    assert w.run_btn.isEnabled() and w.connect_btn.text() == "Disconnect" and not w.gpu.isEnabled()
    # the environment's models replace this computer's, and one of them is loaded
    assert [w.model.itemText(i) for i in range(w.model.count())] == ["fake"]
    assert w.model.currentText() == "fake" and "Model 'fake' ready" in w.status.text()
    assert remote_targets(v)["Cellpose 3 (environment)"][1] is None  # Processing can use it
    w.model.setCurrentText("fake")
    w.image.setCurrentText("DAPI")
    w.run()
    qtbot.waitUntil(lambda: w._worker is None, timeout=60000)
    labels = [l for l in v.layers if "cellpose" in l.name]
    assert labels and labels[0].data.max() == 2
    session = w._sessions["Cellpose 3 (environment)"]
    w.toggle_cluster()  # Disconnect
    assert "Cellpose 3 (environment)" not in w._sessions and "Stopped Cellpose in Cellpose 3" in w.status.text()
    qtbot.waitUntil(lambda: session._proc is None, timeout=20000)
    # Disconnect leaves it stopped (it does not start again by itself) until Connect
    assert w._connecting is None and w.connect_btn.text() == "Connect" and not w.run_btn.isEnabled()
    w.toggle_cluster()  # Connect
    qtbot.waitUntil(lambda: "Cellpose 3 (environment)" in w._sessions, timeout=60000)
    qtbot.waitUntil(lambda: w._connect_worker is None, timeout=20000)
    assert w.connect_btn.text() == "Disconnect"
    # Connecting also loads the model again: wait, or the tab's teardown stops the server mid-reply.
    qtbot.waitUntil(lambda: "Model 'fake' ready" in w.status.text(), timeout=30000)


def test_dialog_checks_and_adds_an_environment(qtbot, tmp_path, monkeypatch):
    if sys.platform.startswith("win"):
        pytest.skip("a shell script stands in for python")
    from ibif_napari._environments_dialog import EnvironmentsDialog

    path = tmp_path / "environments.json"
    d = EnvironmentsDialog(path=path)
    qtbot.addWidget(d)
    fake_python(tmp_path / "cp3", {"ibif_napari": "0.48.3", "cellpose": "3.1.1.3", "torch": "2.5"})
    assert d.add("Cellpose 3", str(tmp_path / "cp3"))["cellpose"] == "3.1.1.3"
    assert "Cellpose 3.1.1.3" in d.status.text() and E.load_environments(path)[0].name == "Cellpose 3"
    assert d.add("Cellpose 3", str(tmp_path / "cp3")) is None and "already" in d.status.text()
    monkeypatch.setattr("ibif_napari._environments_dialog._gpu_here", lambda: True)
    fake_python(tmp_path / "cpu", {"ibif_napari": "0.48.4", "cellpose": "3.1.1.3", "torch": "2.5", "gpu": False})
    assert d.add("CPU", str(tmp_path / "cpu"))["gpu"] is False
    assert "CPU only" in d.status.text() and "CUDA build of PyTorch" in d.status.text()
    fake_python(tmp_path / "bare", {"ibif_napari": None, "cellpose": None, "torch": None})
    assert d.add("Bare", str(tmp_path / "bare")) is None and "not installed" in d.status.text()
    d.list.setCurrentRow(0)
    d.remove_selected()
    assert [e.name for e in E.load_environments(path)] == ["CPU"]
