"""The experiment record (P2): headless record and methods text, following a viewer,
saving with the workspace, the Protocol section, and record completeness (VV-PROT-06)."""
import json

import numpy as np
import pytest

from ibif_napari.protocol import methods_text
from ibif_napari.protocol.record import ExperimentRecord, array_fingerprint, environment, file_info, sha256

# ---- headless --------------------------------------------------------------------------------


def test_entries_are_numbered_timed_and_plain(tmp_path):
    rec = ExperimentRecord()
    heard = []
    rec.listen(heard.append)
    a = rec.add("segment.classic", settings={"smooth": np.float32(1.5), "size": np.int64(3)},
                inputs={"image": {"id": "L1", "name": "dapi"}}, outputs=[{"id": "L2", "name": "nuclei"}],
                started="2026-12-09T10:00:00", time="2026-12-09T10:00:12", run="abc")
    assert a["id"] == "e1" and a["seconds"] == 12 and a["title"] == "Threshold + watershed"
    assert type(a["settings"]["smooth"]) is float and type(a["settings"]["size"]) is int
    b = rec.add("segment.cellpose", status="failed", message="out of memory")
    assert b["id"] == "e2" and b["status"] == "failed" and len(heard) == 2
    with pytest.raises(ValueError):
        rec.add("x", status="maybe")
    rec.add_output("e1", {"id": "L3", "name": "cytoplasm"})
    rec.fill("e1", ["model_file"], {"sha256": "00"})
    assert [o["id"] for o in rec.find_run("abc")["outputs"]] == ["L2", "L3"]
    assert rec.producer("L3")["id"] == "e1" and rec.producer("nope") is None
    path = rec.save(tmp_path / "r.json")
    again = ExperimentRecord.load(path)
    assert again.entries == rec.entries
    assert again.add("measure")["id"] == "e3"  # carries on numbering
    data = json.loads((tmp_path / "r.json").read_text())
    data["version"] = 99
    with pytest.raises(ValueError, match="newer"):
        ExperimentRecord.from_dict(data)
    with pytest.raises(ValueError):
        ExperimentRecord.from_dict({"format": "something else"})


def test_environment_files_and_fingerprints(tmp_path):
    env = environment()
    assert env["python"] and "numpy" in env["packages"] and "ibif-napari" in env["packages"]
    f = tmp_path / "model"
    f.write_bytes(b"weights")
    import hashlib

    assert sha256(f) == hashlib.sha256(b"weights").hexdigest()
    info = file_info(f)
    assert info["file"] == "model" and info["size"] == 7
    assert file_info(tmp_path / "gone.nd2") == {"path": str(tmp_path / "gone.nd2"), "file": "gone.nd2",
                                                 "missing": True}
    a = np.arange(6).reshape(2, 3)
    assert array_fingerprint(a) == array_fingerprint(a.copy()) != array_fingerprint(a.T)


def test_methods_text_uses_what_was_kept_and_current_names():
    rec = ExperimentRecord()
    rec.add("session.started", settings={"python": "3.12.1", "packages": {"ibif-napari": "0.44.0",
                                                                          "cellpose": "3.1.0"}})
    rec.add("file.opened", settings={"file": "embryo.nd2"}, outputs=[{"id": "L1", "name": "embryo DAPI"}])
    rec.add("segment.cellpose", settings={"model": "nuclei", "diameter": 0, "flow_threshold": 0.4,
                                          "cellprob_threshold": 0.0, "min_size": 15, "do_3D": True},
            inputs={"image": {"id": "L1", "name": "embryo DAPI"}}, outputs=[{"id": "L2", "name": "trial"}])
    rec.add("layer.removed", inputs={"layer": {"id": "L2", "name": "trial"}})
    rec.add("segment.cellpose", settings={"model": "nuclei", "diameter": 17.0, "flow_threshold": 0.4,
                                          "cellprob_threshold": 0.0, "min_size": 15, "do_3D": True},
            inputs={"image": {"id": "L1", "name": "embryo DAPI"}}, outputs=[{"id": "L3", "name": "x"}])
    rec.add("layer.renamed", inputs={"layer": {"id": "L3", "name": "x"}}, settings={"from": "x", "to": "nuclei"})
    rec.add("segment.stardist", status="failed", message="no GPU")
    text = methods_text(rec.entries)
    assert "cellpose 3.1.0" in text and "Python 3.12.1" in text
    assert "*embryo DAPI* were read from embryo.nd2" in text
    assert "*nuclei* were segmented in *embryo DAPI* with Cellpose 3 (model nuclei) in 3D" in text
    assert "a diameter of 17 px" in text and "trial" not in text  # the removed trial run is left out
    assert "StarDist" not in text  # failed
    assert "Stringer" in text  # the Cellpose reference


# ---- following a viewer ----------------------------------------------------------------------

napari = pytest.importorskip("napari")
from napari.components import ViewerModel  # noqa: E402

from ibif_napari import _record, _workspace, steps  # noqa: E402


def _viewer():
    v = ViewerModel()
    return v, _record.track(v)


def _steps(record):
    return [e["step"] for e in record]


def test_layers_get_ids_and_steps_are_recorded_with_their_inputs():
    v, tr = _viewer()
    assert _steps(tr.record) == ["session.started"] and _record.track(v) is tr
    img = v.add_image(np.zeros((20, 20)), name="dapi", metadata={"ibif_source": "/data/embryo.nd2"})
    v.add_image(np.zeros((20, 20)), name="membrane", metadata={"ibif_source": "/data/embryo.nd2"})
    opened = tr.record.last()
    assert opened["step"] == "file.opened" and [o["name"] for o in opened["outputs"]] == ["dapi", "membrane"]
    assert opened["settings"]["file"] == "embryo.nd2"
    lid = _record.layer_id(img)
    assert lid.startswith("L") and img.metadata["ibif_output"]["entry"] == opened["id"]

    # A step's layers copy their input's metadata (and its id): they get their own.
    step = steps.get("secondary.cells")
    rec = step.record({"kind": "membrane"}, {"objects": "dapi", "channels": ["membrane"]},
                      started="2026-12-09T10:00:00")
    cells = v.add_labels(np.zeros((20, 20), int), name="cells", metadata={**img.metadata, "ibif_step": rec})
    cyto = v.add_labels(np.zeros((20, 20), int), name="cytoplasm", metadata={**img.metadata, "ibif_step": rec})
    entry = tr.record.last()
    assert entry["step"] == "secondary.cells" and entry["run"] == rec["run"]
    assert [o["name"] for o in entry["outputs"]] == ["cells", "cytoplasm"]  # one run, two layers
    assert entry["inputs"] == {"objects": {"id": lid, "name": "dapi"},
                               "channels": [{"id": _record.layer_id(v.layers["membrane"]), "name": "membrane"}]}
    assert entry["settings"]["kind"] == "membrane" and entry["started"] == "2026-12-09T10:00:00"
    assert len({_record.layer_id(x) for x in (img, cells, cyto)}) == 3

    # A copy of a layer is a copy, not the step again.
    v.add_labels(cells.data.copy(), name="cells copy", metadata=dict(cells.metadata))
    assert tr.record.last()["step"] == "layer.added" and tr.record.last()["settings"]["copy_of"] == \
        _record.layer_id(cells)

    cells.name = "whole cells"
    assert tr.record.last()["settings"] == {"from": "cells", "to": "whole cells"}
    assert tr.record.last()["inputs"]["layer"]["id"] == _record.layer_id(cells)
    v.layers.remove(cyto)
    assert tr.record.last()["step"] == "layer.removed"


def test_processing_and_extracted_layers_are_one_entry_per_run():
    v, tr = _viewer()
    for name in ("a", "b"):
        v.add_image(np.zeros((5, 5)), name=name)
    steps_ = [{"key": "registration", "title": "Stack registration"}]
    for name in ("a", "b"):
        v.add_image(np.zeros((5, 5)), name=name + " [processed]",
                    metadata={"ibif_processing": steps_, "ibif_processed_from": name, "ibif_processing_run": "r1"})
    e = tr.record.last()
    assert e["step"] == "processing" and len(e["outputs"]) == 2
    assert [i["name"] for i in e["inputs"]["images"]] == ["a", "b"]
    for name in ("a", "b"):
        v.add_image(np.zeros((5, 5)), name=name + " T3", metadata={
            **v.layers[name + " [processed]"].metadata,
            "ibif_extracted": {"run": "x1", "from": name + " [processed]", "what": "current time point / position",
                               "at": "T3"}})
    e = tr.record.last()
    assert e["step"] == "extract" and len(e["outputs"]) == 2 and e["settings"]["at"] == "T3"
    assert "processing" not in _steps(tr.record)[-1:]


def test_painting_is_one_edit_entry_until_the_mode_changes():
    v, tr = _viewer()
    labels = v.add_labels(np.zeros((20, 20), int), name="nuclei")
    labels.mode = "paint"
    labels.paint((3, 3), 1)
    labels.paint((4, 4), 1)
    edits = [e for e in tr.record if e["step"] == "labels.edited"]
    assert len(edits) == 1 and edits[0]["inputs"]["labels"]["name"] == "nuclei"
    labels.mode = "pan_zoom"
    edit = tr.record.last()
    assert edit["settings"]["after"] == _record.array_fingerprint(labels.data)
    labels.mode = "paint"
    labels.paint((10, 10), 2)
    assert len([e for e in tr.record if e["step"] == "labels.edited"]) == 2


def test_failed_and_cancelled_runs_are_noted(qtbot):
    from napari.qt.threading import thread_worker

    v, tr = _viewer()
    v.add_image(np.zeros((5, 5)), name="dapi")

    @thread_worker
    def boom():
        raise RuntimeError("out of memory")

    worker = boom()
    worker.errored.connect(lambda e: None)
    started = _record.follow(v, worker, "segment.cellpose", {"model": "cyto3"}, {"image": "dapi"})
    with qtbot.capture_exceptions():  # napari re-raises a worker's error in the event loop
        with qtbot.waitSignal(worker.finished, timeout=10000):
            worker.start()
    e = tr.record.last()
    assert e["step"] == "segment.cellpose" and e["status"] == "failed" and e["started"] == started
    assert "out of memory" in e["message"] and e["inputs"]["image"]["name"] == "dapi"

    @thread_worker
    def fine():
        return 1

    worker = fine()
    _record.follow(v, worker, "segment.classic", {"smooth": 1}, cancelled=lambda: True)
    with qtbot.waitSignal(worker.finished, timeout=10000):
        worker.start()
    assert tr.record.last()["status"] == "cancelled"


def test_cytometry_gates_and_phenotypes_are_recorded():
    pytest.importorskip("vtea_core")
    import pandas as pd
    from vtea_core.classes import Phenotype
    from vtea_core.gates import Gate

    from ibif_napari import _cytometry

    v, tr = _viewer()
    state = _cytometry.state_of(v)
    state.source, state.layer_name = "nuclei", "nuclei"
    state.table = pd.DataFrame({"area": [1.0, 2.0], "mean": [3.0, 4.0]})
    state.changed()
    assert tr.record.last()["step"] == "cytometry.objects"
    gate = state.gates.add(Gate("big", "area", "mean", np.array([[0, 0], [5, 0], [5, 5]])))
    state.changed()
    assert tr.record.last()["step"] == "cytometry.gate.added" and tr.record.last()["settings"]["x"] == "area"
    state.tree.add(Phenotype("bright", rule="mean > 3"))
    state.changed()
    e = tr.record.last()
    assert e["step"] == "cytometry.phenotype.added" and e["settings"]["rule"] == "mean > 3"
    state.tree.get("bright").rule = "mean > 3.5"
    state.changed()
    assert tr.record.last()["step"] == "cytometry.phenotype.changed"
    state.gates.remove(gate.id)
    state.changed()
    assert tr.record.last()["step"] == "cytometry.gate.removed"
    n = len(tr.record)
    state.changed()  # nothing new
    assert len(tr.record) == n


def test_the_record_is_saved_and_restored_with_the_workspace(tmp_path):
    v, tr = _viewer()
    img = v.add_image(np.random.rand(10, 10), name="dapi")
    rec = steps.get("secondary.expand").record({"distance": 2.0}, {"objects": "dapi"})
    v.add_labels(np.zeros((10, 10), int), name="out", metadata={"ibif_step": rec})
    folder, notes = _workspace.save_workspace(v, tmp_path / "ws", include_images=True)
    assert notes == [] and (folder / "record.json").exists()
    assert tr.record.last()["step"] == "workspace.saved"

    v2, tr2 = _viewer()
    v2.add_image(np.zeros((3, 3)), name="scratch")
    assert _workspace.load_workspace(v2, folder) == []
    steps2 = _steps(tr2.record)
    assert steps2[:4] == ["session.started", "layer.added", "secondary.expand", "workspace.saved"]
    assert steps2[-1] == "workspace.opened" and "layer.removed" not in steps2  # loading is not new work
    assert _record.layer_id(v2.layers["dapi"]) == _record.layer_id(img)  # ids are kept
    v2.add_image(np.zeros((3, 3)), name="new")
    assert tr2.record.last()["id"] == f"e{len(tr2.record)}"  # numbering carries on

    # Opened into another session (not replacing): appended.
    v3, tr3 = _viewer()
    _workspace.load_workspace(v3, folder, replace=False)
    assert _steps(tr3.record)[0] == "session.started" and _steps(tr3.record)[1] == "session.started"

    # A workspace from before the record: noted.
    (folder / "record.json").unlink()
    state = json.loads((folder / "workspace.json").read_text())
    del state["extensions"]["record"]
    (folder / "workspace.json").write_text(json.dumps(state))
    v4, tr4 = _viewer()
    _workspace.load_workspace(v4, folder)
    assert tr4.record.last()["step"] == "workspace.opened" and "no experiment record" in tr4.record.last()["message"]


# ---- the Protocol section --------------------------------------------------------------------

def test_protocol_section_lists_filters_and_exports(qtbot, tmp_path):
    from ibif_napari._protocol_widget import SHOW_PROBLEMS, SHOW_RESULTS, ProtocolWidget

    v, tr = _viewer()
    w = ProtocolWidget(v)
    qtbot.addWidget(w)
    v.add_image(np.zeros((5, 5)), name="dapi", metadata={"ibif_source": "/data/embryo.nd2"})
    rec = steps.get("secondary.expand").record({"distance": 2.0}, {"objects": "dapi"})
    v.add_labels(np.zeros((5, 5), int), name="nuclei expanded", metadata={"ibif_step": rec})
    _record.note(v, "segment.cellpose", {"model": "cyto3"}, "failed", "no GPU")
    qtbot.waitUntil(lambda: w.table.rowCount() == 4, timeout=5000)
    assert w.table.item(2, 2).text() == steps.get("secondary.expand").title
    assert w.table.item(2, 3).text() == "dapi" and w.table.item(2, 4).text() == "nuclei expanded"
    w.select("e3")
    assert json.loads(w.details.toPlainText())["settings"]["distance"] == 2.0
    w.filter.setCurrentText(SHOW_RESULTS)
    assert [e["step"] for e in w._shown] == ["file.opened", "secondary.expand"]
    w.filter.setCurrentText(SHOW_PROBLEMS)
    assert [e["step"] for e in w._shown] == ["segment.cellpose"]
    w.filter.setCurrentIndex(0)
    w.search.setText("expanded")
    assert [e["id"] for e in w._shown] == ["e3"]
    w.search.clear()

    path = w.export_record(str(tmp_path / "record.json"))
    assert ExperimentRecord.load(path).entries == tr.record.entries
    path = w.export_methods(str(tmp_path / "methods.md"))
    text = open(path, encoding="utf-8").read()
    assert "*nuclei expanded* were made by expanding *dapi* by 2 µm" in text
    w.copy_methods()
    from qtpy.QtWidgets import QApplication

    assert QApplication.clipboard().text() == text

    # A workspace opened into the viewer replaces the record: the section follows it.
    folder, _ = _workspace.save_workspace(v, tmp_path / "ws", include_images=True)
    v.layers.clear()
    _workspace.load_workspace(v, folder)
    qtbot.waitUntil(lambda: w.table.rowCount() == len(_record.record_of(v)), timeout=5000)
    assert w.record is _record.record_of(v)


# ---- VV-PROT-06: every step done in the panels is in the record, with all its settings ------

def test_record_completeness_vv_prot_06(qtbot):
    from test_secondary_widget import make_viewer
    from test_secondary_widget import run as run_secondary

    from ibif_napari._classic_widget import ClassicWidget
    from ibif_napari._measure_widget import MeasureWidget
    from ibif_napari._secondary_widget import EXPAND, LOGIC, SecondaryWidget

    v = make_viewer()
    tr = _record.track(v)
    before = len(tr.record)

    classic = ClassicWidget(v)
    qtbot.addWidget(classic)
    classic.image.setCurrentText("s DAPI")
    worker = classic.run()
    with qtbot.waitSignal(worker.finished, timeout=30000):
        pass
    secondary = SecondaryWidget(v)
    qtbot.addWidget(secondary)
    secondary.primary.setCurrentText("nuclei")
    secondary.method.setCurrentText(EXPAND)
    secondary.distance.setValue(1.0)
    run_secondary(secondary, qtbot)
    secondary.primary.setCurrentText("nuclei expanded 1 µm")
    secondary.method.setCurrentText(LOGIC)
    secondary.second.setCurrentText("nuclei")
    secondary.operation.setCurrentText("NOT: first without the second")
    run_secondary(secondary, qtbot)
    measure = MeasureWidget(v)
    qtbot.addWidget(measure)
    measure.check(objects=["nuclei"], channels=["s Membrane"])
    measure.measure()
    qtbot.waitUntil(lambda: measure._worker is None, timeout=30000)

    done = [e for e in tr.record.entries[before:] if e["step"] not in ("layer.added",)]
    keys = [e["step"] for e in done]
    assert keys == ["segment.classic", "secondary.expand", "secondary.logic", "measure"], keys
    for e in done:
        step = steps.get(e["step"])
        # every parameter of the step, as it ran: enough to run it again
        assert set(e["settings"]) >= {p.name for p in step.params}, (e["step"], e["settings"])
        assert e["status"] == "finished" and e["outputs"] and e["inputs"]
        assert all(isinstance(i, dict) and i["id"].startswith("L")
                   for v_ in e["inputs"].values() for i in (v_ if isinstance(v_, list) else [v_])
                   if isinstance(i, dict)), e["inputs"]
        assert e.get("ibif_napari") and e.get("version") is not None
    assert done[0]["seconds"] is not None and done[0]["started"] <= done[0]["time"]
    assert done[3]["outputs"][0]["kind"] == "table"
    # and the methods text has a sentence for each
    text = methods_text(tr.record.entries)
    assert "threshold" in text and "expanding *nuclei*" in text and " NOT " in text and "measured" in text
