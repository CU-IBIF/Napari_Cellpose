"""Protocols and the local runner (P3): the protocol format and its load checks, input
matching, making a protocol from the experiment record, and running it on many datasets."""
import json

import numpy as np
import pytest
import tifffile

from ibif_napari.protocol.datasets import check_dataset, match_inputs, open_datasets
from ibif_napari.protocol.format import Protocol
from ibif_napari.protocol.runner import main, run_batch, run_protocol

C_NAMES = ["DAPI", "Membrane"]


def blobs(seed, t=2, z=5, size=64):
    """T C Z Y X: round nuclei (channel 0) with a membrane ring around each (channel 1)."""
    r = np.random.default_rng(seed)
    img = np.zeros((t, 2, z, size, size), np.float32)
    yy, xx = np.mgrid[:size, :size]
    for ti in range(t):
        for _ in range(6):
            cy, cx = r.integers(8, size - 8, 2)
            d = (yy - cy) ** 2 + (xx - cx) ** 2
            img[ti, 0, 1:z - 1][:, d < 25] = 1.0
            img[ti, 1, 1:z - 1][:, (d < 64) & (d >= 25)] = 0.6
    return img + r.normal(0, 0.05, img.shape).astype(np.float32)


def write(path, data, names=C_NAMES, emissions=(455.0, 610.0)):
    tifffile.imwrite(path, data, ome=True, metadata={
        "axes": "TCZYX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5, "PhysicalSizeZ": 2.0,
        "Channel": {"Name": list(names), "EmissionWavelength": list(emissions)}})
    return path


def simple_protocol(**kw):
    return Protocol(
        name="nuclei and bands", author="tests",
        inputs={"DAPI": {"name": "DAPI", "emission_nm": 455.0, "tolerance_nm": 15, "position": 0},
                "Membrane": {"name": "Membrane", "emission_nm": 610.0, "tolerance_nm": 15, "position": 1}},
        steps=[{"id": "s1", "key": "segment.classic", "name": "nuclei", "params": {"min_size": 5},
                "inputs": {"image": "DAPI"}},
               {"id": "s2", "key": "secondary.expand", "name": "expanded", "params": {"distance": 1.5},
                "inputs": {"objects": "s1"}},
               {"id": "s3", "key": "secondary.logic", "name": "band",
                "params": {"operator": "not", "numbering": "shared"}, "inputs": {"objects": "s2", "second": "s1"}},
               {"id": "s4", "key": "measure", "name": "nuclei", "params": {},
                "inputs": {"labels": "s1", "channels": ["DAPI", "Membrane"]}}],
        keep=["s1", "s3", "s4"], **kw)


# ---- the format (RQ-PROT-08, 09; VV-PROT-03) ----------------------------------------------------

def test_protocol_round_trip_is_stable(tmp_path):
    p = simple_protocol()
    path = p.save(tmp_path / "p.ibif-protocol.json")
    text = open(path, encoding="utf-8").read()
    again = Protocol.load(path)
    assert again.to_dict() == p.to_dict() and again.to_json() == text  # byte for byte
    assert again.hash() == p.hash()
    data = json.loads(text)
    assert list(data)[:4] == ["format", "version", "name", "description"]
    assert [list(s)[:2] for s in data["steps"]] == [["id", "key"]] * 4
    assert text.count('\n    {\n      "id"') == 4  # one step per block: diffs cleanly
    assert data["made_with"]["ibif-napari"] and data["created"] and data["author"] == "tests"
    renamed = Protocol.from_dict({**data, "name": "other", "notes": ["x"]})
    assert renamed.hash() == p.hash()  # what it does, not what it is called
    assert Protocol.from_dict({**data, "steps": data["steps"][:3], "keep": ["s1"]}).hash() != p.hash()
    assert p.params(p.step("s1"))["smooth"] == 1.0  # defaults filled in for the run


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(format="something"), "not an IBIF napari protocol"),
    (lambda d: d.update(version=2), "newer IBIF napari"),
    (lambda d: d["steps"][1].update(key="secondary.explode"), "step s2 (secondary.explode): unknown step"),
    (lambda d: d["steps"][1]["params"].update(radius=3), "step s2 (secondary.expand): Expand (dilate): unknown setting"),
    (lambda d: d["steps"][0]["params"].update(min_size=-5), "step s1 (segment.classic)"),
    (lambda d: d["steps"][2]["params"].update(operator="nand"), "step s3 (secondary.logic)"),
    (lambda d: d["steps"][1]["inputs"].update(objects="s9"), "step s2 (secondary.expand): input 'objects' uses s9"),
    (lambda d: d["steps"][3]["inputs"].update(channels=["DAPI", "GFP"]), "step s4 (measure): input 'channels' uses 'GFP'"),
    (lambda d: d["steps"][1]["inputs"].pop("objects"), "step s2 (secondary.expand): missing input(s) objects"),
    (lambda d: d["steps"][1].update(code="import os"), "step s2 (secondary.expand): unknown field(s) code"),
    (lambda d: d.update(keep=["s7"]), "keep: s7"),
    (lambda d: d.update(scope={"T": [3, 1]}), "scope 'T'"),
    (lambda d: d["inputs"].update(s1={"name": "x"}), "cannot be named like a step"),
    (lambda d: d.update(manual={"s1": {"kind": "labels.edited", "rule": "paint it"}}), "manual s1"),
])
def test_protocols_that_are_wrong_are_refused_naming_the_step(change, message):
    data = simple_protocol().to_dict()
    change(data)
    with pytest.raises(ValueError, match=message.replace("(", r"\(").replace(")", r"\)")):
        Protocol.from_dict(data)


def test_processing_and_extract_steps_are_checked():
    data = simple_protocol().to_dict()
    data["steps"].insert(0, {"id": "s0", "key": "processing", "params": {"pipeline": {"steps": [{"key": "nope"}]}},
                             "inputs": {"images": ["DAPI"]}})
    with pytest.raises(ValueError, match=r"step s0 \(processing\): step 1"):
        Protocol.from_dict(data)
    data["steps"][0] = {"id": "s0", "key": "extract", "params": {"what": "a guess"}, "inputs": {"image": "DAPI"}}
    with pytest.raises(ValueError, match="'what' must be"):
        Protocol.from_dict(data)


# ---- datasets and input matching (RQ-PROT-04, 05; VV-PROT-04) -----------------------------------

def test_inputs_match_by_name_then_emission_then_position(tmp_path):
    data = blobs(0)
    p = simple_protocol()
    same = open_datasets(write(tmp_path / "same.ome.tif", data))[0]
    assert same.name == "same" and [c.name for c in same.channels] == C_NAMES and same.spacing() == (2.0, 0.5, 0.5)
    m = match_inputs(p, same)
    assert m["DAPI"][0].name == "DAPI" and m["DAPI"][1] == "by name (DAPI)"

    # Reordered and renamed: Hoechst is found by its emission, Membrane by name.
    swapped = open_datasets(write(tmp_path / "swapped.ome.tif", data[:, ::-1], ["Membrane", "Hoechst"],
                                  (610.0, 461.0)))[0]
    m = match_inputs(p, swapped)
    assert m["DAPI"][0].name == "Hoechst" and m["DAPI"][1].startswith("by emission")
    assert m["Membrane"][0].position == 0
    assert check_dataset(p, swapped)[0]

    # Renamed and no emission: matched only when the protocol allows position.
    plain = open_datasets(write(tmp_path / "plain.ome.tif", data, ["C1", "C2"], (0.0, 0.0)))[0]
    ok, lines = check_dataset(p, plain)
    assert not ok and any("input DAPI: not matched: no channel called DAPI" in line for line in lines)
    p.allow_position = True
    ok, lines = check_dataset(p, plain)
    assert ok and "input DAPI: by position (channel 1, C1)" in lines

    # Missing channel: one channel only.
    one = open_datasets(write(tmp_path / "one.ome.tif", data[:, :1], ["DAPI"], (455.0,)))[0]
    p.allow_position = False
    ok, lines = check_dataset(p, one)
    assert not ok and any(line.startswith("input Membrane: not matched") for line in lines)

    # Two channels emitting alike: ambiguous, said so.
    twins = open_datasets(write(tmp_path / "twins.ome.tif", data, ["A", "B"], (455.0, 460.0)))[0]
    ok, lines = check_dataset(p, twins)
    assert not ok and any("2 channels emit within 15 nm" in line for line in lines)


# ---- running (RQ-BAT-01…04, 07; VV-PROT-05, 07) ---------------------------------------------------

def _datasets(tmp_path, n=3):
    folder = tmp_path / "data"
    folder.mkdir()
    for i in range(n):
        write(folder / f"embryo{i}.ome.tif", blobs(i))
    return folder


def test_batch_writes_results_reports_and_a_pooled_table(tmp_path):
    folder = _datasets(tmp_path)
    write(folder / "wrong.ome.tif", blobs(9)[:, :1], ["GFP"], (510.0,))
    p = simple_protocol()
    out = tmp_path / "out"
    summary = run_batch(p, [folder], out, progress=lambda m: None)
    by = {d["dataset"]: d for d in summary["datasets"]}
    assert by["wrong"]["status"] == "skipped" and summary["status"] == "finished with problems"
    assert [by[f"embryo{i}"]["status"] for i in range(3)] == ["finished"] * 3
    d0 = out / "embryo0"
    assert {f.name for f in d0.iterdir()} >= {"nuclei.tif", "band.tif", "nuclei.csv", "record.json", "report.json",
                                              "report.md", "embryo0.ibif"}
    assert not (d0 / "expanded.tif").exists()  # not kept
    report = json.loads((d0 / "report.json").read_text())
    assert report["status"] == "finished" and [s["id"] for s in report["steps"]] == ["s1", "s2", "s3", "s4"]
    assert report["steps"][0]["settings"]["smooth"] == 1.0  # every setting, defaults too
    assert report["steps"][0]["outputs"][0]["objects"] > 0 and report["versions"]["numpy"]
    record = json.loads((d0 / "record.json").read_text())
    assert [e["step"] for e in record["entries"]] == ["session.started", "file.opened", "segment.classic",
                                                      "secondary.expand", "secondary.logic", "measure"]

    # Each dataset equals running the steps by hand, block by block (VV-PROT-07).
    from ibif_napari import steps

    raw = blobs(1)
    nuclei = tifffile.imread(out / "embryo1" / "nuclei.tif")
    for t in range(2):
        by_hand = steps.get("segment.classic").call({"image": raw[t, 0]}, {"min_size": 5},
                                                    steps.Context(spacing=(2.0, 0.5, 0.5)))["labels"]
        assert np.array_equal(nuclei[t], by_hand)

    # The pooled table is the datasets' tables joined, with a dataset column.
    import pandas as pd

    pooled = pd.read_csv(out / "pooled" / "nuclei.csv")
    parts = [pd.read_csv(out / f"embryo{i}" / "nuclei.csv") for i in range(3)]
    assert list(pooled.columns[:3]) == ["dataset", "T", "label"] and "DAPI mean" in pooled
    assert len(pooled) == sum(len(x) for x in parts)
    pd.testing.assert_frame_equal(pooled[pooled.dataset == "embryo2"].drop(columns="dataset").reset_index(drop=True),
                                  parts[2])


def test_batch_resumes_and_the_workspace_opens(tmp_path, monkeypatch):
    folder = _datasets(tmp_path, n=2)
    p = simple_protocol()
    out = tmp_path / "out"
    ds = open_datasets(folder / "embryo0.ome.tif")[0]

    # Killed during the measurement step: the three steps before it are kept.
    from ibif_napari import steps

    calls = []
    real = steps.Step.execute

    def counting(self, inputs, settings, ctx=None):
        calls.append(self.key)
        if self.key == "measure" and fail[0]:
            raise KeyboardInterrupt
        return (yield from real(self, inputs, settings, ctx))

    fail = [True]
    monkeypatch.setattr(steps.Step, "execute", counting)
    with pytest.raises(KeyboardInterrupt):
        run_protocol(p, ds, out / "embryo0")
    assert calls.count("segment.classic") == 2 and calls.count("measure") == 1
    calls.clear()
    fail[0] = False
    report = run_protocol(p, ds, out / "embryo0")
    assert report["status"] == "finished" and "segment.classic" not in calls and calls.count("measure") == 2
    assert [s.get("resumed") for s in report["steps"]][:3] == ["reused from the checkpoint"] * 3
    resumed = tifffile.imread(out / "embryo0" / "band.tif")
    clean = run_protocol(p, ds, tmp_path / "clean", resume=False)
    assert clean["status"] == "finished"
    assert np.array_equal(resumed, tifffile.imread(tmp_path / "clean" / "band.tif"))  # VV-PROT-05

    calls.clear()
    summary = run_batch(p, [folder], out, progress=lambda m: None)
    assert summary["datasets"][0]["resumed"] == "already finished: skipped"
    assert calls.count("segment.classic") == 2  # only embryo1 ran (two time points)
    changed = simple_protocol()
    changed.step("s2")["params"]["distance"] = 2.0  # another protocol: run again
    calls.clear()
    run_batch(changed, [folder / "embryo0.ome.tif"], out, progress=lambda m: None)
    assert calls.count("segment.classic") == 2

    pytest.importorskip("napari")
    from napari.components import ViewerModel

    from ibif_napari import _record, _workspace

    v = ViewerModel()
    notes = _workspace.load_workspace(v, out / "embryo1" / "embryo1.ibif")
    assert notes == []
    assert [layer.name for layer in v.layers] == ["embryo1 DAPI", "embryo1 Membrane", "nuclei", "band"]
    assert np.array_equal(v.layers["band"].data, tifffile.imread(out / "embryo1" / "band.tif"))
    rec = _record.record_of(v)
    assert [e["step"] for e in rec][2:6] == ["segment.classic", "secondary.expand", "secondary.logic", "measure"]
    assert rec.producer(_record.layer_id(v.layers["band"]))["step"] == "secondary.logic"
    from ibif_napari._measure import tables_of

    assert "nuclei" in tables_of(v)


def test_a_failed_step_and_the_command_line(tmp_path, capsys):
    folder = _datasets(tmp_path, n=1)
    p = simple_protocol()
    path = p.save(tmp_path / "p.ibif-protocol.json")
    assert main([path, str(folder), "--check"]) == 0
    assert "ok   embryo0" in capsys.readouterr().out
    assert main([path, str(folder), "--out", str(tmp_path / "res"), "--no-workspace"]) == 0
    assert (tmp_path / "res" / "embryo0" / "band.tif").exists() and not (tmp_path / "res" / "embryo0" / "embryo0.ibif").exists()
    write(folder / "gfp.ome.tif", blobs(3)[:, :1], ["GFP"], (510.0,))
    assert main([path, str(folder), "--check"]) == 1
    assert main([path, str(folder), "--out", str(tmp_path / "res2"), "--stop-on-fail"]) == 1
    assert not (tmp_path / "res2" / "embryo0").exists()  # nothing run
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    assert main([str(bad), str(folder)]) == 2
    assert "not an IBIF napari protocol" in capsys.readouterr().err

    # A step that fails stops that dataset, and says why.
    p.step("s2")["params"]["distance"] = 1.0
    from ibif_napari import steps

    original = steps.get("secondary.expand").run

    def boom(inputs, settings, ctx):
        raise RuntimeError("disk full")
        yield

    try:
        object.__setattr__(steps.get("secondary.expand"), "run", boom)
        report = run_protocol(p, open_datasets(folder / "embryo0.ome.tif")[0], tmp_path / "fail")
    finally:
        object.__setattr__(steps.get("secondary.expand"), "run", original)
    assert report["status"] == "failed" and "s2" in report["message"] and "disk full" in report["message"]
    assert [s["status"] for s in report["steps"]] == ["finished", "failed"]
    assert "**failed**" in (tmp_path / "fail" / "report.md").read_text()


# ---- making a protocol from the record (RQ-PROT-02; VV-PROT-01) ----------------------------------

def test_make_protocol_from_an_interactive_session_and_replay_it(tmp_path, qtbot):
    pytest.importorskip("napari")
    from napari.components import ViewerModel

    from ibif_napari import _record
    from ibif_napari._classic_widget import SCOPE_ALL, ClassicWidget
    from ibif_napari._measure_widget import MeasureWidget
    from ibif_napari._reader import napari_get_reader
    from ibif_napari._secondary_widget import EXPAND, LOGIC, SecondaryWidget
    from ibif_napari.protocol.make import make_protocol

    path = write(tmp_path / "embryo.ome.tif", blobs(4))
    v = ViewerModel()
    tracker = _record.track(v)
    for ld in napari_get_reader(str(path))(str(path)):
        v._add_layer_from_data(*ld)
    assert [layer.name for layer in v.layers] == ["embryo DAPI", "embryo Membrane"]

    classic = ClassicWidget(v)
    qtbot.addWidget(classic)
    classic.image.setCurrentText("embryo DAPI")
    classic.min_size.setValue(5)
    classic.scope.setCurrentText(SCOPE_ALL)
    for _ in range(2):  # a trial run, then the one kept
        worker = classic.run()
        with qtbot.waitSignal(worker.finished, timeout=30000):
            pass
    trial, nuclei = v.layers["embryo DAPI threshold all"], v.layers["embryo DAPI threshold all [1]"]
    v.layers.remove(trial)
    nuclei.name = "nuclei"
    secondary = SecondaryWidget(v)
    qtbot.addWidget(secondary)
    secondary.primary.setCurrentText("nuclei")
    secondary.method.setCurrentText(EXPAND)
    secondary.distance.setValue(1.5)
    secondary.run()
    qtbot.waitUntil(lambda: secondary._worker is None, timeout=30000)
    secondary.primary.setCurrentText("nuclei expanded 1.5 µm")
    secondary.method.setCurrentText(LOGIC)
    secondary.second.setCurrentText("nuclei")
    secondary.operation.setCurrentText("NOT: first without the second")
    secondary.run()
    qtbot.waitUntil(lambda: secondary._worker is None, timeout=30000)
    band = v.layers["nuclei expanded 1.5 µm NOT nuclei"]
    band.name = "band"
    measure = MeasureWidget(v)
    qtbot.addWidget(measure)
    measure.check(objects=["nuclei"], channels=["embryo DAPI", "embryo Membrane"])
    measure.measure()
    qtbot.waitUntil(lambda: measure._worker is None, timeout=30000)
    nuclei.mode = "paint"
    nuclei.paint((0, 2, 3, 3), 99)  # a hand edit (a batch uses the automatic result)
    nuclei.mode = "pan_zoom"

    p = make_protocol(tracker.record.entries, [_record.layer_id(band), "table:nuclei"], name="from the session")
    assert [s["key"] for s in p.steps] == ["segment.classic", "secondary.expand", "secondary.logic", "measure"]
    assert set(p.inputs) == {"DAPI", "Membrane"} and p.inputs["DAPI"]["emission_nm"] == 455.0
    assert p.steps[0]["inputs"] == {"image": "DAPI"} and p.steps[0]["params"]["min_size"] == 5
    assert p.steps[2]["inputs"] == {"objects": "s2", "second": "s1"} and p.steps[2]["name"] == "band"
    assert p.steps[3]["inputs"]["channels"] == ["DAPI", "Membrane"] and p.keep == ["s3", "s4"]
    assert p.manual["s1"]["kind"] == "labels.edited" and p.manual["s1"]["rule"] == "skip"
    assert any("corrected by hand" in n for n in p.notes)
    p = Protocol.from_json(p.to_json())

    report = run_protocol(p, open_datasets(path)[0], tmp_path / "replay")
    assert report["status"] == "finished"
    assert any("corrected by hand" in w for w in report["warnings"])
    replayed = tifffile.imread(tmp_path / "replay" / "band.tif")
    assert np.array_equal(replayed, band.data)  # VV-PROT-01: identical for CPU steps
    automatic = tifffile.imread(tmp_path / "replay" / "nuclei.tif") if (tmp_path / "replay" / "nuclei.tif").exists() \
        else None
    assert automatic is None  # nuclei were not chosen as a result: not kept
    import pandas as pd

    from ibif_napari._measure import tables_of

    mine = tables_of(v)["nuclei"].rename(columns=lambda c: c.replace("embryo ", ""))
    theirs = pd.read_csv(tmp_path / "replay" / "nuclei.csv")
    assert list(theirs.columns) == list(mine.columns)
    np.testing.assert_allclose(theirs.to_numpy(float), mine.to_numpy(float), rtol=1e-9, equal_nan=True)

    with pytest.raises(ValueError, match="not in the experiment record"):
        make_protocol(tracker.record.entries, ["Lnothing"])

    # The same from the Protocol section, with the layers selected in the layer list.
    from ibif_napari._protocol_widget import ProtocolWidget

    w = ProtocolWidget(v)
    qtbot.addWidget(w)
    v.layers.selection = {band, nuclei}
    saved = w.make_protocol_file(str(tmp_path / "mine"))
    assert (tmp_path / "mine.ibif-protocol.json").exists() and saved.name == "mine"
    assert Protocol.load(tmp_path / "mine.ibif-protocol.json").keep == ["s1", "s3", "s4"]
    assert "Saved a protocol of 4 steps" in w.status.text()
    v.layers.selection = {v.layers["embryo DAPI"]}
    assert w.make_protocol_file(str(tmp_path / "none")) is None and "No protocol" in w.status.text()


def test_processing_and_projection_steps_run_and_are_made_from_the_record(tmp_path):
    from ibif_napari._processing.base import Stack
    from ibif_napari._processing.pipeline import Pipeline
    from ibif_napari.protocol.make import make_protocol

    data = blobs(5)
    data[1] = np.roll(data[0], 3, axis=-1)  # time point 2 drifted 3 px
    path = write(tmp_path / "drift.ome.tif", data)
    pipeline = {"steps": [{"key": "registration", "params": {"axis": "T (time points)"}}]}
    # The record of a session: open, register both channels, project, segment.
    entries = [
        {"id": "e1", "step": "session.started", "status": "finished", "settings": {}},
        {"id": "e2", "step": "file.opened", "status": "finished", "settings": {"file": "drift.ome.tif"},
         "outputs": [{"id": "L1", "name": "drift DAPI", "kind": "image", "channel": "DAPI", "emission_nm": 455.0},
                     {"id": "L2", "name": "drift Membrane", "kind": "image", "channel": "Membrane"}]},
        {"id": "e3", "step": "processing", "status": "finished",
         "settings": {"steps": pipeline["steps"], "reference": "drift DAPI", "scope": "all"},
         "inputs": {"images": [{"id": "L1", "name": "drift DAPI"}, {"id": "L2", "name": "drift Membrane"}]},
         "outputs": [{"id": "L3", "name": "drift DAPI [processed]"}, {"id": "L4", "name": "drift Membrane [processed]"}]},
        {"id": "e4", "step": "extract", "status": "finished", "settings": {"what": "maximum projection"},
         "inputs": {"images": [{"id": "L3", "name": "drift DAPI [processed]"}]},
         "outputs": [{"id": "L5", "name": "drift DAPI [processed] MIP"}]},
        {"id": "e5", "step": "segment.classic", "status": "finished", "settings": {"min_size": 5},
         "inputs": {"image": {"id": "L5", "name": "drift DAPI [processed] MIP"}},
         "outputs": [{"id": "L6", "name": "nuclei", "kind": "labels"}]},
        {"id": "e6", "step": "segment.classic", "status": "failed", "settings": {}, "inputs": {}, "outputs": []},
    ]
    p = make_protocol(entries, ["L6"])
    assert [s["key"] for s in p.steps] == ["processing", "extract", "segment.classic"]
    assert p.steps[0]["inputs"] == {"images": ["DAPI", "Membrane"]} and p.steps[0]["params"]["reference"] == "DAPI"
    assert p.steps[1]["inputs"] == {"image": "s1:DAPI"} and p.steps[2]["inputs"] == {"image": "s2"}
    assert p.keep == ["s3"]
    p = Protocol.from_json(p.to_json())
    report = run_protocol(p, open_datasets(path)[0], tmp_path / "out")
    assert report["status"] == "finished", report.get("message")
    nuclei = tifffile.imread(tmp_path / "out" / "nuclei.tif")
    assert nuclei.shape == (2, 64, 64)  # projected: no Z

    # The same by hand.
    from ibif_napari import steps

    stack = Stack({"DAPI": data[:, 0], "Membrane": data[:, 1]}, "TZYX", {"Z": 2.0, "Y": 0.5, "X": 0.5}, "DAPI")
    registered = Pipeline.from_dict(pipeline).run(stack).stack.channels["DAPI"]
    for t in range(2):
        by_hand = steps.get("segment.classic").call({"image": registered[t].max(axis=0)}, {"min_size": 5},
                                                    steps.Context(spacing=(0.5, 0.5)))["labels"]
        assert np.array_equal(nuclei[t], by_hand)
    assert abs(int(nuclei[0].max()) - int(nuclei[1].max())) <= 1  # registered: both time points alike

    # A projection needs a Z axis: a 2D dataset fails the check.
    flat = open_datasets(write(tmp_path / "flat.ome.tif", data[:, :, :1]))[0]
    tifffile.imwrite(tmp_path / "yx.ome.tif", data[0, :, 2], ome=True, metadata={
        "axes": "CYX", "Channel": {"Name": C_NAMES}})
    yx = open_datasets(tmp_path / "yx.ome.tif")[0]
    ok, lines = check_dataset(p, yx)
    assert not ok and any("needs a Z axis" in line for line in lines)
    assert flat.axes  # opened


def test_the_runner_imports_neither_napari_nor_qt(tmp_path):
    """RQ-NF-01: batches run on installs without napari (a cluster's server install)."""
    import subprocess
    import sys

    folder = _datasets(tmp_path, n=1)
    path = simple_protocol().save(tmp_path / "p.ibif-protocol.json")
    code = (
        "import sys\n"
        "from ibif_napari.protocol.runner import main\n"
        f"assert main([{str(path)!r}, {str(folder)!r}, '--out', {str(tmp_path / 'out')!r}]) == 0\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('napari', 'qtpy', 'PyQt5', 'PyQt6', 'PySide2', "
        "'PySide6', 'vispy', 'magicgui')]\n"
        "assert not bad, bad[:5]\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert (tmp_path / "out" / "embryo0" / "band.tif").exists()
