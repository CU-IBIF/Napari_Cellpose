"""The protocol editor, its tests and the batch dialog with regions per dataset (P4):
RQ-PROT-03, 06, 07, RQ-BAT-09, 10."""
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
from qtpy.QtCore import Qt
from test_protocol import blobs, simple_protocol, write

from ibif_napari.protocol import regions as R
from ibif_napari.protocol.datasets import open_datasets
from ibif_napari.protocol.format import Protocol
from ibif_napari.protocol.runner import main, run_batch, run_protocol


def labels_layer(mask, scale=(0.5, 0.5), translate=(0.0, 0.0)):
    return SimpleNamespace(_type_string="labels", data=mask, scale=scale, translate=translate, name="r")


# ---- editing a protocol (RQ-PROT-03) -------------------------------------------------------------

def test_steps_are_added_wired_removed_moved_and_merged():
    p = Protocol(inputs={"DAPI": {"name": "DAPI"}}, made_with={})
    s1 = p.add_step("segment.classic")
    assert s1["id"] == "s1" and s1["inputs"] == {"image": "DAPI"} and s1["name"] == "s1 Threshold + watershed"
    s2 = p.add_step("secondary.expand")
    assert s2["inputs"] == {"objects": "s1"}  # the latest labels
    s3 = p.add_step("measure")
    assert s3["inputs"] == {"labels": "s2", "channels": ["DAPI"]}
    p.check()
    assert p.keep == ["s1", "s2", "s3"]
    with pytest.raises(ValueError, match="s1 is used by s2"):
        p.remove_step("s1")
    with pytest.raises(ValueError, match="s2 cannot move there"):
        p.move_step("s2", -1)  # it would come before the nuclei it expands
    assert [s["id"] for s in p.steps] == ["s1", "s2", "s3"]
    p.remove_step("s3")
    assert p.keep == ["s1", "s2"] and p.users("s1") == ["s2"]
    mid = p.add_step("secondary.rim", after="s1")
    assert [s["id"] for s in p.steps] == ["s1", "s3", "s2"] and mid["inputs"] == {"objects": "s1"}
    assert p.keep == ["s1", "s3", "s2"]
    assert p.move_step("s3", 1) and [s["id"] for s in p.steps] == ["s1", "s2", "s3"]
    assert [r for r, _, k in p.available("s3") if k == "labels"] == ["s1", "s2"]

    other = simple_protocol(notes=["s1: a note about the nuclei"])
    other.inputs["DAPI"]["name"] = "dapi"  # matched by name, case ignored
    made = p.merge(other)
    assert made == ["s4", "s5", "s6", "s7"]  # other settings: copied, after the steps here
    p.check()
    assert "Membrane" in p.inputs and set(p.inputs) == {"DAPI", "Membrane"}
    assert p.notes == [f"{made[0]}: a note about the nuclei"]
    with pytest.raises(ValueError, match="from the record"):
        p.add_step("processing")


def test_merge_reuses_a_step_already_there():
    p = simple_protocol()
    n = len(p.steps)
    made = p.merge(simple_protocol())
    assert made == ["s1", "s2", "s3", "s4"] and len(p.steps) == n


def test_region_rules_are_checked():
    d = simple_protocol().to_dict()
    d["manual"] = {"s1": {"kind": "region", "rule": "per dataset", "drop_outside": False}}
    p = Protocol.from_dict(d)
    assert p.region_steps() == ["s1"] and not p.drop_outside(p.step("s1"))
    for manual, message in (({"s1": {"kind": "region", "rule": "everywhere"}}, "rule must be one of"),
                            ({"s1": {"kind": "region", "rule": "stop", "drop_outside": "yes"}}, "true or false"),
                            ({"s1": {"kind": "region", "rule": "stop", "colour": 1}}, "unknown field"),
                            ({"s9": {"kind": "region", "rule": "stop"}}, "not a step")):
        with pytest.raises(ValueError, match=message):
            Protocol.from_dict({**d, "manual": manual})
    d["manual"] = {"s1": {"kind": "region", "rule": "whole image"}}
    assert Protocol.from_dict(d).region_steps() == []


# ---- regions (RQ-BAT-09, 10) ----------------------------------------------------------------------

@pytest.fixture
def dataset(tmp_path):
    return open_datasets(write(tmp_path / "a.ome.tif", blobs(1)))[0]


def test_regions_from_layers_and_files(tmp_path, dataset):
    assert R.grid(dataset) == ((5, 64, 64), (2.0, 0.5, 0.5))
    painted = np.zeros((64, 64), np.uint8)
    painted[10:40, 5:50] = 1
    r = R.from_layer(labels_layer(painted), dataset)
    assert r.mask.shape == (64, 64) and r.mask.sum() == painted.sum()
    # A shapes layer in µm (world units): its bounding box, on the image's pixels.
    shapes = SimpleNamespace(_type_string="shapes", data=[np.array([[5.0, 2.5], [5.0, 25.0], [20.0, 25.0]])],
                             scale=(1.0, 1.0), translate=(0.0, 0.0), name="box")
    box = R.from_layer(shapes, dataset)
    ys, xs = np.nonzero(box.mask)
    assert (ys.min(), ys.max(), xs.min(), xs.max()) == (10, 40, 5, 50)
    # The same as a shapes CSV as napari saves it, and as a region TIFF; matched by name.
    folder = tmp_path / "regions"
    folder.mkdir()
    (folder / "a.csv").write_text("index,shape-type,vertex-index,axis-0,axis-1\n"
                                  "0,polygon,0,5.0,2.5\n0,polygon,1,5.0,25.0\n0,polygon,2,20.0,25.0\n")
    assert R.find_file(folder, "a") == folder / "a.csv"
    assert np.array_equal(R.from_file(R.find_file(folder, "a"), dataset).mask, box.mask)
    tifffile.imwrite(folder / "b region.tif", painted)
    assert R.find_file(folder, "B") == folder / "b region.tif" and R.find_file(folder, "c") is None
    assert np.array_equal(R.from_file(folder / "b region.tif", dataset).mask, r.mask)
    tifffile.imwrite(tmp_path / "small.tif", painted[:32])
    with pytest.raises(ValueError, match="the region is 32x64 pixels; a is 5x64x64"):
        R.from_file(tmp_path / "small.tif", dataset)
    with pytest.raises(ValueError, match="empty"):
        R.Region(np.zeros((4, 4)))
    # Painted in 3D on some planes: the planes are kept.
    vol = np.zeros((5, 64, 64), np.uint8)
    vol[1:3, 10:20, 10:20] = 1
    r3 = R.from_layer(labels_layer(vol, (2.0, 0.5, 0.5), (0.0, 0.0, 0.0)), dataset)
    assert r3.mask.shape == (5, 64, 64) and r3.mask[1:3].sum() == r3.mask.sum() == 200
    assert r.fingerprint() != r3.fingerprint() and r.fingerprint() == R.Region(painted, "x").fingerprint()


def test_a_region_restricts_segmentation_as_interactively(tmp_path, dataset):
    from ibif_napari import steps
    from ibif_napari._region import keep_inside, painted_mask, region_crop

    painted = np.zeros((64, 64), np.uint8)
    painted[8:44, 4:52] = 1
    painted[30:44, 4:24] = 0  # not a rectangle: objects mostly outside are dropped
    layer = labels_layer(painted)
    region = R.from_layer(layer, dataset, source="drawn")
    p = simple_protocol()
    report = run_protocol(p, dataset, tmp_path / "out", region=region, workspace=False)
    assert report["status"] == "finished" and report["region"]["fingerprint"] == region.fingerprint()
    assert report["steps"][0]["region"]["source"] == "drawn" and "steps" in report
    assert "region" not in report["steps"][1]  # only segmentation steps take the region
    nuclei = tifffile.imread(tmp_path / "out" / "nuclei.tif")
    # As the Segmentation tab does it: crop to the region, segment, drop objects outside.
    img = np.asarray(dataset.channels[0].data)
    image = SimpleNamespace(data=img[0], scale=(2.0, 0.5, 0.5), translate=(0.0, 0.0, 0.0))
    crop = region_crop(image, "ZYX", layer)
    mask = painted_mask(image, layer, crop)
    for t in range(img.shape[0]):
        block = img[t][:, slice(*crop["Y"]), slice(*crop["X"])]
        labels = steps.get("segment.classic").call({"image": block, "mask": mask}, p.step("s1")["params"],
                                                   steps.Context(spacing=(2.0, 0.5, 0.5)))["labels"]
        assert np.array_equal(nuclei[t][:, slice(*crop["Y"]), slice(*crop["X"])], labels)
        outside = np.ones(nuclei[t].shape, bool)
        outside[:, slice(*crop["Y"]), slice(*crop["X"])] = False
        assert not nuclei[t][outside].any()
    assert keep_inside is not None
    whole = run_protocol(p, dataset, tmp_path / "whole", workspace=False)
    assert whole["region"] == {"source": "whole image"}
    assert tifffile.imread(tmp_path / "whole" / "nuclei.tif").max() > nuclei.max()
    md = (tmp_path / "out" / "report.md").read_text()
    assert "- Region: drawn, " in md and region.fingerprint() in md
    # Another region is another result: a resumed run does not reuse the old one.
    again = run_protocol(p, dataset, tmp_path / "out", region=R.Region(painted[::-1].copy(), "flipped"),
                         workspace=False)
    assert again.get("resumed") is None and again["region"]["source"] == "flipped"


def test_region_rules_whole_image_and_stop(tmp_path, dataset):
    region = R.Region(np.pad(np.ones((24, 24)), 20), "box")
    p = simple_protocol(manual={"s1": {"kind": "region", "rule": "whole image"}})
    a = run_protocol(p, dataset, tmp_path / "a", region=region, workspace=False)
    run_protocol(simple_protocol(), dataset, tmp_path / "b", workspace=False)
    assert np.array_equal(tifffile.imread(tmp_path / "a" / "nuclei.tif"), tifffile.imread(tmp_path / "b" / "nuclei.tif"))
    assert "s1: segmented the whole image (region rule: whole image)" in a["warnings"]
    stop = simple_protocol(manual={"s1": {"kind": "region", "rule": "stop"}})
    c = run_protocol(stop, dataset, tmp_path / "c", workspace=False)
    assert c["status"] == "needs review" and "has no region" in c["message"]
    d = run_protocol(stop, dataset, tmp_path / "d", region=region, workspace=False)
    assert d["status"] == "finished"


def test_a_batch_stores_its_regions_and_the_command_line_takes_a_folder(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for n in range(3):
        write(data / f"e{n}.ome.tif", blobs(n))
    box = np.zeros((64, 64), np.uint8)
    box[10:50, 10:50] = 1
    regions = tmp_path / "regions"
    regions.mkdir()
    tifffile.imwrite(regions / "e0.tif", box)
    tifffile.imwrite(regions / "e2.tif", box[:40])  # the wrong size: e2 is skipped, named
    assert main([str(tmp_path / "p.json")] + ["--help"] * 0 + [str(data), "--out", str(tmp_path / "x")]) == 2
    simple_protocol().save(tmp_path / "p.ibif-protocol.json")
    code = main([str(tmp_path / "p.ibif-protocol.json"), str(data), "--out", str(tmp_path / "out"),
                 "--regions", str(regions), "--no-workspace"])
    import json

    batch = json.loads((tmp_path / "out" / "batch.json").read_text())
    states = {d["dataset"]: d for d in batch["datasets"]}
    assert code == 1 and states["e1"]["status"] == "finished" and states["e1"]["region"] == {"source": "whole image"}
    assert states["e0"]["region"]["file"] == "regions/e0.tif" and states["e0"]["region"]["source"] == "file e0.tif"
    assert states["e2"]["status"] == "skipped" and any("the region is 40x64" in line
                                                        for line in states["e2"]["preflight"])
    assert np.array_equal(tifffile.imread(tmp_path / "out" / "regions" / "e0.tif") > 0, box > 0)
    # Regions given directly.
    summary = run_batch(simple_protocol(), [data], tmp_path / "direct", workspace=False, progress=lambda m: None,
                        regions={"e1": R.Region(box, "drawn on e1")})
    assert summary["status"] == "finished"
    assert (tmp_path / "direct" / "regions" / "e1.tif").exists()
    assert not (tmp_path / "direct" / "regions" / "e0.tif").exists()


# ---- the editor, its tests and the batch dialog (GUI) ----------------------------------------------

def _session(tmp_path, qtbot, region=False):
    """A session: the file opened, nuclei segmented (on a painted region if asked) and measured."""
    pytest.importorskip("napari")
    from napari.components import ViewerModel

    from ibif_napari import _record
    from ibif_napari._classic_widget import SCOPE_ALL, ClassicWidget
    from ibif_napari._measure_widget import MeasureWidget
    from ibif_napari._reader import napari_get_reader

    path = write(tmp_path / "embryo.ome.tif", blobs(4))
    v = ViewerModel()
    _record.track(v)
    for ld in napari_get_reader(str(path))(str(path)):
        v._add_layer_from_data(*ld)
    classic = ClassicWidget(v)
    qtbot.addWidget(classic)
    classic.image.setCurrentText("embryo DAPI")
    classic.min_size.setValue(5)
    classic.scope.setCurrentText(SCOPE_ALL)
    if region:
        classic.add_region_layer()
        layer = v.layers["embryo DAPI region"]
        layer.data[:, 8:44, 4:52] = 1
        layer.data[:, 30:44, 4:24] = 0
        layer.refresh()
        classic.region.setCurrentText(layer.name)
    worker = classic.run()
    with qtbot.waitSignal(worker.finished, timeout=30000):
        pass
    nuclei = next(layer for layer in v.layers if "threshold" in layer.name)
    nuclei.name = "nuclei"
    measure = MeasureWidget(v)
    qtbot.addWidget(measure)
    measure.check(objects=["nuclei"], channels=["embryo DAPI", "embryo Membrane"])
    measure.measure()
    qtbot.waitUntil(lambda: measure._worker is None, timeout=30000)
    return v, path


def test_the_editor_builds_saves_and_tests_a_protocol(tmp_path, qtbot):
    v, _ = _session(tmp_path, qtbot)
    from ibif_napari._protocol_widget import ProtocolWidget

    w = ProtocolWidget(v)
    qtbot.addWidget(w)
    e = w.editor
    # From scratch: inputs, a step from the library, its settings in the form.
    e.new()
    assert e.save(str(tmp_path / "empty")) is None and "no steps" in e.status.text()
    e.add_input("DAPI", 455)
    e.add_input("Membrane", 610)
    e.library.setCurrentIndex(e.library.findData("segment.classic"))
    step = e.add_step()
    assert step["inputs"] == {"image": "DAPI"} and e.steps.count() == 1
    e.editor("min_size").setValue(5)
    e.editor("threshold").setCurrentText("triangle")
    e.editor("@name").setText("nuclei")
    e.editor("@name").textEdited.emit("nuclei")
    assert step["params"]["min_size"] == 5 and step["params"]["threshold"] == "triangle" and step["name"] == "nuclei"
    e.editor("threshold").setCurrentText("otsu")
    e.add_step("measure")
    assert e.protocol.step("s2")["inputs"] == {"labels": "s1", "channels": ["DAPI", "Membrane"]}
    e.select_step("s2")
    e.editor("@name").textEdited.emit("nuclei")
    e.protocol.step("s2")["name"] = "nuclei"
    e.select_step("s1")
    assert e.editor("@region").currentData() == "per dataset" and e.editor("@drop").isChecked()
    assert e.check() and "ready" in e.status.text()
    e.remove_step("s1")
    assert "s1 is used by s2" in e.status.text()
    e.steps.item(0).setCheckState(Qt.Unchecked)
    assert e.protocol.step("s1")["enabled"] is False
    e.steps.item(0).setCheckState(Qt.Checked)
    saved = e.save(str(tmp_path / "built"))
    assert saved.endswith("built.ibif-protocol.json")
    e.new()
    assert e.open(saved).step("s1")["params"]["min_size"] == 5 and e.name.text() == "built"

    # Test on this dataset: [test] layers, compared with the session's (the same: identical).
    result = e.test_here(background=False)
    assert result["status"] == "finished"
    assert "nuclei [test]" in v.layers and "nuclei" in v.layers  # nothing overwritten
    nuclei = next(r for r in result["results"] if r["name"] == "nuclei" and r["kind"] == "labels")
    assert nuclei["comparison"]["identical"] and nuclei["comparison"]["mean_iou"] == 1.0
    table = next(r for r in result["results"] if r["kind"] == "table")
    cmp = table["comparison"]
    assert cmp["test_rows"] == cmp["session_rows"] == cmp["matched_rows"] > 0
    assert "DAPI mean" in cmp["columns"] and max(cmp["columns"].values()) < 1e-6
    assert "mean IoU 1.000" in e.status.text()
    # A changed setting shows in the comparison.
    e.select_step("s1")
    e.editor("min_size").setValue(5000)
    changed = e.test_here(background=False)
    c = next(r for r in changed["results"] if r["kind"] == "labels")["comparison"]
    assert c["test_objects"] < c["session_objects"] and not c["identical"]

    # Test on another file: its image comes in too, nothing is compared.
    other = write(tmp_path / "other.ome.tif", blobs(9))
    out = e.test_file(str(other), background=False)
    assert out["dataset"] == "other" and "other DAPI [test]" in v.layers
    assert all("comparison" not in r for r in out["results"])


def test_steps_are_copied_from_the_record_and_rules_set(tmp_path, qtbot):
    v, _ = _session(tmp_path, qtbot, region=True)
    from ibif_napari._protocol_widget import ProtocolWidget

    w = ProtocolWidget(v)
    qtbot.addWidget(w)
    measured = next(e for e in w.record.entries if e["step"] == "measure")
    w.refresh()
    assert w.select(measured["id"])
    made = w.editor.copy_from_record()
    p = w.editor.protocol
    assert made == ["s1", "s2"] and [s["key"] for s in p.steps] == ["segment.classic", "measure"]
    assert p.manual["s1"]["kind"] == "region" and p.manual["s1"]["rule"] == "per dataset"
    assert w.editor.copy_from_record() == ["s1", "s2"] and len(p.steps) == 2  # already there
    w.editor.select_step("s1")
    rule = w.editor.editor("@region")
    rule.setCurrentIndex(rule.findData("stop"))
    w.editor.editor("@drop").setChecked(False)
    assert p.manual["s1"]["rule"] == "stop" and p.manual["s1"]["drop_outside"] is False
    # Edit as a protocol: made from the selected layers, opened in the editor.
    v.layers.selection = {v.layers["nuclei"]}
    assert w.edit_protocol() is not None and w.tabs.currentWidget() is w.editor
    # Testing on this dataset with the session's region gives the session's objects.
    w.editor.test_region.setCurrentText("embryo DAPI region")
    result = w.editor.test_here(background=False)
    c = next(r for r in result["results"] if r["kind"] == "labels")["comparison"]
    assert c["identical"] and result["region"]["source"] == "layer embryo DAPI region"


def test_the_batch_dialog_gives_regions_per_dataset_and_runs(tmp_path, qtbot):
    v, _ = _session(tmp_path, qtbot)
    from ibif_napari._protocol_batch import BatchDialog

    data = tmp_path / "data"
    data.mkdir()
    for n in range(3):
        write(data / f"e{n}.ome.tif", blobs(n + 10))
    write(data / "big.ome.tif", blobs(20, size=80))
    d = BatchDialog(v, simple_protocol())
    qtbot.addWidget(d)
    d.add_paths([data])
    assert [r["name"] for r in d.rows] == ["big", "e0", "e1", "e2"] and all(r["ok"] for r in d.rows)
    assert d.table.item(1, 2).text() == "Whole image"
    # From a layer (the session's painted region, mapped by its scale), for two datasets.
    region_layer = v.add_labels(np.zeros((5, 64, 64), np.uint8), name="area", scale=(2.0, 0.5, 0.5),
                                metadata={"ibif_region": True})
    region_layer.data[:, 10:40, 10:40] = 1
    d.select(["e0", "e1"])
    assert d.from_layer("area")
    assert d.row("e0")["region"].mask.sum() == d.row("e1")["region"].mask.sum() == 5 * 900
    assert not d.table.item(1, 2).icon().isNull()
    # Draw…: a region painted on the dataset, given to e2 and refused for big (another size).
    d.select(["e2", "big"])
    layer = d.draw()
    assert layer.name == "big region" or layer.name == "e2 region"
    layer.data[:, 20:30, 20:30] = 1
    assert d.use_drawn() is False and "Not given to: " in d.status.text()
    assert d.row(layer.name.removesuffix(" region"))["region"].source.startswith("drawn on")
    # From a file, matched by name.
    folder = tmp_path / "regions"
    folder.mkdir()
    box = np.zeros((80, 80), np.uint8)
    box[5:25, 5:25] = 1
    tifffile.imwrite(folder / "big.tif", box)
    d.select(["big"])
    assert d.from_file(str(folder))
    assert d.row("big")["region"].source == "file big.tif"
    d.set_whole_image(["e1"])
    assert d.row("e1")["region"] is None
    d.out.setText(str(tmp_path / "results"))
    summary = d.run(background=False)
    assert summary["status"] == "finished" and "4 of 4 datasets finished" in d.status.text()
    stored = sorted(f.name for f in (tmp_path / "results" / "regions").iterdir())
    assert "big.tif" in stored and "e0.tif" in stored and "e1.tif" not in stored
    by_name = {x["dataset"]: x for x in summary["datasets"]}
    assert by_name["e1"]["region"] == {"source": "whole image"} and by_name["e0"]["region"]["source"] == "layer area"
    assert (tmp_path / "results" / "pooled" / "nuclei.csv").exists()
    # Again, in the background: everything is already done (resumed), and the log says so.
    worker = d.run()
    assert d.run_btn.text() == "Cancel"
    qtbot.waitUntil(lambda: d._worker is None, timeout=60000)
    assert d.summary["status"] == "finished" and "already finished" in d.log.toPlainText()
    assert all(x["resumed"] for x in d.summary["datasets"]) and worker is not None


def test_a_test_runs_in_the_background(tmp_path, qtbot):
    v, _ = _session(tmp_path, qtbot)
    from ibif_napari._protocol_editor import ProtocolEditor

    e = ProtocolEditor(v)
    qtbot.addWidget(e)
    e.set_protocol(simple_protocol())
    assert e.test_here() is not None and not e.test_btn.isEnabled()
    qtbot.waitUntil(lambda: e._worker is None, timeout=60000)
    assert e.last_test["status"] == "finished" and "nuclei [test]" in v.layers and e.test_btn.isEnabled()
    assert e.open_batch() is not None and e._batch.protocol.hash() == e.protocol.hash()
