"""Detect + classify: tiles, boxes to objects, the download, the step, a protocol, the tab, and the
classes' way to Measurements and Cytometry. A stand-in network finds the bright areas."""
import hashlib
import io
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from ibif_napari import _detect, _measure, steps  # noqa: E402
from ibif_napari.vv import hair_cells  # noqa: E402

PX = 0.28888  # the model's own pixel size: no resizing


@pytest.fixture
def network(monkeypatch):
    net = hair_cells.stand_in_network()
    monkeypatch.setattr(_detect, "get_model", lambda name="hair_cells", gpu=False: net)
    return net


class Process:
    """The detector's process, in this one."""

    label = "Detect + classify"

    def __init__(self):
        self.calls = []

    def load(self, model, gpu=False):
        yield f"Loading {model}"

    def call(self, op, *args, **kwargs):
        yield None
        if op == "info":
            return {"device": "CPU"}
        self.calls.append((args, kwargs))
        return _detect.segment(*args, **kwargs)

    def cancel(self):
        pass


def _scene():
    """(bundle, body): two outer cells and an inner one, 80 x 120."""
    bundle, body = np.zeros((80, 120), np.uint16), np.zeros((80, 120), np.uint16)
    for y, x, outer in ((20, 20, True), (20, 60, True), (55, 90, False)):
        body[y - 8:y + 8, x - 6:x + 6] = 900
        if outer:
            bundle[y - 8:y + 8, x - 6:x + 6] = 500
    return bundle, body


# ---- the network's side -----------------------------------------------------------------------

def test_boxes_classes_and_order(network):
    found = _detect.segment(np.stack(_scene()), pixel_size=PX)
    assert found["boxes"].tolist() == [[12, 14, 28, 26], [12, 54, 28, 66], [47, 84, 63, 96]]
    assert found["classes"].tolist() == [1, 1, 2] and found["tiles"] == 1 and (found["scores"] > 0.9).all()
    one = _detect.segment(_scene()[1][None], pixel_size=PX, stains="body")  # no bundle stain: all inner
    assert one["classes"].tolist() == [2, 2, 2]
    swapped = _detect.segment(np.stack(_scene()[::-1]), pixel_size=PX, stains="body, bundle")
    assert swapped["classes"].tolist() == [1, 1, 2]
    assert len(_detect.segment(np.stack(_scene()), pixel_size=PX, confidence=0.99)["boxes"]) == 0


def test_tiles_cover_the_image_and_resizing_is_undone(network):
    assert _detect._starts(100, 256, 192) == [0] and _detect._starts(500, 256, 192) == [0, 192, 244]
    scene = hair_cells.draw_scene()
    found = _detect.segment(np.stack([scene.bundle, scene.body]), pixel_size=scene.pixel_size)
    assert network.tiles == found["tiles"] == _detect.tile_count(scene.body.shape, scene.pixel_size) > 1
    assert len(hair_cells.match_boxes(found["boxes"], scene.boxes, 0.8)) == len(scene.boxes) == len(found["boxes"])


def test_what_cannot_run_is_refused(network):
    image = np.stack(_scene())
    for bad, why in ((dict(pixel_size=None), "pixel size"), (dict(pixel_size=PX, stains="body"), "2 channels given"),
                     (dict(pixel_size=PX, stains="body, dapi"), "takes the stains"),
                     (dict(pixel_size=PX, model="yolo"), "not a detection model"),
                     (dict(pixel_size=5000.0), "check the Pixel size")):
        with pytest.raises(ValueError, match=why):
            _detect.segment(image, **bad)
    with pytest.raises(ValueError, match="expected channels"):
        _detect.segment(image[0], pixel_size=PX)


def test_the_real_network_is_built_as_its_weights_expect():
    from ibif_napari._detection.convnext import hair_cell_network

    names = set(hair_cell_network().state_dict())
    assert {"backbone.downsample_layers.0.0.weight", "backbone.stages.2.26.gamma", "backbone.norms.3.bias",
            "backbone.fpn.layer_blocks.3.0.weight", "rpn.head.cls_logits.weight",
            "roi_heads.box_predictor.cls_score.weight"} <= names


# ---- the weights --------------------------------------------------------------------------------

def test_download_is_checked_before_it_is_used(monkeypatch, tmp_path):
    from dataclasses import replace
    from urllib import request

    monkeypatch.setenv("IBIF_NAPARI_HOME", str(tmp_path))
    good = b"weights" * 100
    model = replace(_detect.MODELS["hair_cells"], sha256=hashlib.sha256(good).hexdigest(), size=len(good))
    monkeypatch.setitem(_detect.MODELS, "hair_cells", model)
    sent = [b"a page that says no", good]
    monkeypatch.setattr(request, "urlopen", lambda url, timeout: io.BytesIO(sent.pop(0)))
    said = []
    assert _detect.download(report=said.append) == ["hair_cells"]
    assert "not the published weights" in said[-1] and str(_detect.model_file("hair_cells")) in said[-1]
    assert not list((tmp_path / "detection-models").iterdir())  # nothing left behind
    assert _detect.download(report=said.append) == [] and _detect.is_downloaded()
    assert _detect.download(report=said.append) == [] and not sent  # not again


def test_a_file_that_is_not_the_weights_is_refused(monkeypatch, tmp_path):
    monkeypatch.setenv("IBIF_NAPARI_HOME", str(tmp_path))
    path = _detect.model_file("hair_cells")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="delete it"):
        _detect.get_model("hair_cells")


# ---- boxes to objects ---------------------------------------------------------------------------

def test_ellipses_share_pixels_by_the_nearest_centre():
    labels = _detect.ellipses([[0, 0, 20, 20], [0, 14, 20, 34]], (20, 40))
    assert labels[10, 3] == 1 and labels[10, 30] == 2 and labels[10, 15] == 1 and labels[10, 18] == 2
    assert labels[0, 0] == 0 and labels[10, 36] == 0  # corners are not in it
    tiny = _detect.ellipses([[5.2, 5.2, 5.4, 5.4], [19.5, 39.5, 25, 45]], (20, 40))
    assert set(np.unique(tiny)) == {0, 1, 2}  # one pixel at least, also at the image's edge


def test_outlines_stay_in_their_boxes_and_split_touching_objects():
    image = np.zeros((40, 60), np.float32)
    image[10:30, 10:30] = image[10:30, 30:50] = 100
    image[10:30, 29:31] = 60
    boxes = [[8, 8, 32, 30], [8, 30, 32, 52]]
    labels = _detect.outlines(boxes, image)
    assert (labels[12:28, 12:28] == 1).all() and (labels[12:28, 32:48] == 2).all()
    assert not labels[:8].any() and labels[9, 9] == 0
    flat = _detect.outlines([[2, 2, 12, 12]], np.ones((20, 20)))
    assert set(np.unique(flat)) == {0, 1}


def test_existing_objects_take_the_detection_they_overlap_most():
    objects = np.zeros((3, 40, 60), np.uint16)
    objects[0, 5:15, 5:15] = 7
    objects[2, 5:15, 5:20] = 7  # wider on another plane: seen from above
    objects[1, 5:15, 30:40] = 9
    objects[:, 30:38, 5:15] = 4  # nothing found here
    detections = np.zeros((40, 60), np.uint32)
    detections[5:15, 4:16] = 1
    detections[5:15, 16:19] = 2
    detections[14:24, 39:49] = 3  # touches 9 by one pixel only
    assert _detect.match_existing(objects, detections) == {7: 1}
    assert _detect.match_existing(np.zeros((40, 60), int), detections) == {}


# ---- the step, a protocol --------------------------------------------------------------------------

def _step(inputs, settings, spacing=(PX, PX), **ctx):
    return steps.get("segment.detect").call(inputs, settings, steps.Context(spacing=spacing, backend=Process(), **ctx))


def test_step_makes_objects_with_a_class(network):
    bundle, body = _scene()
    out = _step({"channels": [bundle, body]}, {})
    table = out["classes"]
    assert list(table.columns) == list(_detect.COLUMNS) and table["label"].tolist() == [1, 2, 3]
    assert table["class name"].tolist() == ["OHC", "OHC", "IHC"] and out["labels"].shape == body.shape
    assert table.loc[2, ["box y min (px)", "box x max (px)"]].tolist() == [47, 96]
    mask = np.zeros(body.shape, bool)
    mask[:40] = True
    kept = _step({"channels": [bundle, body], "mask": mask}, {}, origin=(10 * PX, 0.0))["classes"]
    assert kept["label"].tolist() == [1, 2] and kept["box y min (px)"].tolist() == [22, 22]  # in the whole image
    named = _step({"channels": [bundle, body], "objects": (body > 0) * np.uint8(5)}, {"make": "existing"})
    assert named["labels"].max() == 5 and named["classes"]["label"].tolist() == [5]
    with pytest.raises(ValueError, match="objects to name"):
        _step({"channels": [bundle, body]}, {"make": "existing"})
    empty = _step({"channels": [body * 0, body * 0]}, {})
    assert not empty["labels"].any() and len(empty["classes"]) == 0


def test_stack_is_seen_as_its_projection(network):
    bundle, body = _scene()
    stack = [np.stack([c * 0, c, c // 2]) for c in (bundle, body)]
    flat = _step({"channels": [bundle, body]}, {})
    for make in ("ellipse", "outline"):
        out = _step({"channels": stack}, {"make": make}, spacing=(1.0, PX, PX))
        assert out["labels"].shape == (3, 80, 120) and (out["labels"] == out["labels"][0]).all()
        pd.testing.assert_frame_equal(out["classes"], flat["classes"])


def test_class_columns_follow_the_objects():
    found = pd.DataFrame({"T": [0, 1], "label": [1, 1], "class": [1, 2], "class name": ["OHC", "IHC"],
                          "confidence": [0.9, 0.8]})
    info = json.loads(json.dumps(_detect.class_info(found)))  # as saved in a workspace
    table = pd.DataFrame({"T": [0, 0, 1], "label": [1, 2, 1], "voxels": [5, 6, 7]})
    table.attrs["kept"] = 1
    out = _detect.add_class_columns(table, info)
    assert out["Hair cells class"].tolist() == [1, 0, 2] and out["Hair cells class name"].tolist() == ["OHC", "", "IHC"]
    assert np.isnan(out["Hair cells confidence"][1]) and out.attrs == {"kept": 1} and out["voxels"].tolist() == [5, 6, 7]
    assert list(_detect.add_class_columns(out, info).columns) == list(out.columns)  # replaced, not doubled
    none = _detect.add_class_columns(table, _detect.class_info(found[:0]))
    assert none["Hair cells class"].tolist() == [0, 0, 0]


def test_protocol_measures_the_classes(network, tmp_path):
    from ibif_napari.protocol import runner
    from ibif_napari.protocol.format import Protocol

    proto = Protocol(name="hair cells", inputs={"bundle": {"name": "bundle", "position": 0},
                                                "body": {"name": "body", "position": 1}}, steps=[
        {"id": "s1", "key": "segment.detect", "name": "cells", "params": {},
         "inputs": {"channels": ["bundle", "body"]}},
        {"id": "s2", "key": "secondary.expand", "name": "grown", "params": {"distance": 1.0},
         "inputs": {"objects": "s1"}},
        {"id": "s3", "key": "measure", "name": "grown table", "params": {}, "inputs": {"labels": "s2",
                                                                                         "channels": ["body"]}},
        {"id": "s4", "key": "cytometry.gate", "name": "outer", "inputs": {"table": "s3"}, "params": {"analysis": {
            "actions": [{"do": "phenotype", "name": "outer", "rule": "`Hair cells class` == 1", "parent": None}]}}},
    ])
    proto.check()
    ys = np.stack(_scene())
    values = {"bundle": runner.Value(np.stack([ys[0], ys[0] * 0]), "TYX", "image", "bundle"),
              "body": runner.Value(np.stack([ys[1], ys[1]]), "TYX", "image", "body")}
    scale, backends = {"T": 1.0, "Y": PX, "X": PX}, {"segment.detect": Process()}
    for step in proto.steps:
        out = runner._run_step(proto, step, values, scale, backends, lambda m: None, lambda: False, step["id"])
        values.update({f"{step['id']}:{port}": v for port, v in out.items()})
        values[step["id"]] = next(iter(out.values()))
    assert values["s1:classes"].data["T"].tolist() == [0, 0, 0, 1, 1, 1]
    table = values["s3"].data
    assert table["Hair cells class"].tolist() == [1, 1, 2, 2, 2, 2]
    assert values["s4:counts"].data.set_index("population").loc["outer", "objects"] == 2


# ---- the tab, Measurements and Cytometry ------------------------------------------------------------

@pytest.fixture
def tab(qtbot, network, monkeypatch, tmp_path):
    from napari.components import ViewerModel

    from ibif_napari._detect_widget import DetectWidget

    monkeypatch.setenv("IBIF_NAPARI_HOME", str(tmp_path))
    monkeypatch.setattr(_detect, "ensure_weights", lambda name: iter(()))
    process = Process()
    monkeypatch.setattr(_detect, "get_process", lambda: process)
    v = ViewerModel()
    bundle, body = _scene()
    for name, image in (("Phalloidin", bundle), ("MYO7A", body)):
        v.add_image(np.stack([image, np.where(np.arange(120) < 40, image, 0)]), name=name, scale=(1, PX, PX),
                    metadata={"ibif_axes": "TYX", "ibif_voxel_um": [PX, PX]})
    w = DetectWidget(v)
    qtbot.addWidget(w)
    return w, v, process


def _run(w, qtbot):
    worker = w.run()
    assert worker is not None, w.status.text()
    qtbot.waitUntil(lambda: w._worker is None, timeout=30000)


def test_tab_finds_the_stains_and_makes_coloured_objects(tab, qtbot):
    w, v, process = tab
    assert w._used() == {"bundle": "Phalloidin", "body": "MYO7A"} and "420 MB" in w.card.text()
    assert "no licence" in w.card.text() and not w.objects.isEnabled()
    w.boxes.setChecked(True)
    _run(w, qtbot)
    layer = v.layers["Phalloidin hair cells T0"]
    assert layer.data.shape == (80, 120) and layer.data.max() == 3 and "2 OHC, 1 IHC" in w.status.text()
    assert layer.metadata["ibif_approximate_outlines"] and "Ran on CPU" in w.status.text()
    colors = layer.colormap.color_dict
    assert np.allclose(colors[1], colors[2]) and not np.allclose(colors[1], colors[3])
    boxes = v.layers["Phalloidin hair cells T0 boxes"]
    assert len(boxes.data) == 3 and boxes.features["class"].tolist() == ["OHC", "OHC", "IHC"]
    assert boxes.data[0].min(axis=0).tolist() == [11.5, 13.5]
    assert boxes.name not in [w.region.itemText(i) for i in range(w.region.count())]
    json.dumps(layer.metadata[_detect.CLASSES_KEY])
    record = layer.metadata[steps.RECORD_KEY]
    assert record["inputs"] == {"channels": ["Phalloidin", "MYO7A"]} and record["settings"]["stains"] == "bundle, body"


def test_tab_every_time_point_numbers_each_object_once(tab, qtbot):
    w, v, process = tab
    w.scope.setCurrentText("Every time point / position")
    w.boxes.setChecked(True)
    _run(w, qtbot)
    layer = v.layers["Phalloidin hair cells all"]
    assert layer.data.shape == (2, 80, 120) and set(np.unique(layer.data[1])) == {0, 4}
    assert layer.metadata[_detect.CLASSES_KEY]["objects"]["T"] == [0, 0, 0, 1]
    assert v.layers["Phalloidin hair cells all boxes"].data[3][0].tolist() == [1, 11.5, 13.5]


def test_tab_names_existing_objects(tab, qtbot):
    w, v, _ = tab
    w.make.setCurrentText("Name existing objects")
    assert w.objects.isEnabled() and w.run() is None and "objects to name" in w.status.text()
    mine = np.zeros((2, 80, 120), np.uint8)
    mine[0, 10:30, 10:30], mine[0, 45:65, 80:100], mine[0, 60:75, 10:20] = 3, 8, 9
    v.add_labels(mine, name="cp", scale=(1, PX, PX), metadata={"ibif_axes": "TYX"})
    w.objects.setCurrentText("cp")
    _run(w, qtbot)
    layer = v.layers["cp hair cells T0"]
    assert np.array_equal(layer.data, mine[0]) and "2 objects named" in w.status.text()
    assert layer.metadata[_detect.CLASSES_KEY]["objects"]["label"] == [3, 8]
    assert not layer.metadata["ibif_approximate_outlines"]


def test_tab_says_what_is_missing(tab):
    w, v, _ = tab
    v.layers["Phalloidin"].scale = v.layers["MYO7A"].scale = (1, 1, 1)
    w._update_enabled()
    assert "set it here" in w.note.text() and w.run() is None and "Set the Pixel size" in w.status.text()
    for box in w.stains.values():
        box.setCurrentText("(none)")
    assert w.run() is None and "at least one stain" in w.status.text()


def test_classes_reach_cytometry_and_a_protocol(tab, qtbot, tmp_path):
    from ibif_napari import _cytometry, _record
    from ibif_napari.protocol.make import make_protocol
    from ibif_napari.protocol.methods import methods_text

    w, v, _ = tab
    tracker = _record.track(v)
    w.scope.setCurrentText("Every time point / position")
    _run(w, qtbot)
    layer = v.layers["Phalloidin hair cells all"]
    table = _measure.measure_layer(v, layer, [v.layers["MYO7A"]])
    assert table["Hair cells class name"].tolist() == ["OHC", "OHC", "IHC", "OHC"]
    _measure.remember(v, {layer.name: table})

    state = _cytometry.state_of(v)
    state.set_table(layer.name, table, layer.name)
    assert state.analysis_kind("Hair cells") == "classification" and not state.dropped_analyses
    assert [c[:2] for c in state.classification_counts("Hair cells")] == [("OHC", 3), ("IHC", 1)]
    assert "Hair cells class" not in state.table.columns and len(set(state.features())) == len(state.features())
    assert "Hair cells class" not in state.measured_features()
    made = state.phenotypes_from_classification("Hair cells")
    assert [p.name for p in made] == ["OHC", "IHC"] and made[0].color == "#ff7f0e"
    state.set_table(layer.name, table, layer.name)  # measured again: the classes and phenotypes stay
    assert list(state.analyses) == ["Hair cells"] and not state.broken_phenotypes()
    assert state.typed_table()["phenotype"].tolist() == ["OHC", "OHC", "IHC", "OHC"]
    assert state.show_classification("Hair cells") is not None

    saved = json.loads(json.dumps(state.to_dict()))
    state.save_derived(tmp_path)
    again = _cytometry.Cytometry(None)
    assert again.load_dict(saved, {layer.name: table}, tmp_path / "cytometry/derived.csv") == []
    assert again.classification_counts("Hair cells") == state.classification_counts("Hair cells")
    assert "Hair cells class" not in again.table.columns

    entries = tracker.record.entries
    text = methods_text(entries)
    assert "were detected and classified in *Phalloidin*, *MYO7A*" in text and "3002041" in text
    assert "analysis run" not in text


def test_joined_tables_and_unknown_classes():
    from ibif_napari import _cytometry

    table = pd.DataFrame({"label": [1, 2, 3], "a: voxels": [1, 2, 3], "a: X class": [2, 0, 2],
                          "a: X class name": ["b", "", "b"], "a: X confidence": [0.5, np.nan, 0.7]})
    state = _cytometry.Cytometry(None)
    state.set_table("All", table, None)
    assert [c[:2] for c in state.classification_counts("a: X")] == [("class 1", 0), ("b", 2)]
    none = table.assign(**{"a: X class": 0, "a: X class name": ""})
    state.set_table("All", none, None)
    assert not state.analyses and "a: X class" in state.table.columns
