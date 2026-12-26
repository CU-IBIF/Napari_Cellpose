import json
import subprocess
import sys

import numpy as np
import pytest

from ibif_napari import _classic, _logic, _secondary, steps
from ibif_napari.steps import Context, Param, Step


def nuclei():
    labels = np.zeros((3, 30, 40), np.uint16)
    yy, xx = np.indices((30, 40))
    labels[:, ((yy - 15) ** 2 + (xx - 12) ** 2) <= 16] = 1
    labels[:, ((yy - 15) ** 2 + (xx - 28) ** 2) <= 16] = 2
    return labels


def test_the_library_is_headless():
    code = ("import sys; from ibif_napari import steps; keys = [s.key for s in steps.library()]; "
            "print(len(keys), 'napari' in sys.modules, 'qtpy' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["16", "False", "False"]
    assert {s.key for s in steps.library("Segmentation")} == {"segment.classic", "segment.cellpose", "segment.stardist",
                                                           "segment.instanseg", "segment.detect"}


def test_settings_are_checked_and_completed():
    step = steps.get("secondary.ring")
    assert step.check_params({"width": 3}) == {"width": 3.0, "gap": 0.0}
    with pytest.raises(ValueError, match="unknown setting"):
        step.check_params({"widht": 3})
    with pytest.raises(ValueError, match="below"):
        step.check_params({"width": -1})
    cells = steps.get("secondary.cells")
    assert cells.check_params({"max_distance": None})["max_distance"] is None  # optional: no limit
    with pytest.raises(ValueError, match="not one of"):
        cells.check_params({"kind": "nucleus"})
    cp = steps.get("segment.cellpose")
    with pytest.raises(ValueError, match="expected text"):
        cp.check_params({"model": 3})
    deep = steps.get("secondary.structures_deep")
    assert deep.check_params({"engine": {"diameter": 5, "mode": (1, 2)}})["engine"] == {"diameter": 5, "mode": [1, 2]}
    with pytest.raises(ValueError, match="plain data"):
        deep.check_params({"engine": {"model": object()}})
    with pytest.raises(ValueError, match="missing input"):
        steps.get("secondary.logic").call({"objects": nuclei()}, {})
    with pytest.raises(ValueError, match="unknown input"):
        steps.get("secondary.expand").call({"objects": nuclei(), "image": nuclei()}, {})
    with pytest.raises(ValueError, match="unknown step"):
        steps.get("segment.magic")


def test_cpu_steps_give_what_the_functions_give():
    seeds = nuclei()
    sp = (2.0, 0.5, 0.5)
    ctx = Context(spacing=sp)
    image = np.random.default_rng(0).random(seeds.shape).astype(np.float32) + (seeds > 0)
    got = steps.get("secondary.expand").call({"objects": seeds}, {"distance": 1.5}, ctx)["labels"]
    assert np.array_equal(got, _secondary.expand(seeds, 1.5, sp))
    got = steps.get("secondary.ring").call({"objects": seeds}, {"width": 1, "gap": 0.5}, ctx)["labels"]
    assert np.array_equal(got, _secondary.ring(seeds, 1, 0.5, sp))
    got = steps.get("secondary.rim").call({"objects": seeds}, {"width": 1}, ctx)["labels"]
    assert np.array_equal(got, _secondary.ring(seeds, 1, spacing=sp, inside=True))
    out = steps.get("secondary.cells").call({"objects": seeds, "channels": [image]}, {"kind": "distance"}, ctx)
    cells, used = _secondary.seeded_cells(seeds, _secondary.combine_channels([image]), sp, "distance",
                                          "otsu", 0.2, 1.0, None, 0.5)
    assert np.array_equal(out["labels"], cells) and out["info"]["threshold"] == used
    assert np.array_equal(out["cytoplasm"], _secondary.cytoplasm(cells, seeds))
    out = steps.get("secondary.structures").call({"objects": seeds, "channels": {"a": image}}, {}, ctx)
    found, _, single = _secondary.structures(seeds, _secondary.combine_channels([image]), sp, return_inclusions=True,
                                             smooth=0.5)
    assert np.array_equal(out["labels"], found) and np.array_equal(out["inclusions"], single)
    second = np.roll(seeds, 3, axis=-1)
    got = steps.get("secondary.logic").call({"objects": seeds, "second": second}, {"operator": "xor"})["labels"]
    assert np.array_equal(got, _logic.combine(seeds, second, "xor"))
    blobs = (seeds > 0).astype(np.float32) * 100
    out = steps.get("segment.classic").call({"image": blobs}, {"planes": True}, ctx)
    labels, _ = _classic.segment_planes(blobs, sp, _classic.Settings())
    assert np.array_equal(out["labels"], labels)
    table = steps.get("measure").call({"labels": seeds, "channels": {"img": image}}, {}, ctx)["table"]
    assert list(table["label"]) == [1, 2] and "img mean" in table


def test_painted_region_drops_objects_outside():
    blobs = (nuclei()[1] > 0).astype(np.float32)
    mask = np.zeros(blobs.shape, bool)
    mask[:, :20] = True  # covers object 1 only
    out = steps.get("segment.classic").call({"image": blobs, "mask": mask}, {"min_size": 1})["labels"]
    assert len(np.unique(out)) == 2


class FakeProcess:
    def __init__(self):
        self.loaded, self.calls = [], []

    def load(self, name, gpu=False):
        self.loaded.append((name, gpu))
        yield f"Loading {name}"

    def call(self, op, image, nuclei=None, **params):
        self.calls.append((op, params))
        yield "working"
        out = np.zeros(image.shape, np.uint16)
        out[..., :5, :5] = 1
        out[..., -5:, -5:] = 2
        return out


def test_gpu_steps_run_in_the_backend(monkeypatch):
    from ibif_napari import _cellpose

    monkeypatch.setattr(_cellpose, "ensure_weights", lambda name: iter(()))
    monkeypatch.setattr(_cellpose, "default_model", lambda: "cpsam")
    step, process = steps.get("segment.cellpose"), FakeProcess()
    ctx = Context(backend=process)
    assert list(step.start({}, ctx)) == ["Loading cpsam"] and process.loaded == [("cpsam", False)]
    mask = np.zeros((20, 20), bool)
    mask[:10, :10] = True
    gen = step.execute({"image": np.zeros((20, 20))}, {"diameter": 12}, ctx)
    assert next(gen) == "working"  # progress passes through to the panel's worker
    out = steps.drain(gen)
    assert out["labels"].max() == 2
    assert process.calls[0][1]["diameter"] == 12.0 and process.calls[0][1]["model"] == "cpsam"
    out = step.call({"image": np.zeros((20, 20)), "mask": mask}, {}, ctx)
    assert set(np.unique(out["labels"])) == {0, 1}
    with pytest.raises(ValueError, match="needs a process"):
        step.call({"image": np.zeros((4, 4))}, {}, Context())
    sd = steps.get("segment.stardist")
    sd.call({"image": np.zeros((20, 20))}, {"model": "2D_versatile_fluo", "prob_thresh": 0.6}, ctx)
    assert process.calls[-1][1]["prob_thresh"] == 0.6 and process.calls[-1][1]["mode"] == "planes"


def test_records_are_complete_plain_data():
    from ibif_napari import __version__

    rec = steps.get("segment.classic").record({"threshold": "li"}, {"image": "DAPI"}, region=True)
    assert rec["key"] == "segment.classic" and rec["version"] == 1 and rec["ibif_napari"] == __version__
    assert rec["settings"]["threshold"] == "li" and rec["settings"]["min_size"] == 15  # every setting
    assert rec["inputs"] == {"image": "DAPI"} and rec["region"] is True
    assert json.loads(json.dumps(rec)) == rec


def test_register_a_step():
    def run(inputs, settings, ctx):
        return {"labels": inputs["objects"] * settings["k"]}
        yield

    step = steps.register(Step("test.scale", "Scale", "Test", "", run, params=(Param("k", "k", "int", 2),),
                               inputs=(steps.Port("objects", "labels"),)))
    try:
        assert steps.get("test.scale").call({"objects": np.ones(3, int)}, {})["labels"].tolist() == [2, 2, 2]
        with pytest.raises(TypeError):
            steps.register("not a step")
        with pytest.raises(ValueError, match="port kind"):
            steps.Port("x", "volume")
    finally:
        steps.STEPS.pop(step.key)


def test_protocol_runs_deep_secondary_steps_in_the_right_process(monkeypatch):
    """A recorded Cellpose / StarDist secondary step replays in its own process: StarDist's
    when the step's finder is StarDist, and loads the recorded model there."""
    from ibif_napari import _stardist
    from ibif_napari.protocol import runner

    sd = object()
    monkeypatch.setattr(_stardist, "get_process", lambda: sd)
    for key in ("secondary.structures_deep", "secondary.cells_deep"):
        spec = steps.get(key)
        assert runner._backend(spec, {}, {"params": {"finder": "stardist"}}) is sd
        assert runner._backend(spec, {key: "cp"}, {"params": {"finder": "cellpose"}}) == "cp"

    class Process:
        loaded = []

        def load(self, name, gpu=False):
            self.loaded.append((name, gpu))
            yield f"Loading {name}"

    p = Process()
    settings = {"finder": "stardist", "min_overlap": 0.0, "cytoplasm": True,
                "engine": {"model": "/models/my_cells"}}
    list(steps.get("secondary.cells_deep").start(settings, Context(backend=p)))
    assert p.loaded == [("/models/my_cells", False)]
