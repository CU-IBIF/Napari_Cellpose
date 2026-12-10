"""Cytometry in protocols (P6): gates, phenotypes and trained classifiers repeated in a batch
exactly as the Cytometry workbench applied them, and the pooled table opened in Cytometry."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_protocol import blobs, write
from test_protocol_editor import _session

from ibif_napari import steps
from ibif_napari.protocol import cytometry as pc
from ibif_napari.protocol.format import Protocol
from ibif_napari.protocol.runner import run_batch


def objects(n=300, seed=0, prefix="e1 "):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "T": np.repeat([0, 1], n // 2), "label": np.tile(np.arange(1, n // 2 + 1), 2),
        "volume (µm³)": rng.gamma(4, 50, n),
        f"{prefix}CD3 mean": np.r_[rng.normal(800, 100, n // 2), rng.normal(100, 40, n - n // 2)],
        f"{prefix}CD4 mean": rng.normal(500, 200, n),
        "centroid Y (µm)": rng.uniform(0, 100, n), "centroid X (µm)": rng.uniform(0, 100, n)})


ANALYSIS = {"actions": [
    {"do": "gate", "name": "CD3+", "x": "asinh(e1 CD3 mean/150)", "y": "volume (µm³)",
     "vertices": [[1.5, 0], [5, 0], [5, 2000], [1.5, 2000]], "within": None},
    {"do": "phenotype", "name": "T cell", "rule": "`gate: CD3+`", "parent": None},
    {"do": "gate", "name": "CD4 hi", "x": "e1 CD4 mean", "y": "volume (µm³)",
     "vertices": [[500, 0], [2000, 0], [2000, 2000], [500, 2000]], "within": ["phenotype", "T cell"]},
    {"do": "phenotype", "name": "helper", "rule": "`gate: CD4 hi`", "parent": "T cell"},
    {"do": "image gate", "name": "left", "gate": {"polygons": [[[0, 0], [0, 50], [100, 50], [100, 0]]]}}]}


def workbench(table):
    """The same analysis, made as the workbench makes it."""
    from ibif_napari._cytometry import Cytometry

    c = Cytometry(None)
    c.set_table("m", table, None)
    c.add_gate("CD3+", "asinh(e1 CD3 mean/150)", "volume (µm³)", [[1.5, 0], [5, 0], [5, 2000], [1.5, 2000]])
    c.add_phenotype("T cell", "`gate: CD3+`")
    c.add_gate("CD4 hi", "e1 CD4 mean", "volume (µm³)", [[500, 0], [2000, 0], [2000, 2000], [500, 2000]],
               ("phenotype", "T cell"))
    c.add_phenotype("helper", "`gate: CD4 hi`", "T cell")
    c.add_image_gate("left", [[[0, 0], [0, 50], [100, 50], [100, 0]]])
    return c


def same(a, b, columns):
    for col in columns:
        x, y = a[col].to_numpy(), b[col].to_numpy()
        if x.dtype.kind == "f" or y.dtype.kind == "f":
            assert np.array_equal(x.astype(float), y.astype(float), equal_nan=True), col
        else:
            assert (x.astype(str) == y.astype(str)).all(), col


# ---- the steps (headless) --------------------------------------------------------------------------

def test_the_gate_step_equals_the_workbench_and_renames_columns():
    t = objects()
    ref = workbench(t).typed_table()
    out = steps.get("cytometry.gate").call({"table": t}, {"analysis": ANALYSIS})
    same(ref, out["table"], ref.columns)
    assert out["table"]["in phenotype: T cell"].sum() == (ref["phenotype path"].str.startswith("T cell")).sum()
    counts = out["counts"].set_index("population")
    assert counts.loc["CD3+", "objects"] == ref["gate: CD3+"].sum() and counts.loc["helper", "kind"] == "phenotype"
    # The batch's columns are named after the protocol's inputs, not the session's layers.
    batch = t.rename(columns={"e1 CD3 mean": "CD3 mean", "e1 CD4 mean": "CD4 mean"})
    out = steps.get("cytometry.gate").call({"table": batch}, {"analysis": ANALYSIS,
                                                              "renames": {"e1 CD3": "CD3", "e1 CD4": "CD4"}})
    same(ref, out["table"], [c for c in ref.columns if c.startswith(("gate", "image gate", "phenotype"))])
    # Every object passes an image gate with "all"; a missing column is named.
    out = steps.get("cytometry.gate").call({"table": t}, {"analysis": ANALYSIS, "image_gates": "all"})
    assert out["table"]["image gate: left"].all()
    with pytest.raises(ValueError, match="CD4 mean"):
        steps.get("cytometry.gate").call({"table": t.drop(columns=["e1 CD4 mean"])}, {"analysis": ANALYSIS})
    with pytest.raises(ValueError, match="earlier"):
        pc.check_analysis({"actions": [ANALYSIS["actions"][2]]})


def test_rename_column_handles_transforms_and_joined_tables():
    r = {"e1 CD3": "CD3", "e1 CD3 2": "CD3 2"}
    assert pc.rename_column("asinh(e1 CD3 mean/150)", r) == "asinh(CD3 mean/150)"
    assert pc.rename_column("log10(e1 CD3 2 max)", r) == "log10(CD3 2 max)"
    assert pc.rename_column("cells: e1 CD3 mean", r) == "cells: CD3 mean"
    assert pc.rename_column("volume (µm³)", r) == "volume (µm³)"
    assert pc.rename_rule("`e1 CD3 mean` > 300 AND `gate: CD3+`", r, None) == "`CD3 mean` > 300 AND `gate: CD3+`"


@pytest.fixture
def model(tmp_path, monkeypatch):
    """A classifier trained on the session's table, saved in the model library."""
    from ibif_napari import _cytometry as cy
    from ibif_napari._cyto_training import train_model

    monkeypatch.setenv("IBIF_NAPARI_MODELS", str(tmp_path / "library"))
    t = objects()
    c = cy.Cytometry(None)
    c.set_table("m", t, None)
    labels = np.where(t["e1 CD3 mean"] > 400, "T", "other").astype(object)
    labels[::3] = None
    result = train_model(c, labels, ["e1 CD3 mean", "e1 CD4 mean", "volume (µm³)"], seed=1)
    return result["model"].save(cy.model_library() / "tcells")


def test_the_classify_step_equals_the_classification_tab(tmp_path, model):
    from vtea_core.classification import model_hash

    from ibif_napari import _cytometry as cy

    t = objects()
    c = workbench(t)
    gate = next(g for g in c.gates if g.name == "CD3+")
    cy.apply_model(c, model, "Classes", ("gate", gate.id))
    ref = c.frame()
    gated = steps.get("cytometry.gate").call({"table": t}, {"analysis": ANALYSIS})["table"]
    settings = {"model": str(model), "model_hash": model_hash(model), "name": "Classes",
                "population": "`gate: CD3+`"}
    out = steps.get("cytometry.classify").call({"table": gated}, settings)["table"]
    same(ref, out, [col for col in ref.columns if col.startswith("Classes")])
    assert set(out.loc[out["Classes class"] > 0, "Classes class name"]) <= {"T", "other"}
    assert (out.loc[~out["gate: CD3+"], "Classes class"] == 0).all()
    # Within a phenotype: the same objects as the workbench's population.
    cy.apply_model(c, model, "P", ("phenotype", "T cell"))
    out = steps.get("cytometry.classify").call({"table": gated}, {**settings, "name": "P",
                                                                 "population": "`in phenotype: T cell`"})["table"]
    same(c.frame(), out, ["P class", "P confidence"])
    # Moved: found again in the library by its name and fingerprint; another version is refused.
    out = steps.get("cytometry.classify").call({"table": t}, {**settings, "model": "/elsewhere/tcells",
                                                              "population": ""})["table"]
    assert (out["Classes class"] > 0).all()
    with pytest.raises(ValueError, match="fingerprint differs"):
        steps.get("cytometry.classify").call({"table": t}, {**settings, "model_hash": "0" * 64})
    with pytest.raises(ValueError, match="not found"):
        steps.get("cytometry.classify").call({"table": t}, {**settings, "model": "/elsewhere/other"})


# ---- a session made into a protocol, run as a batch -------------------------------------------------

def _cytometry_session(tmp_path, qtbot, model=None):
    """The editor's session (nuclei segmented and measured), then in Cytometry: a gate, a
    phenotype, a gate within it, a classifier on the gate and phenotypes from its classes."""
    from ibif_napari import _cytometry as cy
    from ibif_napari._cytometry_widget import CytometryWidget

    v, path = _session(tmp_path, qtbot)
    w = CytometryWidget(v)
    qtbot.addWidget(w)
    w.use("nuclei", "nuclei")
    state = cy.state_of(v).root
    dapi = next(c for c in state.table.columns if c.endswith("DAPI mean"))
    membrane = next(c for c in state.table.columns if c.endswith("Membrane mean"))
    lo = float(np.median(state.table[dapi]))
    bright = state.add_gate("bright", f"asinh({dapi}/150)", "volume (µm³)",
                            [[np.arcsinh(lo / 150), 0], [10, 0], [10, 1e6], [np.arcsinh(lo / 150), 1e6]])
    state.add_phenotype("Bright", "`gate: bright`")
    state.add_gate("ringed", membrane, "volume (µm³)", [[0.2, 0], [10, 0], [10, 1e6], [0.2, 1e6]],
                   ("phenotype", "Bright"))
    state.add_phenotype("Bright ringed", "`gate: ringed`", "Bright")
    if model is not None:
        cy.apply_model(state, model, "Kind", ("gate", bright.id))
        state.phenotypes_from_classification("Kind", {"big": "Big", "small": "Small"})
    return v, path, state


@pytest.fixture
def session_model(tmp_path, monkeypatch):
    """A classifier of the session's nuclei (big / small), trained on a table like theirs."""
    from ibif_napari import _cytometry as cy
    from ibif_napari._cyto_training import train_model

    monkeypatch.setenv("IBIF_NAPARI_MODELS", str(tmp_path / "library"))
    rng = np.random.default_rng(3)
    n = 200
    t = pd.DataFrame({"volume (µm³)": rng.uniform(5, 200, n), "embryo DAPI mean": rng.uniform(0, 1.2, n)})
    c = cy.Cytometry(None)
    c.set_table("m", t, None)
    labels = np.where(t["volume (µm³)"] > 80, "big", "small").astype(object)
    return train_model(c, labels, ["volume (µm³)", "embryo DAPI mean"], seed=2)["model"].save(
        cy.model_library() / "nucleus size")


def test_a_session_with_cytometry_becomes_a_protocol_with_the_same_classes(tmp_path, qtbot, session_model):
    from ibif_napari._protocol_widget import ProtocolWidget

    v, path, state = _cytometry_session(tmp_path, qtbot, session_model)
    ref = state.typed_table()
    pw = ProtocolWidget(v)
    qtbot.addWidget(pw)
    nuclei = v.layers["nuclei"]
    targets = pw.targets([nuclei])
    assert "cytometry:nuclei" in targets and "table:nuclei" in targets
    pw.with_cytometry.setChecked(False)
    assert "cytometry:nuclei" not in pw.targets([nuclei])
    pw.with_cytometry.setChecked(True)
    protocol = pw.make_protocol([nuclei], name="with cytometry")
    keys = [s["key"] for s in protocol.steps]
    assert keys[-3:] == ["cytometry.gate", "cytometry.classify", "cytometry.gate"], keys
    gate1, classify, gate2 = protocol.steps[-3:]
    assert classify["params"]["population"] == "`gate: bright`"
    from vtea_core.classification import model_hash

    assert classify["params"]["model_name"] == "nucleus size"
    assert classify["params"]["model_hash"] == model_hash(session_model)
    assert gate1["params"]["renames"] == {"embryo DAPI": "DAPI", "embryo Membrane": "Membrane"}
    names = [a["name"] for a in gate2["params"]["analysis"]["actions"]]
    assert names == ["bright", "Bright", "ringed", "Bright ringed", "Big", "Small"]
    assert protocol.manual[gate1["id"]]["kind"] == "gate" and protocol.manual[gate1["id"]]["rule"] == "apply"
    assert protocol.keep[-1] == gate2["id"] and classify["id"] not in protocol.keep  # the last table, once
    assert gate2["name"] == "nuclei cytometry" and gate2["names"]["counts"] == "nuclei counts"
    protocol.save(tmp_path / "p.ibif-protocol.json")
    again = Protocol.load(tmp_path / "p.ibif-protocol.json")
    assert again.to_dict() == protocol.to_dict()

    # The batch on the same file: the same gates, phenotypes and classes as the workbench.
    summary = run_batch(again, [path], tmp_path / "out", workspace=False, progress=lambda m: None)
    assert summary["status"] == "finished", summary
    out = pd.read_csv(tmp_path / "out" / "embryo" / f"{gate2['name']}.csv")
    assert len(out) == len(ref)
    out = out.sort_values(["T", "label"]).reset_index(drop=True)
    ref = ref.sort_values(["T", "label"]).reset_index(drop=True)
    columns = [c for c in ref.columns if c.startswith(("gate: ", "phenotype", "Kind"))]
    same(ref, out, columns)
    # (Objects in Bright are not also given to Big or Small: siblings take objects in order.)
    assert ref["Kind class"].gt(0).any() and ref["phenotype"].eq("Bright").any() and "Big" in state.tree
    report = json.loads((tmp_path / "out" / "embryo" / "report.json").read_text())
    assert any("applied with the same limits" in w for w in report["warnings"])
    pooled = pd.read_csv(tmp_path / "out" / "pooled" / f"{gate2['name']}.csv")
    assert pooled["dataset"].eq("embryo").all() and len(pooled) == len(ref)


def test_the_pooled_table_opens_in_cytometry(tmp_path, qtbot):
    from ibif_napari import _cytometry as cy
    from ibif_napari._cytometry_widget import CytometryWidget

    p = Protocol(
        name="gated", inputs={"DAPI": {"name": "DAPI", "position": 0}, "Membrane": {"name": "Membrane", "position": 1}},
        steps=[{"id": "s1", "key": "segment.classic", "name": "nuclei", "params": {"min_size": 5},
                "inputs": {"image": "DAPI"}},
               {"id": "s2", "key": "measure", "name": "nuclei", "params": {},
                "inputs": {"labels": "s1", "channels": ["DAPI", "Membrane"]}},
               {"id": "s3", "key": "cytometry.gate", "name": "nuclei gated",
                "params": {"analysis": {"actions": [
                    {"do": "gate", "name": "bright", "x": "DAPI mean", "y": "volume (µm³)",
                     "vertices": [[0.5, 0], [10, 0], [10, 1e6], [0.5, 1e6]], "within": None},
                    {"do": "phenotype", "name": "Bright", "rule": "`gate: bright`", "parent": None}]}},
                "inputs": {"table": "s2"}}],
        keep=["s3"])
    data = tmp_path / "data"
    data.mkdir()
    for n in range(3):
        write(data / f"e{n}.ome.tif", blobs(n + 40))
    p.manual = {"s3": {"kind": "gate", "rule": "stop"}}  # stop for review: nothing gated
    summary = run_batch(p, [data], tmp_path / "review", workspace=False, progress=lambda m: None)
    assert {d["status"] for d in summary["datasets"]} == {"needs review"}
    assert "gates to check" in summary["datasets"][0]["message"]
    p.manual = {"s3": {"kind": "gate", "rule": "apply"}}
    summary = run_batch(p, [data], tmp_path / "out", workspace=False, progress=lambda m: None)
    assert summary["status"] == "finished"
    pooled = tmp_path / "out" / "pooled" / "nuclei gated.csv"
    from napari.components import ViewerModel

    v = ViewerModel()
    w = CytometryWidget(v)
    qtbot.addWidget(w)
    name = w.open_pooled(str(pooled))
    state = cy.state_of(v).root
    assert name == "pooled: nuclei gated" and state.source == name and state.layer_name is None
    assert sorted(state.table["dataset"].unique()) == ["e0", "e1", "e2"]
    assert "dataset" not in state.features() and "gate: bright" not in state.features()
    keys = state.object_keys()
    assert keys[0] == "dataset" and not state.table.duplicated(keys).any()  # objects stay apart across datasets
    # The batch's gate, drawn again here on all datasets at once, selects what each dataset's did.
    g = state.add_gate("bright again", "DAPI mean", "volume (µm³)", [[0.5, 0], [10, 0], [10, 1e6], [0.5, 1e6]])
    assert np.array_equal(state.mask("gate", g.id), state.table["gate: bright"].to_numpy(bool))


def test_a_cluster_batch_uploads_the_classifier(tmp_path, monkeypatch, session_model):
    """The model goes with the batch: the cluster's tasks find it in <batch>/models even
    where the protocol's path and the model library are not there."""
    from test_protocol_remote import drive, local_profile, wait_done
    from vtea_core.classification import model_hash

    from ibif_napari._cluster import LocalShell
    from ibif_napari.protocol import cluster as C
    from ibif_napari.protocol.datasets import open_datasets

    p = Protocol(
        name="classified",
        inputs={"DAPI": {"name": "DAPI", "emission_nm": 455.0, "tolerance_nm": 15, "position": 0}},
        steps=[{"id": "s1", "key": "segment.classic", "name": "nuclei", "params": {"min_size": 5},
                "inputs": {"image": "DAPI"}},
               {"id": "s2", "key": "measure", "name": "nuclei", "params": {}, "inputs": {"labels": "s1",
                                                                                       "channels": ["DAPI"]}},
               {"id": "s3", "key": "cytometry.classify", "name": "nuclei cytometry",
                "params": {"model": str(tmp_path / "gone" / session_model.name), "model_name": session_model.name,
                           "model_hash": model_hash(session_model), "name": "Kind",
                           "renames": {"embryo DAPI": "DAPI"}}, "inputs": {"table": "s2"}}],
        keep=["s3"])
    data = tmp_path / "data"
    data.mkdir()
    for n in range(2):
        write(data / f"e{n}.ome.tif", blobs(n + 50))
    profile = local_profile(tmp_path, "none")
    profile.setup += "\nunset IBIF_NAPARI_MODEL_DIRS\nexport IBIF_NAPARI_MODELS=" + str(tmp_path / "empty")
    monkeypatch.setenv("IBIF_NAPARI_MODEL_DIRS", str(session_model.parent))  # found here, by name and hash
    client = C.ProtocolBatchClient(profile, ssh=LocalShell(profile))
    datasets = [d for f in sorted(data.iterdir()) for d in open_datasets(f)]
    record, messages = drive(client.submit(p, datasets, local_out=str(tmp_path / "fetched"),
                                           records_path=tmp_path / "r.json"))
    assert any(str(m).startswith(f"Uploading the model {session_model.name}") for m in messages)
    assert (Path(record.remote_dir) / "models" / session_model.name / "card.json").exists()
    st, _ = wait_done(client, record)
    assert st["state"] == "done" and st["done"] == 2, client.progress(record)
    summary, _ = drive(client.fetch(record, records_path=tmp_path / "r.json"))
    assert summary["status"] == "finished"
    pooled = pd.read_csv(tmp_path / "fetched" / "pooled" / "nuclei cytometry.csv")
    assert "Kind class name" in pooled.columns and set(pooled["dataset"]) == {"e0", "e1"}
