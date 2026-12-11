"""V&V checks of protocols, the local and remote runners and regions per dataset
(VV-PROT-01, 02, 03, 04, 05, 07, 08, 09)."""
from __future__ import annotations

import json
import shutil

import numpy as np

from .checks import check

EMISSION = {"nuclei": 455.0, "cytoplasm": 520.0, "membrane": 610.0}


def _write_dataset(path, channels, spacing, names=None, emissions=None, seed=None):
    """An OME-TIFF of a scene's channels (Z Y X each, or T Z Y X), named and with emissions."""
    import tifffile

    keys = list(channels)
    names = names or keys
    emissions = emissions if emissions is not None else [EMISSION.get(k, 0.0) for k in keys]
    data = np.stack([np.asarray(channels[k]) for k in keys], axis=-4)  # ... C Z Y X
    if seed is not None:
        rng = np.random.default_rng(seed)
        data = np.clip(data.astype(np.float64) + rng.normal(0, 20, data.shape), 0, 65535).astype(np.uint16)
    axes = "TCZYX" if data.ndim == 5 else "CZYX"
    meta = {"axes": axes, "PhysicalSizeZ": spacing[0], "PhysicalSizeY": spacing[1], "PhysicalSizeX": spacing[2],
            "Channel": {"Name": list(names)}}
    if any(emissions):
        meta["Channel"]["EmissionWavelength"] = [float(e) for e in emissions]
    tifffile.imwrite(path, data, ome=True, metadata=meta)
    return path


def _protocol(nuclei="nuclei", membrane="membrane"):
    from ..protocol.format import Protocol

    return Protocol(
        name="V&V nuclei, bands, measurements",
        inputs={nuclei: {"name": nuclei, "emission_nm": EMISSION["nuclei"], "tolerance_nm": 15, "position": 0},
                membrane: {"name": membrane, "emission_nm": EMISSION["membrane"], "tolerance_nm": 15, "position": 2}},
        steps=[{"id": "s1", "key": "segment.classic", "name": "nuclei objects", "params": {"min_size": 30},
                "inputs": {"image": nuclei}},
               {"id": "s2", "key": "secondary.expand", "name": "expanded", "params": {"distance": 1.5},
                "inputs": {"objects": "s1"}},
               {"id": "s3", "key": "secondary.logic", "name": "band",
                "params": {"operator": "not", "numbering": "shared"}, "inputs": {"objects": "s2", "second": "s1"}},
               {"id": "s4", "key": "measure", "name": "nuclei objects", "params": {},
                "inputs": {"labels": "s1", "channels": [nuclei, membrane]}}],
        keep=["s1", "s3", "s4"])


def _by_hand(image, membrane, spacing):
    """The protocol's steps called one by one, without the runner (independent of it)."""
    from .. import steps

    ctx = steps.Context(spacing=tuple(spacing))
    nuc = steps.get("segment.classic").call({"image": image}, {"min_size": 30}, ctx)["labels"]
    exp = steps.get("secondary.expand").call({"objects": nuc}, {"distance": 1.5}, ctx)["labels"]
    band = steps.get("secondary.logic").call({"objects": exp, "second": nuc},
                                             {"operator": "not", "numbering": "shared"}, ctx)["labels"]
    table = steps.get("measure").call({"labels": nuc, "channels": {"nuclei": image, "membrane": membrane}},
                                      {}, ctx)["table"]
    return nuc, band, table


@check("VV-PROT-01")
def _replay(ctx, res):
    """An interactive session, turned into a protocol and replayed on the same data."""
    import tifffile
    from napari.components import ViewerModel

    from .. import _measure, _record, steps
    from .._processing import session
    from .._processing.pipeline import Pipeline
    from .._reader import napari_get_reader
    from ..protocol.datasets import open_datasets
    from ..protocol.make import make_protocol
    from ..protocol.runner import run_protocol

    sc = ctx.scene("timelapse_3d")
    sp = tuple(float(s) for s in sc.spec.spacing)
    folder = ctx.out / "protocol" / "replay"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    path = _write_dataset(folder / "timelapse.ome.tif", sc.acquired, sp)
    v = ViewerModel()
    tracker = _record.track(v)
    for ld in napari_get_reader(str(path))(str(path)):
        v._add_layer_from_data(*ld)
    nuc_in, cyto_in = v.layers["timelapse nuclei"], v.layers["timelapse cytoplasm"]

    # Processing, as the Processing section does it.
    pipe = Pipeline.from_dict({"steps": [{"key": "registration", "params": {"axis": "T (time points)"}}]})
    stack, index = session.stack_from_layers(v, [nuc_in, cyto_in])
    added = session.add_result_layers(v, [nuc_in, cyto_in], pipe.run(stack), index)
    processed = added[0]

    def as_panel(key, settings, inputs, name, like, blocks):
        """Run a step block by block and add its layer with its record, as the panels do."""
        step = steps.get(key)
        out = np.stack([step.call(b, settings, steps.Context(spacing=sp))["labels"] for b in blocks])
        rec = step.record(settings, inputs)
        return v.add_labels(out, name=name, scale=like.scale, translate=like.translate,
                            metadata={**like.metadata, "ibif_step": rec})

    T = processed.data.shape[0]
    nuclei = as_panel("segment.classic", {"min_size": 30}, {"image": processed.name}, "nuclei", processed,
                      [{"image": np.asarray(processed.data[t])} for t in range(T)])
    trial = as_panel("secondary.expand", {"distance": 4.0}, {"objects": nuclei.name}, "trial", nuclei,
                     [{"objects": nuclei.data[t]} for t in range(T)])
    v.layers.remove(trial)
    expanded = as_panel("secondary.expand", {"distance": 1.5}, {"objects": nuclei.name}, "expanded", nuclei,
                        [{"objects": nuclei.data[t]} for t in range(T)])
    band = as_panel("secondary.logic", {"operator": "not", "numbering": "shared"},
                    {"objects": expanded.name, "second": nuclei.name}, "band", nuclei,
                    [{"objects": expanded.data[t], "second": nuclei.data[t]} for t in range(T)])
    table = _measure.measure_layer(v, nuclei, [processed, added[1]])
    _measure.remember(v, {"nuclei": table})
    nuclei.name = "my nuclei"

    protocol = make_protocol(tracker.record.entries, [_record.layer_id(nuclei), _record.layer_id(band),
                                                      "table:nuclei"], name="replay")
    keys = [s["key"] for s in protocol.steps]
    res.check("the protocol has the steps that made the results, in order (the trial left out)",
              keys == ["processing", "segment.classic", "secondary.expand", "secondary.logic", "measure"], "is", True)
    protocol.save(folder / "replay.ibif-protocol.json")
    report = run_protocol(protocol, open_datasets(path)[0], folder / "out", workspace=False)
    res.check("the replay finished", report["status"] == "finished", "is", True)
    out = folder / "out"
    same_nuclei = (out / "my nuclei.tif").exists() and np.array_equal(tifffile.imread(out / "my nuclei.tif"),
                                                                       nuclei.data)
    same_band = (out / "band.tif").exists() and np.array_equal(tifffile.imread(out / "band.tif"), band.data)
    res.check("labels identical (CPU steps)", same_nuclei and same_band, "is", True)
    import pandas as pd

    mine = table.rename(columns=lambda c: c.replace("timelapse ", ""))
    theirs = pd.read_csv(out / "nuclei.csv") if (out / "nuclei.csv").exists() else None
    equal = (theirs is not None and list(theirs.columns) == list(mine.columns)
             and np.allclose(theirs.to_numpy(float), mine.to_numpy(float), rtol=1e-9, equal_nan=True))
    res.check("measurement table equal", equal, "is", True)
    res.notes.append("Cellpose is not part of this check; VV-PROT-02 checks that a GPU step gives the same "
                     "results wherever a batch runs it.")
    res.evidence.append(
        f"A session on timelapse_3d ({T} time points: registration, threshold + watershed, a trial expansion "
        f"removed again, expand, NOT, Measurements, a rename) was turned into a protocol of {len(keys)} steps; "
        f"replayed on the file by ibif-napari-run, it gave the nuclei and bands bit for bit and the same table.")


@check("VV-PROT-03")
def _format(ctx, res):
    from ..protocol.format import Protocol

    p = _protocol()
    text = p.to_json()
    again = Protocol.from_json(text)
    res.check("JSON round trip exact", again.to_json() == text and again.hash() == p.hash(), "is", True)
    cases = {
        "unknown step": (lambda d: d["steps"][1].update(key="secondary.explode"), "step s2"),
        "unknown setting": (lambda d: d["steps"][1]["params"].update(radius=3), "step s2"),
        "out-of-range value": (lambda d: d["steps"][0]["params"].update(min_size=-5), "step s1"),
        "unknown choice": (lambda d: d["steps"][2]["params"].update(operator="nand"), "step s3"),
        "input from a later step": (lambda d: d["steps"][1]["inputs"].update(objects="s3"), "step s2"),
        "unknown dataset input": (lambda d: d["steps"][3]["inputs"].update(channels=["GFP"]), "step s4"),
        "code in a step": (lambda d: d["steps"][2].update(code="__import__('os')"), "step s3"),
        "newer format version": (lambda d: d.update(version=99), "newer IBIF napari"),
    }
    refused = {}
    for what, (change, expect) in cases.items():
        d = json.loads(text)
        change(d)
        try:
            Protocol.from_dict(d)
            refused[what] = None
        except ValueError as e:
            refused[what] = str(e)
    named = all(m is not None and expect in m for (_, expect), m in zip(cases.values(), refused.values()))
    res.check("every wrong protocol refused", all(m is not None for m in refused.values()), "is", True)
    res.check("every refusal names the step (or the format)", named, "is", True)
    for what, m in refused.items():
        res.notes.append(f"{what}: {m}")
    res.evidence.append(f"A protocol of {len(p.steps)} steps saved and reopened identical (same JSON and hash); "
                        f"{len(cases)} kinds of wrong protocol were each refused with a message naming the step.")


def _variant_files(ctx, folder):
    sc = ctx.scene("cells_3d")
    sp = tuple(float(s) for s in sc.spec.spacing)
    a = sc.acquired
    files = {
        "same": (_write_dataset(folder / "same.ome.tif", a, sp), {"nuclei": "nuclei", "membrane": "membrane"}),
        "reordered": (_write_dataset(folder / "reordered.ome.tif", {k: a[k] for k in ("membrane", "cytoplasm", "nuclei")},
                                     sp), {"nuclei": "nuclei", "membrane": "membrane"}),
        "renamed": (_write_dataset(folder / "renamed.ome.tif", a, sp, names=["Hoechst", "GFP", "WGA"],
                                   emissions=[461.0, 520.0, 600.0]), {"nuclei": "Hoechst", "membrane": "WGA"}),
        "missing": (_write_dataset(folder / "missing.ome.tif", {k: a[k] for k in ("nuclei", "cytoplasm")}, sp),
                    {"nuclei": "nuclei", "membrane": None}),
        "anonymous": (_write_dataset(folder / "anonymous.ome.tif", a, sp, names=["C1", "C2", "C3"],
                                     emissions=[0.0, 0.0, 0.0]), {"nuclei": None, "membrane": None}),
    }
    return files, sp


@check("VV-PROT-04")
def _matching(ctx, res):
    from ..protocol.datasets import match_inputs, open_datasets
    from ..protocol.runner import run_batch

    folder = ctx.out / "protocol" / "matching"
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "data").mkdir(parents=True)
    files, _ = _variant_files(ctx, folder / "data")
    p = _protocol()
    right, lines = 0, []
    for name, (path, expected) in files.items():
        got = {k: (c.name if c is not None else None) for k, (c, _) in match_inputs(p, open_datasets(path)[0]).items()}
        right += got == expected
        lines.append(f"{name}: " + "; ".join(f"{k} → {how}" for k, (_, how) in
                                             match_inputs(p, open_datasets(path)[0]).items()))
    res.check("every match or mismatch as expected", right == len(files), "is", True)
    summary = run_batch(p, [folder / "data"], folder / "out", progress=lambda m: None, workspace=False)
    status = {d["dataset"]: d["status"] for d in summary["datasets"]}
    ran = {n for n, s in status.items() if s == "finished"}
    res.check("the matched datasets ran", ran == {"same", "reordered", "renamed"}, "is", True)
    res.check("nothing ran on a mismatched dataset",
              not (folder / "out" / "missing").exists() and not (folder / "out" / "anonymous").exists(), "is", True)
    res.notes += lines
    res.evidence.append("Five copies of cells_3d (as is, channels reordered, renamed with emissions, a channel "
                        "missing, renamed without emissions) were matched by name, by emission or not at all, "
                        "as expected; the batch ran on the three that matched and on neither of the others.")


@check("VV-PROT-05")
def _resume(ctx, res):
    import tifffile

    from ..protocol.datasets import open_datasets
    from ..protocol.runner import Cancelled, run_protocol

    folder = ctx.out / "protocol" / "resume"
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "data").mkdir(parents=True)
    files, _ = _variant_files(ctx, folder / "data")
    ds = open_datasets(files["same"][0])[0]
    p = _protocol()
    progress = []
    try:  # killed when the third step starts
        run_protocol(p, ds, folder / "killed", progress=progress.append,
                     cancelled=lambda: sum("s3" in m for m in progress) > 0)
        killed = False
    except Cancelled:
        killed = True
    report = run_protocol(p, ds, folder / "killed", progress=progress.append)
    reused = [s["id"] for s in report["steps"] if s.get("resumed")]
    run_protocol(p, ds, folder / "clean", resume=False)
    same = all(np.array_equal(tifffile.imread(folder / "killed" / f), tifffile.imread(folder / "clean" / f))
               for f in ("nuclei objects.tif", "band.tif"))
    import pandas as pd

    same_table = pd.read_csv(folder / "killed" / "nuclei objects.csv").equals(
        pd.read_csv(folder / "clean" / "nuclei objects.csv"))
    res.check("the run was stopped part-way", killed, "is", True)
    res.check("same outputs as an uninterrupted run", same and same_table and report["status"] == "finished",
              "is", True)
    res.check("no step run twice to completion", reused == ["s1", "s2"], "is", True)
    again = run_protocol(p, ds, folder / "killed")
    res.check("a finished dataset is skipped", again.get("resumed") == "already finished: skipped", "is", True)
    res.evidence.append("A run on cells_3d stopped as its third step started; run again it reused steps 1 and 2 "
                        "from the checkpoint, ran 3 and 4, and gave the same labels and table as a run never "
                        "stopped. Run a third time, the finished dataset was skipped.")


@check("VV-PROT-07")
def _batch(ctx, res):
    import pandas as pd
    import tifffile

    from ..protocol.runner import run_batch

    sc = ctx.scene("cells_3d")
    sp = tuple(float(s) for s in sc.spec.spacing)
    folder = ctx.out / "protocol" / "batch"
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "data").mkdir(parents=True)
    for i in range(5):  # five datasets: the scene shifted and with its own noise
        shifted = {k: np.roll(v, 6 * i, axis=-1) for k, v in sc.acquired.items()}
        _write_dataset(folder / "data" / f"embryo{i}.ome.tif", shifted, sp, seed=i)
    p = _protocol()
    summary = run_batch(p, [folder / "data"], folder / "out", progress=lambda m: None)
    res.check("every dataset finished", [d["status"] for d in summary["datasets"]] == ["finished"] * 5, "is", True)
    same, tables = True, []
    for i in range(5):
        raw = tifffile.imread(folder / "data" / f"embryo{i}.ome.tif")
        nuc, band, table = _by_hand(raw[0], raw[2], sp)
        out = folder / "out" / f"embryo{i}"
        same &= np.array_equal(tifffile.imread(out / "nuclei objects.tif"), nuc)
        same &= np.array_equal(tifffile.imread(out / "band.tif"), band)
        mine = pd.read_csv(out / "nuclei objects.csv")
        same &= list(mine.columns) == list(table.columns) and np.allclose(mine.to_numpy(float), table.to_numpy(float),
                                                                           rtol=1e-9, equal_nan=True)
        tables.append(mine.assign(dataset=f"embryo{i}"))
    res.check("each dataset equals its steps run by hand", same, "is", True)
    pooled = pd.read_csv(folder / "out" / "pooled" / "nuclei objects.csv")
    joined = pd.concat(tables, ignore_index=True)
    joined = joined[["dataset"] + [c for c in joined.columns if c != "dataset"]]
    res.check("the pooled table equals the datasets' tables joined", pooled.equals(joined), "is", True)
    res.evidence.append(f"A batch over 5 copies of cells_3d (shifted, each with its own noise) gave, for each, "
                        f"the same nuclei, bands and table as calling the steps by hand, and a pooled table of "
                        f"{len(pooled)} rows equal to the five tables joined with a dataset column.")


@check("VV-PROT-08")
def _regions(ctx, res):
    """A batch with regions per dataset against the Segmentation tab's own region handling."""
    import tifffile
    from napari.components import ViewerModel

    from .. import steps
    from .._region import painted_mask, region_crop
    from ..protocol import regions as R
    from ..protocol.datasets import open_datasets
    from ..protocol.format import Protocol
    from ..protocol.runner import run_batch

    sc = ctx.scene("cells_3d")
    sp = tuple(float(s) for s in sc.spec.spacing)
    folder = ctx.out / "protocol" / "regions"
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "data").mkdir(parents=True)
    kinds = ("drawn", "layer", "file", "whole")
    tiled = {k: np.tile(np.asarray(a), (1, 2, 2)) for k, a in sc.acquired.items()}  # 2 x 2 copies: more objects
    for i, kind in enumerate(kinds):
        _write_dataset(folder / "data" / f"{kind}.ome.tif", tiled, sp, seed=10 + i)
    datasets = {d.name: d for k in kinds for d in open_datasets(folder / "data" / f"{k}.ome.tif")}
    p = Protocol(name="V&V regions", inputs={"nuclei": {"name": "nuclei", "position": 0}},
                 steps=[{"id": "s1", "key": "segment.classic", "name": "nuclei objects", "params": {"min_size": 30},
                         "inputs": {"image": "nuclei"}}],
                 manual={"s1": {"kind": "region", "rule": "per dataset", "drop_outside": True}})
    zyx = tiled["nuclei"].shape
    v = ViewerModel()
    v.add_image(tiled["nuclei"], scale=sp, name="nuclei")
    # Drawn: a region painted on the image (not a rectangle, so objects mostly outside are dropped).
    drawn = v.add_labels(np.zeros(zyx, np.uint8), scale=sp, name="drawn", metadata={"ibif_region": True})
    yy, xx = np.mgrid[:zyx[1], :zyx[2]]
    disc = (yy - zyx[1] * 0.45) ** 2 + (xx - zyx[2] * 0.55) ** 2 < (min(zyx[1:]) * 0.3) ** 2
    drawn.data[:] = disc
    # From a layer: a Shapes rectangle in µm (its bounding box, as in the tab).
    h, w = zyx[1] * sp[1], zyx[2] * sp[2]
    box = v.add_shapes([np.array([[h * 0.1, w * 0.2], [h * 0.1, w * 0.7], [h * 0.6, w * 0.7], [h * 0.6, w * 0.2]])],
                       shape_type="polygon", name="box")
    # From a file: a region TIFF (a painted 2D outline), read back as a labels layer in the tab.
    outline = np.zeros(zyx[1:], np.uint8)
    outline[zyx[1] // 3: zyx[1] - 4, 4: zyx[2] // 2] = 1
    outline[zyx[1] // 3: zyx[1] // 2, 4: zyx[2] // 4] = 0
    (folder / "region files").mkdir()
    tifffile.imwrite(folder / "region files" / "file.tif", outline)
    from_file = v.add_labels(tifffile.imread(folder / "region files" / "file.tif"), scale=sp[1:], name="file",
                             metadata={"ibif_region": True})
    given = {"drawn": R.from_layer(drawn, datasets["drawn"], source="drawn on drawn"),
             "layer": R.from_layer(box, datasets["layer"], source="layer box"),
             "file": R.from_file(R.find_file(folder / "region files", "file"), datasets["file"])}
    summary = run_batch(p, [folder / "data"], folder / "out", regions=given, workspace=False, progress=lambda m: None)
    res.check("every dataset finished", [d["status"] for d in summary["datasets"]] == ["finished"] * 4, "is", True)

    def by_tab(raw, layer):
        """What the Segmentation tab makes with this region layer (crop, drop outside), in place."""
        img = v.layers["nuclei"]
        img.data = raw
        crop = region_crop(img, "ZYX", layer)
        mask = painted_mask(img, layer, crop) if layer is not None and layer._type_string == "labels" else None
        cut = tuple(slice(*crop[a]) if a in crop else slice(None) for a in "ZYX")
        labels = steps.get("segment.classic").call({"image": raw[cut], "mask": mask}, {"min_size": 30},
                                                   steps.Context(spacing=sp))["labels"]
        full = np.zeros(raw.shape, labels.dtype)
        full[cut] = labels
        return full, labels

    layers = {"drawn": drawn, "layer": box, "file": from_file, "whole": None}
    rows = {}
    for kind in kinds:
        raw = tifffile.imread(folder / "data" / f"{kind}.ome.tif")[0]
        tab, cropped = by_tab(raw, layers[kind])
        batch = tifffile.imread(folder / "out" / kind / "nuclei objects.tif")
        rows[kind] = (np.array_equal(batch, tab), int(len(np.unique(cropped[cropped > 0]))),
                      int(len(np.unique(batch[batch > 0]))))
    res.check("a drawn region equals the tab's", rows["drawn"][0], "is", True)
    res.check("a region from a layer equals the tab's", rows["layer"][0], "is", True)
    res.check("a region file equals the tab's", rows["file"][0], "is", True)
    res.check("whole image equals no region", rows["whole"][0], "is", True)
    stored = sorted(f.name for f in (folder / "out" / "regions").iterdir())
    reports = {d["dataset"]: d.get("region") or {} for d in summary["datasets"]}
    recorded = all(reports[k].get("fingerprint") == given[k].fingerprint() and reports[k].get("file") == f"regions/{k}.tif"
                   for k in given) and reports["whole"] == {"source": "whole image"}
    res.check("regions stored with the batch, source and fingerprint reported",
              stored == ["drawn.tif", "file.tif", "layer.tif"] and recorded, "is", True)
    res.metrics = {k: {"identical": bool(r[0]), "objects (tab)": r[1], "objects (batch)": r[2]} for k, r in rows.items()}
    res.evidence.append(
        "Four copies of cells_3d tiled 2 x 2 (each with its own noise) in one batch: a painted region (a disc on every plane), "
        "a Shapes rectangle in µm, a region TIFF, and the whole image. Each gave, bit for bit, what the "
        "Segmentation tab's region handling (bounding-box crop, objects mostly outside a painted area dropped) "
        "gives with the same region: " + ", ".join(f"{k} {r[2]} objects" for k, r in rows.items()) + ".")


STANDIN = "ibif_napari.vv.standin_cellpose"


def _gpu_protocol(spacing):
    """VV-PROT-07's protocol with Cellpose (played by the stand-in) for the nuclei, marked for the GPU."""
    p = _protocol()
    p.name = "V&V GPU nuclei, bands, measurements"
    p.steps[0] = {"id": "s1", "key": "segment.cellpose", "name": "nuclei objects", "run_on": "gpu",
                  "params": {"model": "standin", "min_size": 30, "anisotropy": spacing[0] / spacing[-1]},
                  "inputs": {"image": "nuclei"}}
    return p


def _same_outputs(a, b, names):
    import pandas as pd
    import tifffile

    for name in names:
        fa, fb = a / name, b / name
        if not (fa.exists() and fb.exists()):
            return False
        if name.endswith(".tif"):
            if not np.array_equal(tifffile.imread(fa), tifffile.imread(fb)):
                return False
        else:
            ta, tb = pd.read_csv(fa), pd.read_csv(fb)
            if list(ta.columns) != list(tb.columns) or not np.allclose(
                    ta.to_numpy(float), tb.to_numpy(float), rtol=1e-9, equal_nan=True):
                return False
    return True


@check("VV-PROT-02")
def _everywhere(ctx, res):
    """One protocol, the same datasets and region: the editor's runner, the command line, a
    facility server for the GPU step, and a Slurm array job (a stand-in Slurm on this computer)."""
    import os
    import shlex
    import stat
    import subprocess
    import sys
    import threading
    import time
    from importlib.resources import files
    from pathlib import Path

    from .._cluster import ClusterProfile, LocalShell, bash_path
    from .._remote import RemoteProcess
    from .._server import CellposeServer, Users, make_http_server
    from ..protocol import cluster as C
    from ..protocol.datasets import open_datasets
    from ..protocol.regions import Region
    from ..protocol.runner import CELLPOSE_BACKEND, run_batch, run_protocol

    sc = ctx.scene("cells_3d")
    sp = tuple(float(s) for s in sc.spec.spacing)
    folder = ctx.out / "protocol" / "everywhere"
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "data").mkdir(parents=True)
    names = ["embryo0", "embryo1", "embryo2"]
    for i, name in enumerate(names):
        shifted = {k: np.roll(v, 8 * i, axis=-1) for k, v in sc.acquired.items()}
        _write_dataset(folder / "data" / f"{name}.ome.tif", shifted, sp, seed=10 + i)
    p = _gpu_protocol(sp)
    p.save(folder / "protocol.ibif-protocol.json")
    shape = np.asarray(sc.acquired["nuclei"]).shape
    box = np.zeros(shape[-2:], np.uint8)
    box[shape[-2] // 8: shape[-2] * 5 // 8, shape[-1] // 8: shape[-1] * 5 // 8] = 1
    region = Region(box, "drawn on embryo1")
    regions = {"embryo1": region}
    outputs = ["nuclei objects.tif", "band.tif", "nuclei objects.csv"]
    ways = {}

    old = os.environ.get(CELLPOSE_BACKEND)
    os.environ[CELLPOSE_BACKEND] = STANDIN
    httpd = app = None
    try:
        # 1. The editor: Test here runs the runner on one dataset at a time, in napari's process.
        for name in names:
            ds = open_datasets(folder / "data" / f"{name}.ome.tif")[0]
            run_protocol(p, ds, folder / "editor" / name, workspace=False, region=regions.get(name))
        ways["editor"] = folder / "editor"
        # 2. The command line, in its own process, with the region as a file.
        (folder / "regions").mkdir()
        import tifffile

        tifffile.imwrite(folder / "regions" / "embryo1.tif", box)
        env = {**os.environ, CELLPOSE_BACKEND: STANDIN}
        r = subprocess.run([sys.executable, "-m", "ibif_napari.protocol.runner", str(folder / "protocol.ibif-protocol.json"),
                            str(folder / "data"), "--out", str(folder / "cli"), "--regions", str(folder / "regions"),
                            "--no-workspace"], capture_output=True, text=True, env=env, timeout=1800)
        res.check("the command line finished", r.returncode == 0, "is", True)
        ways["command line"] = folder / "cli"
        # 3. A facility server (in-process) runs the GPU step; the rest runs here.
        users = Users(folder / "server-users.json")
        token = users.add("vv")
        app = CellposeServer(users, backend=STANDIN, gpu=False, model_names=lambda: ["standin"],
                             prepare=lambda name: iter(()))
        httpd = make_http_server(app, "127.0.0.1", 0)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        remote = RemoteProcess(f"http://127.0.0.1:{httpd.server_address[1]}", token, name="V&V server")
        summary = run_batch(p, [folder / "data"], folder / "server", regions=regions, workspace=False,
                            backends={"server": remote}, progress=lambda m: None)
        ran = [s["ran_on"] for s in json.loads((folder / "server" / "embryo0" / "report.json").read_text())["steps"]]
        res.check("the server ran the GPU step and only it",
                  summary["status"] == "finished" and ran == ["V&V server"] + ["this computer"] * 3, "is", True)
        ways["server"] = folder / "server"
        # 4. A Slurm array job: one task per dataset, files and region uploaded, fetched back.
        slurm = folder / "fake_slurm"
        slurm.mkdir()
        for f in files("ibif_napari.vv").joinpath("fake_slurm").iterdir():
            (slurm / f.name).write_bytes(f.read_bytes())
            (slurm / f.name).chmod(stat.S_IRWXU)
        # Paths go to bash absolute and with forward slashes (on Windows bash would drop the
        # backslashes), and PATH entries in bash's own form (/c/Users: the colon splits PATH).
        here = folder.resolve()
        profile = ClusterProfile(
            name="V&V Slurm", host="localhost", user="vv", workdir=shlex.quote((here / "cluster").as_posix()),
            gpus="1", array_limit=2,
            setup=f"export PATH={shlex.quote(bash_path(slurm.resolve()))}:$PATH\n"
                  f"export FAKE_SLURM_DIR={shlex.quote((here / 'slurm-state').as_posix())}\n"
                  f"export {CELLPOSE_BACKEND}={STANDIN}",
            activate=f"export PATH={shlex.quote(bash_path(Path(os.path.abspath(sys.executable)).parent))}:$PATH")
        client = C.ProtocolBatchClient(profile, ssh=LocalShell(profile))
        datasets = [open_datasets(folder / "data" / f"{n}.ome.tif")[0] for n in names]
        gen = client.submit(p, datasets, regions=regions, workspace=False, local_out=str(folder / "slurm"),
                            records_path=folder / "records.json")
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            record = stop.value
        script = (Path(record.remote_dir) / "run.sh").read_text()
        res.check("one Slurm array task per dataset", f"#SBATCH --array=0-{len(names) - 1}%2" in script, "is", True)
        res.check("the region was uploaded with the batch",
                  (Path(record.remote_dir) / "regions" / "embryo1.tif").exists(), "is", True)
        end = time.monotonic() + 1800
        while (st := client.status(record))["state"] not in ("done", "stopped") and time.monotonic() < end:
            time.sleep(1)
        gen = client.fetch(record, records_path=folder / "records.json")
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            fetched = stop.value
        res.check("the cluster batch finished and was fetched",
                  st["state"] == "done" and fetched["status"] == "finished", "is", True)
        ways["Slurm array"] = folder / "slurm"
    finally:
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if app is not None:
            app.close()
        if old is None:
            os.environ.pop(CELLPOSE_BACKEND, None)
        else:
            os.environ[CELLPOSE_BACKEND] = old

    base = ways["editor"]
    rows = []
    for way, out in ways.items():
        same = all(_same_outputs(base / n, out / n, outputs) for n in names)
        rows.append({"way": way, "datasets": len(names), "same outputs as the editor": same})
        if way != "editor":
            res.check(f"{way}: labels and tables identical to the editor's", same, "is", True)
    import pandas as pd

    res.tables["ways"] = pd.DataFrame(rows)
    reports = {w: json.loads((o / "embryo1" / "report.json").read_text()) for w, o in ways.items()}
    res.check("the region applied everywhere", all((r.get("region") or {}).get("fingerprint") == region.fingerprint()
                                                  for r in reports.values()), "is", True)
    res.notes.append("Cellpose is played by a stand-in with Cellpose's interface and the Threshold + watershed "
                     "segmentation behind it, so every way can be compared exactly without Cellpose's weights or a "
                     "GPU: the check is that a GPU step is sent, run and brought back the same wherever the batch "
                     "runs, not Cellpose itself. Slurm is a stand-in on this computer (sbatch --array, squeue, "
                     "scancel) reached through a local shell in place of SSH; the SSH path is covered by the tests.")
    res.evidence.append(
        f"One protocol (Cellpose marked for the GPU, expand, NOT, Measurements) on {len(names)} copies of cells_3d, "
        f"one with a drawn region, was run by the editor's runner, by ibif-napari-run in its own process, with the "
        f"Cellpose step on an in-process facility server, and as a Slurm array job of {len(names)} tasks with the "
        f"files and region uploaded and the results fetched back: all gave the same labels and tables.")


@check("VV-PROT-09")
def _cytometry(ctx, res):
    """Gates, a phenotype and a trained classifier: in a batch against the Cytometry workbench
    on each dataset's own table."""
    import pandas as pd
    import tifffile

    from .._cyto_training import train_model
    from .._cytometry import Cytometry, apply_model
    from ..protocol.runner import run_batch

    sc = ctx.scene("cells_3d")
    sp = tuple(float(s) for s in sc.spec.spacing)
    folder = ctx.out / "protocol" / "cytometry"
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "data").mkdir(parents=True)
    tiled = {k: np.tile(np.asarray(a), (1, 3, 3)) for k, a in sc.acquired.items()}  # 3 x 3 copies: more objects
    for i in range(3):
        shifted = {k: np.roll(v, 5 * i, axis=-1) for k, v in tiled.items()}
        _write_dataset(folder / "data" / f"embryo{i}.ome.tif", shifted, sp, seed=20 + i)
    tables = []
    for i in range(3):
        raw = tifffile.imread(folder / "data" / f"embryo{i}.ome.tif")
        tables.append(_by_hand(raw[0], raw[2], sp)[2])

    # Worked out on the first dataset, as in the workbench: a gate, a phenotype, a classifier.
    first = tables[0]
    lo, big = float(np.median(first["nuclei mean"])), float(np.median(first["volume (µm³)"]))
    vertices = [[lo, 0.0], [1e6, 0.0], [1e6, 1e9], [lo, 1e9]]
    features = ["volume (µm³)", "nuclei mean", "membrane mean"]
    c = Cytometry(None)
    c.set_table("nuclei objects", first, None)
    labels = np.where(first["volume (µm³)"] > big, "big", "small").astype(object)
    labels[::4] = None  # not every object labelled, as when drawn by hand
    model = train_model(c, labels, features, seed=4)["model"].save(folder / "models" / "nucleus size")
    from vtea_core.classification import model_hash

    def workbench(table):
        w = Cytometry(None)
        w.set_table("nuclei objects", table, None)
        gate = w.add_gate("bright", "nuclei mean", "volume (µm³)", vertices)
        w.add_phenotype("Bright", "`gate: bright`")
        apply_model(w, model, "Size", ("gate", gate.id))
        return w.typed_table()

    analysis = {"actions": [{"do": "gate", "name": "bright", "x": "nuclei mean", "y": "volume (µm³)",
                             "vertices": vertices, "within": None},
                            {"do": "phenotype", "name": "Bright", "rule": "`gate: bright`", "parent": None}]}
    p = _protocol()
    p.steps += [{"id": "s5", "key": "cytometry.gate", "name": "nuclei gated", "params": {"analysis": analysis},
                 "inputs": {"table": "s4"}},
                {"id": "s6", "key": "cytometry.classify", "name": "nuclei cytometry",
                 "params": {"model": str(model), "model_hash": model_hash(model), "name": "Size",
                            "population": "`gate: bright`"}, "inputs": {"table": "s5"}}]
    p.keep = ["s1", "s6"]
    summary = run_batch(p, [folder / "data"], folder / "out", workspace=False, progress=lambda m: None)
    res.check("every dataset finished", [d["status"] for d in summary["datasets"]] == ["finished"] * 3, "is", True)
    columns = ["gate: bright", "phenotype", "Size class", "Size confidence"]
    rows, pooled_ref, classes = {}, [], []
    for i, table in enumerate(tables):
        ref = workbench(table)
        mine = pd.read_csv(folder / "out" / f"embryo{i}" / "nuclei cytometry.csv")
        same = len(mine) == len(ref)
        for col in columns:
            a, b = ref[col].to_numpy(), mine[col].to_numpy()
            if col == "Size confidence":
                same &= bool(np.allclose(a.astype(float), b.astype(float), rtol=1e-9, equal_nan=True))
            else:
                same &= bool((pd.Series(a).fillna("").astype(str).to_numpy()
                              == pd.Series(b).fillna("").astype(str).to_numpy()).all())
        rows[f"embryo{i}"] = {"identical": same, "objects": int(len(mine)), "gated": int(mine["gate: bright"].sum()),
                              "classified": int((mine["Size class"] > 0).sum())}
        pooled_ref.append(mine.assign(dataset=f"embryo{i}"))
        classes += [n for n in mine["Size class name"].dropna() if n]
    res.check("gate and phenotype columns equal the workbench's", all(r["identical"] for r in rows.values()), "is", True)
    res.check("classes equal the Classification tab's on the gated objects",
              all(r["classified"] == r["gated"] for r in rows.values()), "is", True)
    pooled = pd.read_csv(folder / "out" / "pooled" / "nuclei cytometry.csv")
    joined = pd.concat(pooled_ref, ignore_index=True)
    res.check("the pooled table holds every dataset's classified objects",
              len(pooled) == len(joined) and list(pooled["dataset"]) == list(joined["dataset"])
              and (pooled["Size class"].to_numpy() == joined["Size class"].to_numpy()).all(), "is", True)
    res.metrics = rows
    gated = ", ".join(f"{k} {r['gated']}/{r['objects']} gated" for k, r in rows.items())
    res.evidence.append(
        "Three copies of cells_3d tiled 3 x 3 (shifted, each with its own noise). A gate, a phenotype and a classifier "
        "trained on the first dataset's table were applied by the batch's cytometry.gate and cytometry.classify "
        "steps and, separately, by the Cytometry workbench and Classification tab code on each dataset's own "
        f"table: {gated}, classes "
        f"{sorted(set(classes))}; gate, phenotype, class and confidence columns identical.")
