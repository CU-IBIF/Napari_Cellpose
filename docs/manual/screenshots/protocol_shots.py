"""The user guide's pictures of the Protocol section (§12): the record, the protocol editor,
the batch dialog with a cluster, Batch jobs and a batch's pooled table in Cytometry.

Only the panels and dialogs are pictured (no image canvas), so this runs without a display:

    QT_QPA_PLATFORM=offscreen python protocol_shots.py ../../../src/ibif_napari/manual/images

The session is made on synthetic data: four small embryos (nuclei and membranes), the
nuclei segmented by threshold + watershed and measured, then gated, phenotyped and
classified in Cytometry. Nothing is sent anywhere: the cluster is a profile only, and the
Batch jobs dialog is given the status a running job would have.
"""
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "shots").resolve()
OUT.mkdir(parents=True, exist_ok=True)
WORK = Path(tempfile.mkdtemp(prefix="ibif-protocol-shots-"))
os.environ["IBIF_NAPARI_MODELS"] = str(WORK / "models")  # the classifier stays in this folder

import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])


def pump(seconds=0.2):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.02)


def wait(cond, timeout=120, what=""):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError(what)
        pump(0.1)


def snap(name, widget, size=None):
    if size:
        widget.resize(*size)
    widget.show()
    pump(0.5)
    img = widget.grab()
    img.save(str(OUT / f"{name}.png"))
    print("saved", name, img.width(), img.height(), flush=True)


def embryo(seed, size=96, n=14):
    """T C Z Y X: round nuclei of two sizes (channel 0), a membrane ring around each (channel 1)."""
    r = np.random.default_rng(seed)
    img = np.zeros((1, 2, 5, size, size), np.float32)
    yy, xx = np.mgrid[:size, :size]
    for k in range(n):
        cy, cx = r.integers(10, size - 10, 2)
        rad = 4.0 if k % 2 else 6.0
        d = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        img[0, 0, 1:4][:, d < rad] = r.uniform(0.5, 1.0)
        img[0, 1, 1:4][:, (d < rad + 3) & (d >= rad)] = 0.6
    img += r.normal(0, 0.04, img.shape).astype(np.float32)
    return np.clip(img * 1000 + 100, 0, 65535).astype(np.uint16)


DATA = WORK / "embryos"
DATA.mkdir()
for i in range(4):
    tifffile.imwrite(DATA / f"embryo{i + 1}.ome.tif", embryo(i + 7), ome=True, metadata={
        "axes": "TCZYX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5, "PhysicalSizeZ": 2.0,
        "Channel": {"Name": ["DAPI", "Membrane"], "EmissionWavelength": [455.0, 610.0]}})

# ---- the session: open, segment, measure ----------------------------------------------------------
from napari.components import ViewerModel  # noqa: E402

from ibif_napari import _cytometry as cy  # noqa: E402
from ibif_napari import _record  # noqa: E402
from ibif_napari._classic_widget import SCOPE_ALL, ClassicWidget  # noqa: E402
from ibif_napari._measure_widget import MeasureWidget  # noqa: E402
from ibif_napari._reader import napari_get_reader  # noqa: E402

viewer = ViewerModel()
_record.track(viewer)
first = str(DATA / "embryo1.ome.tif")
for ld in napari_get_reader(first)(first):
    viewer._add_layer_from_data(*ld)
classic = ClassicWidget(viewer)
classic.image.setCurrentText("embryo1 DAPI")
classic.min_size.setValue(5)
classic.scope.setCurrentText(SCOPE_ALL)
worker = classic.run()
wait(lambda: any("threshold" in layer.name for layer in viewer.layers), what="segmentation")
pump(0.5)
nuclei = next(layer for layer in viewer.layers if "threshold" in layer.name)
nuclei.name = "nuclei"
measure = MeasureWidget(viewer)
measure.check(objects=["nuclei"], channels=["embryo1 DAPI", "embryo1 Membrane"])
measure.measure()
wait(lambda: measure._worker is None, what="measurements")

# ---- Cytometry: a gate, a phenotype within it, a classifier ----------------------------------------
from ibif_napari._cyto_training import train_model  # noqa: E402
from ibif_napari._cytometry_widget import CytometryWidget  # noqa: E402

cw = CytometryWidget(viewer)
cw.use("nuclei", "nuclei")
state = cy.state_of(viewer).root
dapi, membrane = "embryo1 DAPI mean", "embryo1 Membrane mean"
lo = float(np.percentile(state.table[dapi], 30))
bright = state.add_gate("bright", dapi, "volume (µm³)", [[lo, 0], [1e5, 0], [1e5, 1e6], [lo, 1e6]])
state.add_phenotype("Bright", "`gate: bright`")
big = float(np.median(state.table["volume (µm³)"]))
labels = np.where(state.table["volume (µm³)"] > big, "large", "small").astype(object)
model = train_model(state, labels, ["volume (µm³)", dapi, membrane], seed=1)["model"].save(
    cy.model_library() / "nucleus size")
cy.apply_model(state, model, "Size", ("gate", bright.id))
state.phenotypes_from_classification("Size", {"large": "Large", "small": "Small"}, parent="Bright")

# ---- 18: the Record tab ------------------------------------------------------------------------
from ibif_napari._protocol_widget import ProtocolWidget  # noqa: E402

pw = ProtocolWidget(viewer)
pw.refresh()
pw.table.selectRow(next(r for r in range(pw.table.rowCount()) if "gate added" in pw.table.item(r, 2).text()))
snap("18_protocol_record", pw, (560, 720))

# ---- 19: the protocol editor, with the gate step chosen --------------------------------------------
protocol = pw.edit_protocol([nuclei])
pw.editor.protocol.name = "Nuclei, gated and sized"
pw.editor.name.setText(pw.editor.protocol.name)
ed = pw.editor
gate_row = next(i for i, s in enumerate(protocol.steps) if s["key"] == "cytometry.gate")
ed.steps.setCurrentRow(gate_row)
snap("19_protocol_editor", pw, (560, 900))

# ---- 20: Run batch…, on a Slurm cluster, one dataset with a drawn region ------------------------------
from ibif_napari._cluster import ClusterProfile  # noqa: E402
from ibif_napari._protocol_batch import BatchDialog  # noqa: E402
from ibif_napari.protocol.regions import Region  # noqa: E402

hpc = ClusterProfile(name="campus GPU cluster", host="login.cluster.example.edu", user="me", scheduler="slurm",
                     workdir="/scratch/me/ibif", gpus="1", array_limit=4)
dlg = BatchDialog(viewer, ed.protocol, servers=[], clusters=[hpc])
dlg.add_paths([DATA])
wait(lambda: len(dlg.rows) == 4, what="datasets checked")
box = np.zeros((96, 96), np.uint8)
box[10:80, 20:90] = 1
dlg.set_region(Region(box, "drawn on embryo3"), ["embryo3"])
dlg.where.setCurrentIndex(next(i for i in range(dlg.where.count()) if "cluster" in dlg.where.itemText(i)))
snap("20_protocol_batch", dlg, (760, 620))

# ---- 21: Batch jobs, a protocol batch running on the cluster -----------------------------------------
from ibif_napari._batch_ui import BatchJobsDialog  # noqa: E402
from ibif_napari.protocol import cluster as pcluster  # noqa: E402

records = WORK / "protocol-batches.json"
rec = pcluster.ProtocolBatchRecord(id="b7c2e1", cluster=hpc.name, remote_dir="/scratch/me/ibif/pbatch-b7c2e1",
                                   job_id="4810233", name=ed.protocol.name or "nuclei", count=4,
                                   submitted="2026-12-10T09:12:00",
                                   datasets=["embryo1", "embryo2", "embryo3", "embryo4"])
pcluster.update_record(rec, records)


class _Job:
    """The status a running array job has (no cluster is contacted)."""

    def status(self, record):
        return {"state": "running", "done": 2, "total": 4, "message": "embryo3: s4 Gate", "datasets": {
            "embryo1": "finished", "embryo2": "finished", "embryo3": "running", "embryo4": "waiting"}}

    def close(self):
        pass


jobs = BatchJobsDialog(clusters=[hpc], records_path=WORK / "batches.json", protocol_records_path=records,
                       clients={hpc.name: _Job(), ("protocol", hpc.name): _Job()})
wait(lambda: rec.id in jobs.statuses, what="status")
jobs.table.selectRow(0)
jobs.table.resizeColumnsToContents()
jobs.table.horizontalHeader().setStretchLastSection(True)
snap("21_protocol_batch_jobs", jobs, (900, 360))

# ---- 22: the batch's pooled table in Cytometry --------------------------------------------------------
from ibif_napari.protocol.runner import run_batch  # noqa: E402

summary = run_batch(ed.protocol, [DATA], WORK / "results", workspace=False, progress=lambda m: None)
pooled = next((WORK / "results" / "pooled").glob("*cytometry.csv"))
v2 = ViewerModel()
cw2 = CytometryWidget(v2)
cw2.open_pooled(str(pooled))
pool = cy.state_of(v2).root  # one gate over every dataset's objects, as after a batch
cut = float(np.median(pool.table["DAPI mean"]))
pool.add_gate("bright (all)", "DAPI mean", "volume (µm³)", [[cut, 0], [1e5, 0], [1e5, 1e6], [cut, 1e6]])
pool.add_phenotype("Bright, all embryos", "`gate: bright (all)`")
cw2.refresh()
snap("22_pooled_cytometry", cw2, (560, 760))
print("batch:", summary["status"], "; pooled:", pooled.name, flush=True)
