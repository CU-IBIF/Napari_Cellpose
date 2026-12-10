"""Real-data acceptance kit (P7): a batch compared with the session it was built in, and a
sample of the other datasets' objects to check by eye."""
import shutil

import numpy as np
import pandas as pd
import tifffile
from test_protocol import blobs, write
from test_protocol_cytometry import (  # noqa: F401  (a fixture)
    _cytometry_session,
    session_model,
)

from ibif_napari.protocol.runner import run_batch
from ibif_napari.vv import acceptance
from ibif_napari.vv.cli import main as vv_main


def test_a_batch_passes_against_its_session_and_a_changed_one_fails(tmp_path, qtbot, session_model):  # noqa: F811
    from ibif_napari._protocol_widget import ProtocolWidget
    from ibif_napari._workspace import save_workspace

    v, path, state = _cytometry_session(tmp_path, qtbot, session_model)
    ws, _ = save_workspace(v, tmp_path / "session")
    state.typed_table().to_csv(tmp_path / "export.csv", index=False)  # the workbench's Export…
    pw = ProtocolWidget(v)
    qtbot.addWidget(pw)
    protocol = pw.make_protocol([v.layers["nuclei"]])
    data = tmp_path / "data"
    data.mkdir()
    shutil.copy(path, data / "embryo.ome.tif")
    write(data / "embryo2.ome.tif", blobs(9))
    summary = run_batch(protocol, [data], tmp_path / "results", workspace=False, progress=lambda m: None)
    assert summary["status"] == "finished"

    code = vv_main(["acceptance", str(ws), str(tmp_path / "results"), "--built-on", "embryo",
                    "--cytometry", str(tmp_path / "export.csv"), "--sample", "3"])
    assert code == 0
    md = (tmp_path / "results" / "acceptance" / "acceptance.md").read_text()
    assert "**PASS**" in md and "| labels | nuclei |" in md and "| cytometry |" in md and "FAIL |" not in md
    sample = pd.read_csv(tmp_path / "results" / "acceptance" / "sample.csv")
    assert set(sample["dataset"]) == {"embryo2"} and set(sample["result"]) == {"nuclei"}
    assert sample.groupby("result").size().max() <= 3 and sample["correct (y/n)"].isna().all()

    # A batch that segmented differently (a CPU step) fails, and says where.
    labels = tifffile.imread(tmp_path / "results" / "embryo" / "nuclei.tif")
    labels[labels == labels.max()] = 0
    tifffile.imwrite(tmp_path / "results" / "embryo" / "nuclei.tif", labels)
    passed, out = acceptance.run(ws, tmp_path / "results", "embryo")
    md = (out / "acceptance.md").read_text()
    assert not passed and "**FAIL**" in md and "identical (CPU step) | FAIL" in md


def test_gpu_labels_pass_within_the_iou_limit(tmp_path):
    """Cellpose results may differ slightly between machines: a mean IoU ≥ 0.99 passes."""
    a = np.zeros((40, 40), np.uint16)
    a[5:25, 5:25] = 1
    b = a.copy()
    b[5, 5] = 0  # one pixel of 400
    (tmp_path / "ws.ibif" / "layers").mkdir(parents=True)
    tifffile.imwrite(tmp_path / "ws.ibif" / "layers" / "00 cp.tif", a)
    (tmp_path / "ws.ibif" / "workspace.json").write_text(
        '{"layers": [{"name": "cp", "type": "labels", "file": "layers/00 cp.tif"}], "measurements": {}}')
    (tmp_path / "res" / "d1").mkdir(parents=True)
    tifffile.imwrite(tmp_path / "res" / "d1" / "cp.tif", b)
    (tmp_path / "res" / "d1" / "report.json").write_text(
        '{"steps": [{"key": "segment.cellpose", "ran_on": "server x (GPU)", "outputs": [{"name": "cp", '
        '"kind": "labels"}]}], "outputs": [{"name": "cp", "kind": "labels"}]}')
    rows, _ = acceptance.compare_dataset(tmp_path / "ws.ibif", tmp_path / "res" / "d1")
    assert rows[0][3] is True and "segment.cellpose" in rows[0][4]
