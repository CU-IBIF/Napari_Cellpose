"""The remote-batch GUI (P5): Run on in the batch dialog (a server for the GPU steps, a Slurm
cluster or a workstation, with uploaded files or paths there), protocol batches in Batch jobs,
the cluster kind in Clusters, and Send to the GPU in the editor (RQ-BAT-05, 06, 08)."""
import json

import numpy as np
import pytest
import tifffile
from test_protocol_editor import _session
from test_protocol_remote import (  # noqa: F401  (fixtures)
    data,
    gpu_protocol,
    local_profile,
    same_results,
    server,
    standin,
    wait_done,
)

from ibif_napari.protocol import cluster as C
from ibif_napari.protocol.runner import run_batch


def test_the_cluster_kind_and_task_limit_are_saved(tmp_path, qtbot):
    from ibif_napari._cluster import ClusterProfile, load_profiles, save_profiles
    from ibif_napari._cluster_ui import ClustersDialog

    path = tmp_path / "clusters.json"
    save_profiles([ClusterProfile(name="ws", host="ws.lab", user="me", scheduler="none", array_limit=1)], path)
    d = ClustersDialog(path=path)
    qtbot.addWidget(d)
    assert d.fields["scheduler"].currentData() == "none" and d.fields["array_limit"].value() == 1
    d.fields["scheduler"].setCurrentIndex(d.fields["scheduler"].findData("slurm"))
    d.fields["array_limit"].setValue(8)
    d._save_current()
    p = load_profiles(path)[0]
    assert (p.scheduler, p.array_limit) == ("slurm", 8)
    assert "#SBATCH --array=0-4%8" in p.protocol_script("/w/pbatch-x", 5)


def test_gpu_steps_on_a_server_from_the_batch_dialog(tmp_path, qtbot, data, server, standin):
    url, token, _app = server
    v, _ = _session(tmp_path, qtbot)
    from ibif_napari._protocol_batch import SERVER, BatchDialog

    p = gpu_protocol()
    here = run_batch(p, [data], tmp_path / "here", progress=lambda m: None)
    d = BatchDialog(v, p, servers=[{"name": "facility", "url": url, "token": token}], clusters=[])
    qtbot.addWidget(d)
    texts = [d.where.itemText(i) for i in range(d.where.count())]
    assert texts == ["This computer", "This computer, GPU steps on the server facility"]
    d.set_where(SERVER)
    assert not d.data_mode.isVisible() and d.run_btn.text() == "Run"
    d.add_paths([data])
    d.out.setText(str(tmp_path / "there"))
    summary = d.run(background=False)
    assert summary["status"] == "finished"
    for name in ("e0", "e1", "e2"):
        same_results(tmp_path / "here" / name, tmp_path / "there" / name)
        report = json.loads((tmp_path / "there" / name / "report.json").read_text())
        assert [s["ran_on"] for s in report["steps"]] == ["facility", "this computer", "this computer"]
    assert here["status"] == "finished"


def _cluster_dialog(tmp_path, qtbot, scheduler="slurm"):
    from ibif_napari._cluster import LocalShell
    from ibif_napari._protocol_batch import BatchDialog

    v, _ = _session(tmp_path, qtbot)
    profile = local_profile(tmp_path, scheduler)
    records = tmp_path / "protocol-batches.json"
    d = BatchDialog(v, gpu_protocol(), servers=[], clusters=[profile], records_path=records)
    qtbot.addWidget(d)
    shell = LocalShell(profile)
    d._clients[profile.name] = C.ProtocolBatchClient(profile, ssh=shell)
    return v, d, profile, shell, records


def test_a_cluster_batch_from_the_dialog_followed_and_fetched_in_batch_jobs(tmp_path, qtbot, data, standin):
    from ibif_napari._batch_ui import BatchJobsDialog
    from ibif_napari._protocol_batch import CLUSTER, UPLOAD

    _v, d, profile, shell, records = _cluster_dialog(tmp_path, qtbot)
    assert d.where.itemText(1) == "local slurm (Slurm cluster): a batch job"
    d.set_where(CLUSTER, UPLOAD)
    assert d.run_btn.text() == "Submit batch job" and d.out_label.text() == "Fetch results to"
    assert not d.remote_row.isVisibleTo(d)
    d.add_paths([data])
    box = np.zeros((64, 64), np.uint8)
    box[8:48, 8:48] = 1
    folder = tmp_path / "regions"
    folder.mkdir()
    tifffile.imwrite(folder / "e1.tif", box)
    d.select(["e1"])
    assert d.from_file(str(folder))
    d.out.setText(str(tmp_path / "fetched"))
    assert d.run(background=False)
    rec = d.record
    assert rec is not None and "Submitted" in d.status.text() and rec.count == 3
    assert "Uploading e0.ome.tif" in d.log.toPlainText()
    assert (tmp_path / "work" / f"pbatch-{rec.id}" / "regions" / "e1.tif").exists()
    st, _ = wait_done(d._clients[profile.name], rec)
    assert st["state"] == "done"

    # Batch jobs lists it beside any Cellpose batches and fetches it to the chosen folder.
    jobs = BatchJobsDialog(prompts=None, records_path=tmp_path / "batches.json", clusters=[profile],
                           protocol_records_path=records,
                           clients={profile.name: shell_client(profile, shell),
                                    ("protocol", profile.name): C.ProtocolBatchClient(profile, ssh=shell)})
    qtbot.addWidget(jobs)
    assert jobs.table.item(0, 2).text() == "Protocol: gpu nuclei" and jobs.table.item(0, 3).text() == "3 datasets"
    qtbot.waitUntil(lambda: not jobs._busy, timeout=60000)
    assert jobs.statuses[rec.id]["state"] == "done"
    assert "done: 3/3" in jobs.table.item(0, 5).text()
    got = []
    jobs.on_protocol = lambda r, summary: got.append(summary)
    jobs.table.selectRow(0)
    jobs.fetch()
    qtbot.waitUntil(lambda: not jobs._busy, timeout=60000)
    assert got and got[0]["status"] == "finished", jobs.message.text()
    assert "3 of 3 datasets finished" in jobs.message.text() and str(tmp_path / "fetched") in jobs.message.text()
    assert (tmp_path / "fetched" / "pooled" / "nuclei.csv").exists()
    assert "(fetched)" in jobs.table.item(0, 5).text()
    # Remove: the batch folder there and the record go.
    jobs._remove(jobs.selected())
    qtbot.waitUntil(lambda: not jobs._busy, timeout=60000)
    assert not (tmp_path / "work" / f"pbatch-{rec.id}").exists() and C.load_records(records) == []
    assert jobs.table.rowCount() == 0


def shell_client(profile, shell):
    from ibif_napari._batch import BatchClient

    client = BatchClient.__new__(BatchClient)
    client.profile, client.ssh = profile, shell
    return client


def test_files_already_on_a_workstation_are_checked_there(tmp_path, qtbot, data, standin):
    from ibif_napari._protocol_batch import CLUSTER, ON_CLUSTER

    _v, d, profile, _shell, records = _cluster_dialog(tmp_path, qtbot, scheduler="none")
    assert d.where.itemText(1) == "local none (workstation over SSH): a batch job"
    d.add_paths([data / "e0.ome.tif"])
    d.set_where(CLUSTER, ON_CLUSTER)
    assert d.rows == [] and "Removed 1 datasets that are on this computer" in d.status.text()
    assert d.remote_row.isVisibleTo(d) and not d.add_buttons[0].isEnabled() and not d.draw_btn.isEnabled()
    d.remote_paths.setText(f"{data}")
    d.remote_pattern.setText("e[01]*")
    assert d.check_remote(background=False)
    assert [r["name"] for r in d.rows] == ["e0", "e1"] and all(r["ok"] for r in d.rows)
    assert isinstance(d.rows[0]["ds"], C.RemoteDataset) and d.draw(["e0"]) is None
    # A region from a file fits a dataset there (by its grid as the check described it).
    box = np.zeros((64, 64), np.uint8)
    box[0:20, 0:20] = 1
    tifffile.imwrite(tmp_path / "r.tif", box)
    d.select(["e0"])
    assert d.from_file(str(tmp_path / "r.tif"))
    assert d.run(background=False) and d.record.job_id.startswith("pid:")
    folder = tmp_path / "work" / f"pbatch-{d.record.id}"
    spec = json.loads((folder / "datasets.json").read_text())
    assert [e["path"] for e in spec["datasets"]] == [str(data / "e0.ome.tif"), str(data / "e1.ome.tif")]
    assert not any((folder / "data").iterdir()) and (folder / "regions" / "e0.tif").exists()
    st, _ = wait_done(d._clients[profile.name], d.record)
    assert st["state"] == "done" and set(st["datasets"].values()) == {"finished"}
    # A bad path: the check there says so.
    d.remote_paths.setText(str(tmp_path / "nothing-here"))
    assert d.check_remote(background=False)
    assert any(not r["ok"] for r in d.rows)


def test_the_editor_marks_steps_for_the_gpu(tmp_path, qtbot):
    from ibif_napari._protocol_editor import ProtocolEditor

    v, _ = _session(tmp_path, qtbot)
    w = ProtocolEditor(v)
    qtbot.addWidget(w)
    w.set_protocol(gpu_protocol())
    w.select_step("s1")
    gpu = w.editor("@gpu")
    assert gpu.isChecked()
    gpu.setChecked(False)
    assert "run_on" not in w.protocol.step("s1")
    gpu.setChecked(True)
    assert w.protocol.step("s1")["run_on"] == "gpu" and "[GPU]" in w.steps.currentItem().text()
    w.select_step("s2")
    with pytest.raises(KeyError):
        w.editor("@gpu")  # expanding objects runs where the batch runs
