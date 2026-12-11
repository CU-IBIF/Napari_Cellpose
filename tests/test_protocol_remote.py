"""Remote protocol batches (P5): GPU steps on a facility server, Slurm array batches and a
workstation over SSH, with uploaded files or paths on the cluster (RQ-BAT-05, 06, 08)."""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import tifffile
from test_protocol import blobs, write

from ibif_napari.protocol import cluster as C
from ibif_napari.protocol.datasets import open_datasets
from ibif_napari.protocol.format import Protocol
from ibif_napari.protocol.regions import Region
from ibif_napari.protocol.runner import main, run_batch, run_protocol

STANDIN = "ibif_napari.vv.standin_cellpose"


def gpu_protocol():
    """Cellpose (played by the stand-in) on the nuclei, marked for the GPU, then CPU steps."""
    return Protocol(
        name="gpu nuclei",
        inputs={"DAPI": {"name": "DAPI", "emission_nm": 455.0, "tolerance_nm": 15, "position": 0},
                "Membrane": {"name": "Membrane", "emission_nm": 610.0, "tolerance_nm": 15, "position": 1}},
        steps=[{"id": "s1", "key": "segment.cellpose", "name": "nuclei", "run_on": "gpu",
                "params": {"model": "standin", "min_size": 5, "anisotropy": 4.0}, "inputs": {"image": "DAPI"}},
               {"id": "s2", "key": "secondary.expand", "name": "cells", "params": {"distance": 1.0},
                "inputs": {"objects": "s1"}},
               {"id": "s3", "key": "measure", "name": "nuclei", "params": {},
                "inputs": {"labels": "s1", "channels": ["DAPI", "Membrane"]}}],
        keep=["s1", "s2", "s3"])


@pytest.fixture
def data(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    for n in range(3):
        write(folder / f"e{n}.ome.tif", blobs(n + 30))
    return folder


@pytest.fixture
def standin(monkeypatch):
    monkeypatch.setenv("IBIF_NAPARI_CELLPOSE_BACKEND", STANDIN)


def same_results(a, b, names=("nuclei.tif", "cells.tif", "nuclei.csv")):
    import pandas as pd

    for name in names:
        if name.endswith(".tif"):
            assert np.array_equal(tifffile.imread(Path(a) / name), tifffile.imread(Path(b) / name)), name
        else:
            pd.testing.assert_frame_equal(pd.read_csv(Path(a) / name), pd.read_csv(Path(b) / name))


# ---- GPU steps on a facility server (RQ-BAT-05) -------------------------------------------------

@pytest.fixture
def server(tmp_path):
    from ibif_napari._server import CellposeServer, Users, make_http_server

    users = Users(tmp_path / "users.json")
    token = users.add("alice")
    app = CellposeServer(users, backend=STANDIN, gpu=False, model_names=lambda: ["standin"],
                         prepare=lambda name: iter(()))
    httpd = make_http_server(app, "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", token, app
    httpd.shutdown()
    httpd.server_close()
    app.close()


def test_gpu_steps_go_to_the_server_and_give_the_same_results(tmp_path, data, server, standin, monkeypatch):
    from ibif_napari._remote import RemoteProcess

    url, token, app = server
    p = gpu_protocol()
    ds = open_datasets(data / "e0.ome.tif")[0]
    here = run_protocol(p, ds, tmp_path / "here", workspace=False)
    remote = RemoteProcess(url, token, name="facility-gpu")
    there = run_protocol(p, ds, tmp_path / "there", workspace=False, backends={"server": remote})
    assert here["status"] == there["status"] == "finished"
    assert [s["ran_on"] for s in here["steps"]] == ["this computer"] * 3
    assert [s["ran_on"] for s in there["steps"]] == ["facility-gpu", "this computer", "this computer"]
    same_results(tmp_path / "here", tmp_path / "there")
    record = json.loads((tmp_path / "there" / "record.json").read_text())
    assert next(e for e in record["entries"] if e["step"] == "segment.cellpose")["ran_on"] == "facility-gpu"
    # A step not marked for the GPU stays here, even with a server.
    p.steps[0].pop("run_on")
    local = run_protocol(p, ds, tmp_path / "local", workspace=False, backends={"server": remote})
    assert local["steps"][0]["ran_on"] == "this computer"
    # From the command line: --server with a URL and the token in the environment.
    p.steps[0]["run_on"] = "gpu"
    p.save(tmp_path / "p.ibif-protocol.json")
    monkeypatch.setenv("IBIF_NAPARI_SERVER_TOKEN", token)
    code = main([str(tmp_path / "p.ibif-protocol.json"), str(data), "--out", str(tmp_path / "cli"),
                 "--server", url, "--no-workspace"])
    assert code == 0
    same_results(tmp_path / "here", tmp_path / "cli" / "e0")
    report = json.loads((tmp_path / "cli" / "e0" / "report.json").read_text())
    assert report["steps"][0]["ran_on"] == url
    monkeypatch.delenv("IBIF_NAPARI_SERVER_TOKEN")
    assert main([str(tmp_path / "p.ibif-protocol.json"), str(data), "--server", "nowhere"]) == 2


def test_check_as_json_describes_the_datasets(data, capsys, tmp_path):
    gpu_protocol().save(tmp_path / "p.ibif-protocol.json")
    assert main([str(tmp_path / "p.ibif-protocol.json"), str(data), "--check", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)["datasets"]
    assert [r["name"] for r in rows] == ["e0", "e1", "e2"] and all(r["ok"] for r in rows)
    assert rows[0]["axes"] == "TZYX" and rows[0]["shape"] == [2, 5, 64, 64] and rows[0]["scale"][-1] == 0.5
    ds = C.remote_dataset(rows[1])
    from ibif_napari.protocol import regions as R

    assert R.grid(ds) == ((5, 64, 64), (2.0, 0.5, 0.5)) and ds.path.endswith("e1.ome.tif")


# ---- cluster batches (RQ-BAT-06) ----------------------------------------------------------------

def local_profile(tmp_path, scheduler="slurm"):
    """A profile run on this computer through `LocalShell` and the stand-in Slurm."""
    from _ssh_helpers import FAKE_SLURM

    from ibif_napari._cluster import ClusterProfile

    setup = "\n".join([f"export PATH={FAKE_SLURM}:$PATH", f"export FAKE_SLURM_DIR={tmp_path / 'slurm'}",
                       f"export IBIF_NAPARI_CELLPOSE_BACKEND={STANDIN}"])
    return ClusterProfile(name=f"local {scheduler}", host="localhost", user="me", setup=setup,
                          workdir=str(tmp_path / "work"), activate=f"source {Path(sys.executable).parent}/activate",
                          gpus="1", scheduler=scheduler, array_limit=2)


def drive(gen):
    messages = []
    try:
        while True:
            messages.append(next(gen))
    except StopIteration as stop:
        return stop.value, messages


def wait_done(client, record, timeout=180):
    end = time.monotonic() + timeout
    seen = []
    while time.monotonic() < end:
        st = client.status(record)
        seen.append(st["state"])
        if st["state"] in ("done", "stopped"):
            return st, seen
        time.sleep(0.5)
    raise TimeoutError(seen)


def test_status_while_a_batch_runs_and_after_it_stopped(tmp_path):
    """Status from the progress files and whether the job is still there (no timing involved)."""
    import subprocess

    from ibif_napari._cluster import LocalShell

    profile = local_profile(tmp_path, "none")
    client = C.ProtocolBatchClient(profile, ssh=LocalShell(profile))
    folder = tmp_path / "work" / "pbatch-x"
    (folder / "progress").mkdir(parents=True)
    job = subprocess.Popen(["sleep", "60"])
    try:
        record = C.ProtocolBatchRecord(id="x", cluster=profile.name, remote_dir=str(folder), job_id=f"pid:{job.pid}",
                                       name="p", count=3, submitted="2026-12-10T10:00:00", datasets=["a", "b", "c"],
                                       scheduler="none")
        st = client.status(record)
        assert st["state"] == "running" and st["done"] == 0
        C._write_json(folder / "progress" / "00000.json", {"dataset": "a", "state": "finished", "message": "done"})
        C._write_json(folder / "progress" / "00001.json", {"dataset": "b", "state": "running", "message": "s2 Expand"})
        st = client.status(record)
        assert (st["state"], st["done"], st["message"]) == ("running", 1, "b: s2 Expand")
        assert st["datasets"] == {"a": "finished", "b": "running", "c": "waiting"}
    finally:
        job.kill()
        job.wait()
    st = client.status(record)  # the job ended with b and c unfinished
    assert st["state"] == "stopped" and st["done"] == 1 and "resubmit" in st["message"]


@pytest.mark.parametrize("scheduler", ["slurm", "none"])
def test_a_batch_on_the_cluster_equals_one_here(tmp_path, data, scheduler, standin):
    from ibif_napari._cluster import LocalShell

    p = gpu_protocol()
    box = np.zeros((64, 64), np.uint8)
    box[8:48, 8:48] = 1
    regions = {"e1": Region(box, "drawn on e1")}
    here = run_batch(p, [data], tmp_path / "here", regions=regions, progress=lambda m: None)
    assert here["status"] == "finished"

    profile = local_profile(tmp_path, scheduler)
    records = tmp_path / "protocol-batches.json"
    client = C.ProtocolBatchClient(profile, ssh=LocalShell(profile))
    datasets = [d for f in sorted(data.iterdir()) for d in open_datasets(f)]
    record, messages = drive(client.submit(p, datasets, regions=regions, local_out=str(tmp_path / "fetched"),
                                           records_path=records))
    assert (3, 3) in messages and messages[-1].startswith(f"Batch {record.id} submitted")
    assert [r.id for r in C.load_records(records)] == [record.id] and record.datasets == ["e0", "e1", "e2"]
    script = Path(record.remote_dir, "run.sh").read_text()
    if scheduler == "slurm":
        assert "#SBATCH --array=0-2%2" in script and "#SBATCH --gpus=1" in script
    else:
        assert record.job_id.startswith("pid:") and "SBATCH" not in script
    st, seen = wait_done(client, record)
    assert st["state"] == "done" and st["done"] == 3
    assert set(seen) <= {"queued", "running", "done"}  # a fast machine may finish before the first look
    assert set(st["datasets"].values()) == {"finished"}
    summary, progress = drive(client.fetch(record, records_path=records))
    assert summary["status"] == "finished" and progress[-1] == (progress[-1][1], progress[-1][1])
    out = tmp_path / "fetched"
    for name in ("e0", "e1", "e2"):
        same_results(tmp_path / "here" / name, out / name)
    import pandas as pd

    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "here" / "pooled" / "nuclei.csv"),
                                  pd.read_csv(out / "pooled" / "nuclei.csv"))
    assert (out / "regions" / "e1.tif").exists() and not (out / "e0" / ".checkpoint").exists()
    e1 = json.loads((out / "e1" / "report.json").read_text())
    assert e1["region"]["source"] == "drawn on e1" and e1["region"]["file"] == "regions/e1.tif"
    ws = json.loads(next((out / "e0").glob("*.ibif/workspace.json")).read_text())
    assert ws["layers"][0]["source"] == str((data / "e0.ome.tif").resolve())  # opens this computer's copy
    assert C.load_records(records)[0].fetched == str(out)

    # Resubmitted: everything is already done, nothing runs again.
    client.resubmit(record, records)
    st, _ = wait_done(client, record)
    assert st["state"] == "done"
    progress = client.progress(record)
    assert all(v["message"] == "already finished: skipped" for v in progress.values())
    client.remove(record, records)
    assert not Path(record.remote_dir).exists() and C.load_records(records) == []


def test_datasets_on_the_cluster_are_checked_there_and_cancelled(tmp_path, data, standin):
    from ibif_napari._cluster import LocalShell

    profile = local_profile(tmp_path)
    client = C.ProtocolBatchClient(profile, ssh=LocalShell(profile))
    p = gpu_protocol()
    checked = client.check(p, [str(data)], "e[01]*")
    assert [(name, ok) for _, name, ok, _ in checked] == [("e0", True), ("e1", True)]
    remote = [ds for ds, _, _, _ in checked]
    assert isinstance(remote[0], C.RemoteDataset) and remote[0].path == str(data / "e0.ome.tif")
    record, _ = drive(client.submit(p, remote, upload=False, records_path=tmp_path / "r.json"))
    spec = json.loads(Path(record.remote_dir, "datasets.json").read_text())
    assert [e["path"] for e in spec["datasets"]] == [str(data / "e0.ome.tif"), str(data / "e1.ome.tif")]
    assert not list(Path(record.remote_dir, "data").iterdir())  # nothing uploaded
    st, _ = wait_done(client, record)
    assert st["state"] == "done"
    # A batch cancelled while it waits in the queue ends "stopped", and resumes when resubmitted.
    import os

    os.environ["FAKE_SLURM_PENDING"] = "30"
    try:
        rec2, _ = drive(client.submit(p, remote, upload=False, records_path=tmp_path / "r.json"))
        assert client.status(rec2)["state"] == "queued"
        client.cancel(rec2)
        st, _ = wait_done(client, rec2, timeout=30)
        assert st["state"] == "stopped" and "resubmit" in st["message"]
    finally:
        del os.environ["FAKE_SLURM_PENDING"]
    client.resubmit(rec2, tmp_path / "r.json")
    st, _ = wait_done(client, rec2)
    assert st["state"] == "done"
    bad = Protocol.from_dict({**p.to_dict(), "inputs": {"GFP": {"name": "GFP"}},
                              "steps": [{**p.steps[0], "inputs": {"image": "GFP"}}], "keep": ["s1"]})
    assert [ok for _, _, ok, _ in client.check(bad, [str(data)])] == [False] * 3


def test_a_task_that_fails_is_reported(tmp_path, data):
    folder = tmp_path / "pbatch-x"
    (folder / "out").mkdir(parents=True)
    gpu_protocol().save(folder / "protocol.json")
    (folder / "datasets.json").write_text(json.dumps({"datasets": [
        {"name": "missing", "path": str(tmp_path / "nothing.tif"), "image": 0}]}))
    assert C.run_task(folder, 0) == 1
    progress = json.loads((folder / "progress" / "00000.json").read_text())
    assert progress["state"] == "failed" and "traceback" in progress
    assert C.main(["what"]) == 2


def test_protocol_batches_over_ssh(profile, tmp_path, data):
    """The same over a real SSH login (the throwaway sshd), with the stand-in Slurm."""
    from _ssh_helpers import Prompts

    profile.setup += f"\nexport IBIF_NAPARI_CELLPOSE_BACKEND={STANDIN}"
    client = C.ProtocolBatchClient(profile, Prompts(), tmp_path / "known_hosts")
    p = gpu_protocol()
    datasets = [open_datasets(data / "e2.ome.tif")[0]]
    record, _ = drive(client.submit(p, datasets, records_path=tmp_path / "r.json"))
    st, _ = wait_done(client, record)
    assert st["state"] == "done"
    summary, _ = drive(client.fetch(record, tmp_path / "fetched", records_path=tmp_path / "r.json"))
    assert summary["status"] == "finished" and (tmp_path / "fetched" / "e2" / "nuclei.tif").exists()
    client.close()


def test_local_shell_paths_on_windows():
    """VV-PROT-02 on Windows: bash there prints C:\\Users as /c/Users, which Python reads as
    \\c\\Users on the current drive; and C:\\ in PATH is split at its colon."""
    from ibif_napari._cluster import bash_path, local_path

    for printed in ("/c/Users/me/work", "/cygdrive/c/Users/me/work", "/mnt/c/Users/me/work", "C:/Users/me/work"):
        assert local_path(printed, windows=True) == "C:/Users/me/work"
    assert local_path("/d", windows=True) == "D:"
    for kept in ("/home/me/work", "/mnt/data/work", "~/ibif", "relative/work"):
        assert local_path(kept, windows=True) == kept
    assert local_path("/c/Users/me", windows=False) == "/c/Users/me"  # a cluster's own paths stay
    assert bash_path(r"C:\Users\me\env\Scripts", windows=True) == "/c/Users/me/env/Scripts"
    assert bash_path("D:/data", windows=True) == "/d/data"
    assert bash_path("/home/me/bin", windows=False) == "/home/me/bin"


def test_work_folder_from_a_local_shell_is_translated_and_from_ssh_kept(tmp_path):
    from ibif_napari._cluster import ClusterProfile

    class Printed:
        def __init__(self, translate):
            if translate:
                self.remote_path = lambda p: p.replace("/c/", "C:/", 1)

        def check(self, command, what, timeout=120):
            return "/c/Users/me/work\n"

    profile = ClusterProfile(name="x", host="h", user="u", workdir="~/work")
    client = C.ProtocolBatchClient(profile, ssh=Printed(True))
    assert client._workdir(client.ssh) == "C:/Users/me/work"
    client = C.ProtocolBatchClient(profile, ssh=Printed(False))
    assert client._workdir(client.ssh) == "/c/Users/me/work"  # an SSH login: as the cluster printed it
