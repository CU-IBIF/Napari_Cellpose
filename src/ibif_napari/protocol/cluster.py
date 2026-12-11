"""Protocol batches on a Slurm cluster or a workstation reached over SSH (RQ-BAT-05, 06).

The cluster profiles of the Cellpose panel are used as they are. A batch is one folder in the
profile's work folder:

    pbatch-<id>/protocol.json        the protocol
    pbatch-<id>/datasets.json        the datasets: name, path on the cluster, image, region
    pbatch-<id>/data/                the files uploaded from this computer (if uploaded)
    pbatch-<id>/regions/<name>.tif   each dataset's region (RQ-BAT-09), if it has one
    pbatch-<id>/out/<name>/          each dataset's results, report and record, as on this computer
    pbatch-<id>/progress/<n>.json    each dataset's state and latest message
    pbatch-<id>/run.sh               the job script
    pbatch-<id>/logs/                the job's logs

On Slurm the batch is **one array job with one task per dataset** (at most the profile's
`array_limit` at once). On a workstation (scheduler "none") one background process runs
the datasets one after the other. Datasets are uploaded from this computer, or read from
paths on the cluster's own storage (D3). A task runs the same `run_protocol` as this
computer, so a batch resubmitted after a stop resumes: finished datasets are skipped, and a
dataset stopped part-way continues after its last finished step (RQ-BAT-07).

*Fetch results* downloads `out/` into a folder on this computer and pools the tables there,
as a local batch does. Protocol batches are listed in the Batch jobs dialog with the
Cellpose batches; their records live in ~/.ibif-napari/protocol-batches.json.

Run on the cluster: `python -m ibif_napari.protocol.cluster task <folder> <n>` (one dataset)
or `... all <folder>` (every dataset).
"""
from __future__ import annotations

import dataclasses
import datetime
import json
import os
import posixpath
import secrets
import shlex
import sys
import traceback
from pathlib import Path

from .._remote import CONFIG as _SERVERS_CONFIG
from .runner import _safe

RECORDS = _SERVERS_CONFIG.with_name("protocol-batches.json")
FINAL = ("finished", "failed", "needs review", "skipped", "cancelled")


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def _write_json(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


# ---- runs on the cluster ----------------------------------------------------------------------

def run_task(folder, index):
    """Run the protocol on dataset `index` of the batch in `folder`. Returns an exit code."""
    from .datasets import open_datasets
    from .format import Protocol
    from .runner import run_protocol

    folder = Path(folder)
    index = int(index)
    spec = json.loads((folder / "datasets.json").read_text(encoding="utf-8"))
    entry = spec["datasets"][index]
    name = entry["name"]
    (folder / "progress").mkdir(exist_ok=True)
    progress = folder / "progress" / f"{index:05d}.json"

    def report(state, message, **extra):
        _write_json(progress, {"dataset": name, "state": state, "message": message, "updated": _now(), **extra})

    report("running", "starting")
    models = folder / "models"
    if models.is_dir():  # the classifier models uploaded with the batch
        from .cytometry import MODEL_DIRS

        os.environ[MODEL_DIRS] = os.pathsep.join([str(models)] + [d for d in [os.environ.get(MODEL_DIRS)] if d])
    try:
        protocol = Protocol.load(folder / "protocol.json")
        datasets = open_datasets(entry["path"])
        ds = datasets[int(entry.get("image") or 0)]
        ds.name = name
        region, region_file = None, None
        rpath = folder / "regions" / f"{_safe(name)}.tif"
        if rpath.exists():
            import tifffile

            from .regions import Region

            region = Region(tifffile.imread(rpath), entry.get("region_source") or "region file")
            region_file = f"regions/{rpath.name}"
        options = spec.get("options") or {}
        result = run_protocol(protocol, ds, folder / "out" / _safe(name), workspace=options.get("workspace", True),
                              resume=True, region=region, region_file=region_file,
                              progress=lambda message: report("running", message))
    except Exception as e:
        report("failed", f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        traceback.print_exc()
        return 1
    report(result["status"], result.get("message") or result.get("resumed") or result["status"],
           seconds=result.get("seconds"))
    return 0 if result["status"] in ("finished", "needs review") else 1


def run_all(folder):
    """Every dataset of the batch, one after the other (a workstation without a queue)."""
    spec = json.loads((Path(folder) / "datasets.json").read_text(encoding="utf-8"))
    codes = [run_task(folder, i) for i in range(len(spec["datasets"]))]
    return 1 if any(codes) else 0


# ---- records on this computer -----------------------------------------------------------------

@dataclasses.dataclass
class ProtocolBatchRecord:
    id: str
    cluster: str  # profile name
    remote_dir: str
    job_id: str  # Slurm job (array) id, or "pid:<n>" on a workstation
    name: str  # the protocol's name
    count: int  # datasets
    submitted: str
    datasets: list = None  # names, in task order
    scheduler: str = "slurm"
    protocol_hash: str = ""
    local_out: str = ""  # where Fetch results puts them
    fetched: str = ""  # that folder, once fetched
    kind: str = "protocol"

    @classmethod
    def from_dict(cls, d):
        fields = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in fields})


def load_records(path=None):
    try:
        data = json.loads(Path(path or RECORDS).read_text())
        return [ProtocolBatchRecord.from_dict(d) for d in data["batches"]]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def save_records(records, path=None):
    path = Path(path or RECORDS)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"batches": [dataclasses.asdict(r) for r in records]}, indent=2))
    os.replace(tmp, path)


def update_record(record, path=None):
    records = [r for r in load_records(path) if r.id != record.id] + [record]
    save_records(sorted(records, key=lambda r: r.submitted), path)


def remove_record(record, path=None):
    save_records([r for r in load_records(path) if r.id != record.id], path)


# ---- datasets that are on the cluster -----------------------------------------------------------

class _Grid:
    def __init__(self, shape):
        self.shape = tuple(shape)


@dataclasses.dataclass
class RemoteDataset:
    """A dataset on the cluster, as a check there described it: enough to list it, to give
    it a region (its grid) and to run it."""

    name: str
    path: str
    image: int = 0
    axes: str = ""
    shape: tuple = ()
    scale: tuple = ()
    channels_text: str = ""

    @property
    def channels(self):
        return [type("Channel", (), {"axes": self.axes, "data": _Grid(self.shape), "scale": tuple(self.scale)})()]

    def describe(self):
        return self.channels_text


def remote_dataset(row):
    return RemoteDataset(row["name"], row["path"], int(row.get("image") or 0), row.get("axes", ""),
                         tuple(row.get("shape") or ()), tuple(row.get("scale") or ()), row.get("channels", ""))


# ---- this computer's side ---------------------------------------------------------------------

class ProtocolBatchClient:
    """One SSH login to a cluster or workstation, for checking, submitting, following and
    fetching protocol batches. `ssh` replaces the login (the V&V suite runs on this computer)."""

    def __init__(self, profile, prompts=None, known_hosts=None, ssh=None):
        from .._cluster import SSH

        self.profile = profile
        self._owns = ssh is None  # a shared login (or a local shell) is closed by its owner
        self.ssh = ssh if ssh is not None else SSH(profile, prompts, known_hosts)

    def _connected(self):
        if not hasattr(self.ssh, "connect"):  # LocalShell: always there
            return self.ssh
        if self.ssh.transport is None or not self.ssh.transport.is_active():
            self.ssh.transport = None
            self.ssh.connect()
        return self.ssh

    def close(self):
        if self._owns:
            self.ssh.close()

    def _workdir(self, ssh):
        p = self.profile
        path = ssh.check(p.shell(f"mkdir -p {p.workdir} && chmod 700 {p.workdir} && cd {p.workdir} && pwd"),
                         "creating the work folder").strip().splitlines()[-1]
        # On a cluster the path stays as `pwd` printed it. A local shell on Windows prints
        # C:\Users as /c/Users, which Python there (uploads, the job's own runner) cannot
        # open: it gives C:/Users back, which bash and Python both understand.
        remote_path = getattr(ssh, "remote_path", None)
        return remote_path(path) if remote_path else path

    def _python(self, command):
        return self.profile.shell(f"{self.profile.activate_line()}\n{command}")

    def check(self, protocol, paths, pattern="*"):
        """Check datasets that are on the cluster (files or folders there) against the
        protocol, there. Returns [(RemoteDataset or None, name, ok, lines)] like `preflight`."""
        from .._cluster import ClusterError

        ssh = self._connected()
        workdir = self._workdir(ssh)
        tmp = posixpath.join(workdir, f"check-{secrets.token_hex(4)}.ibif-protocol.json")
        ssh.write_file(tmp, protocol.to_json())
        try:
            command = (f"python -m ibif_napari.protocol.runner {shlex.quote(tmp)} " + " ".join(shlex.quote(str(p)) for p in paths)
                       + f" --pattern {shlex.quote(pattern)} --check --json")
            _, out, err = ssh.run(self._python(command), timeout=600)
        finally:
            ssh.run(f"rm -f {shlex.quote(tmp)}", timeout=60)
        line = next((x for x in reversed(out.strip().splitlines()) if x.startswith("{")), None)
        if line is None:
            detail = (err or out).strip().splitlines()[-3:]
            raise ClusterError(f"the check on {self.profile.name} failed: {' / '.join(detail) or 'no answer'} "
                               "(is IBIF napari installed there? Install it from Clusters…)")
        rows = json.loads(line)["datasets"]
        return [(remote_dataset(r) if r.get("path") else None, r["name"], bool(r["ok"]), r.get("lines") or [])
                for r in rows]

    def submit(self, protocol, datasets, regions=None, upload=True, workspace=True, local_out="",
               records_path=None):
        """Generator: make the batch folder, upload the files (if `upload`) and the regions,
        and submit the job; yields messages and (done, total) upload progress; returns the
        record. `datasets`: `Dataset`s (files on this computer) or `RemoteDataset`s (paths
        on the cluster); `regions`: {dataset name: Region}."""
        from .._cluster import ClusterError

        p = self.profile
        regions = regions or {}
        names = [d.name for d in datasets]
        if len(set(names)) != len(names):
            raise ValueError("two datasets have the same name")
        yield f"Logging in to {p.host}…"
        ssh = self._connected()
        workdir = self._workdir(ssh)
        batch_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)
        folder = posixpath.join(workdir, f"pbatch-{batch_id}")
        ssh.check(f"mkdir -p {folder}/data {folder}/out {folder}/progress {folder}/regions {folder}/logs",
                  "creating the batch folder")
        done = False
        try:
            entries, uploaded = [], {}
            files = list(dict.fromkeys(str(d.path) for d in datasets)) if upload else []
            for n, local in enumerate(files):
                yield (n, len(files))
                yield f"Uploading {Path(local).name} ({n + 1} of {len(files)})…"
                remote = f"{folder}/data/{n:03d}_{Path(local).name}"
                ssh.put_file(local, remote)
                uploaded[local] = remote
            if files:
                yield (len(files), len(files))
            for d in datasets:
                entry = {"name": d.name, "path": uploaded.get(str(d.path), str(d.path)), "image": int(d.image)}
                if upload:
                    entry["local"] = str(Path(d.path).resolve())
                region = regions.get(d.name)
                if region is not None:
                    import io

                    import numpy as np
                    import tifffile

                    buf = io.BytesIO()
                    tifffile.imwrite(buf, region.mask.astype(np.uint8))
                    ssh.put_bytes(f"{folder}/regions/{_safe(d.name)}.tif", buf.getvalue())
                    entry["region_source"] = region.source
                entries.append(entry)
            for message in _upload_models(ssh, protocol, folder):
                yield message
            ssh.write_file(f"{folder}/protocol.json", protocol.to_json())
            ssh.write_file(f"{folder}/datasets.json", json.dumps(
                {"datasets": entries, "options": {"workspace": bool(workspace)}, "submitted": _now()}, indent=1))
            gpu = any(s.get("run_on") == "gpu" for s in protocol.enabled())
            ssh.write_file(f"{folder}/run.sh", p.protocol_script(folder, len(entries), gpu=gpu), 0o700)
            where = "the queue" if p.scheduler != "none" else p.host
            yield f"Submitting {len(entries)} datasets to {where} on {p.name}…"
            job_id = self._start(ssh, folder)
            record = ProtocolBatchRecord(
                id=batch_id, cluster=p.name, remote_dir=folder, job_id=job_id, name=protocol.name or "protocol",
                count=len(entries), submitted=_now(), datasets=names, scheduler=p.scheduler,
                protocol_hash=protocol.hash(), local_out=str(local_out or ""))
            update_record(record, records_path)
            done = True
            yield f"Batch {batch_id} submitted on {p.name} (job {job_id}): {len(entries)} datasets."
            return record
        except ClusterError:
            raise
        finally:
            if not done:  # cancelled or failed part-way: remove the partial batch
                try:
                    ssh.run(f"rm -rf {folder}", timeout=60)
                except Exception:  # noqa: BLE001  (cleaning up after an error already raised)
                    pass

    def _start(self, ssh, folder):
        from .._cluster import ClusterError

        p = self.profile
        if p.scheduler == "none":
            out = ssh.check(p.shell(f"cd {shlex.quote(folder)} && nohup setsid bash run.sh "
                                    f"> logs/run.log 2>&1 < /dev/null & echo $!"), "starting the batch")
            pid = out.strip().splitlines()[-1].strip()
            if not pid.isdigit():
                raise ClusterError(f"the batch did not start on {p.host}")
            return f"pid:{pid}"
        out = ssh.check(p.shell(f"sbatch --parsable {folder}/run.sh"), "sbatch")
        job_id = out.strip().splitlines()[-1].split(";")[0]
        if not job_id:
            raise ClusterError("sbatch did not return a job ID")
        return job_id

    def progress(self, record):
        """{dataset: progress} from the batch's progress files."""
        ssh = self._connected()
        _, out, _ = ssh.run(f"cd {shlex.quote(record.remote_dir)}/progress 2>/dev/null && "
                            "for f in *.json; do [ -f \"$f\" ] && cat \"$f\" && echo && echo '%%END%%'; done", timeout=60)
        found = {}
        for chunk in out.split("%%END%%"):
            try:
                d = json.loads(chunk)
            except ValueError:
                continue
            found[d.get("dataset")] = d
        return found

    def _queued(self, ssh, record):
        """"running", "queued" or "" (not in the queue / not running)."""
        p = self.profile
        if record.job_id.startswith("pid:"):
            code, _, _ = ssh.run(f"kill -0 {record.job_id[4:]} 2>/dev/null", timeout=30)
            return "running" if code == 0 else ""
        _, queue, _ = ssh.run(p.shell(f"squeue -h -j {record.job_id} -o '%T'"), timeout=60)
        states = [line.strip() for line in queue.splitlines() if line.strip()]
        if any(s in ("RUNNING", "COMPLETING", "CONFIGURING") for s in states):
            return "running"
        return "queued" if states else ""

    def status(self, record):
        """{"state": queued/running/done/stopped, "done", "total", "message", "datasets"}."""
        ssh = self._connected()
        queued = self._queued(ssh, record)
        prog = self.progress(record)
        states = {name: (prog.get(name) or {}).get("state", "waiting") for name in record.datasets or []}
        final = [n for n, s in states.items() if s in FINAL]
        counts = {}
        for s in states.values():
            counts[s] = counts.get(s, 0) + 1
        summary = ", ".join(f"{n} {s}" for s, n in sorted(counts.items()))
        total = record.count
        if queued == "queued" and not final:
            return {"state": "queued", "done": 0, "total": total, "message": "Waiting in the queue", "datasets": states}
        if queued:
            running = next((p for p in prog.values() if p.get("state") == "running"), None)
            message = f"{running['dataset']}: {running['message']}" if running else summary
            return {"state": "running", "done": len(final), "total": total, "message": message, "datasets": states}
        if len(final) == total:
            bad = total - counts.get("finished", 0)
            return {"state": "done", "done": total, "total": total, "datasets": states,
                    "message": f"{counts.get('finished', 0)} of {total} datasets finished"
                               + (f" ({summary})" if bad else "")}
        return {"state": "stopped", "done": len(final), "total": total, "datasets": states,
                "message": f"The job ended after {len(final)} of {total} datasets ({summary}); "
                           "resubmit to finish (finished work is kept)"}

    def cancel(self, record):
        ssh = self._connected()
        if record.job_id.startswith("pid:"):
            ssh.run(f"kill -TERM -- -{record.job_id[4:]} 2>/dev/null; kill -TERM {record.job_id[4:]} 2>/dev/null",
                    timeout=60)
        else:
            ssh.run(self.profile.shell(f"scancel {record.job_id}"), timeout=60)

    def resubmit(self, record, records_path=None):
        """Start the batch again: finished datasets are skipped, stopped ones resume."""
        record.job_id = self._start(self._connected(), record.remote_dir)
        update_record(record, records_path)
        return record

    def remove(self, record, records_path=None):
        """End the job, delete the batch folder on the cluster, and forget the batch."""
        if record.remote_dir and "/pbatch-" in record.remote_dir:  # never anything else
            self.cancel(record)
            self._connected().run(f"rm -rf {shlex.quote(record.remote_dir)}", timeout=120)
        remove_record(record, records_path)

    def fetch(self, record, local_out=None, records_path=None):
        """Generator: download the results into `local_out` (default: the record's, else
        ~/ibif-napari-results/<protocol> <id>), pool the tables there and write batch.json;
        yields (done, total); returns the batch summary."""
        from .runner import _write_json as write_json
        from .runner import pool_tables

        ssh = self._connected()
        out = Path(local_out or record.local_out or Path.home() / "ibif-napari-results" / f"{_safe(record.name)} {record.id}")
        out.mkdir(parents=True, exist_ok=True)
        files = [f"out/{f}" for f in ssh.walk(f"{record.remote_dir}/out", skip=(".checkpoint",))]
        files += [f"regions/{f}" for f in ssh.walk(f"{record.remote_dir}/regions")]
        files += ["protocol.json", "datasets.json"]
        for n, rel in enumerate(files):
            yield (n, len(files))
            target = out / (rel[4:] if rel.startswith("out/") else rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(ssh.get_bytes(f"{record.remote_dir}/{rel}"))
        yield (len(files), len(files))
        spec = json.loads((out / "datasets.json").read_text(encoding="utf-8"))
        prog = self.progress(record)
        summary = {"protocol": {"name": record.name, "hash": record.protocol_hash}, "started": record.submitted,
                   "ran_on": f"{record.cluster} ({'Slurm array' if record.scheduler != 'none' else 'workstation'}, "
                             f"job {record.job_id})", "datasets": []}
        pooled = {}
        for entry in spec["datasets"]:
            name, folder = entry["name"], out / _safe(entry["name"])
            report = None
            if (folder / "report.json").exists():
                report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
            state = report["status"] if report else (prog.get(name) or {}).get("state", "not run")
            summary["datasets"].append({"dataset": name, "status": state, "folder": folder.name,
                                        "message": (report or {}).get("message", (prog.get(name) or {}).get("message", "")),
                                        "seconds": (report or {}).get("seconds"), "region": (report or {}).get("region")})
            if report and report["status"] == "finished":
                for o in report.get("outputs", []):
                    if o["kind"] == "table":
                        pooled.setdefault(o["name"], []).append((name, folder / o["file"]))
                if entry.get("local"):
                    _relink_workspace(folder, entry["path"], entry["local"])
        if pooled:
            summary["pooled"] = pool_tables(out, pooled)
        states = [d["status"] for d in summary["datasets"]]
        summary["status"] = "finished" if states and all(s == "finished" for s in states) else "finished with problems"
        summary["fetched"] = _now()
        write_json(out / "batch.json", summary)
        record.fetched = str(out)
        if not record.local_out:
            record.local_out = str(out)
        update_record(record, records_path)
        return summary


def _upload_models(ssh, protocol, folder):
    """Upload the model folders of the protocol's classify steps to <batch>/models/<name>
    (the tasks look there first); yields messages."""
    from .cytometry import find_model, models_of

    done = set()
    for sid, path, model_hash in models_of(protocol):
        local = find_model(path, model_hash)  # ValueError before anything is submitted
        if local.name in done:
            continue
        done.add(local.name)
        yield f"Uploading the model {local.name} ({sid})…"
        for f in sorted(p for p in local.rglob("*") if p.is_file()):
            rel = f.relative_to(local).as_posix()
            ssh.check(f"mkdir -p {shlex.quote(posixpath.dirname(f'{folder}/models/{local.name}/{rel}'))}",
                      "creating the models folder")
            ssh.put_file(str(f), f"{folder}/models/{local.name}/{rel}")


def _relink_workspace(folder, remote_path, local_path):
    """A fetched workspace opens the image from this computer's copy, not the cluster's."""

    def same(path):  # the uploaded copy (perhaps reached through a link on the cluster)
        return bool(path) and (str(path) == str(remote_path) or (
            "/pbatch-" in str(path) and posixpath.basename(str(path)) == posixpath.basename(str(remote_path))))

    for ws in folder.glob("*.ibif/workspace.json"):
        state = json.loads(ws.read_text(encoding="utf-8"))
        for layer in state.get("layers", []):
            if same(layer.get("source")):
                layer["source"] = local_path
            meta = layer.get("metadata") or {}
            if same(meta.get("ibif_source")):
                meta["ibif_source"] = local_path
        ws.write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 3 and argv[0] == "task":
        return run_task(argv[1], argv[2])
    if len(argv) == 2 and argv[0] == "all":
        return run_all(argv[1])
    print("usage: python -m ibif_napari.protocol.cluster task <batch folder> <n> | all <batch folder>",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
