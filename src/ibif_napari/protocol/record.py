"""The experiment record: every step done in a session, in order, as plain data.

An **entry** is a JSON-able dict:

    {"id": "e12", "step": "secondary.cells", "title": "Whole cells from these seeds",
     "settings": {...}, "inputs": {"objects": {"id": "L3f2a...", "name": "nuclei"}, ...},
     "outputs": [{"id": "L9c0d...", "name": "nuclei cells", "kind": "labels"}, ...],
     "status": "finished" | "failed" | "cancelled",
     "time": "2026-12-09T15:04:05", "started": "...", "seconds": 12.3,
     "ran_on": "this computer", "models": [...], "message": "...", "run": "..."}

Steps of the library use their step key (`segment.cellpose`, `measure`, ...); other
actions use an event key: `session.started`, `file.opened`, `processing`, `extract`,
`filaments`, `region.added`, `segment.clicks`, `labels.edited`, `layer.added`, `layer.removed`,
`layer.renamed`, `cytometry.*`, `workspace.saved`, `workspace.opened`.

The record is append-only (RQ-REC-02): entries are added, never rewritten or removed. The
one exception is a value that takes time to work out (a model file's sha256), which is
filled in when it is ready. Nothing here imports napari or Qt.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import sys
import threading
from importlib import metadata

FORMAT = "ibif-napari-record"
VERSION = 1
STATUSES = ("finished", "failed", "cancelled")

# Packages whose version can change the results; recorded when a session starts.
PACKAGES = ("ibif-napari", "napari", "numpy", "scipy", "scikit-image", "pandas", "dask", "cellpose", "torch",
            "stardist", "tensorflow", "instanseg-torch", "sam2", "vtea-core", "nd2", "bioio", "bioio-czi", "bioio-lif", "tifffile")

# What a reader of the record calls each event; steps of the library use their own title.
TITLES = {
    "session.started": "Session started",
    "file.opened": "Opened a file",
    "processing": "Processing pipeline",
    "extract": "Extracted the current time point / position",
    "channels.summed": "Summed channels",
    "filaments": "Filament tracing",
    "region.added": "Added a region to paint",
    "segment.clicks": "Click to segment",
    "labels.edited": "Edited labels by hand",
    "layer.added": "Added a layer",
    "layer.removed": "Removed a layer",
    "layer.renamed": "Renamed a layer",
    "measure.combined": "Joined the measurement tables",
    "cytometry.objects": "Cytometry: objects to analyse",
    "cytometry.level.added": "Cytometry: level added",
    "cytometry.level.removed": "Cytometry: level removed",
    "cytometry.gate.added": "Cytometry: gate added",
    "cytometry.gate.changed": "Cytometry: gate changed",
    "cytometry.gate.removed": "Cytometry: gate removed",
    "cytometry.phenotype.added": "Cytometry: phenotype added",
    "cytometry.phenotype.changed": "Cytometry: phenotype rule changed",
    "cytometry.phenotype.removed": "Cytometry: phenotype removed",
    "cytometry.analysis.added": "Cytometry: analysis run",
    "cytometry.analysis.removed": "Cytometry: analysis removed",
    "workspace.saved": "Saved the workspace",
    "workspace.opened": "Opened a workspace",
}


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def environment():
    """The Python and package versions that can change the results."""
    versions = {}
    try:  # the running code's own version (an editable install's metadata can be stale)
        from .. import __version__

        versions["ibif-napari"] = __version__
    except ImportError:
        pass
    for name in PACKAGES:
        if name in versions:
            continue
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": versions}


# ---- fingerprints --------------------------------------------------------------------------

_hashes = {}  # (path, size, mtime) -> sha256
_hash_lock = threading.Lock()


def file_info(path):
    """{"path", "file", "size", "modified"} of a file (or folder); only "path", "file" and
    "missing": True if it is not there."""
    name = os.path.basename(str(path).rstrip("/\\"))
    try:
        st = os.stat(path)
    except (OSError, TypeError, ValueError):
        return {"path": str(path), "file": name, "missing": True}
    return {"path": str(path), "file": name, "size": int(st.st_size),
            "modified": datetime.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")}


def sha256(path, chunk=1 << 20):
    """sha256 of a file, cached by path, size and modification time."""
    st = os.stat(path)
    key = (str(path), st.st_size, st.st_mtime)
    with _hash_lock:
        if key in _hashes:
            return _hashes[key]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    digest = h.hexdigest()
    with _hash_lock:
        _hashes[key] = digest
    return digest


def array_fingerprint(array):
    """A short sha256 of an array's contents (shape, type and values)."""
    import numpy as np

    a = np.ascontiguousarray(np.asarray(array))
    h = hashlib.sha256(f"{a.shape}{a.dtype}".encode())
    h.update(a.view(np.uint8).reshape(-1) if a.size else b"")
    return h.hexdigest()[:16]


# ---- the record ------------------------------------------------------------------------------

class ExperimentRecord:
    """Entries in order; `listen(callback)` is told about every new entry (and filled-in
    value). Thread-safe: panels' workers and the main thread may add entries."""

    def __init__(self, entries=()):
        self._entries = [dict(e) for e in entries]
        self._lock = threading.RLock()
        self._listeners = []
        self._next = 1 + max((_number(e.get("id")) for e in self._entries), default=0)

    def __len__(self):
        return len(self._entries)

    def __iter__(self):
        return iter(self.entries)

    @property
    def entries(self):
        with self._lock:
            return [dict(e) for e in self._entries]

    def last(self):
        with self._lock:
            return dict(self._entries[-1]) if self._entries else None

    def listen(self, callback):
        self._listeners.append(callback)

    def _notify(self, entry):
        for callback in list(self._listeners):
            try:
                callback(entry)
            except RuntimeError:  # a closed panel
                pass

    def add(self, step, *, title=None, settings=None, inputs=None, outputs=None, status="finished",
            time=None, started=None, message="", **extra):
        """Add an entry; returns it (a copy)."""
        if status not in STATUSES:
            raise ValueError(f"unknown status {status!r}")
        time = time or now()
        entry = {"step": step, "title": title or TITLES.get(step) or _step_title(step),
                 "settings": _plain(settings or {}), "inputs": _plain(inputs or {}),
                 "outputs": _plain(list(outputs or [])), "status": status, "time": time}
        if started:
            entry["started"] = started
            seconds = _seconds(started, time)
            if seconds is not None:
                entry["seconds"] = seconds
        if message:
            entry["message"] = str(message)
        entry.update(_plain(extra))
        with self._lock:
            entry = {"id": f"e{self._next}", **entry}
            self._next += 1
            self._entries.append(entry)
        self._notify(dict(entry))
        return dict(entry)

    def add_output(self, entry_id, output):
        """A further layer or table made by the same run (e.g. a cytoplasm with its cells)."""
        with self._lock:
            entry = self._find(entry_id)
            entry["outputs"].append(_plain(output))
        self._notify(dict(entry))

    def fill(self, entry_id, path, value):
        """Fill in a value that took time to work out (`path`: keys into the entry)."""
        with self._lock:
            target = self._find(entry_id)
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = _plain(value)
            entry = dict(self._find(entry_id))
        self._notify(entry)

    def _find(self, entry_id):
        for e in self._entries:
            if e["id"] == entry_id:
                return e
        raise KeyError(entry_id)

    def find_run(self, run):
        """The entry of a step run (by the `run` of its record), or None."""
        with self._lock:
            for e in reversed(self._entries):
                if run and e.get("run") == run:
                    return dict(e)
        return None

    def producer(self, output_id):
        """The entry that made a layer or table (by its id), or None."""
        with self._lock:
            for e in reversed(self._entries):
                if any(o.get("id") == output_id for o in e.get("outputs", [])):
                    return dict(e)
        return None

    # ---- saving --------------------------------------------------------------------------

    def to_dict(self):
        return {"format": FORMAT, "version": VERSION, "entries": self.entries}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise ValueError("not an IBIF napari experiment record")
        if int(data.get("version", 0)) > VERSION:
            raise ValueError(f"this record was written by a newer IBIF napari (format {data['version']}); "
                             "update IBIF napari to open it")
        return cls(data.get("entries") or [])

    def to_json(self):
        return json.dumps(self.to_dict(), indent=1, ensure_ascii=False)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())
        return str(path)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def extend(self, entries):
        """Add entries from another record (e.g. a workspace opened into this session)."""
        for e in entries:
            e = {k: v for k, v in e.items() if k != "id"}
            self.add(e.pop("step"), **{k: v for k, v in e.items()})


def _number(entry_id):
    try:
        return int(str(entry_id).lstrip("e"))
    except ValueError:
        return 0


def _seconds(started, finished):
    try:
        return round((datetime.datetime.fromisoformat(finished)
                      - datetime.datetime.fromisoformat(started)).total_seconds(), 1)
    except (TypeError, ValueError):
        return None


def _step_title(key):
    try:
        from .. import steps

        return steps.get(key).title
    except ValueError:
        return key


def _plain(value):
    """`value` as plain JSON data (NumPy numbers and arrays, tuples and paths converted)."""
    return json.loads(json.dumps(value, default=_default))


def _default(o):
    import numpy as np

    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, (set, frozenset)):
        return sorted(o, key=str)
    return str(o)
