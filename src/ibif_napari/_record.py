"""Keeps a viewer's experiment record (see `protocol.record`): watches the layer list, the
labels being painted, the measurement tables and the cytometry analysis, and adds an
entry for each thing done.

Every layer gets an id in its metadata (`ibif_output`: {"id": "L…", "entry": "e…"}) that
is saved with the workspace, so the record can say which layer each step read and made
even after layers are renamed. Panels need not call anything to be recorded: a layer that
carries a step record (`ibif_step`) is recorded as that step. They do call `note()` for
runs that fail or are cancelled, which leave no layer behind.
"""
from __future__ import annotations

import json
import threading
import time as _time
import uuid
import weakref
from contextlib import contextmanager

from .protocol.record import ExperimentRecord, array_fingerprint, environment, file_info, now, sha256

ID_KEY = "ibif_output"
EXTRACTED_KEY = "ibif_extracted"  # {"from": name, "run": token}: a time point / position taken out
PROCESSING_RUN_KEY = "ibif_processing_run"  # the layers one processing run makes share it
STEP_KEY = "ibif_step"
CLICKING = "clicks"  # the "ibif_preview" of the layers shown only while clicking: not recorded or saved
CLICKS_KEY = "ibif_clicks"  # objects outlined by clicking: {"model", "image"}
SUMMED_KEY = "ibif_summed"  # the sum of several channels (`_channels.SUM_KEY`)
BURST_S = 5.0  # layers added this close together by one action are one entry
STROKE_S = 0.3  # paint events closer than this are one stroke

_trackers = weakref.WeakKeyDictionary()


def track(viewer):
    """Start keeping `viewer`'s record (idempotent); returns its tracker."""
    tracker = _trackers.get(viewer)
    if tracker is None:
        tracker = _trackers[viewer] = Tracker(viewer)
    return tracker


def record_of(viewer):
    """The viewer's ExperimentRecord (tracking starts if it had not)."""
    return track(viewer).record


def layer_id(layer):
    """The id the record knows a layer by (None if it has none yet)."""
    return ((getattr(layer, "metadata", None) or {}).get(ID_KEY) or {}).get("id")


def note(viewer, step, settings=None, status="failed", message="", inputs=None, started=None):
    """Record a run that left no layer behind: it failed or was cancelled."""
    tracker = track(viewer)
    return tracker.record.add(step, settings=_settings_of(settings), inputs=tracker.inputs(inputs or {}),
                              status=status, message=_message(message), started=started)


def follow(viewer, worker, step, settings=None, inputs=None, cancelled=None):
    """Record `worker`'s run of `step` if it fails, or ends cancelled (`cancelled()` is true
    when it finishes). Connect it before the panel's own `finished` handler, which may
    reset the panel's cancelling flag. Returns when the run started (for its step record)."""
    started = now()
    try:
        worker.errored.connect(lambda e: note(viewer, step, settings, "failed", e, inputs, started))
        if cancelled is not None:
            worker.finished.connect(lambda: cancelled() and note(viewer, step, settings, "cancelled",
                                                                 "cancelled", inputs, started))
    except Exception:  # the record must never stop a run
        pass
    return started


@contextmanager
def clicking(viewer, layer, settings, inputs):
    """Around adding one clicked object to `layer`: counts it in the record, instead of the paint stroke
    it would look like. Objects added one after the other are one entry."""
    tracker = track(viewer)
    tracker.clicking = True
    try:
        yield
    finally:
        tracker.clicking = False
    try:
        tracker.clicked(layer, settings, inputs)
    except Exception:  # the record must never stop an object being added
        pass


def new_run():
    return uuid.uuid4().hex[:12]


def _message(error):
    if isinstance(error, BaseException):
        return f"{type(error).__name__}: {error}"
    return str(error or "")


def _settings_of(settings):
    if settings is None:
        return {}
    if isinstance(settings, dict):
        return settings
    return dict(vars(settings)) if hasattr(settings, "__dict__") else {"value": settings}


def _kind(layer):
    return type(layer).__name__.lower()


class Tracker:
    clicking = False  # an object outlined by clicks is being added

    def __init__(self, viewer):
        self.viewer = viewer
        self.record = ExperimentRecord()
        self.restored = False  # the workspace being opened had a record
        self._names = {}  # layer id -> its name, to record renames
        self._edit = {}  # layer id -> (entry id, strokes, last paint time) while painting
        self._layers = weakref.WeakValueDictionary()  # layer id -> live layer
        self._cyto = None  # the last cytometry snapshot
        self._lock = threading.RLock()
        self.session_started()
        layers = viewer.layers
        for layer in list(layers):
            self._give_id(layer)
            self._connect(layer)
        layers.events.inserted.connect(self._inserted)
        layers.events.removed.connect(self._removed)
        self._watch_tables()
        self._watch_cytometry()
        from . import _workspace

        _workspace.on_loaded(viewer, self._after_load)

    def session_started(self):
        self.record.add("session.started", settings=environment())

    # ---- ids ---------------------------------------------------------------------------------

    def _give_id(self, layer, entry=None):
        """Make sure the layer has an id of its own (a copied layer carries its original's)."""
        meta = layer.metadata
        carried = current = (meta.get(ID_KEY) or {}).get("id")
        other = self._layers.get(current) if current else None
        taken = current is not None and ((other is not None and other is not layer) or (
            not self.loading and other is None and self.record.producer(current) is not None))
        if current is None or taken:
            current = "L" + uuid.uuid4().hex[:8]
        info = {"id": current, "entry": entry or (meta.get(ID_KEY) or {}).get("entry")}
        if meta.get(ID_KEY) != info:
            meta[ID_KEY] = info
        self._layers[current] = layer
        self._names[current] = layer.name
        return current, (carried if taken else None)

    def ref(self, layer):
        lid = layer_id(layer) or self._give_id(layer)[0]
        return {"id": lid, "name": layer.name}

    def output(self, layer):
        out = {"id": layer_id(layer), "name": layer.name, "kind": _kind(layer),
               "shape": [int(s) for s in getattr(layer.data, "shape", ())] if _kind(layer) != "shapes" else None,
               "scale": [float(s) for s in layer.scale]}
        meta = layer.metadata or {}
        if _kind(layer) == "image":  # what a protocol matches a dataset's channels by
            if meta.get("ibif_channel"):
                out["channel"] = str(meta["ibif_channel"])
            if meta.get("ibif_emission_nm"):
                out["emission_nm"] = float(meta["ibif_emission_nm"])
            if meta.get("ibif_processing_port"):  # a channel a pipeline made, e.g. a dye
                out["port"] = str(meta["ibif_processing_port"])
            elif meta.get("ibif_processed_from"):
                out["processed_from"] = str(meta["ibif_processed_from"])
            if meta.get("ibif_axes"):
                out["axes"] = str(meta["ibif_axes"])
        return out

    def inputs(self, inputs):
        """Layer names in a step's inputs, given as {"id", "name"} where the layer is open."""
        out = {}
        for key, value in dict(inputs or {}).items():
            if isinstance(value, (list, tuple)):
                out[key] = [self._resolve(v) for v in value]
            else:
                out[key] = self._resolve(value)
        return out

    def _resolve(self, value):
        if isinstance(value, str) and value in self.viewer.layers:
            return self.ref(self.viewer.layers[value])
        if hasattr(value, "metadata") and hasattr(value, "name"):
            return self.ref(value)
        return value

    # ---- layers added and removed -------------------------------------------------------------

    @property
    def loading(self):
        from . import _workspace

        return _workspace.is_loading(self.viewer)

    def _inserted(self, event):
        layer = event.value
        if (layer.metadata or {}).get("ibif_preview") == CLICKING:
            return
        lid, copied = self._give_id(layer)
        self._connect(layer)
        if self.loading:
            return
        try:
            self._classify(layer, copied)
        except Exception as e:  # the record must never stop a layer being added
            self.record.add("layer.added", outputs=[self.output(layer)], message=f"not classified: {e}")

    def _fresh(self, run, last):
        """A run not recorded yet, or the one just recorded (adding another layer)."""
        return bool(run) and (last.get("run") == run or self.record.find_run(run) is None)

    def _classify(self, layer, copied):
        """`copied`: the id the layer carried that belongs to another layer (its metadata was
        copied from it), or None."""
        meta = layer.metadata
        last = self.record.last() or {}
        step = meta.get(STEP_KEY)
        if isinstance(step, dict) and step.get("run"):
            if self.record.find_run(step["run"]) is None:
                return self._step_entry(layer, step)
            made = {o.get("id") for o in last.get("outputs") or []}
            if last.get("run") == step["run"] and copied not in made:  # e.g. the cytoplasm with the cells
                return self._also(last, layer)
        extracted = meta.get(EXTRACTED_KEY)
        if isinstance(extracted, dict) and self._fresh(extracted.get("run"), last):
            return self._grouped(layer, "extract", extracted["run"], last,
                                 inputs={"images": [self._resolve(extracted.get("from"))]},
                                 settings={k: v for k, v in extracted.items() if k not in ("run", "from")},
                                 input_list="images")
        run = meta.get(PROCESSING_RUN_KEY)
        if meta.get("ibif_processing") is not None and self._fresh(run, last):
            return self._grouped(layer, "processing", run, last,
                                 inputs={"images": [self._resolve(n) for n in meta.get("ibif_processing_inputs")
                                                    or [meta.get("ibif_processed_from")]]},
                                 settings={"steps": meta.get("ibif_processing"),
                                           "reference": meta.get("ibif_processing_reference"),
                                           "scope": meta.get("ibif_processing_scope", "all")},
                                 input_list="images")
        clicks = meta.get(CLICKS_KEY)
        if isinstance(clicks, dict) and not copied:
            return self._new(layer, "segment.clicks", settings={"model": clicks.get("model"), "objects": 0},
                             inputs={"image": self._resolve(clicks.get("image"))})
        summed = meta.get(SUMMED_KEY)
        if isinstance(summed, dict) and summed.get("from"):  # Segmentation: Sum channels
            return self._new(layer, "channels.summed", settings={"dtype": summed.get("dtype")},
                             inputs={"images": [self._resolve(n) for n in summed["from"]]})
        if copied:
            return self._new(layer, "layer.added", settings={"copy_of": copied})
        if meta.get("ibif_filaments"):
            return self._new(layer, "filaments", settings={k: v for k, v in meta.items()
                                                           if k.startswith("ibif_filament")})
        if meta.get("ibif_region"):
            return self._new(layer, "region.added")
        source = meta.get("ibif_source")
        if source:
            if last.get("step") == "file.opened" and (last.get("settings") or {}).get("path") == str(source) \
                    and self._recent(last):
                return self._also(last, layer)
            return self._new(layer, "file.opened", settings=file_info(source))
        return self._new(layer, "layer.added")

    def _recent(self, entry):
        try:
            import datetime

            then = datetime.datetime.fromisoformat(entry["time"])
            return (datetime.datetime.now() - then).total_seconds() <= BURST_S
        except Exception:
            return False

    def _new(self, layer, step, settings=None, inputs=None, **extra):
        entry = self.record.add(step, settings=settings, inputs=inputs, outputs=[self.output(layer)], **extra)
        self._mark(layer, entry["id"])
        return entry

    def _also(self, entry, layer):
        self.record.add_output(entry["id"], self.output(layer))
        self._mark(layer, entry["id"])
        return entry

    def _grouped(self, layer, step, run, last, inputs, settings, input_list=None):
        """Layers made by one run of something that adds several (one per channel)."""
        if last.get("run") == run:
            entry = self._also(last, layer)
            if input_list:
                have = last["inputs"].get(input_list) or []
                more = inputs.get(input_list) or []
                new = [m for m in more if m not in have]
                if new:
                    self.record.fill(last["id"], ["inputs", input_list], have + new)
            return entry
        return self._new(layer, step, settings=settings, inputs=inputs, run=run)

    def _mark(self, layer, entry_id):
        info = dict(layer.metadata.get(ID_KEY) or {})
        info["entry"] = entry_id
        layer.metadata[ID_KEY] = info

    def _step_entry(self, layer, step):
        from . import steps as _steps

        key = step.get("key", "step")
        try:
            title = _steps.get(key).title
        except Exception:
            title = None
        extra = {k: v for k, v in step.items()
                 if k not in ("key", "settings", "inputs", "time", "started", "run")}
        entry = self.record.add(key, title=title, settings=step.get("settings") or {},
                                inputs=self.inputs(step.get("inputs") or {}), outputs=[self.output(layer)],
                                time=None, started=step.get("started") or step.get("time"), run=step["run"],
                                **extra)
        self._mark(layer, entry["id"])
        if key == "segment.cellpose":
            self._model_hash(entry, step.get("settings") or {})
        return entry

    def _model_hash(self, entry, settings):
        """The Cellpose model file's sha256 (RQ-REC-05), worked out in the background."""
        model = settings.get("model") or settings.get("pretrained_model")
        if not model:
            return

        def work():
            from pathlib import Path

            from . import _cellpose

            path = Path(str(model))
            if not path.is_file():
                # Cellpose 3's built-in models are stored under other file names (nuclei:
                # nucleitorch_0), in the folder Cellpose 3 and 4 share.
                path = _cellpose.models_dir() / _cellpose.CP3_FILES.get(str(model), (str(model),))[0]
            if path.is_file():
                try:
                    self.record.fill(entry["id"], ["model_file"], {"path": str(path), "sha256": sha256(path)})
                except Exception:
                    pass

        threading.Thread(target=work, daemon=True).start()

    def _removed(self, event):
        layer = event.value
        lid = layer_id(layer)
        self._close_edit(lid)
        if self.loading or lid is None:
            return
        self.record.add("layer.removed", inputs={"layer": {"id": lid, "name": layer.name}})

    # ---- renames and painting -----------------------------------------------------------------

    def _connect(self, layer):
        if getattr(layer, "_ibif_recorded", False):
            return
        layer._ibif_recorded = True
        ref = weakref.ref(layer)
        layer.events.name.connect(lambda e: self._renamed(ref()))
        if _kind(layer) == "labels":
            layer.events.paint.connect(lambda e: self._painted(ref()))
            layer.events.mode.connect(lambda e: self._mode(ref()))

    def _renamed(self, layer):
        if layer is None:
            return
        lid = layer_id(layer)
        old = self._names.get(lid)
        self._names[lid] = layer.name
        if self.loading or lid is None or old == layer.name or old is None:
            return
        self.record.add("layer.renamed", inputs={"layer": {"id": lid, "name": old}},
                        settings={"from": old, "to": layer.name})

    def clicked(self, layer, settings, inputs):
        lid = self.ref(layer)["id"]
        last = self.record.last() or {}
        made = [o.get("id") for o in last.get("outputs") or []]
        changed = ((last.get("inputs") or {}).get("labels") or {}).get("id")
        if last.get("step") == "segment.clicks" and lid in (*made, changed) \
                and last["settings"].get("model") == settings.get("model"):
            self.record.fill(last["id"], ["settings", "objects"], last["settings"].get("objects", 0) + 1)
            return
        self._close_edit(lid)
        self.record.add("segment.clicks", settings=settings, inputs={**self.inputs(inputs), "labels": self.ref(layer)})

    def _painted(self, layer):
        if layer is None or self.loading or self.clicking:
            return
        lid = layer_id(layer)
        if lid is None:
            return
        t = _time.monotonic()
        with self._lock:
            open_ = self._edit.get(lid)
            last = self.record.last() or {}
            if open_ is None or last.get("id") != open_[0]:
                self._close_edit(lid)
                entry = self.record.add("labels.edited", inputs={"labels": self.ref(layer)},
                                        settings={"strokes": 1})
                self._edit[lid] = (entry["id"], 1, t)
                return
            entry_id, strokes, before = open_
            if t - before > STROKE_S:
                strokes += 1
                self.record.fill(entry_id, ["settings", "strokes"], strokes)
            self._edit[lid] = (entry_id, strokes, t)

    def _mode(self, layer):
        if layer is not None and str(layer.mode) not in ("paint", "erase", "fill", "polygon"):
            self._close_edit(layer_id(layer))

    def _close_edit(self, lid):
        """Painting a layer is done: note what its labels are now."""
        with self._lock:
            open_ = self._edit.pop(lid, None)
        if open_ is None:
            return
        layer = self._layers.get(lid)
        if layer is not None:
            try:
                self.record.fill(open_[0], ["settings", "after"], array_fingerprint(layer.data))
            except Exception:
                pass

    def close_edits(self):
        for lid in list(self._edit):
            self._close_edit(lid)

    # ---- measurements -------------------------------------------------------------------------

    def _watch_tables(self):
        from . import _measure

        _measure.watch(self.viewer, self._tables)

    def _tables(self, tables):
        if self.loading:
            return
        for name, table in tables.items():
            rec = getattr(table, "attrs", {}).get(STEP_KEY)
            if not isinstance(rec, dict) or not rec.get("run") or self.record.find_run(rec["run"]):
                continue
            output = {"id": f"table:{name}", "name": name, "kind": "table", "rows": int(len(table)),
                      "columns": int(len(table.columns))}
            self.record.add(rec.get("key", "measure"), settings=rec.get("settings") or {},
                            inputs=self.inputs(rec.get("inputs") or {}), outputs=[output], run=rec["run"],
                            started=rec.get("started") or rec.get("time"),
                            **{k: v for k, v in rec.items()
                               if k not in ("key", "settings", "inputs", "time", "started", "run")})

    # ---- cytometry ----------------------------------------------------------------------------

    def _watch_cytometry(self):
        from . import _cytometry

        _cytometry.on_state(self.viewer, self._cyto_state)

    def _cyto_state(self, state):
        self._cyto = cytometry_snapshot(state)
        state.listen(lambda: self._cyto_changed(state))

    def _cyto_changed(self, state):
        try:
            snap = cytometry_snapshot(state)
        except Exception:
            return
        before, self._cyto = self._cyto or {}, snap
        if self.loading:
            return
        for step, settings in cytometry_changes(before, snap):
            self.record.add(step, settings=settings)

    def rebaseline(self):
        from . import _cytometry

        state = _cytometry._states.get(self.viewer)
        if state is not None:
            self._cyto = cytometry_snapshot(state)

    # ---- workspaces ---------------------------------------------------------------------------

    def _after_load(self):
        from . import _workspace

        for layer in list(self.viewer.layers):
            self._give_id(layer)
        self.rebaseline()
        if not self.restored:
            self.record.add("workspace.opened", settings={"folder": _workspace.loading_folder(self.viewer)},
                            message="the workspace has no experiment record (saved before 0.44)")
        self.restored = False


# ---- cytometry snapshots --------------------------------------------------------------------

def cytometry_snapshot(state):
    """What the record follows of a cytometry analysis: each level's objects, gates,
    phenotypes (with their rules) and analyses."""
    snap = {}
    for _, name in state.level_tree():
        level = state.level(name)
        info = state._info.get(name, {})
        from ._cytometry import _image_gate_to_json

        gates = {}
        names = {g.id: g.name for g in level.gates}

        def within(item):  # what a gate was drawn within, by name (a protocol replays it)
            kind, key = level.scope.get(item) or (None, None)
            if kind == "gate":
                return ["gate", names.get(key, key)]
            return [kind, key] if kind in ("phenotype", "image", "selection") else None

        for g in level.gates:
            gates[g.id] = {"id": g.id, "name": g.name, "x": g.x_axis, "y": g.y_axis, "parent": g.parent_id,
                           "vertices": [[float(a) for a in v] for v in g.vertices],
                           "within": ["gate", names[g.parent_id]] if g.parent_id in names else within(("gate", g.id))}
        for gname, g in level.image_gates.items():
            gates["image:" + gname] = {"name": gname, "kind": "drawn on the image",
                                       "gate": {k: v for k, v in _image_gate_to_json(g).items() if k != "color"},
                                       "within": within(("image", gname))}
        snap[name] = {
            "source": level.source, "layer": level.layer_name,
            "kind": info.get("kind"), "parent": info.get("parent"),
            "gates": gates,
            "phenotypes": {p.name: {"rule": p.rule, "parent": p.parent} for p in level.tree},
            "analyses": {k: json.loads(json.dumps(v, default=str)) for k, v in (level.analyses or {}).items()},
        }
    return snap


def cytometry_changes(before, after):
    """(event key, settings) for each difference between two snapshots."""
    out = []
    for level, now_ in after.items():
        was = before.get(level)
        if was is None and now_["parent"] is not None:
            out.append(("cytometry.level.added", {"level": level, "kind": now_["kind"], "parent": now_["parent"]}))
            was = {"gates": {}, "phenotypes": {}, "analyses": {}, "source": None}
        was = was or {"gates": {}, "phenotypes": {}, "analyses": {}, "source": None}
        if now_["source"] != was.get("source") and now_["source"]:
            out.append(("cytometry.objects", {"level": level, "source": now_["source"], "layer": now_["layer"]}))
        for kind, key in (("gate", "gates"), ("phenotype", "phenotypes"), ("analysis", "analyses")):
            old, new = was.get(key) or {}, now_.get(key) or {}
            for k in new:
                if k not in old:
                    out.append((f"cytometry.{kind}.added", _cyto_settings(level, kind, k, new[k])))
                elif new[k] != old[k] and kind != "analysis":
                    out.append((f"cytometry.{kind}.changed", _cyto_settings(level, kind, k, new[k], old[k])))
            for k in old:
                if k not in new:
                    out.append((f"cytometry.{kind}.removed", _cyto_settings(level, kind, k, old[k])))
    for level, was in before.items():
        if level not in after:
            out.append(("cytometry.level.removed", {"level": level}))
    return out


def _cyto_settings(level, kind, key, value, old=None):
    name = value.get("name", key) if kind == "gate" else key
    s = {"level": level, "name": name}
    if kind == "analysis":
        s["settings"] = value
    else:
        s.update({k: v for k, v in value.items() if k != "name"})
    if old is not None:
        s["before"] = {k: v for k, v in old.items() if k != "name"}
    return s


# ---- the workspace extension ----------------------------------------------------------------

def _save(viewer, folder):
    tracker = _trackers.get(viewer)
    if tracker is None:  # nothing was recorded for this viewer (no IBIF panel opened)
        return None
    tracker.close_edits()
    tracker.record.add("workspace.saved", settings={"folder": str(folder)})
    tracker.record.save(folder / "record.json")
    return {"file": "record.json", "entries": len(tracker.record)}


def _load(viewer, folder, data):
    from . import _workspace

    tracker = track(viewer)
    replace = _workspace.loading_replaces(viewer)
    path = folder / (data or {}).get("file", "record.json")
    try:
        saved = ExperimentRecord.load(path)
    except FileNotFoundError:
        return ["the experiment record was not found in the workspace"]
    if replace:
        tracker.record = _replaced(tracker.record, saved)
    else:
        tracker.record.extend(saved.entries)
    tracker.record.add("workspace.opened", settings={"folder": str(folder), "replaced": bool(replace)})
    tracker.restored = True
    return []


def _replaced(current, saved):
    """The saved record, carrying on in this session: the panels listening to the current
    one are moved over to it."""
    saved._listeners = current._listeners
    for callback in list(saved._listeners):
        try:
            callback(None)  # None: the whole record changed
        except RuntimeError:
            pass
    return saved


def _register():
    from . import _workspace

    _workspace.register_extension("record", _save, _load)


_register()
