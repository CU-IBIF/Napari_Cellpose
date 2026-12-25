"""The protocol runner: applies a protocol to datasets on this computer, without napari or
Qt (RQ-BAT-01, 04). `ibif-napari-run protocol.json data/*.nd2 --out results/`.

For each dataset it matches the protocol's inputs to the file's channels, runs the steps in
order over every time point and position (or the protocol's scope), one block at a time, and
writes, in `<out>/<dataset>/`:

- the kept labels as TIFF and tables as CSV;
- `record.json`, the dataset's experiment record (every step, its settings and timings);
- `report.json` and `report.md`: input matches, steps, settings, versions, timings,
  warnings and object counts;
- `<dataset>.ibif`, a workspace that opens in IBIF napari with the image, the kept layers
  and tables, and the record (unless turned off).

A checkpoint is written after every step (`.checkpoint/`), keyed by the protocol's hash and
the dataset's fingerprint, so a batch run again resumes: finished datasets are skipped and
a dataset stopped part-way continues after its last finished step (RQ-BAT-07). After all
datasets, `<out>/pooled/<table>.csv` joins each table over the datasets, with a `dataset`
column, and `<out>/batch.json` lists what happened to each.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
import uuid
from pathlib import Path

import numpy as np

from .datasets import check_dataset, find_datasets, match_inputs, open_datasets
from .format import Protocol, _ref_name, is_step_ref, split_ref
from .record import ExperimentRecord, environment, file_info, now

CHECKPOINT = ".checkpoint"


class Cancelled(Exception):
    pass


class Value:
    """A step's output (or a dataset input) inside the runner: an array with its axes, or a table."""

    def __init__(self, data, axes=None, kind="image", name="", nm=None):
        self.data, self.axes, self.kind, self.name = data, axes, kind, name
        self.nm = nm  # the wavelengths along a lambda stack's "L" axis


def _safe(name):
    return "".join(c if c.isalnum() or c in " -_.()[]" else "_" for c in str(name)).strip() or "output"


# ---- one dataset ------------------------------------------------------------------------------

def run_protocol(protocol, dataset, out, *, backends=None, progress=None, cancelled=None, workspace=True,
                 resume=True, region=None, region_file=None):
    """Run `protocol` on one `Dataset`; writes into `out` (its folder) and returns the report.
    `region` (a `regions.Region` on the dataset's grid, or None for the whole image)
    restricts the protocol's segmentation steps (RQ-BAT-10); `region_file` is where the batch
    stored it, for the report."""
    out = Path(out)
    say = progress or (lambda message: None)
    stop = cancelled or (lambda: False)
    backends = {} if backends is None else backends
    phash, dfp = protocol.hash(), dataset.fingerprint()
    if region is not None:
        from .regions import fits

        problem = fits(region, dataset)
        if problem:
            raise ValueError(f"{dataset.name}: {problem}")
        dfp = f"{dfp}+{region.fingerprint()}"  # another region: another result
    ck = out / CHECKPOINT
    state = _state(ck, phash, dfp) if resume else None
    if state and state.get("finished") and (out / "report.json").exists():
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        report["resumed"] = "already finished: skipped"
        say(f"{dataset.name}: already finished with this protocol, skipped")
        return report
    if state is None:
        if ck.exists():
            shutil.rmtree(ck)
        state = {"protocol": phash, "dataset": dfp, "done": [], "finished": False}
    out.mkdir(parents=True, exist_ok=True)
    ck.mkdir(exist_ok=True)
    _write_json(ck / "state.json", state)

    started = time.monotonic()
    record = ExperimentRecord()
    record.add("session.started", settings=environment())
    warnings = list(protocol.notes)
    matches = match_inputs(protocol, dataset)
    ok, lines = check_dataset(protocol, dataset)
    report = {"dataset": dataset.name, "file": dataset.path, "image": dataset.image, "fingerprint": dfp,
              "protocol": {"name": protocol.name, "hash": phash}, "started": now(), "inputs": lines,
              "steps": [], "warnings": warnings, "versions": environment()["packages"], "status": "running",
              "region": region.info(region_file) if region is not None else {"source": "whole image"}}
    if not ok:
        report.update(status="failed", message="the dataset does not match the protocol: " + "; ".join(
            line for line in lines if "not matched" in line or "differ" in line or "needs" in line or "scope" in line))
        _finish(out, report, record)
        return report

    values, ids = {}, {}
    scope = _scope_index(dataset, protocol)
    opened = []
    for key, (channel, how) in matches.items():
        if channel is None:
            continue
        values[key] = Value(_scoped(channel.data, channel.axes, scope), channel.axes, "image", key,
                            nm=(channel.metadata or {}).get("ibif_lambda_nm"))
        ids[key] = "L" + uuid.uuid4().hex[:8]
        opened.append({"id": ids[key], "name": channel.layer_name, "kind": "image", "channel": channel.name,
                       "input": key})
    record.add("file.opened", settings=file_info(dataset.path) or {}, outputs=opened)
    axis_scale = {a: float(s) for a, s in zip(dataset.channels[0].axes, dataset.channels[0].scale)}

    for step in protocol.enabled():
        sid = step["id"]
        if stop():
            raise Cancelled()
        t0 = time.monotonic()
        title = protocol.title(step)
        params = protocol.params(step)
        manual = (protocol.manual or {}).get(sid)
        if manual and manual.get("rule") == "stop" and not (manual["kind"] == "region" and region is not None):
            why = {"region": "has no region", "gate": "has gates to check on this dataset"}.get(
                manual["kind"], "is a manual step")
            report.update(status="needs review", message=f"{sid} ({title}) {why}: stopped for review")
            break
        restrict = region if region is not None and sid in protocol.region_steps() else None
        say(f"{dataset.name}: {sid} {title}")
        try:
            outputs = _load_checkpoint(ck, protocol, step) if sid in state["done"] else None
            reused = outputs is not None
            if outputs is None:
                outputs = _run_step(protocol, step, values, axis_scale, backends, say, stop,
                                    f"{dataset.name}: {sid}", region=restrict)
                _save_checkpoint(ck, protocol, step, outputs)
                state["done"].append(sid)
                _write_json(ck / "state.json", state)
        except Cancelled:
            raise
        except Exception as e:
            seconds = round(time.monotonic() - t0, 3)
            record.add(step["key"], title=title, settings=params,
                       inputs=_named_inputs(step, values, ids), status="failed", message=f"{type(e).__name__}: {e}")
            report["steps"].append({"id": sid, "key": step["key"], "title": title, "status": "failed",
                                    "seconds": seconds, "message": f"{type(e).__name__}: {e}"})
            report.update(status="failed", message=f"{sid} ({title}) failed: {e}", traceback=traceback.format_exc())
            break
        seconds = round(time.monotonic() - t0, 3)
        made = []
        for port, value in outputs.items():
            ref = f"{sid}:{port}"
            values[ref] = value
            if port == protocol.output_ports(step)[0]:
                values[sid] = value
            ids[ref] = "table:" + value.name if value.kind == "table" else "L" + uuid.uuid4().hex[:8]
            made.append({"id": ids[ref], "name": value.name, "kind": value.kind, "port": port,
                         **_counts(value)})
        first_port = f"{sid}:{protocol.output_ports(step)[0]}"
        if first_port in ids:
            ids[sid] = ids[first_port]
        run = uuid.uuid4().hex[:12]
        extra = {"resumed": True} if reused else {}
        if restrict is not None:
            extra["region"] = {"source": restrict.source, "fingerprint": restrict.fingerprint(),
                               "drop_outside": protocol.drop_outside(step)}
        record.add(step["key"], title=title, settings=params, inputs=_named_inputs(step, values, ids),
                   outputs=made, seconds=seconds, run=run, protocol_step=sid,
                   ran_on=where_ran(step, backends), **extra)
        entry = {"id": sid, "key": step["key"], "title": title, "status": "finished", "seconds": seconds,
                 "settings": params, "outputs": made, "ran_on": where_ran(step, backends)}
        if restrict is not None:
            entry["region"] = extra["region"]
        if reused:
            entry["resumed"] = "reused from the checkpoint"
        if manual:
            entry["manual"] = manual
            if manual["kind"] == "region":
                warnings.append(f"{sid}: segmented {'in ' + region.source if restrict is not None else 'the whole image'}"
                                f" (region rule: {manual['rule']})")
            else:
                warnings.append(f"{sid}: {manual.get('note') or manual['kind']} (rule: {manual['rule']})")
        report["steps"].append(entry)
        for port, value in outputs.items():
            value._run = {"key": step["key"], "settings": params, "run": run, "protocol_step": sid}
    else:
        report["status"] = "finished"

    kept = _write_outputs(protocol, values, out)
    report["outputs"] = kept
    report["seconds"] = round(time.monotonic() - started, 3)
    if workspace and report["status"] == "finished":
        try:
            report["workspace"] = str(_write_workspace(out, dataset, matches, protocol, values, ids, record))
        except Exception as e:  # results are written; a workspace is a convenience
            warnings.append(f"the workspace could not be written: {e}")
    if report["status"] == "finished":
        state["finished"] = True
        _write_json(ck / "state.json", state)
        for f in ck.iterdir():  # the step results are written out: keep only what says so
            if f.name != "state.json":
                f.unlink()
    _finish(out, report, record)
    return report


def _state(ck, phash, dfp):
    try:
        state = json.loads((ck / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return state if state.get("protocol") == phash and state.get("dataset") == dfp else None


def _scope_index(dataset, protocol):
    return {a: span for a, span in (protocol.scope or {}).items() if a in dataset.axes}


def _scoped(data, axes, scope):
    if not scope:
        return data
    index = tuple(slice(scope[a][0], scope[a][1] + 1) if a in scope else slice(None) for a in axes)
    return data[index]


def _counts(value):
    if value.kind == "table":
        return {"rows": int(len(value.data))}
    if value.kind == "labels":
        a = np.asarray(value.data)
        return {"objects": int(len(np.unique(a[a > 0]))) if a.size else 0, "max_label": int(a.max()) if a.size else 0}
    return {}


# ---- running a step ---------------------------------------------------------------------------

def _resolve(ref, values):
    if ref in values:
        return values[ref]
    if is_step_ref(ref):
        sid, port = split_ref(ref)
        if port is None and sid in values:
            return values[sid]
    raise ValueError(f"{ref} has no value (was its step run?)")


def _run_step(protocol, step, values, axis_scale, backends, say, stop, where, region=None):
    key, params, inputs = step["key"], protocol.params(step), step.get("inputs") or {}
    if key == "processing":
        return _run_processing(protocol, step, values, axis_scale, say, backends)
    if key == "extract":
        src = _resolve(inputs["image"], values)
        port = protocol.output_ports(step)[0]
        if params["what"] == "maximum projection":
            z = src.axes.index("Z")
            data = _block_max(src.data, z)
            return {port: Value(data, src.axes.replace("Z", ""), "image", protocol.output_name(step, port))}
        return {port: Value(src.data, src.axes, "image", protocol.output_name(step, port))}
    from .. import steps as _steps

    spec = _steps.get(key)
    resolved = {}
    for port in spec.inputs:
        ref = inputs.get(port.name)
        if ref in (None, [], ""):
            continue
        if isinstance(ref, list):
            resolved[port.name] = [(r, _resolve(r, values)) for r in ref]
        else:
            resolved[port.name] = (ref, _resolve(ref, values))
    if spec.inputs and all(p.kind == "table" for p in spec.inputs):
        return _run_table_step(protocol, step, spec, resolved, params, backends, say, where)
    # The input that sets the axes and size: the first one (a list, for a step of channels only).
    first = next((v for v in resolved.values() if not isinstance(v, list)), None)
    first = (first if first is not None else next(iter(resolved.values()))[0])[1]
    axes = first.axes
    spatial = "".join(a for a in axes if a in "ZYX")
    lead = len(axes) - len(spatial)
    shape = np.shape(first.data)
    backend = _backend(spec, backends, step)
    ctx = _steps.Context(spacing=tuple(axis_scale.get(a, 1.0) for a in spatial),
                         origin=(0.0,) * len(spatial), backend=backend,
                         remote=backend is not None and not getattr(backend, "local", True), where="")
    crop, painted = None, None
    if region is not None:
        from .regions import crop_and_mask

        crop, painted = crop_and_mask(region, spatial, shape[lead:], ctx.spacing)
        if crop is None:
            raise ValueError("the region is outside the image")
        if not protocol.drop_outside(step):
            painted = None
    cut = tuple(slice(*crop[a]) if crop and a in crop else slice(None) for a in spatial)
    if crop is not None:  # where the crop starts, for a step that says where things are
        ctx.origin = tuple((s.start or 0) * d for s, d in zip(cut, ctx.spacing))
    classes = _classes_of(protocol, inputs.get("labels"), values) if key == "measure" else None
    if spec.prepare is not None:
        for message in spec.start(params, ctx):
            if message:
                say(f"{where}: {message}")
    outs = {p.name: None for p in spec.outputs}
    tables = []
    positions = list(np.ndindex(*shape[:lead]))
    lead_names = list(axes[:lead])
    for n, pos in enumerate(positions):
        if stop():
            raise Cancelled()
        block = {}
        for name, val in resolved.items():
            if isinstance(val, list):
                arrays = [np.asarray(v.data[pos])[cut] for _, v in val]
                if key == "measure":
                    block[name] = {v.name: a for (_, v), a in zip(val, arrays)}
                else:
                    block[name] = arrays
            else:
                block[name] = np.asarray(val[1].data[pos])[cut]
        if crop is not None and "mask" in {p.name for p in spec.inputs}:
            block["mask"] = painted
        if len(positions) > 1:
            ctx.where = f" ({', '.join(f'{a}{i}' for a, i in zip(lead_names, pos))})"
        result = None
        gen = spec.execute(block, params, ctx)
        try:
            while True:
                message = next(gen)
                if isinstance(message, str) and message:
                    say(f"{where}{ctx.where}: {message}")
        except StopIteration as done:
            result = done.value
        for p in spec.outputs:
            got = result.get(p.name)
            if got is None:
                continue
            if p.kind == "table":
                for a, i in zip(reversed(lead_names), reversed(pos)):
                    got.insert(0, a, i)
                tables.append(got)
            else:
                full = shape[lead:] if crop is not None else np.shape(got)  # a region's objects go back in place
                if outs[p.name] is None:
                    outs[p.name] = np.zeros(tuple(shape[:lead]) + tuple(full), np.asarray(got).dtype)
                arr = outs[p.name]
                if np.asarray(got).dtype != arr.dtype:
                    arr = outs[p.name] = arr.astype(np.result_type(arr.dtype, np.asarray(got).dtype))
                arr[pos + cut] = got
    out = {}
    for p in spec.outputs:
        name = protocol.output_name(step, p.name)
        if p.kind == "table":
            import pandas as pd

            if tables:
                table = pd.concat(tables, ignore_index=True)
                if classes is not None:  # the objects were found with their class (Detect + classify)
                    from .. import _detect

                    table = _detect.add_class_columns(table, classes)
                out[p.name] = Value(table, None, "table", name)
        elif outs[p.name] is not None:
            out[p.name] = Value(outs[p.name], axes, "labels" if p.kind in ("labels", "mask") else "image", name)
    return out


def _classes_of(protocol, ref, values):
    """The classes of the objects `ref` (a step's labels), when Detect + classify made them, or
    made the objects they were grown from and share numbers with; else None. (In napari the
    layers' metadata carry them the same way.)"""
    from .. import _detect

    while is_step_ref(ref):
        sid, port = split_ref(ref)
        step = protocol.step(sid)
        if step["key"] == "segment.detect":
            table = values.get(f"{sid}:classes")
            if table is None or port not in (None, "labels"):
                return None
            params = protocol.params(step)
            return _detect.class_info(table.data, params["model"], params["name"])
        if not step["key"].startswith("secondary.") or step["key"] == "secondary.logic" or port == "inclusions":
            return None
        ref = (step.get("inputs") or {}).get("objects")
    return None


def _run_table_step(protocol, step, spec, resolved, params, backends, say, where):
    """A step over whole tables (every time point and position at once), e.g. Cytometry."""
    from .. import steps as _steps

    block = {}
    for name, val in resolved.items():
        value = val[1]
        if value.kind != "table":
            raise ValueError(f"{name}: {value.name} is not a table")
        block[name] = value.data
    ctx = _steps.Context(backend=_backend(spec, backends, step))
    gen = spec.execute(block, params, ctx)
    try:
        while True:
            message = next(gen)
            if isinstance(message, str) and message:
                say(f"{where}: {message}")
    except StopIteration as done:
        result = done.value
    return {p.name: Value(result[p.name], None, "table", protocol.output_name(step, p.name))
            for p in spec.outputs if result.get(p.name) is not None}


def _block_max(data, axis):
    return np.asarray(data).max(axis=axis)


CELLPOSE_BACKEND = "IBIF_NAPARI_CELLPOSE_BACKEND"  # a stand-in Cellpose module (tests and V&V only)
SERVER_STEPS = ("segment.cellpose",)
DEEP_SECONDARY = ("secondary.structures_deep", "secondary.cells_deep")  # Cellpose or StarDist ("finder")  # steps a facility server runs (it runs Cellpose and pipelines)


def _backend(spec, backends, step=None):
    """Where a GPU step runs: on the server given (`backends["server"]`, for steps marked
    "run_on": "gpu" that it can run), the process given for the step, else this computer."""
    if not spec.gpu:
        return None
    server = backends.get("server")
    if server is not None and spec.key in SERVER_STEPS and (step or {}).get("run_on") == "gpu":
        return server
    if spec.key in backends:
        return backends[spec.key]
    stardist_finder = spec.key in DEEP_SECONDARY and ((step or {}).get("params") or {}).get("finder") == "stardist"
    if spec.key == "segment.stardist" or stardist_finder:
        from .. import _stardist

        return _stardist.get_process()
    if spec.key == "segment.instanseg":
        from .. import _instanseg

        return _instanseg.get_process()
    if spec.key == "segment.detect":
        from .. import _detect

        return _detect.get_process()
    from .. import _process

    if os.environ.get(CELLPOSE_BACKEND):
        key = "_standin"
        if key not in backends:
            backends[key] = _process.CellposeProcess(backend=os.environ[CELLPOSE_BACKEND])
        return backends[key]
    return _process.get_process()


def where_ran(step, backends):
    """Where a step ran, for the record and the report."""
    server = (backends or {}).get("server")
    if server is not None and step.get("run_on") == "gpu" and (
            step["key"] in SERVER_STEPS or step["key"] == "processing"):
        return getattr(server, "name", "a server")
    return "this computer"


def _run_processing(protocol, step, values, axis_scale, say, backends=None):
    from .._processing import bands
    from .._processing.base import Stack
    from .._processing.pipeline import Pipeline

    params = step.get("params") or {}
    refs = step["inputs"]["images"]
    names = [_ref_name(r) for r in refs]
    srcs = [_resolve(r, values) for r in refs]
    axes = srcs[0].axes.replace("L", "")
    channels, emission = {}, {}
    for name, v in zip(names, srcs):
        if "L" in v.axes:  # a lambda stack: a channel per band
            each, _, nms = bands.split(name, np.asarray(v.data), v.axes, v.nm)
            channels.update(each)
            emission.update(nms)
        else:
            channels[name] = np.asarray(v.data)
    spacing = {a: axis_scale.get(a, 1.0) for a in axes if a in "ZYX"}
    reference = params.get("reference") if params.get("reference") in channels else next(iter(channels))
    stack = Stack(channels, axes, spacing, reference, emission)
    pipeline = Pipeline.from_dict(params["pipeline"])
    server = (backends or {}).get("server")
    if server is not None and step.get("run_on") == "gpu":  # on the facility server, a position at a time
        gen = server.process(stack, pipeline)
        try:
            while True:
                message = next(gen)
                if message:
                    say(f"processing: {message}")
        except StopIteration as done:
            out_stack = done.value[0]
    else:
        out_stack = pipeline.run(
            stack, progress=lambda fraction, message="": say(f"processing: {message}") if message else None).stack
    out = {}
    for port in protocol.output_ports(step):
        name = protocol.output_name(step, port)
        if port in out_stack.channels:
            out[port] = Value(out_stack.channels[port], axes, "image", name)
        else:  # a lambda stack that was not unmixed: its bands together again
            v = srcs[names.index(port)]
            data = bands.join(out_stack.channels, port, v.nm, v.data.shape[v.axes.index("L")])
            out[port] = Value(data, "L" + axes, "image", name, nm=v.nm)
    return out


def _named_inputs(step, values, ids):
    out = {}
    for port, ref in (step.get("inputs") or {}).items():
        refs = ref if isinstance(ref, list) else [ref]
        named = [{"id": ids.get(r) or ids.get(r.split(":")[0]), "name": values[r].name if r in values else r,
                  "ref": r} for r in refs]
        out[port] = named if isinstance(ref, list) else named[0]
    return out


# ---- checkpoints ------------------------------------------------------------------------------

def _save_checkpoint(ck, protocol, step, outputs):
    meta = {}
    for port, v in outputs.items():
        base = f"{step['id']}_{_safe(port)}"
        if v.kind == "table":
            v.data.to_csv(ck / f"{base}.csv", index=False)
            meta[port] = {"file": f"{base}.csv", "kind": "table", "name": v.name}
        else:
            np.save(ck / f"{base}.npy", np.asarray(v.data), allow_pickle=False)
            meta[port] = {"file": f"{base}.npy", "kind": v.kind, "axes": v.axes, "name": v.name,
                          "nm": v.nm}
    _write_json(ck / f"{step['id']}.json", meta)


def _load_checkpoint(ck, protocol, step):
    try:
        meta = json.loads((ck / f"{step['id']}.json").read_text(encoding="utf-8"))
        out = {}
        for port, m in meta.items():
            if m["kind"] == "table":
                import pandas as pd

                out[port] = Value(pd.read_csv(ck / m["file"]), None, "table", m["name"])
            else:
                out[port] = Value(np.load(ck / m["file"], allow_pickle=False), m["axes"], m["kind"], m["name"],
                                  m.get("nm"))
        return out
    except (OSError, ValueError, KeyError):
        return None


# ---- outputs ----------------------------------------------------------------------------------

def _write_outputs(protocol, values, out):
    from .._workspace import write_tiff

    kept = []
    for sid in protocol.keep:
        try:
            step = protocol.step(sid)
        except KeyError:
            continue
        if not step.get("enabled", True):
            continue
        for port in protocol.output_ports(step):
            v = values.get(f"{sid}:{port}")
            if v is None:
                continue
            if v.kind == "table":
                path = out / f"{_safe(v.name)}.csv"
                v.data.to_csv(path, index=False)
            else:
                path = out / f"{_safe(v.name)}.tif"
                write_tiff(path, np.asarray(v.data))
            kept.append({"step": sid, "port": port, "name": v.name, "kind": v.kind, "file": path.name, **_counts(v)})
    return kept


def _finish(out, report, record):
    out.mkdir(parents=True, exist_ok=True)
    report.setdefault("finished", now())
    record.save(out / "record.json")
    _write_json(out / "report.json", report)
    (out / "report.md").write_text(report_markdown(report), encoding="utf-8")


def report_markdown(report):
    lines = [f"# Run report: {report['dataset']}", "",
             f"- File: `{report['file']}`" + (f" (image {report['image'] + 1})" if report.get("image") else ""),
             f"- Protocol: {report['protocol']['name'] or '(unnamed)'} (`{report['protocol']['hash']}`)",
             f"- Status: **{report['status']}**" + (f": {report['message']}" if report.get("message") else ""),
             "- Region: " + _region_line(report.get("region")),
             f"- Started {report['started']}, finished {report.get('finished', '')}"
             + (f", {report['seconds']:.1f} s" if report.get("seconds") is not None else ""), "",
             "## Inputs", ""] + [f"- {line}" for line in report["inputs"]] + ["", "## Steps", "",
                                                                             "| Step | What | Status | Seconds | Made |",
                                                                             "|---|---|---|---|---|"]
    for s in report["steps"]:
        made = "; ".join(f"{o['name']}" + (f" ({o['objects']} objects)" if "objects" in o else "")
                         + (f" ({o['rows']} rows)" if "rows" in o else "") for o in s.get("outputs", []))
        lines.append(f"| {s['id']} | {s['title']} | {s['status']}{' (resumed)' if s.get('resumed') else ''} | "
                     f"{s.get('seconds', '')} | {made or s.get('message', '')} |")
    lines += ["", "## Settings", ""]
    for s in report["steps"]:
        if s.get("settings") is not None:
            lines.append(f"- **{s['id']} {s['title']}**: " + ", ".join(
                f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in s["settings"].items()))
    if report.get("warnings"):
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in report["warnings"]]
    lines += ["", "## Software", "", ", ".join(f"{k} {v}" for k, v in sorted(report.get("versions", {}).items()))]
    return "\n".join(lines) + "\n"


def _region_line(info):
    if not info or info.get("source") == "whole image":
        return "whole image"
    return (f"{info['source']}, {info.get('pixels', '?')} px" + (f", stored as `{info['file']}`" if info.get("file") else "")
            + f" (fingerprint `{info['fingerprint']}`)")


def _write_json(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def _write_workspace(out, dataset, matches, protocol, values, ids, record):
    """A workspace that opens the dataset's image with the kept layers, tables and record."""
    from .. import _workspace

    folder = out / f"{_safe(dataset.name)}{_workspace.SUFFIX}"
    if folder.exists():
        shutil.rmtree(folder)
    (folder / "layers").mkdir(parents=True)
    layers = []
    for ch in dataset.channels:
        meta = {**{k: v for k, v in ch.metadata.items()}, "ibif_source": str(Path(dataset.path).resolve())}
        key = next((k for k, (c, _) in matches.items() if c is ch), None)
        if key is not None and key in ids:
            meta["ibif_output"] = {"id": ids[key], "entry": "e2"}
        layers.append({"name": ch.layer_name, "type": "image", "visible": True, "opacity": 1.0,
                       "blending": "additive", "scale": list(ch.scale), "translate": [0.0] * len(ch.scale),
                       "metadata": _workspace._jsonable(meta), "source": str(Path(dataset.path).resolve()),
                       "colormap": "gray", "contrast_limits": None, "gamma": 1.0, "rgb": False})
    scale_of = {a: float(s) for a, s in zip(dataset.channels[0].axes, dataset.channels[0].scale)}
    tables = {}
    n = 0
    for sid in protocol.keep:
        try:
            step = protocol.step(sid)
        except KeyError:
            continue
        for port in protocol.output_ports(step):
            ref = f"{sid}:{port}"
            v = values.get(ref)
            if v is None:
                continue
            if v.kind == "table":
                tables[v.name] = v
                continue
            rel = f"layers/{n:02d} {_workspace._safe(v.name)}.tif"
            n += 1
            _workspace.write_tiff(folder / rel, np.asarray(v.data))
            meta = {"ibif_axes": v.axes, "ibif_voxel_um": {a: scale_of.get(a) for a in "ZYX" if a in v.axes},
                    "ibif_output": {"id": ids.get(ref)}}
            if v.nm:
                meta["ibif_lambda_nm"] = v.nm
            if getattr(v, "_run", None):
                meta["ibif_step"] = {**v._run, "ibif_napari": record.entries[0]["settings"]["packages"].get(
                    "ibif-napari")}
            if v.kind == "image":
                layers.append({"name": v.name, "type": "image", "visible": True, "opacity": 1.0, "blending": "additive",
                               "scale": [scale_of.get(a, 1.0) for a in v.axes], "translate": [0.0] * len(v.axes),
                               "metadata": meta, "file": rel, "colormap": "gray", "contrast_limits": None,
                               "gamma": 1.0, "rgb": False})
            else:
                layers.append({"name": v.name, "type": "labels", "visible": True, "opacity": 0.7,
                               "blending": "translucent", "scale": [scale_of.get(a, 1.0) for a in v.axes],
                               "translate": [0.0] * len(v.axes), "metadata": meta, "file": rel})
    table_files = {}
    if tables:
        (folder / "measurements").mkdir()
    for name, v in tables.items():
        rel = f"measurements/{_workspace._safe(name)}.csv"
        v.data.to_csv(folder / rel, index=False)
        table_files[name] = rel
    record.save(folder / "record.json")
    state = {"format": _workspace.FORMAT, "version": _workspace.VERSION, "layers": layers, "dims": {},
             "camera": {}, "measurements": table_files,
             "extensions": {"record": {"file": "record.json", "entries": len(record)},
                            "measurements": {name: getattr(v, "_run", None) for name, v in tables.items()
                                             if getattr(v, "_run", None)}}}
    (folder / "workspace.json").write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")
    return folder


# ---- many datasets ----------------------------------------------------------------------------

def preflight(protocol, paths, pattern="*"):
    """Open every dataset and check it against the protocol, before any work (RQ-BAT-02).
    Returns [(dataset or None, name, ok, lines)]."""
    out = []
    for path in find_datasets(paths, pattern):
        try:
            datasets = open_datasets(path)
        except Exception as e:
            out.append((None, Path(path).name, False, [f"could not be opened: {e}"]))
            continue
        for ds in datasets:
            ok, lines = check_dataset(protocol, ds)
            out.append((ds, ds.name, ok, lines))
    names = [name for _, name, _, _ in out]
    for i, (ds, name, ok, lines) in enumerate(out):  # two files with the same name: keep both
        if names.count(name) > 1 and ds is not None:
            ds.name = f"{name} ({Path(ds.path).parent.name})"
            out[i] = (ds, ds.name, ok, lines)
    return out


def run_batch(protocol, paths, out, *, pattern="*", stop_on_fail=False, resume=True, workspace=True,
              backends=None, progress=print, cancelled=None, regions=None, checked=None):
    """Run `protocol` on every dataset in `paths` (files or folders), one after the other.
    `regions`: {dataset name: Region} (the others: whole image), or a folder of region files
    matched by name (RQ-BAT-09); each is stored as `<out>/regions/<dataset>.tif`. `checked`:
    a preflight already made (the batch dialog's). Returns the batch summary (also written to
    `<out>/batch.json`)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    protocol.save(out / "protocol.json")
    if checked is None:
        checked = preflight(protocol, paths, pattern)
    regions, region_problems = _regions_for(regions, checked)
    summary = {"protocol": {"name": protocol.name, "hash": protocol.hash()}, "started": now(), "datasets": []}
    for ds, name, ok, lines in checked:
        progress(f"{'ok  ' if ok else 'SKIP'} {name}" + ("" if ok else ": " + "; ".join(
            line for line in lines if "not matched" in line or "could not" in line or "differ" in line
            or "needs" in line or "scope" in line)))
    failed = [name for _, name, ok, _ in checked if not ok]
    if failed and stop_on_fail:
        summary.update(status="stopped", message="preflight failed for: " + ", ".join(failed),
                       datasets=[{"dataset": n, "status": "not run", "preflight": lines} for _, n, _, lines in checked])
        _write_json(out / "batch.json", summary)
        return summary
    pooled = {}
    for ds, name, ok, lines in checked:
        if ok and name in region_problems:
            ok, lines = False, lines + [f"region: {region_problems[name]}"]
        if not ok:
            summary["datasets"].append({"dataset": name, "status": "skipped", "preflight": lines})
            continue
        if cancelled is not None and cancelled():
            summary["datasets"].append({"dataset": name, "status": "cancelled"})
            continue
        folder = out / _safe(name)
        region, region_file = regions.get(name), None
        if region is not None:
            region_file = f"regions/{_safe(name)}.tif"
            region.save(out / region_file)
        try:
            report = run_protocol(protocol, ds, folder, backends=backends, progress=progress,
                                  cancelled=cancelled, workspace=workspace, resume=resume, region=region,
                                  region_file=region_file)
        except Cancelled:
            summary["datasets"].append({"dataset": name, "status": "cancelled", "folder": folder.name})
            break
        summary["datasets"].append({"dataset": name, "status": report["status"], "folder": folder.name,
                                    "message": report.get("message", ""), "resumed": report.get("resumed", ""),
                                    "seconds": report.get("seconds"), "region": report.get("region")})
        if report["status"] == "finished":
            for o in report.get("outputs", []):
                if o["kind"] == "table":
                    pooled.setdefault(o["name"], []).append((name, folder / o["file"]))
    if pooled:
        summary["pooled"] = pool_tables(out, pooled)
    states = [d["status"] for d in summary["datasets"]]
    summary["status"] = "finished" if states and all(s == "finished" for s in states) else (
        "cancelled" if "cancelled" in states else "finished with problems")
    summary["finished"] = now()
    _write_json(out / "batch.json", summary)
    progress(f"{states.count('finished')} of {len(states)} datasets finished; results in {out}")
    return summary


def pool_tables(out, pooled):
    """Write `<out>/pooled/<table>.csv` from {table: [(dataset, csv path)]}: each table over
    the datasets, with a `dataset` column. Returns the files written (relative to `out`)."""
    import pandas as pd

    (Path(out) / "pooled").mkdir(exist_ok=True)
    for table, parts in pooled.items():
        frames = []
        for dname, path in parts:
            f = pd.read_csv(path)
            f.insert(0, "dataset", dname)
            frames.append(f)
        pd.concat(frames, ignore_index=True).to_csv(Path(out) / "pooled" / f"{_safe(table)}.csv", index=False)
    return sorted(f"pooled/{_safe(t)}.csv" for t in pooled)


def describe(ds):
    """What a dataset is, as JSON (for a check run on a cluster): its name, file, image and
    grid, so regions can be drawn for it elsewhere."""
    ch = ds.channels[0]
    return {"name": ds.name, "path": ds.path, "image": ds.image, "axes": ch.axes,
            "shape": [int(n) for n in ch.data.shape], "scale": [float(x) for x in ch.scale],
            "channels": ds.describe()}


def _regions_for(regions, checked):
    """({name: Region}, {name: problem}) for the datasets of a batch."""
    if regions is None:
        return {}, {}
    if isinstance(regions, (str, Path)):
        from .regions import find_file, from_file

        found, problems = {}, {}
        for ds, name, _, _ in checked:
            if ds is None:
                continue
            f = find_file(regions, name)
            if f is None:
                continue
            try:
                found[name] = from_file(f, ds)
            except (OSError, ValueError) as e:
                problems[name] = str(e)
        return found, problems
    from .regions import fits

    by_name = {name: ds for ds, name, _, _ in checked if ds is not None}
    problems = {name: fits(r, by_name[name]) for name, r in regions.items() if r is not None and name in by_name}
    return ({k: v for k, v in regions.items() if v is not None},
            {k: v for k, v in problems.items() if v})


# ---- command line -----------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(
        prog="ibif-napari-run",
        description="Run an IBIF napari protocol on many datasets, without napari (results per dataset, "
                    "a run report each, and pooled tables).")
    p.add_argument("protocol", type=Path, help="the protocol (*.ibif-protocol.json)")
    p.add_argument("datasets", nargs="+", help="microscope files (ND2, CZI, LIF, TIFF) or folders of them")
    p.add_argument("--out", "-o", type=Path, required=False, help="results folder (default: ./results)")
    p.add_argument("--pattern", default="*", help="which files to take from folders (e.g. '*.nd2')")
    p.add_argument("--check", action="store_true", help="only check the datasets against the protocol")
    p.add_argument("--stop-on-fail", action="store_true",
                   help="run nothing if any dataset fails the check (default: skip it and go on)")
    p.add_argument("--no-resume", action="store_true", help="redo datasets and steps already finished")
    p.add_argument("--no-workspace", action="store_true", help="do not write a workspace per dataset")
    p.add_argument("--json", action="store_true", help="with --check: the result as JSON")
    p.add_argument("--server", default=None,
                   help="send the GPU steps (Cellpose, and pipelines marked for the GPU) to this facility "
                        "server, by its name under Servers… (or its URL with IBIF_NAPARI_SERVER_TOKEN set)")
    p.add_argument("--regions", type=Path, default=None,
                   help="a folder of region files (<dataset>.tif mask or <dataset>.csv shapes); "
                        "datasets without one are segmented whole")
    args = p.parse_args(argv)
    try:
        protocol = Protocol.load(args.protocol)
    except (OSError, ValueError) as e:
        print(f"ibif-napari-run: {args.protocol}: {e}", file=sys.stderr)
        return 2
    if args.check and args.json:
        rows = [dict(describe(ds) if ds is not None else {"name": name}, ok=ok, lines=lines)
                for ds, name, ok, lines in preflight(protocol, args.datasets, args.pattern)]
        print(json.dumps({"datasets": rows}))
        return 1 if any(not r["ok"] for r in rows) else 0
    if args.check:
        bad = 0
        for _, name, ok, lines in preflight(protocol, args.datasets, args.pattern):
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {name}")
            for line in lines:
                print(f"       {line}")
        return 1 if bad else 0
    backends = {}
    if args.server:
        try:
            backends["server"] = server_process(args.server)
        except ValueError as e:
            print(f"ibif-napari-run: {e}", file=sys.stderr)
            return 2
    summary = run_batch(protocol, args.datasets, args.out or Path("results"), pattern=args.pattern,
                        stop_on_fail=args.stop_on_fail, resume=not args.no_resume,
                        workspace=not args.no_workspace, regions=args.regions, backends=backends)
    return 0 if summary["status"] == "finished" else 1


def server_process(name):
    """A `RemoteProcess` for a saved server (by name) or a URL (token from the environment)."""
    from .._remote import RemoteProcess, load_servers

    for s in load_servers():
        if s.get("name") == name or s.get("url") == name:
            return RemoteProcess(s["url"], s.get("token", ""), name=s.get("name"), cafile=s.get("cafile") or None)
    if name.startswith(("http://", "https://")):
        token = os.environ.get("IBIF_NAPARI_SERVER_TOKEN", "")
        if not token:
            raise ValueError("set IBIF_NAPARI_SERVER_TOKEN to the server's access token")
        return RemoteProcess(name, token)
    raise ValueError(f"no saved server called {name!r} (add it under Servers… in the Cellpose panel)")


if __name__ == "__main__":
    sys.exit(main())
