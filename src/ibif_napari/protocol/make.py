"""Make a protocol from the experiment record (RQ-PROT-02): follow the record back from the
chosen results (layers or tables, by id) to the files they came from, keeping only the
steps that led to them, in the order they were done. Trial runs, cancelled and failed runs,
and layers made and removed on the way are left out, because nothing chosen depends on them.
"""
from __future__ import annotations

from .format import RUNNER_STEPS, TOLERANCE_NM, Protocol
from .methods import _context

# Steps a protocol can repeat; other producers (a layer added by hand, a filament
# tracing...) cannot be part of one yet.
REPEATABLE_EVENTS = ("processing", "extract")


def make_protocol(entries, targets, name="", description="", author=""):
    """A Protocol that remakes `targets` (output ids: layer ids, or "table:<name>") from the
    files they came from. Raises ValueError if a target was not made by repeatable steps."""
    entries = [e for e in entries]
    ctx = _context(entries)
    producer = {}  # output id -> (entry, index)
    for e in entries:
        if e.get("status") != "finished":
            continue
        for i, o in enumerate(e.get("outputs") or []):
            if o.get("id"):
                producer[o["id"]] = (e, i)
    edits = {}
    for e in entries:
        if e["step"] in ("labels.edited", "segment.clicks") and e.get("status") == "finished":
            lid = ((e.get("inputs") or {}).get("labels") or {}).get("id")
            edits.setdefault(lid, []).append(e)

    targets = list(dict.fromkeys(targets))
    if not targets:
        raise ValueError("choose at least one result to make a protocol from")
    from . import cytometry as pc

    cyto = [t[len(pc.TARGET):] for t in targets if t.startswith(pc.TARGET)]  # Cytometry of these tables
    targets = [t for t in targets if not t.startswith(pc.TARGET)]
    targets += [f"table:{name}" for name in cyto if f"table:{name}" not in targets]
    missing = [t for t in targets if t not in producer]
    if missing:
        raise ValueError("not in the experiment record (made before it, or by hand): " + ", ".join(missing))

    needed = set()  # (entry id, output index)

    def need(output_id, path=()):
        if output_id not in producer:
            return
        e, i = producer[output_id]
        if (e["id"], i) in needed:
            return
        needed.add((e["id"], i))
        for ref in _refs(e):
            if isinstance(ref, dict) and ref.get("id"):
                need(ref["id"])

    for t in targets:
        need(t)

    proto_inputs, input_of = {}, {}  # dataset inputs; output id -> input key
    steps, ref_of, notes, manual = [], {}, [], {}
    order = {e["id"]: n for n, e in enumerate(entries)}
    used = sorted({eid for eid, _ in needed}, key=lambda eid: order[eid])
    by_id = {e["id"]: e for e in entries}

    def ref(r, what):
        """A protocol reference for a recorded input."""
        if not isinstance(r, dict) or not r.get("id"):
            raise ValueError(f"{what}: its input {r!r} is not linked to a layer in the record")
        if r["id"] in input_of:
            return input_of[r["id"]]
        if r["id"] in ref_of:
            return ref_of[r["id"]]
        shown = ctx["names"].get(r["id"], r.get("name"))
        raise ValueError(f"{what}: {shown} was not made by steps a protocol can repeat "
                         "(added by hand or opened before the record)")

    def new_id():
        return f"s{len(steps) + 1}"

    for eid in used:
        e = by_id[eid]
        key = e["step"]
        what = f"{e.get('title') or key} ({eid})"
        outs = e.get("outputs") or []
        if key == "file.opened":
            for i, o in enumerate(outs):
                if (eid, i) in needed:
                    input_of[o["id"]] = _add_input(proto_inputs, o, i)
            continue
        if key == "extract":
            s = e.get("settings") or {}
            what_ = s.get("what") or "current time point / position"
            images = (e.get("inputs") or {}).get("images") or []
            for i, o in enumerate(outs):
                if (eid, i) not in needed:
                    continue
                sid = new_id()
                steps.append({"id": sid, "key": "extract", "title": RUNNER_STEPS["extract"],
                              "name": _name(o, ctx), "params": {"what": what_},
                              "inputs": {"image": ref(images[i] if i < len(images) else None, what)}})
                ref_of[o["id"]] = sid
                if what_ != "maximum projection":
                    notes.append(f"{sid}: '{_name(o, ctx)}' was one time point / position; the protocol "
                                 "runs every time point and position (restrict it with the protocol's scope)")
            continue
        if key == "processing":
            s = e.get("settings") or {}
            images = (e.get("inputs") or {}).get("images") or []
            refs = [ref(r, what) for r in images]
            sid = new_id()
            names = [r.get("name") for r in images]
            ports = [_port_name(r) for r in refs]
            pipeline = {"steps": [{"key": x.get("key"), "params": _port_params(x, names, ports),
                                   "enabled": True} for x in s.get("steps") or []]}
            params = {"pipeline": pipeline}
            if s.get("reference"):
                params["reference"] = _channel_of(s["reference"], images, refs)
            steps.append({"id": sid, "key": "processing", "title": RUNNER_STEPS["processing"],
                          "name": ", ".join(_name(o, ctx) for o in outs), "params": params, "inputs": {"images": refs}})
            for i, o in enumerate(outs):
                if o.get("port"):  # a channel the pipeline made, e.g. a dye
                    ref_of[o["id"]] = f"{sid}:{o['port']}"
                    continue
                if o.get("processed_from") in names:
                    i = names.index(o["processed_from"])
                if i < len(refs):
                    ref_of[o["id"]] = f"{sid}:{_port_name(refs[i])}"
            if s.get("scope") and s["scope"] != "all":
                notes.append(f"{sid}: Processing ran on one position; the protocol processes every position")
            continue
        from .. import steps as _steps

        try:
            step = _steps.get(key)
        except ValueError:
            raise ValueError(f"{what}: this kind of step cannot be repeated by a protocol yet") from None
        sid = new_id()
        inputs = {}
        for port, val in (e.get("inputs") or {}).items():
            if val in (None, [], ""):
                continue
            inputs[port] = [ref(v, what) for v in val] if isinstance(val, list) else ref(val, what)
        params = step.check_params(e.get("settings") or {})
        ports = [p.name for p in step.outputs]
        entry = {"id": sid, "key": key, "title": step.title, "name": _name(outs[0], ctx) if outs else sid,
                 "names": {ports[i]: _name(o, ctx) for i, o in enumerate(outs) if i < len(ports)},
                 "params": params, "inputs": inputs}
        if step.gpu:
            entry["run_on"] = "gpu"
        steps.append(entry)
        for i, o in enumerate(outs):
            port = ports[i] if i < len(ports) else ports[0]
            ref_of[o["id"]] = sid if i == 0 else f"{sid}:{port}"
            if edits.get(o["id"]):
                n = sum(int(s.get("strokes") or s.get("objects") or 1)
                        for s in (x.get("settings") or {} for x in edits[o["id"]]))
                manual[sid] = {"kind": "labels.edited", "rule": "skip",
                               "note": f"{_name(o, ctx)} was corrected by hand ({n} edit{'s' if n != 1 else ''}); "
                                       "a batch uses the automatic result"}
        if e.get("region"):
            manual.setdefault(sid, {"kind": "region", "rule": "per dataset", "drop_outside": True,
                                    "note": f"{step.title} ran on a painted region; a batch uses the region "
                                            "chosen for each dataset (the whole image by default)"})
    _cyto_last = {}
    for table in cyto:
        _cyto_last[table] = _add_cytometry(entries, table, producer, {**input_of, **ref_of}, steps, proto_inputs, manual, notes, new_id)
    keep = [_cyto_last[t] for t in cyto if t in _cyto_last]  # the last Cytometry step of each table
    for t in targets:
        r = ref_of.get(t)
        if r is None:  # a file's channel chosen as a result: nothing to make
            continue
        sid = r.split(":", 1)[0]
        if sid not in keep:
            keep.append(sid)
    keep.sort(key=lambda sid: int(sid[1:]))  # in step order, whatever order the results were chosen in
    for sid, m in manual.items():
        notes.append(f"{sid}: {m['note']}")
    protocol = Protocol(name=name, description=description, author=author, steps=steps, inputs=proto_inputs,
                        keep=keep, manual=manual, notes=notes)
    protocol.check()
    return protocol


def _add_cytometry(entries, table, producer, ref_of, steps, proto_inputs, manual, notes, new_id):
    """The Cytometry steps that repeat the gates, phenotypes and classifiers applied to
    `table` (a measurement table made by a step of the protocol)."""
    from . import cytometry as pc

    tid = f"table:{table}"
    if tid not in ref_of:
        raise ValueError(f"Cytometry: the table {table!r} was not made by steps a protocol can repeat")
    made, extra = pc.from_record(entries, table)
    notes.extend(extra)
    if not made:
        raise ValueError(f"Cytometry: nothing was gated or classified in {table!r}")
    renames = _renames(producer[tid][0], ref_of, steps, proto_inputs)
    source, analysis, gated = ref_of[tid], {"actions": []}, set()
    for n, (kind, data) in enumerate(made, 1):
        sid = new_id()
        if kind == "gates":
            analysis = data
            drawn = [a for a in data["actions"] if a["do"] in ("gate", "image gate")]
            step = {"id": sid, "key": "cytometry.gate", "title": "Cytometry: gates and phenotypes",
                    "name": f"{table} cytometry" if n == len(made) else f"{table} gated ({sid})",
                    "names": {"counts": f"{table} counts" if n == len(made) else f"{table} counts ({sid})"},
                    "params": {"analysis": data, "renames": renames, "image_gates": "apply"},
                    "inputs": {"table": source}}
            if drawn:
                new = [a["name"] for a in drawn if a["name"] not in gated]
                shown = new or [a["name"] for a in drawn]
                names = ", ".join(f"'{g}'" for g in shown)
                gates = f"the drawn gate{'s' if len(shown) != 1 else ''} {names}"
                note = (f"{gates} {'are' if len(shown) != 1 else 'is'} applied with the same limits to every dataset"
                        if new else f"repeats {gates}, applied with the same limits to every dataset")
                manual[sid] = {"kind": "gate", "rule": "apply", "note": note}
                gated.update(a["name"] for a in drawn)
        else:
            step = {"id": sid, "key": "cytometry.classify", "title": "Cytometry: classify with a trained model",
                    "name": f"{table} cytometry" if n == len(made) else f"{table} {data['name']} ({sid})",
                    "params": {"model": data.get("model") or "", "model_name": data.get("model_name") or "",
                               "model_hash": data.get("model_hash") or "", "name": data["name"],
                               "population": pc.population_rule(data.get("population") or ["all"], analysis),
                               "renames": renames},
                    "inputs": {"table": source}}
        steps.append(step)
        source = sid
    return source


def _renames(entry, ref_of, steps, proto_inputs):
    """{channel name in the session: its name in a batch} for the channels a measurement
    table was measured in (its columns are named after them)."""
    from .format import Protocol, is_step_ref, split_ref

    temp = Protocol(steps=steps, inputs=proto_inputs, made_with={})
    out = {}
    for r in (entry.get("inputs") or {}).get("channels") or []:
        ref = ref_of.get(r.get("id")) if isinstance(r, dict) and r.get("name") else None
        if ref is None:
            continue
        if is_step_ref(ref):
            sid, port = split_ref(ref)
            step = next(s for s in steps if s["id"] == sid)
            name = temp.output_name(step, port or temp.output_ports(step)[0])
        else:
            name = ref
        if r["name"] != name:
            out[r["name"]] = name
    return out


def _refs(e):
    for val in (e.get("inputs") or {}).values():
        yield from (val if isinstance(val, list) else [val])


def _name(output, ctx):
    return ctx["names"].get(output.get("id"), output.get("name")) or ""


def _port_params(step, names, ports):
    """A recorded Processing step's settings, with the channels its mixing matrix names (layers
    of the session) called as they are in the protocol."""
    from .._processing import unmixing

    params = dict(step.get("params") or {})
    matrix = params.get("matrix")
    if step.get("key") == unmixing.KEY and matrix and not matrix.get("lambda"):
        try:
            used = unmixing.match_channels(matrix, names)
        except ValueError:  # channels an earlier step made: they keep their names
            return params
        to_port = dict(zip(names, ports))
        params["matrix"] = unmixing.rename_channels(matrix, {c: to_port[u] for c, u in zip(matrix["channels"], used)})
    return params


def _port_name(ref):
    return ref.split(":", 1)[1] if ":" in ref else ref


def _channel_of(reference, images, refs):
    for img, r in zip(images, refs):
        if isinstance(img, dict) and img.get("name") == reference:
            return _port_name(r)
    return _port_name(refs[0]) if refs else reference


def _add_input(inputs, output, position):
    """A dataset input for an opened channel: matched by its channel name, then emission."""
    channel = output.get("channel") or output.get("name") or f"C{position}"
    key, n = channel, 2
    while key in inputs:
        key, n = f"{channel} {n}", n + 1
    spec = {"name": channel, "position": int(position)}
    if output.get("emission_nm"):
        spec["emission_nm"] = float(output["emission_nm"])
        spec["tolerance_nm"] = TOLERANCE_NM
    inputs[key] = spec
    return key
