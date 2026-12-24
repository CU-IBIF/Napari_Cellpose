"""Cytometry in protocols (P6): gates, phenotypes and trained classifiers applied to a
batch's tables exactly as the Cytometry workbench applies them.

A protocol's Cytometry steps rebuild the analysis on each dataset's table without napari:
a headless `Cytometry` (the workbench's own class) gets the table, then the gates and
phenotypes are added in the order they were made, through the same `add_gate`,
`add_image_gate` and `add_phenotype` the workbench calls, and a model is applied through
the same `apply_model` as the Classification tab. So the gate columns, phenotypes and
classes in a batch are the workbench's, by construction (VV-PROT-09).

An analysis, as a step's `analysis` setting, is plain JSON, in creation order:

    {"actions": [
      {"do": "gate", "name": "CD3+", "x": "asinh(CD3 mean/150)", "y": "volume (µm³)",
       "vertices": [[x, y], ...], "within": null | ["gate" | "phenotype" | "image", name]},
      {"do": "image gate", "name": "cortex", "gate": {"polygons": ...} | {"mask": ...},
       "within": ...},
      {"do": "phenotype", "name": "T cell", "rule": "`gate: CD3+`", "parent": null}]}

`renames` ({name in the session: name in the batch}) carries the column names of the
session (its layer names, e.g. "embryo1 DAPI mean") over to the batch's (its inputs,
"DAPI mean").
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

IN_PHENOTYPE = "in phenotype: "  # a batch table's column per phenotype: its objects (and its children's)
MODEL_DIRS = "IBIF_NAPARI_MODEL_DIRS"  # more folders to look for classifier models in (os.pathsep)


def headless(table, source="table"):
    """A Cytometry analysis of `table` without a viewer."""
    from .._cytometry import Cytometry

    state = Cytometry(None)
    state.source, state.layer_name = source, None
    state.table = table.reset_index(drop=True).copy()
    return state


# ---- renaming session columns to a batch's ------------------------------------------------------

def rename_column(name, renames):
    """`name` (a column, or an axis such as "asinh(e1 DAPI mean/150)") with the first
    part found in `renames` replaced: "e1 DAPI mean" -> "DAPI mean"."""
    from .._cytometry import axis_column, split_axis

    if not renames or not isinstance(name, str):
        return name
    column, transform, cofactor = split_axis(name)
    if column != name:
        new = rename_column(column, renames)
        return name if new == column else axis_column(new, transform, cofactor)
    for old in sorted(renames, key=len, reverse=True):  # the longest first ("e1 DAPI 2" before "e1 DAPI")
        new = renames[old]
        if name == old:
            return new
        for sep in (" ", ": "):
            if name.startswith(old + sep):
                return new + name[len(old):]
            if (": " + old + sep) in name:  # a joined table: "<layer>: <channel> mean"
                return name.replace(": " + old + sep, ": " + new + sep, 1)
    return name


def rename_rule(rule, renames, columns):
    """A phenotype rule with the session's column names written as the batch's."""
    if not renames or not rule:
        return rule
    from vtea_core.classes import column_references, rename_columns

    mapping = {}
    for written, _, _ in column_references(rule):
        new = rename_column(written, renames)
        if new != written:
            mapping[written] = new
    return rename_columns(rule, mapping) if mapping else rule


def renamed_analysis(analysis, renames):
    if not renames:
        return analysis
    out = []
    for a in analysis.get("actions") or []:
        a = dict(a)
        if a["do"] == "gate":
            a["x"], a["y"] = rename_column(a["x"], renames), rename_column(a["y"], renames)
        elif a["do"] == "phenotype":
            a["rule"] = rename_rule(a.get("rule") or "", renames, None)
        out.append(a)
    return {**analysis, "actions": out}


# ---- gates and phenotypes -----------------------------------------------------------------------

def check_analysis(analysis):
    """ValueError unless `analysis` is a list of known actions with what each needs."""
    actions = analysis.get("actions")
    if not isinstance(actions, list):
        raise ValueError("the analysis needs a list of actions")
    names = set()
    need = {"gate": ("name", "x", "y", "vertices"), "image gate": ("name", "gate"), "phenotype": ("name", "rule")}
    for n, a in enumerate(actions, 1):
        if not isinstance(a, dict) or a.get("do") not in need:
            raise ValueError(f"action {n}: 'do' must be one of {', '.join(need)}")
        missing = [k for k in need[a["do"]] if k not in a]
        if missing:
            raise ValueError(f"action {n} ({a.get('name', a['do'])}): missing {', '.join(missing)}")
        if a["name"] in names:
            raise ValueError(f"action {n}: the name {a['name']!r} is used twice")
        within = a.get("within")
        if within is not None and (not isinstance(within, list) or len(within) != 2 or within[1] not in names):
            raise ValueError(f"action {n} ({a['name']}): 'within' must name an earlier gate or phenotype")
        if a["do"] == "phenotype" and a.get("parent") not in (None, "") and a["parent"] not in names:
            raise ValueError(f"action {n} ({a['name']}): its parent {a['parent']!r} is not an earlier phenotype")
        names.add(a["name"])
    return True


def build(table, analysis, renames=None, image_gates="apply", source="table"):
    """The headless analysis of `table` with `analysis` replayed on it. `image_gates`:
    "apply" (the same area, in world units) or "all" (every object, e.g. a check)."""
    from .._cytometry import _image_gate_from_json

    check_analysis(analysis)
    analysis = renamed_analysis(analysis, renames)
    state = headless(table, source)
    gate_ids = {}

    def population(within):
        if not within:
            return ("all", None)
        kind, name = within
        return ("gate", gate_ids[name]) if kind == "gate" else (kind, name)

    for a in analysis["actions"]:
        try:
            if a["do"] == "gate":
                gate = state.add_gate(a["name"], a["x"], a["y"], a["vertices"], population(a.get("within")),
                                      color=a.get("color"))
                gate_ids[a["name"]] = gate.id
                missing = state.missing_gate_columns().get(("gate", gate.id))
                if missing:
                    raise ValueError(f"the table has no column {', '.join(missing)}")
            elif a["do"] == "image gate":
                g = _image_gate_from_json(a["gate"])
                if image_gates == "all":
                    big = 1e15
                    g = {"polygons": [[[-big, -big], [-big, big], [big, big], [big, -big]]]}
                if "mask" in g:
                    state.add_image_gate(a["name"], population=population(a.get("within")), color=a.get("color"),
                                         mask=g["mask"], scale=g["scale"], translate=g["translate"])
                else:
                    state.add_image_gate(a["name"], g["polygons"], population(a.get("within")), color=a.get("color"))
            else:
                state.add_phenotype(a["name"], a.get("rule") or "", a.get("parent") or None, a.get("color"))
        except (ValueError, KeyError) as e:
            raise ValueError(f"{a['do']} {a['name']!r}: {e}") from None
    return state


def typed_table(state):
    """The workbench's typed table (every gate column and the phenotype columns), plus one
    "in phenotype: <name>" column per phenotype (its objects and its children's, as the
    plot's population)."""
    out = state.typed_table()
    frame = state.frame()
    for node in state.tree:
        out[IN_PHENOTYPE + node.name] = state.tree.members(node.name, frame, exclusive=True)
    return out


def counts(state):
    """Objects per gate and phenotype: [population, kind, objects, % of all]."""
    from .._cytometry import GATE_PREFIX, IMAGE_GATE_PREFIX

    frame = state.frame()
    n = len(frame)
    rows = []
    for kind, key in state.order:
        if kind == "gate":
            name = state.gates.get(key).name
            hit = int(frame[GATE_PREFIX + name].sum())
        else:
            name, hit = key, int(frame[IMAGE_GATE_PREFIX + key].sum())
        rows.append({"population": name, "kind": "gate" if kind == "gate" else "image gate", "objects": hit})
    for node in state.tree:
        hit = int(state.tree.members(node.name, frame, exclusive=True).sum())
        rows.append({"population": node.name, "kind": "phenotype", "objects": hit})
    table = pd.DataFrame(rows, columns=["population", "kind", "objects"])
    table["% of all"] = (100.0 * table["objects"] / n) if n else np.nan
    return table


# ---- classifiers ----------------------------------------------------------------------------

def find_model(path, model_hash="", name=""):
    """The model folder: `path` if it is there (and has `model_hash`, when given), else a
    folder of that name with that hash in $IBIF_NAPARI_MODEL_DIRS or the model library.
    ValueError saying where it looked otherwise."""
    from vtea_core.classification import model_hash as hash_of

    from .._cytometry import model_library

    base = name or Path(path).name
    candidates = [Path(path)] if path else []
    for d in (os.environ.get(MODEL_DIRS) or "").split(os.pathsep):
        if d:
            candidates.append(Path(d) / base)
    candidates.append(model_library() / base)
    wrong = []
    for c in candidates:
        if not (c / "card.json").exists() and not c.is_dir():
            continue
        try:
            h = hash_of(c)
        except (OSError, ValueError):
            continue
        if not model_hash or h == model_hash:
            return c
        wrong.append(str(c))
    looked = ", ".join(str(c) for c in candidates)
    if wrong:
        raise ValueError(f"the model {base!r} at {', '.join(wrong)} is not the one in the protocol (another "
                         "version: its fingerprint differs)")
    raise ValueError(f"the model {base!r} was not found (looked in {looked})")


def classify(table, model, name, population="", model_hash="", columns=None, renames=None):
    """`table` with the classes of `model` for the objects that `population` selects (a
    rule over the table, e.g. "`gate: CD3+`" or "`in phenotype: T cell`"; empty: all
    objects): the Classification tab's columns ("<name> class", "<name> confidence",
    "<name> p <class>") and "<name> class name". Returns (table, info)."""
    from vtea_core.classification import read_card

    from .._cytometry import apply_model

    folder = find_model(model, model_hash)
    card = read_card(folder)
    features = card.inputs.get("features", [])
    cols = {f: rename_column(f, renames) for f in features} if renames else {}
    cols = {f: c for f, c in cols.items() if c in table.columns}
    cols.update(columns or {})
    state = headless(table)
    pop = ("all", None)
    if population.strip():
        from vtea_core.classes import evaluate

        resolved, _ = state.resolve_rule(population)
        mask = np.asarray(evaluate(resolved, state.frame()), bool)
        state.table["__population__"] = mask.astype(np.int64)
        state.analyses["__population__"] = {"kind": "link", "columns": {"selection": ["__population__"]}}
        pop = ("selection", "__population__")
    info = apply_model(state, folder, name, pop, columns=cols)
    state.analyses.pop("__population__", None)
    out = state.frame().drop(columns=["__population__"], errors="ignore")
    codes = out[info["columns"]["class"]].to_numpy(np.int64)
    labels = np.array([""] + list(info["classes"]), dtype=object)
    out[f"{name} class name"] = labels[codes]
    return out, {**info, "model": str(folder)}


def models_of(protocol):
    """The model folders a protocol's classify steps use: [(step id, path, hash)]."""
    return [(s["id"], (s.get("params") or {}).get("model", ""), (s.get("params") or {}).get("model_hash", ""))
            for s in protocol.enabled() if s["key"] == "cytometry.classify"]


# ---- from the experiment record (make a protocol) -------------------------------------------------

TARGET = "cytometry:"  # a protocol target: "cytometry:<measurement table>" (its gates, phenotypes, classifiers)
ROOT = "Objects"  # the workbench's level of segmented objects (spatial levels are not repeated yet)


def from_record(entries, table):
    """Replay the record's Cytometry entries for the objects of `table` (the root level,
    since it was last given that table) into [(kind, data)] in the order they were made:
    ("gates", analysis so far) before each classification and at the end, and
    ("classify", settings). Also returns notes on what a protocol does not repeat."""
    start = None
    for n, e in enumerate(entries):
        s = e.get("settings") or {}
        if e["step"] == "cytometry.objects" and s.get("level") == ROOT and e.get("status", "finished") == "finished":
            start = n if s.get("source") == table else (None if start is not None else start)
    if start is None:
        raise ValueError(f"Cytometry did not analyse the table {table!r} (in the record)")
    actions, notes, classes, out = [], [], {}, []
    gate_names = {}
    old_record = False

    def position(name):
        return next((i for i, a in enumerate(actions) if a["name"] == name), None)

    for e in entries[start + 1:]:
        key, s = e["step"], e.get("settings") or {}
        if not key.startswith("cytometry.") or s.get("level") != ROOT:
            if key == "cytometry.objects" and (e.get("settings") or {}).get("level") == ROOT:
                break  # other objects from here on
            continue
        name = s.get("name")
        if key in ("cytometry.gate.added", "cytometry.gate.changed"):
            if s.get("kind") == "drawn on the image":
                if "gate" not in s:
                    raise ValueError(f"the image gate {name!r} was drawn before its area was recorded (0.48): "
                                     "draw it again to repeat it in a protocol")
                action = {"do": "image gate", "name": name, "gate": s["gate"], "within": s.get("within")}
            else:
                if "within" not in s:
                    old_record = True
                within = s.get("within")
                if within is None and s.get("parent"):
                    within = ["gate", gate_names.get(s["parent"], s["parent"])]
                action = {"do": "gate", "name": name, "x": s["x"], "y": s["y"], "vertices": s["vertices"],
                          "within": within, **({"id": s["id"]} if s.get("id") else {})}
            i = position(name)
            if key.endswith("added") or i is None:
                actions.append(action)
            else:
                actions[i] = action
            if s.get("id"):
                gate_names[s["id"]] = name
        elif key == "cytometry.gate.removed":
            i = position(name)
            if i is not None:
                actions.pop(i)
        elif key in ("cytometry.phenotype.added", "cytometry.phenotype.changed"):
            action = {"do": "phenotype", "name": name, "rule": s.get("rule") or "", "parent": s.get("parent")}
            i = position(name)
            if key.endswith("added") or i is None:
                actions.append(action)
            else:
                actions[i] = action
        elif key == "cytometry.phenotype.removed":
            i = position(name)
            if i is not None:
                actions.pop(i)
        elif key == "cytometry.analysis.added":
            info = s.get("settings") or {}
            if info.get("measured"):
                continue  # classes that came with the measurements: they are in the batch's tables too
            if info.get("kind") == "classification":
                classes[name] = len(out)
                out.append(("gates", {"actions": [dict(a) for a in actions]}))
                out.append(("classify", {"name": name, **info}))
            else:
                notes.append(f"Cytometry's {info.get('kind') or 'analysis'} {name!r} is not repeated in each "
                             "dataset: run it once on the batch's pooled table")
        elif key == "cytometry.analysis.removed":
            if name in classes:
                k = classes.pop(name)
                out[k + 1] = ("removed", None)
    out.append(("gates", {"actions": [dict(a) for a in actions]}))
    if old_record:
        notes.append("gates drawn before 0.48 were recorded without what they were drawn within: "
                     "a gate drawn within a phenotype applies to all objects")
    # Keep a gates step only where something new comes in (or at the end, if anything was gated).
    steps, last = [], None
    for kind, data in out:
        if kind == "removed":
            continue
        if kind == "gates":
            if data["actions"] and data != last:
                steps.append(("gates", data))
                last = data
        else:
            steps.append((kind, data))
    return steps, notes


def population_rule(population, analysis):
    """A classifier's population (as the workbench recorded it) as a rule over a batch's
    table: "" (all), "`gate: X`", "`image gate: X`" or "`in phenotype: X`"."""
    from vtea_core.classes import quote_column

    from .._cytometry import GATE_PREFIX, IMAGE_GATE_PREFIX

    kind, key = (list(population) + [None, None])[:2]
    if kind in (None, "all"):
        return ""
    names = {a["name"] for a in analysis.get("actions") or []}
    if kind == "gate":
        # recorded by its id; the analysis names it (ids are new in every session)
        gate = next((a["name"] for a in analysis["actions"] if a["do"] == "gate" and a.get("id") == key), key)
        if gate not in names:
            raise ValueError(f"the classifier ran on a gate ({key}) that is not in the protocol")
        return quote_column(GATE_PREFIX + gate)
    if kind == "image":
        return quote_column(IMAGE_GATE_PREFIX + key)
    if kind == "phenotype":
        return quote_column(IN_PHENOTYPE + key)
    raise ValueError(f"a classifier run on a {kind} cannot be repeated by a protocol yet")
