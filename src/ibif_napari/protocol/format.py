"""Protocols: a reusable recipe of steps, saved as plain, versioned JSON (`*.ibif-protocol.json`).

    {"format": "ibif-napari-protocol", "version": 1,
     "name": "...", "description": "...", "author": "...", "created": "...",
     "made_with": {"ibif-napari": "0.45.0", ...},
     "inputs": {"DAPI": {"name": "DAPI", "emission_nm": 450.0, "tolerance_nm": 15, "position": 0}},
     "allow_position": false,
     "scope": {"T": [0, 9]},
     "steps": [{"id": "s1", "key": "segment.classic", "name": "nuclei",
                "params": {...}, "inputs": {"image": "DAPI"}}, ...],
     "keep": ["s1", ...],
     "manual": {"s1": {"kind": "labels.edited", "rule": "skip", "note": "..."}},
     "notes": [...]}

A step's input is either a dataset input (a key of "inputs") or an earlier step's output:
"s2" (its first output) or "s2:cytoplasm" (a named output; for Processing, the channel).
Steps refer to each other by id, never by layer name. Nothing in a protocol is executed as
code: `Protocol.from_dict` checks every step key and setting against the step library and
refuses, naming the step, anything unknown or out of range (RQ-PROT-08).
"""
from __future__ import annotations

import hashlib
import json
import re

from .record import environment, now

FORMAT = "ibif-napari-protocol"
VERSION = 1
SUFFIX = ".ibif-protocol.json"
TOLERANCE_NM = 15.0  # D5: emission wavelengths within this match

# Steps the runner does itself (they are not in the step library).
RUNNER_STEPS = {
    "processing": "Processing pipeline",
    "extract": "Projection / time point",
}
EXTRACT_WHAT = ("maximum projection", "current time point / position")
# Rules for steps that were done by hand (RQ-PROT-07, §2F of the plan). A "region" rule is on a
# segmentation step: "per dataset" uses the region the batch gives the dataset (the whole
# image when none is given), "whole image" always segments the whole image, and "stop" marks
# a dataset without a region "needs review". Its "drop_outside" (default true) drops objects
# mostly outside a painted region, as the Segmentation tabs do.
MANUAL_RULES = {"labels.edited": ("skip", "stop"), "region": ("per dataset", "whole image", "stop"),
                "gate": ("apply", "stop")}
MANUAL_FIELDS = {"kind", "rule", "note", "drop_outside"}
STEP_ID = re.compile(r"^s\d+$")
SCOPE_AXES = ("T", "P")


def is_step_ref(ref):
    return isinstance(ref, str) and bool(STEP_ID.match(ref.split(":", 1)[0]))


def split_ref(ref):
    """("s2", "cytoplasm") for "s2:cytoplasm", ("s2", None) for "s2"."""
    sid, _, port = ref.partition(":")
    return sid, (port or None)


def processing_outputs(step, names):
    """The channels a processing step makes of those called `names`: the same ones, unless a
    step of its pipeline (Spectral unmixing) replaces them."""
    from .._processing.pipeline import Pipeline

    pipeline = (step.get("params") or {}).get("pipeline") or {}
    if not pipeline.get("steps") or not names:
        return list(names)
    return list(Pipeline.from_dict(pipeline).outputs(names))


class Protocol:
    def __init__(self, name="", steps=(), inputs=None, keep=None, description="", author="",
                 created=None, made_with=None, allow_position=False, scope=None, manual=None, notes=None):
        self.name = name
        self.description = description
        self.author = author
        self.created = created or now()
        self.made_with = dict(made_with) if made_with is not None else environment()["packages"]
        self.inputs = {k: dict(v) for k, v in (inputs or {}).items()}
        self.allow_position = bool(allow_position)
        self.scope = dict(scope or {})
        self.steps = [dict(s) for s in steps]
        self.keep = list(keep) if keep is not None else [s["id"] for s in self.steps]
        self.manual = {k: dict(v) for k, v in (manual or {}).items()}
        self.notes = list(notes or [])

    # ---- reading the steps ------------------------------------------------------------------

    def step(self, sid):
        for s in self.steps:
            if s["id"] == sid:
                return s
        raise KeyError(sid)

    def enabled(self):
        return [s for s in self.steps if s.get("enabled", True)]

    def output_ports(self, step):
        """The names of a step's outputs, in order."""
        key = step["key"]
        if key == "processing":
            names = [_ref_name(r) for r in step["inputs"].get("images") or []]
            try:
                return processing_outputs(step, names)
            except ValueError:  # shown while it is edited; `check` reports what is wrong
                return names
        if key == "extract":
            return ["image"]
        from .. import steps as _steps

        return [p.name for p in _steps.get(key).outputs]

    def title(self, step):
        if step.get("title"):
            return step["title"]
        if step["key"] in RUNNER_STEPS:
            return RUNNER_STEPS[step["key"]]
        from .. import steps as _steps

        return _steps.get(step["key"]).title

    def params(self, step):
        """A step's complete settings: those given, with the library's defaults for the rest."""
        if step["key"] in RUNNER_STEPS:
            return dict(step.get("params") or {})
        from .. import steps as _steps

        return _steps.get(step["key"]).check_params(step.get("params") or {})

    def output_name(self, step, port):
        """What the layer or table a step's output makes is called."""
        names = step.get("names") or {}
        if port in names:
            return names[port]
        ports = self.output_ports(step)
        if step["key"] == "processing":
            from .._processing.unmixing import made_by

            made = made_by(((step.get("params") or {}).get("pipeline") or {}).get("steps"))
            return f"{port} [unmixed]" if port in made else f"{port} [processed]"
        if port == (ports[0] if ports else None) and step.get("name"):
            return step["name"]
        return f"{step.get('name') or step['id']} {port}".strip()

    def output_kind(self, step, port):
        if step["key"] in RUNNER_STEPS:
            return "image"
        from .. import steps as _steps

        return next(p.kind for p in _steps.get(step["key"]).outputs if p.name == port)

    # ---- editing (the Protocol section's editor, RQ-PROT-03) ----------------------------------

    def new_id(self):
        n = max((int(s["id"][1:]) for s in self.steps), default=0)
        return f"s{n + 1}"

    def index(self, sid):
        return next(i for i, s in enumerate(self.steps) if s["id"] == sid)

    def available(self, before=None):
        """What a step's inputs can use: [(ref, label, kind)] for the dataset inputs and the
        outputs of the steps before `before` (a step id; None: all steps)."""
        out = [(key, f"{key} (dataset input)", "image") for key in self.inputs]
        for s in self.steps:
            if s["id"] == before:
                break
            ports = self.output_ports(s)
            for i, port in enumerate(ports):
                ref = s["id"] if i == 0 else f"{s['id']}:{port}"
                out.append((ref, f"{s['id']} {self.output_name(s, port)}", self.output_kind(s, port)))
        return out

    def input_ports(self, step):
        """[(port, label, kind, optional)] of a step's inputs, as the editor shows them
        (a painted-region input is not wired: it comes from the batch's region)."""
        key = step["key"]
        if key == "processing":
            return [("images", "Channels", "images", False)]
        if key == "extract":
            return [("image", "Image", "image", False)]
        from .. import steps as _steps

        return [(p.name, p.label or p.name, p.kind, p.optional) for p in _steps.get(key).inputs if p.kind != "mask"]

    def takes_region(self, step):
        """Does a dataset's region restrict this step (a segmentation step with a painted-region input)?"""
        if step["key"] in RUNNER_STEPS:
            return False
        from .. import steps as _steps

        return any(p.kind == "mask" for p in _steps.get(step["key"]).inputs)

    def region_rule(self, step):
        m = (self.manual or {}).get(step["id"])
        return m["rule"] if m and m.get("kind") == "region" else "per dataset"

    def region_steps(self):
        """Ids of the enabled steps a dataset's region applies to."""
        return [s["id"] for s in self.enabled() if self.takes_region(s) and self.region_rule(s) != "whole image"]

    def drop_outside(self, step):
        m = (self.manual or {}).get(step["id"]) or {}
        return bool(m.get("drop_outside", True))

    def add_step(self, key, after=None, params=None, name=None):
        """Add a step from the library (or "extract") after step `after` (default: at the end),
        with default settings and its inputs wired to the latest suitable outputs; returns it."""
        if key == "extract":
            params = {"what": EXTRACT_WHAT[0], **(params or {})}
        elif key == "processing":
            raise ValueError("a Processing pipeline is added from the record (Copy from the record)")
        else:
            from .. import steps as _steps

            params = _steps.get(key).check_params(params or {})
        sid = self.new_id()
        step = {"id": sid, "key": key, "params": params, "inputs": {}}
        pos = len(self.steps) if after is None else self.index(after) + 1
        self.steps.insert(pos, step)
        step["name"] = name or f"{sid} {self.title(step)}"
        if key not in RUNNER_STEPS:
            from .. import steps as _steps

            if _steps.get(key).gpu:
                step["run_on"] = "gpu"
        avail = self.available(sid)
        for port, _label, kind, optional in self.input_ports(step):
            if optional and kind == "images" and self.inputs:  # e.g. measure every channel
                step["inputs"][port] = list(self.inputs)
                continue
            if optional:
                continue
            want = kind if kind in ("labels", "table") else "image"
            if want == "table":
                refs = [r for r, _, k in avail if k == "table"]
            else:
                refs = [r for r, _, k in avail if k != "table" and (k in ("labels", "mask")) == (want == "labels")]
            made = [r for r in refs if is_step_ref(r)]
            if want == "image" and not made and refs and kind != "images":
                refs = refs[:1]  # the first channel (e.g. the nuclei), until a step makes an image
            if refs:
                step["inputs"][port] = list(refs) if kind == "images" and key != "processing" else refs[-1]
        if sid not in self.keep:
            self.keep.append(sid)
            self.keep.sort(key=lambda k: self.index(k) if any(s["id"] == k for s in self.steps) else 10**6)
        return step

    def users(self, sid):
        """Ids of the steps that use an output of step `sid`."""
        out = []
        for s in self.steps:
            for ref in (s.get("inputs") or {}).values():
                if any(is_step_ref(r) and split_ref(r)[0] == sid for r in (ref if isinstance(ref, list) else [ref])):
                    out.append(s["id"])
                    break
        return out

    def remove_step(self, sid):
        users = self.users(sid)
        if users:
            raise ValueError(f"{sid} is used by {', '.join(users)}: remove or rewire those first")
        self.steps.pop(self.index(sid))
        self.keep = [k for k in self.keep if k != sid]
        self.manual.pop(sid, None)

    def move_step(self, sid, delta):
        """Move a step up (-1) or down (+1); refused if a step would then use a later one."""
        i = self.index(sid)
        j = i + delta
        if not 0 <= j < len(self.steps):
            return False
        self.steps[i], self.steps[j] = self.steps[j], self.steps[i]
        try:
            self.check()
        except ValueError as e:
            self.steps[i], self.steps[j] = self.steps[j], self.steps[i]
            raise ValueError(f"{sid} cannot move there: {e}") from None
        self.keep.sort(key=self.index)
        return True

    def merge(self, other):
        """Copy the steps of protocol `other` in after this one's (its inputs are matched by
        name, and added if missing; a step already here with the same settings and inputs is
        reused). Returns the ids, here, of other's steps."""
        rename = {}
        for key, spec in other.inputs.items():
            same = next((k for k, v in self.inputs.items() if str(v.get("name") or k).casefold()
                         == str(spec.get("name") or key).casefold()), None)
            if same is None:
                same, n = key, 2
                while same in self.inputs or STEP_ID.match(same):
                    same, n = f"{key} {n}", n + 1
                self.inputs[same] = dict(spec)
            rename[key] = same

        def mapped(ref):
            if is_step_ref(ref):
                sid, port = split_ref(ref)
                return rename[sid] + (f":{port}" if port else "")
            return rename.get(ref, ref)

        made = []
        for s in other.steps:
            step = json.loads(json.dumps(s))
            step["inputs"] = {p: [mapped(r) for r in v] if isinstance(v, list) else mapped(v)
                              for p, v in (step.get("inputs") or {}).items()}
            twin = next((t for t in self.steps if t["key"] == step["key"] and t.get("inputs") == step["inputs"]
                         and self.params(t) == other.params(s)), None)
            if twin is not None:
                rename[s["id"]] = twin["id"]
                made.append(twin["id"])
                continue
            step["id"] = self.new_id()
            rename[s["id"]] = step["id"]
            self.steps.append(step)
            made.append(step["id"])
            if s["id"] in other.keep and step["id"] not in self.keep:
                self.keep.append(step["id"])
            if s["id"] in other.manual:
                self.manual[step["id"]] = dict(other.manual[s["id"]])
        for note in other.notes:  # "s2: ..." notes follow their step's new id
            head, sep, rest = note.partition(": ")
            if sep and STEP_ID.match(head):
                note = f"{rename.get(head, head)}: {rest}"
            if note not in self.notes:
                self.notes.append(note)
        return made

    # ---- saving -----------------------------------------------------------------------------

    def to_dict(self):
        out = {"format": FORMAT, "version": VERSION, "name": self.name, "description": self.description,
               "author": self.author, "created": self.created, "made_with": dict(sorted(self.made_with.items())),
               "inputs": self.inputs, "allow_position": self.allow_position, "scope": self.scope,
               "steps": [_ordered_step(s) for s in self.steps], "keep": list(self.keep), "manual": self.manual,
               "notes": list(self.notes)}
        return json.loads(json.dumps(out, sort_keys=False))

    def to_json(self):
        """Stable JSON that diffs cleanly: fixed key order, one step per block (RQ-PROT-09)."""
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"

    def save(self, path):
        path = str(path)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())
        return path

    def hash(self):
        """A fingerprint of what the protocol does (not its name, notes or dates): results
        made with the same hash can be reused when a batch resumes."""
        d = self.to_dict()
        what = {k: d[k] for k in ("inputs", "allow_position", "scope", "steps", "keep", "manual")}
        return hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()[:16]

    @classmethod
    def from_dict(cls, data):
        check_dict(data)
        return cls(name=data.get("name", ""), steps=data["steps"], inputs=data.get("inputs"),
                   keep=data.get("keep"), description=data.get("description", ""), author=data.get("author", ""),
                   created=data.get("created"), made_with=data.get("made_with") or {},
                   allow_position=data.get("allow_position", False), scope=data.get("scope"),
                   manual=data.get("manual"), notes=data.get("notes"))

    @classmethod
    def from_json(cls, text):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"not a protocol (invalid JSON: {e})") from None
        return cls.from_dict(data)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_json(f.read())

    def check(self):
        """Raise ValueError (naming the step) if anything in the protocol is wrong."""
        check_dict(self.to_dict())
        return self


def _ordered_step(s):
    order = ("id", "key", "title", "name", "names", "enabled", "run_on", "params", "inputs", "notes")
    out = {k: s[k] for k in order if k in s}
    out.update({k: v for k, v in s.items() if k not in out})
    return out


def _ref_name(ref):
    """The channel a processing input stands for: "DAPI" for "DAPI" or "s1:DAPI"."""
    if is_step_ref(ref):
        sid, port = split_ref(ref)
        return port or sid
    return ref


# ---- checks (RQ-PROT-04, 08) --------------------------------------------------------------------

def check_dict(data):
    """Check a protocol as loaded from JSON, against the step library. Raises ValueError
    naming the step and what is wrong."""
    from .. import steps as _steps

    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError("not an IBIF napari protocol")
    try:
        version = int(data.get("version", 0))
    except (TypeError, ValueError):
        raise ValueError("the protocol's format version is not a number") from None
    if version > VERSION:
        raise ValueError(f"this protocol was written by a newer IBIF napari (format {version}); "
                         "update IBIF napari to open it")
    inputs = data.get("inputs") or {}
    if not isinstance(inputs, dict):
        raise ValueError("the protocol's inputs must be an object")
    for name, spec in inputs.items():
        if STEP_ID.match(name):
            raise ValueError(f"input {name!r}: an input cannot be named like a step (s1, s2, …)")
        if not isinstance(spec, dict):
            raise ValueError(f"input {name!r}: expected an object")
        unknown = set(spec) - {"name", "emission_nm", "tolerance_nm", "position", "kind"}
        if unknown:
            raise ValueError(f"input {name!r}: unknown field(s) {', '.join(sorted(unknown))}")
    scope = data.get("scope") or {}
    for axis, span in scope.items():
        if axis not in SCOPE_AXES or not (isinstance(span, list) and len(span) == 2
                                          and all(isinstance(i, int) and i >= 0 for i in span) and span[0] <= span[1]):
            raise ValueError(f"scope {axis!r}: expected T or P with [first, last] (0-based)")
    steps = data.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("the protocol has no steps")
    seen = {}
    for n, s in enumerate(steps, start=1):
        if not isinstance(s, dict) or "key" not in s or "id" not in s:
            raise ValueError(f"step {n}: needs an id and a key")
        sid, key = s["id"], s["key"]
        where = f"step {sid} ({key})"
        if not STEP_ID.match(str(sid)) or sid in seen:
            raise ValueError(f"{where}: its id must be s1, s2, … and unique")
        unknown = set(s) - {"id", "key", "title", "name", "names", "enabled", "run_on", "params", "inputs", "notes"}
        if unknown:
            raise ValueError(f"{where}: unknown field(s) {', '.join(sorted(unknown))}")
        params = s.get("params") or {}
        if not isinstance(params, dict):
            raise ValueError(f"{where}: its settings must be an object")
        if key == "processing":
            from .._processing.pipeline import Pipeline

            try:
                Pipeline.from_dict(params.get("pipeline") or {})
            except ValueError as e:
                raise ValueError(f"{where}: {e}") from None
            extra = set(params) - {"pipeline", "reference"}
            if extra:
                raise ValueError(f"{where}: unknown setting(s) {', '.join(sorted(extra))}")
            ports = ["images"]
            try:
                names = [_ref_name(r) for r in (s.get("inputs") or {}).get("images") or [] if isinstance(r, str)]
                processing_outputs(s, names)
            except ValueError as e:
                raise ValueError(f"{where}: {e}") from None
        elif key == "extract":
            if params.get("what") not in EXTRACT_WHAT or set(params) - {"what"}:
                raise ValueError(f"{where}: 'what' must be one of {', '.join(EXTRACT_WHAT)}")
            ports = ["image"]
        else:
            try:
                step = _steps.get(key)
            except ValueError:
                raise ValueError(f"{where}: unknown step") from None
            try:
                checked = step.check_params(params)
                if key == "cytometry.gate":
                    from .cytometry import check_analysis

                    check_analysis(checked["analysis"])
            except ValueError as e:
                raise ValueError(f"{where}: {e}") from None
            ports = [p.name for p in step.inputs]
            missing = [p.name for p in step.inputs if not p.optional and p.kind != "mask"
                       and (s.get("inputs") or {}).get(p.name) in (None, [], "")]
            if missing:
                raise ValueError(f"{where}: missing input(s) {', '.join(missing)}")
        refs = s.get("inputs") or {}
        if not isinstance(refs, dict):
            raise ValueError(f"{where}: its inputs must be an object")
        for port, ref in refs.items():
            if port not in ports:
                raise ValueError(f"{where}: unknown input {port!r}")
            for r in ref if isinstance(ref, list) else [ref]:
                if not isinstance(r, str):
                    raise ValueError(f"{where}: input {port!r} must name a dataset input or an earlier step")
                if is_step_ref(r):
                    rid, rport = split_ref(r)
                    if rid not in seen:
                        raise ValueError(f"{where}: input {port!r} uses {rid}, which is not an earlier step")
                    if rport is not None and rport not in seen[rid]:
                        raise ValueError(f"{where}: {rid} has no output {rport!r}")
                elif r not in inputs:
                    raise ValueError(f"{where}: input {port!r} uses {r!r}, which is not one of the protocol's inputs")
        seen[sid] = Protocol(steps=[s], inputs=inputs, made_with={}).output_ports(s)
    for sid in data.get("keep") or []:
        if sid not in seen:
            raise ValueError(f"keep: {sid} is not a step of the protocol")
    for sid, m in (data.get("manual") or {}).items():
        if not isinstance(m, dict) or m.get("kind") not in MANUAL_RULES:
            raise ValueError(f"manual {sid}: unknown kind of manual step")
        if m.get("rule") not in MANUAL_RULES[m["kind"]]:
            raise ValueError(f"manual {sid}: rule must be one of {', '.join(MANUAL_RULES[m['kind']])}")
        unknown = set(m) - MANUAL_FIELDS
        if unknown:
            raise ValueError(f"manual {sid}: unknown field(s) {', '.join(sorted(unknown))}")
        if "drop_outside" in m and not isinstance(m["drop_outside"], bool):
            raise ValueError(f"manual {sid}: drop_outside must be true or false")
        if sid not in seen:
            raise ValueError(f"manual {sid}: not a step of the protocol")
    return True
