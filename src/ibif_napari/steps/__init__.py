"""The step library: every action a section performs, as a function with a schema.

A step takes named **inputs** (images, labels, masks as NumPy arrays of one 2D or 3D block,
i.e. one time point / position) and **settings** checked against its parameters, and
returns named **outputs**. The panels call the steps for their work, and the protocol
runner (docs/protocols-and-batch-plan.md) will call exactly the same code, without napari
or Qt: nothing in this package imports either.

    from ibif_napari import steps
    out = steps.get("secondary.expand").call({"objects": nuclei}, {"distance": 2.0},
                                             steps.Context(spacing=(2.0, 0.5, 0.5)))
    cells = out["labels"]

A step's `execute` is a generator: GPU steps wait on a Cellpose / StarDist process and
yield its progress messages (strings) meanwhile, so a panel's worker can `yield from` it;
`call` runs it to the end and returns the outputs. Every layer a step makes carries
`metadata["ibif_step"] = step.record(settings)`: the step, its version and its complete
settings, enough to repeat it (RQ-REC-05).
"""
from __future__ import annotations

import datetime
import uuid
from dataclasses import dataclass, field

from .._processing.base import Param  # noqa: F401  (the same schema as Processing steps)

PORT_KINDS = ("image", "images", "labels", "mask", "table")
RECORD_KEY = "ibif_step"  # layer metadata: how the layer was made

STEPS = {}  # key -> Step, in library order


@dataclass(frozen=True)
class Port:
    """A named input or output of a step. `kind`: image (one channel), images (several
    channels, name -> array), labels, mask (bool, e.g. a painted region) or table."""

    name: str
    kind: str
    label: str = ""
    optional: bool = False

    def __post_init__(self):
        if self.kind not in PORT_KINDS:
            raise ValueError(f"unknown port kind {self.kind!r}")


@dataclass
class Context:
    """What a step needs besides its inputs and settings: the voxel size of the block per
    spatial axis (µm, e.g. (Z, Y, X); None = pixels), its origin in world units, where
    GPU steps run (`backend`: the panel's Cellpose / StarDist process, local or remote),
    and `where`, added to progress messages (e.g. " (position 2 of 5)")."""

    spacing: tuple | None = None
    origin: tuple | None = None
    backend: object = None
    remote: bool = False
    where: str = ""
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Step:
    """A step of the library. `run(inputs, settings, ctx)` is a generator function that
    returns the outputs (a dict); `prepare(settings, ctx)`, if given, is a generator run
    once before a series of blocks (e.g. loading a Cellpose model)."""

    key: str
    title: str
    section: str
    description: str
    run: object
    params: tuple = ()
    inputs: tuple = ()
    outputs: tuple = ()
    prepare: object = None
    gpu: bool = False  # may run on a server / cluster (a "run_on": "gpu" step in a protocol)
    version: int = 1  # bumped when the step's settings or results change incompatibly

    def defaults(self):
        return {p.name: p.default for p in self.params}

    def check_params(self, settings):
        """A full, checked set of settings: defaults filled in, unknown names refused."""
        known = {p.name: p for p in self.params}
        unknown = set(settings) - set(known)
        if unknown:
            raise ValueError(f"{self.title}: unknown setting(s) {', '.join(sorted(unknown))}")
        return {name: p.check(settings[name]) if name in settings else p.default for name, p in known.items()}

    def check_inputs(self, inputs):
        known = {p.name: p for p in self.inputs}
        unknown = set(inputs) - set(known)
        if unknown:
            raise ValueError(f"{self.title}: unknown input(s) {', '.join(sorted(unknown))}")
        missing = [p.name for p in self.inputs if not p.optional and inputs.get(p.name) is None]
        if missing:
            raise ValueError(f"{self.title}: missing input(s) {', '.join(missing)}")
        return {name: inputs.get(name) for name in known}

    def start(self, settings, ctx=None):
        """Generator: get ready for a series of blocks (load a model...)."""
        if self.prepare is not None:
            yield from self.prepare(self.check_params(settings), ctx or Context())

    def execute(self, inputs, settings, ctx=None):
        """Generator: run on one block, yielding progress messages; returns the outputs."""
        inputs = self.check_inputs(inputs)
        settings = self.check_params(settings)
        out = yield from self.run(inputs, settings, ctx or Context())
        return out

    def call(self, inputs, settings, ctx=None):
        """Run on one block to the end (progress messages are dropped); returns the outputs."""
        gen = self.execute(inputs, settings, ctx)
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            return stop.value

    def record(self, settings, inputs=None, **extra):
        """What goes in a layer's metadata (`ibif_step`): the step, its version, its complete
        settings, and optionally what its inputs were (e.g. layer names). `run` identifies
        this run (the layers one run makes share it), `time` is when the record was made;
        a panel may add `started` (when the run began) and `ran_on`."""
        from .. import __version__

        rec = {"key": self.key, "version": self.version, "settings": self.check_params(settings),
               "ibif_napari": __version__, "run": uuid.uuid4().hex[:12], "time": _now()}
        if inputs:
            rec["inputs"] = dict(inputs)
        rec.update(extra)
        return rec


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def register(step):
    if not isinstance(step, Step):
        raise TypeError("register a Step")
    STEPS[step.key] = step
    return step


def get(key):
    _load_builtin()
    try:
        return STEPS[key]
    except KeyError:
        raise ValueError(f"unknown step {key!r}") from None


def library(section=None):
    _load_builtin()
    return [s for s in STEPS.values() if section is None or s.section == section]


_loaded = False


def _load_builtin():
    global _loaded
    if _loaded:
        return
    _loaded = True
    # They register themselves, in this order in the library.
    from . import segmentation  # noqa: F401
    from . import secondary  # noqa: F401
    from . import measure  # noqa: F401
    from . import cytometry  # noqa: F401


def drain(gen):
    """Run a generator to the end; returns its value (progress messages are dropped)."""
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        return stop.value


__all__ = ["Context", "Param", "Port", "Step", "STEPS", "RECORD_KEY", "register", "get", "library", "drain"]
