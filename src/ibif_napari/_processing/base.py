"""What a processing step is: its parameters (a schema the settings pane is built from)
and the function that runs it.

A step works on a `Stack`: one or more channels of the same image, each a NumPy array
with the same axes (e.g. "TZYX"), and the voxel size. It returns the processed stack,
and may add `records` (one row per frame or plane, e.g. a registration's shifts) that are
kept with the result.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from .._process import Cancelled  # noqa: F401  (raised by a progress callback to stop a run)

AVAILABLE = "available"
COMING_SOON = "coming_soon"
KINDS = ("float", "int", "choice", "bool", "text", "mapping")


@dataclass(frozen=True)
class Param:
    """One setting of a step. `kind` is float / int / choice / bool / text (a string, e.g. a
    model name or path) / mapping (plain JSON data, e.g. an engine's own settings, checked
    by that engine); `options` lists the choices; `unit` is shown after the value (µm, px,
    %...). An `optional` setting may also be None (e.g. "no limit", "automatic")."""

    name: str
    label: str
    kind: str
    default: object
    tip: str = ""
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    decimals: int = 2
    unit: str = ""
    options: tuple = ()
    optional: bool = False
    unset: str = "Not set"  # what a mapping's editor says while it is empty

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown parameter kind {self.kind!r}")
        if self.kind == "choice" and self.default not in self.options:
            raise ValueError(f"{self.name}: default {self.default!r} is not one of the options")

    def check(self, value):
        """`value` converted to this parameter's type, or ValueError if it does not fit."""
        if value is None and self.optional:
            return None
        if self.kind == "text":
            if not isinstance(value, str):
                raise ValueError(f"{self.label}: expected text, got {value!r}")
            return value
        if self.kind == "mapping":
            import json

            if not isinstance(value, dict):
                raise ValueError(f"{self.label}: expected a set of settings, got {value!r}")
            try:  # plain data only: it is saved and sent as JSON
                return json.loads(json.dumps(value))
            except (TypeError, ValueError):
                raise ValueError(f"{self.label}: settings must be plain data (numbers, text, lists)") from None
        if self.kind == "bool":
            if not isinstance(value, bool):
                raise ValueError(f"{self.label}: expected yes / no, got {value!r}")
            return value
        if self.kind == "choice":
            if value not in self.options:
                raise ValueError(f"{self.label}: {value!r} is not one of {', '.join(map(str, self.options))}")
            return value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{self.label}: expected a number, got {value!r}")
        if self.kind == "int":
            if int(value) != value:
                raise ValueError(f"{self.label}: expected a whole number, got {value!r}")
            value = int(value)
        else:
            value = float(value)
        if self.minimum is not None and value < self.minimum:
            raise ValueError(f"{self.label}: {value} is below {self.minimum}")
        if self.maximum is not None and value > self.maximum:
            raise ValueError(f"{self.label}: {value} is above {self.maximum}")
        return value


@dataclass(frozen=True)
class StepSpec:
    """A routine in the library. `run(stack, params, progress)` returns the processed
    stack; `progress(fraction 0-1, message)` may be called, and raises `Cancelled` when
    the run is cancelled. Steps with status COMING_SOON have no `run` and cannot be added
    to a pipeline."""

    key: str
    title: str
    category: str
    description: str
    params: tuple = ()
    run: object = None
    status: str = AVAILABLE
    needs_reference: bool = False  # uses the stack's reference channel
    # Quick, and needs every position at once: at the start of a pipeline sent to a server
    # (which gets one position at a time) it runs on this computer before sending.
    local: bool = False
    # For a step that makes other channels than it is given (e.g. one per dye):
    # outputs(params, names, emission) -> {channel: emission in nm or None}, in order, or
    # ValueError when the settings do not fit the channels. None: the same channels.
    outputs: object = None
    # Settings that write files: used on this computer only, refused by a server.
    here_only: tuple = ()

    @property
    def available(self):
        return self.status == AVAILABLE and self.run is not None

    def defaults(self):
        return {p.name: p.default for p in self.params}

    def check_params(self, params):
        """A full, checked set of parameters: defaults filled in, unknown names refused."""
        known = {p.name: p for p in self.params}
        unknown = set(params) - set(known)
        if unknown:
            raise ValueError(f"{self.title}: unknown setting(s) {', '.join(sorted(unknown))}")
        return {name: p.check(params[name]) if name in params else p.default for name, p in known.items()}


@dataclass
class Stack:
    """Channels of one image (name -> array, all the same shape and axes), the axes
    (e.g. "TZYX"), the voxel size per axis in µm ({"Z": 2.0, "Y": 0.5, "X": 0.5}), the
    channel the steps that need one use as their reference, and the emission wavelength
    of each channel in nm where the file gives it ({"GFP": 510.0}; used by deconvolution)."""

    channels: dict
    axes: str
    spacing: dict = field(default_factory=dict)
    reference: str | None = None
    emission: dict = field(default_factory=dict)

    def __post_init__(self):
        shapes = {tuple(a.shape) for a in self.channels.values()}
        if not self.channels:
            raise ValueError("no channels to process")
        if len(shapes) != 1:
            raise ValueError("the channels differ in size: " + ", ".join(
                f"{n} {tuple(a.shape)}" for n, a in self.channels.items()))
        if len(self.axes) != len(next(iter(shapes))):
            raise ValueError(f"axes {self.axes!r} do not match the data's {len(next(iter(shapes)))} dimensions")
        if self.reference is None:
            self.reference = next(iter(self.channels))
        if self.reference not in self.channels:
            raise ValueError(f"reference channel {self.reference!r} is not among the channels")

    @property
    def shape(self):
        return next(iter(self.channels.values())).shape

    def with_channels(self, channels, emission=None):
        """The same image with other channel data. For other channels, give their `emission`
        ({channel: nm}); the reference stays if it is still there, else it is the first."""
        channels = dict(channels)
        emission = {k: v for k, v in (self.emission if emission is None else emission).items() if k in channels}
        return replace(self, channels=channels, emission=emission,
                       reference=self.reference if self.reference in channels else None)

