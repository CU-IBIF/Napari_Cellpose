"""Measurement step: size, position and intensity statistics of every object in one block."""
from __future__ import annotations

from . import Param, Port, Step, register


def _measure(inputs, settings, ctx):
    from .. import _measure

    table = _measure.measure_block(
        inputs["labels"], inputs.get("channels") or {}, ctx.spacing, ctx.origin, settings["units"],
        inclusions=settings["inclusions"], inclusion_labels=inputs.get("inclusion_labels"),
        parents=inputs.get("parents"))
    return {"table": table}
    yield  # a generator, like every step


MEASURE = register(Step(
    key="measure", title="Measurements", section="Measurements",
    description="Size, position and per-channel intensity statistics of every object",
    run=_measure,
    params=(
        Param("units", "Units", "choice", "µm", options=("µm", "px"),
              tip="µm when the voxel size is known, else pixels"),
        Param("inclusions", "Count the inclusions in each object", "bool", False),
    ),
    inputs=(Port("labels", "labels", "Objects"), Port("channels", "images", "Channels", optional=True),
            Port("inclusion_labels", "labels", "Inclusions, numbered one by one", optional=True),
            Port("parents", "labels", "Parent objects", optional=True)),
    outputs=(Port("table", "table", "Measurements"),),
))
