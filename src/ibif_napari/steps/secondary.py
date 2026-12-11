"""Secondary objects steps: expand, ring, rim, whole cells, structures (inclusions) and
logic (AND, OR, NOT, XOR of two labels layers), on one block.

Distances are in the units of `ctx.spacing` (µm when the voxel size is known).
"""
from __future__ import annotations

import numpy as np

from . import Param, Port, Step, register

OBJECTS = Port("objects", "labels", "Objects")
CHANNELS = Port("channels", "images", "Channels")


def _combined(inputs):
    """The channels (name -> array, or a list) scaled to 0-1 and averaged."""
    from .. import _secondary

    channels = inputs["channels"]
    channels = list(channels.values()) if isinstance(channels, dict) else list(channels)
    return _secondary.combine_channels(channels)


def _gen(fn):
    """A step's run from a plain function (CPU steps never wait)."""
    def run(inputs, settings, ctx):
        return fn(inputs, settings, ctx)
        yield  # noqa: unreachable: makes run a generator, like every step

    return run


# ---- expand, ring, rim -------------------------------------------------------------------

def _expand(inputs, settings, ctx):
    from .. import _secondary

    return {"labels": _secondary.expand(inputs["objects"], settings["distance"], ctx.spacing)}


def _ring(inputs, settings, ctx):
    from .. import _secondary

    return {"labels": _secondary.ring(inputs["objects"], settings["width"], settings["gap"], ctx.spacing)}


def _rim(inputs, settings, ctx):
    from .. import _secondary

    return {"labels": _secondary.ring(inputs["objects"], settings["width"], spacing=ctx.spacing, inside=True)}


EXPAND = register(Step(
    key="secondary.expand", title="Expand (dilate)", section="Secondary objects",
    description="Grow every object by a distance; where two meet, each pixel goes to the nearer one",
    run=_gen(_expand), params=(Param("distance", "Distance", "float", 2.0, minimum=0.0, unit="µm"),),
    inputs=(OBJECTS,), outputs=(Port("labels", "labels", "Expanded objects"),),
))

RING = register(Step(
    key="secondary.ring", title="Ring around each object", section="Secondary objects",
    description="A band of a given width around each object, starting a gap from its edge",
    run=_gen(_ring),
    params=(Param("width", "Width", "float", 2.0, minimum=0.0, unit="µm"),
            Param("gap", "Gap", "float", 0.0, minimum=0.0, unit="µm")),
    inputs=(OBJECTS,), outputs=(Port("labels", "labels", "Rings"),),
))

RIM = register(Step(
    key="secondary.rim", title="Rim inside each object", section="Secondary objects",
    description="The band just inside each object's edge",
    run=_gen(_rim), params=(Param("width", "Width", "float", 2.0, minimum=0.0, unit="µm"),),
    inputs=(OBJECTS,), outputs=(Port("labels", "labels", "Rims"),),
))


# ---- whole cells from seeds ---------------------------------------------------------------

def _cells(inputs, settings, ctx):
    from .. import _secondary

    seeds = inputs["objects"]
    cells, used = _secondary.seeded_cells(
        seeds, _combined(inputs), ctx.spacing, settings["kind"], settings["threshold"], settings["value"],
        settings["factor"], settings["max_distance"], settings["smooth"])
    out = {"labels": cells, "info": {"threshold": used}}
    if settings["cytoplasm"]:
        out["cytoplasm"] = _secondary.cytoplasm(cells, seeds)
    return out


def _cells_params():
    from .. import _secondary

    return (
        Param("kind", "Channel shows", "choice", "membrane", options=_secondary.CHANNEL_KINDS),
        Param("threshold", "Foreground", "choice", "otsu", options=_secondary.THRESHOLDS),
        Param("value", "Manual threshold", "float", 0.2, optional=True, minimum=0.0, maximum=1.0),
        Param("factor", "Threshold ×", "float", 1.0, minimum=0.0),
        Param("max_distance", "Max distance", "float", None, optional=True, minimum=0.0, unit="µm"),
        Param("smooth", "Smoothing", "float", 0.5, minimum=0.0, unit="µm"),
        Param("cytoplasm", "Also add cytoplasm (cell minus seed)", "bool", True),
    )


CELLS = register(Step(
    key="secondary.cells", title="Whole cells from these seeds", section="Secondary objects",
    description="Each seed (nucleus) grown into its cell in one channel or the average of several",
    run=_gen(_cells), params=_cells_params(), inputs=(OBJECTS, CHANNELS),
    outputs=(Port("labels", "labels", "Cells"), Port("cytoplasm", "labels", "Cytoplasm", optional=True)),
))


# ---- structures (inclusions) ----------------------------------------------------------------

def _structures(inputs, settings, ctx):
    from .. import _secondary

    found, used, one_by_one = _secondary.structures(
        inputs["objects"], _combined(inputs), ctx.spacing, settings["structure"], settings["size"],
        settings["threshold"], settings["value"], settings["factor"], settings["per_object"], settings["dark"],
        settings["smooth"], settings["min_size"], split=settings["split"], diameter=settings["diameter"],
        return_inclusions=True)
    return {"labels": found, "inclusions": one_by_one, "info": {"thresholds": list(used)}}


def _structure_params():
    from .. import _secondary

    return (
        Param("structure", "Find", "choice", "spots", options=_secondary.STRUCTURE_KINDS),
        Param("size", "Size", "float", 1.0, minimum=0.0, unit="µm"),
        Param("threshold", "Threshold", "choice", "otsu", options=("otsu", "li", "triangle", "manual")),
        Param("value", "Manual threshold", "float", 0.2, optional=True, minimum=0.0, maximum=1.0),
        Param("factor", "Threshold ×", "float", 1.0, minimum=0.0),
        Param("per_object", "Threshold each object on its own", "bool", False),
        Param("dark", "Darker than their surroundings", "bool", False),
        Param("smooth", "Smoothing", "float", 0.5, minimum=0.0, unit="µm"),
        Param("min_size", "Smallest inclusion", "float", 0.0, minimum=0.0, unit="µm³"),
        Param("split", "Split touching", "choice", "distance", options=_secondary.INCLUSION_SPLITS),
        Param("diameter", "Inclusion diameter", "float", 0.0, minimum=0.0, unit="µm"),
    )


INCLUSION_OUTPUTS = (Port("labels", "labels", "Structures, numbered by their object"),
                     Port("inclusions", "labels", "Inclusions, numbered one by one"))

STRUCTURES = register(Step(
    key="secondary.structures", title="Structures inside each object", section="Secondary objects",
    description="Spots, filaments or bright regions inside each object, by intensity and a watershed",
    run=_gen(_structures), params=_structure_params(), inputs=(OBJECTS, CHANNELS), outputs=INCLUSION_OUTPUTS,
))


def _process(ctx):
    """The process Cellpose / StarDist runs in: the panel's backend's (a `CellposeBackend`
    or `StarDistBackend`, which know their model), or the process itself (a protocol run)."""
    if ctx.backend is None:
        raise ValueError("Cellpose / StarDist needs a process to run in")
    return getattr(ctx.backend, "process", ctx.backend)


def _prepare_deep(settings, ctx):
    if ctx.backend is None:
        raise ValueError("Cellpose / StarDist needs a process to run in")
    if hasattr(ctx.backend, "process"):  # the panel's backend: it knows its model
        yield from ctx.backend.load()
        return
    engine = settings.get("engine") or {}
    if settings.get("finder") == "stardist":
        for message in ctx.backend.load(engine.get("model") or "2D_versatile_fluo", False):
            if message:
                yield message
        return
    from .. import _cellpose

    model = engine.get("model") or _cellpose.default_model()
    if not ctx.remote:
        yield from _cellpose.ensure_weights(model)
    yield from ctx.backend.load(model, bool(engine.get("gpu")))


def _structures_deep(inputs, settings, ctx):
    """Inclusions found by Cellpose or StarDist (`ctx.backend`, with `.process.call`), shown
    only the objects (`_secondary.CellposePlan`), each given to the object holding most of it."""
    from .. import _secondary

    if ctx.backend is None:
        raise ValueError("Cellpose / StarDist needs a process to run in")
    objects = np.asarray(inputs["objects"])
    spacing = ctx.spacing or (1.0,) * objects.ndim
    margin = [max(1, int(np.ceil(settings["size"] / s))) for s in spacing]
    image = _combined(inputs)
    engine = settings["engine"]
    if settings["finder"] == "stardist":
        plans = [_secondary.CellposePlan(objects, image, margin)]
    else:
        # Cellpose enlarges the whole image it is given before it runs, so small spots in true 3D
        # can need tens of GiB: the objects are then shown to it in groups that each fit.
        plans = _secondary.cellpose_plans(objects, image, margin, engine)
    masks = np.zeros(objects.shape, np.uint32)
    pieces = sum(len(p.pieces) for p in plans)
    top = 0
    for k, plan in enumerate(plans, start=1):
        if not plan.pieces:
            continue
        part = f" of {pieces} objects (part {k} of {len(plans)})" if len(plans) > 1 else " objects"
        share = f"{plan.size / objects.size:.0%} of the image{' (packed)' if plan.packed else ''}"
        if settings["finder"] == "stardist":
            yield f"StarDist on {len(plan.pieces)} objects: {share}{ctx.where}…"
        else:
            work, rescale = _secondary.cellpose_work(plan.image.shape, engine)
            scale = (f"enlarged {rescale:.1f}× for spots of {engine['diameter']:.1f} px"
                     if rescale != 1 else "not rescaled")
            yield (f"Cellpose on {len(plan.pieces)}{part}: {share}, {scale}, so it works "
                   f"on {work / 1e6:,.0f} million voxels{ctx.where}…")
        found = yield from _process(ctx).call("segment", np.ascontiguousarray(plan.image), None, **engine)
        found = plan.unpack(found, settings["max_outside"])
        new = found > 0
        masks[new] = found[new] + top
        top = int(masks.max())
    labels, one_by_one = _secondary.assign_to_parents(objects, masks, ctx.spacing, settings["max_outside"],
                                                      settings["min_size"])
    return {"labels": labels, "inclusions": one_by_one, "info": {}}


STRUCTURES_DEEP = register(Step(
    key="secondary.structures_deep", title="Structures inside each object (Cellpose / StarDist)",
    section="Secondary objects",
    description="Spots or round regions found by Cellpose or StarDist, shown only the objects",
    run=_structures_deep, prepare=_prepare_deep, gpu=True,
    params=(
        Param("finder", "Method", "choice", "cellpose", options=("cellpose", "stardist")),
        Param("size", "Spot / object diameter", "float", 1.0, minimum=0.0, unit="µm",
              tip="Also the margin shown around each object"),
        Param("max_outside", "Outside the object", "float", 0.5, minimum=0.0, maximum=1.0,
              tip="A spot with more than this share outside its object is dropped"),
        Param("min_size", "Smallest inclusion", "float", 0.0, minimum=0.0, unit="µm³"),
        Param("engine", "Cellpose / StarDist settings", "mapping", {},
              tip="Passed to Cellpose or StarDist as they are (model, diameter, thresholds...)"),
    ),
    inputs=(OBJECTS, CHANNELS), outputs=INCLUSION_OUTPUTS,
))


def _cells_deep(inputs, settings, ctx):
    """Whole cells found by Cellpose or StarDist in the cell channel(s), run with the
    Segmentation tab's model and settings (`engine`), each matched to its seed
    (`_secondary.cells_from_masks`) so it takes the seed's number."""
    from .. import _secondary

    seeds = np.asarray(inputs["objects"])
    image = np.ascontiguousarray(_combined(inputs), np.float32)
    engine = dict(settings["engine"])
    spacing = ctx.spacing or (1.0,) * seeds.ndim
    if seeds.ndim == 3:
        engine["anisotropy"] = float(spacing[0]) / float(spacing[-1])  # the voxel size of these seeds
    name = "StarDist" if settings["finder"] == "stardist" else "Cellpose"
    if name == "Cellpose":
        # Cellpose enlarges the whole channel (30 / diameter) and keeps its flows for all of it:
        # say what to change rather than fail deep inside Cellpose with a MemoryError.
        need, budget = _secondary.cellpose_memory(image.shape, engine), _secondary.cellpose_memory_budget()
        if need > budget:
            raise MemoryError(
                f"Cellpose would need about {need / 2**30:,.1f} GiB for this cell channel "
                f"(about {budget / 2**30:,.1f} GiB is available). In Segmentation → Cellpose, set a larger "
                "Diameter (or 0 for the model's own), or choose 2D per plane, stitched, for a Z stack.")
    yield f"{name} (model '{engine.get('model')}') on the cell channel{ctx.where}…"
    masks = yield from _process(ctx).call("segment", image, None, **engine)
    cells, missing = _secondary.cells_from_masks(seeds, masks, settings["min_overlap"])
    out = {"labels": cells, "info": {"missing": missing}}
    if settings["cytoplasm"]:
        out["cytoplasm"] = _secondary.cytoplasm(cells, seeds)
    return out


CELLS_DEEP = register(Step(
    key="secondary.cells_deep", title="Whole cells from these seeds (Cellpose / StarDist)",
    section="Secondary objects",
    description="Cells found by Cellpose or StarDist with the Segmentation tab's model, each given the "
                "number of the seed (nucleus) it holds",
    run=_cells_deep, prepare=_prepare_deep, gpu=True,
    params=(
        Param("finder", "Method", "choice", "cellpose", options=("cellpose", "stardist")),
        Param("min_overlap", "Seed covered", "float", 0.0, minimum=0.0, maximum=1.0,
              tip="Share of a seed a cell must cover to be its cell (0 = any pixel)"),
        Param("cytoplasm", "Also add cytoplasm (cell minus seed)", "bool", True),
        Param("engine", "Cellpose / StarDist settings", "mapping", {},
              tip="The Segmentation tab's settings, passed as they are (model, diameter, thresholds...)"),
    ),
    inputs=(OBJECTS, CHANNELS),
    outputs=(Port("labels", "labels", "Cells"), Port("cytoplasm", "labels", "Cytoplasm", optional=True)),
))


# ---- logic -------------------------------------------------------------------------------

def _logic(inputs, settings, ctx):
    from .. import _logic as logic

    return {"labels": logic.combine(inputs["objects"], inputs["second"], settings["operator"], settings["level"],
                                    settings["numbering"], settings["min_overlap"])}


def _logic_params():
    from .. import _logic as logic

    return (
        Param("operator", "Operation", "choice", "and", options=logic.OPERATORS),
        Param("level", "Apply to", "choice", "pixels", options=logic.LEVELS),
        Param("numbering", "Numbering", "choice", "auto", options=logic.NUMBERINGS),
        Param("min_overlap", "Overlap needed", "float", 0.0, minimum=0.0, maximum=1.0),
    )


LOGIC = register(Step(
    key="secondary.logic", title="Combine with another layer (AND, OR, NOT, XOR)", section="Secondary objects",
    description="Two labels layers combined by a logic operator, pixel by pixel or as whole objects",
    run=_gen(_logic), params=_logic_params(),
    inputs=(OBJECTS, Port("second", "labels", "Second layer")), outputs=(Port("labels", "labels", "Result"),),
))
