"""Segmentation steps: Cellpose, Threshold + watershed, StarDist, InstanSeg and Detect + classify
on one block.

A painted region is the optional `mask` input: objects mostly outside it are dropped, as
the Segmentation tabs do with *Drop cells mostly outside the painted area*. Cropping to the
region's bounding box happens before the step (the block is already the crop).
"""
from __future__ import annotations

from dataclasses import fields

import numpy as np

from . import Param, Port, Step, register


def _keep_inside(labels, mask):
    from .._region import keep_inside

    return keep_inside(np.asarray(labels), mask)


# ---- Threshold + watershed --------------------------------------------------------------

def _classic_params():
    from .. import _classic

    d = _classic.Settings()
    return (
        Param("clahe", "Local contrast (CLAHE)", "bool", d.clahe),
        Param("clahe_clip", "CLAHE clip limit", "float", d.clahe_clip, minimum=0.0, maximum=1.0, decimals=3),
        Param("clahe_tile", "CLAHE tile size", "int", d.clahe_tile, minimum=0, unit="px"),
        Param("smooth", "Smoothing", "float", d.smooth, minimum=0.0, unit="px"),
        Param("threshold", "Threshold", "choice", d.threshold, options=_classic.THRESHOLDS),
        Param("factor", "Threshold ×", "float", d.factor, minimum=0.0),
        Param("value", "Manual threshold", "float", d.value, optional=True, decimals=4),
        Param("block", "Local neighbourhood", "int", d.block, minimum=3, unit="px"),
        Param("offset", "Local offset", "float", d.offset, decimals=3),
        Param("fill_holes", "Fill holes", "bool", d.fill_holes),
        Param("split", "Split touching objects", "choice", d.split, options=_classic.SPLITS),
        Param("diameter", "Object diameter", "float", d.diameter, minimum=0.0, unit="px"),
        Param("min_size", "Min size", "int", d.min_size, minimum=0, unit="px"),
        Param("clear_border", "Drop objects touching the border", "bool", d.clear_border),
        Param("planes", "2D per plane, stitched", "bool", False,
              tip="Segment a Z stack plane by plane and join the planes, instead of in 3D"),
    )


def classic_settings(settings):
    """A `_classic.Settings` from the step's settings (without `planes`)."""
    from .. import _classic

    names = {f.name for f in fields(_classic.Settings)}
    return _classic.Settings(**{k: v for k, v in settings.items() if k in names})


def _run_classic(inputs, settings, ctx):
    from .. import _classic

    image = np.asarray(inputs["image"])
    spacing = ctx.spacing
    if settings["planes"]:
        labels, info = _classic.segment_planes(image, spacing, classic_settings(settings))
    else:
        labels, info = _classic.segment(image, spacing, classic_settings(settings))
    return {"labels": _keep_inside(labels, inputs.get("mask")), "info": info}
    yield  # a generator, like every step


CLASSIC = register(Step(
    key="segment.classic", title="Threshold + watershed", section="Segmentation",
    description="A threshold of the image, then touching objects split by a watershed, on the CPU",
    run=_run_classic, params=_classic_params(),
    inputs=(Port("image", "image", "Image"), Port("mask", "mask", "Painted region", optional=True)),
    outputs=(Port("labels", "labels", "Objects"),),
))


# ---- Cellpose -------------------------------------------------------------------------

CELLPOSE_PARAMS = (
    Param("model", "Model", "text", "", tip="A built-in model name, or a model file (empty: the default)"),
    Param("gpu", "Use GPU", "bool", False),
    Param("do_3D", "True 3D", "bool", False),
    Param("anisotropy", "Anisotropy", "float", None, optional=True, minimum=0.0),
    Param("diameter", "Diameter", "float", None, optional=True, minimum=0.0, unit="px"),
    Param("flow_threshold", "Flow threshold", "float", 0.4),
    Param("cellprob_threshold", "Cell probability threshold", "float", 0.0),
    Param("stitch_threshold", "Stitch threshold", "float", 0.0, minimum=0.0, maximum=1.0),
    Param("min_size", "Min size", "int", 15, minimum=-1, unit="px"),
)


def _model(settings):
    from .. import _cellpose

    return settings["model"] or _cellpose.default_model()


def _prepare_cellpose(settings, ctx):
    from .. import _cellpose

    if ctx.backend is None:
        raise ValueError("Cellpose needs a process to run in (this computer, a server or a cluster)")
    model = _model(settings)
    if not ctx.remote:
        yield from _cellpose.ensure_weights(model)
    yield from ctx.backend.load(model, settings["gpu"])


def _run_cellpose(inputs, settings, ctx):
    if ctx.backend is None:
        raise ValueError("Cellpose needs a process to run in (this computer, a server or a cluster)")
    params = {**settings, "model": _model(settings)}
    masks = yield from ctx.backend.call("segment", np.asarray(inputs["image"]),
                                        None if inputs.get("nuclei") is None else np.asarray(inputs["nuclei"]),
                                        **params)
    return {"labels": _keep_inside(masks, inputs.get("mask"))}


CELLPOSE = register(Step(
    key="segment.cellpose", title="Cellpose", section="Segmentation",
    description="Deep-learning segmentation of cells or nuclei, on this computer, a server or a cluster",
    run=_run_cellpose, prepare=_prepare_cellpose, params=CELLPOSE_PARAMS, gpu=True,
    inputs=(Port("image", "image", "Image"), Port("nuclei", "image", "Nuclear channel", optional=True),
            Port("mask", "mask", "Painted region", optional=True)),
    outputs=(Port("labels", "labels", "Objects"),),
))


# ---- StarDist -------------------------------------------------------------------------

STARDIST_PARAMS = (
    Param("model", "Model", "text", "2D_versatile_fluo", tip="A pretrained model name, or a model folder"),
    Param("gpu", "Use GPU", "bool", False),
    Param("mode", "In a Z stack", "choice", "planes", options=("planes", "3d")),
    Param("prob_thresh", "Probability threshold", "float", 0.0, minimum=0.0, maximum=1.0),
    Param("nms_thresh", "Overlap threshold", "float", 0.0, minimum=0.0, maximum=1.0),
    Param("scale", "Scale", "float", 1.0, minimum=0.0),
    Param("stitch_threshold", "Stitch threshold", "float", 0.3, minimum=0.0, maximum=1.0),
    Param("min_size", "Min size", "int", 0, minimum=0, unit="px"),
    Param("anisotropy", "Anisotropy", "float", None, optional=True, minimum=0.0),
)


def _prepare_stardist(settings, ctx):
    if ctx.backend is None:
        raise ValueError("StarDist needs its process")
    for message in ctx.backend.load(settings["model"], False):
        if message:
            yield message


def _run_stardist(inputs, settings, ctx):
    if ctx.backend is None:
        raise ValueError("StarDist needs its process")
    masks = yield from ctx.backend.call("segment", np.ascontiguousarray(inputs["image"]), None, **settings)
    return {"labels": _keep_inside(masks, inputs.get("mask"))}


STARDIST = register(Step(
    key="segment.stardist", title="StarDist", section="Segmentation",
    description="Star-convex objects such as nuclei: 2D models per plane, or a 3D model",
    run=_run_stardist, prepare=_prepare_stardist, params=STARDIST_PARAMS, gpu=True,
    inputs=(Port("image", "image", "Image"), Port("mask", "mask", "Painted region", optional=True)),
    outputs=(Port("labels", "labels", "Objects"),),
))


# ---- InstanSeg ------------------------------------------------------------------------

INSTANSEG_PARAMS = (
    Param("model", "Model", "text", "fluorescence_nuclei_and_cells", tip="A built-in model name, or a model file"),
    Param("gpu", "Use GPU", "bool", True, tip="When there is one"),
    Param("find", "Find", "choice", "both", options=("both", "cells", "nuclei")),
    Param("pixel_size", "Pixel size", "float", None, optional=True, minimum=0.0, decimals=4, unit="µm",
          tip="Empty: the image's own"),
    Param("seed_threshold", "Detection threshold", "float", None, optional=True, minimum=0.0, maximum=1.0),
    Param("mask_threshold", "Outline threshold", "float", None, optional=True, minimum=0.0, maximum=1.0),
    Param("stitch_threshold", "Stitch threshold", "float", 0.3, minimum=0.0, maximum=1.0),
    Param("min_size", "Min size", "int", 15, minimum=0, unit="px"),
)


def _prepare_instanseg(settings, ctx):
    if ctx.backend is None:
        raise ValueError("InstanSeg needs its process")
    for message in ctx.backend.load(settings["model"], settings["gpu"]):
        if message:
            yield message


def _run_instanseg(inputs, settings, ctx):
    if ctx.backend is None:
        raise ValueError("InstanSeg needs its process")
    channels = inputs["channels"]
    channels = list(channels.values()) if isinstance(channels, dict) else list(channels)
    nuclei = inputs.get("nuclei")
    params = {**settings, "pixel_size": settings["pixel_size"] or (ctx.spacing[-1] if ctx.spacing else None)}
    out = yield from ctx.backend.call("segment", np.stack([np.asarray(c) for c in channels]),
                                      None if nuclei is None else np.asarray(nuclei), **params)
    labels = _keep_inside(out["labels"], inputs.get("mask"))
    found = {"labels": labels}
    if out["nuclei"] is not None:  # the nuclei of the cells kept
        found["nuclei"] = np.where(np.isin(out["nuclei"], np.unique(labels)), out["nuclei"], 0)
    return found


INSTANSEG = register(Step(
    key="segment.instanseg", title="InstanSeg", section="Segmentation",
    description="Nuclei and whole cells in one run, from any number of channels, per plane",
    run=_run_instanseg, prepare=_prepare_instanseg, params=INSTANSEG_PARAMS, gpu=True,
    inputs=(Port("channels", "images", "Channels"), Port("nuclei", "image", "Nuclear channel", optional=True),
            Port("mask", "mask", "Painted region", optional=True)),
    outputs=(Port("labels", "labels", "Cells (or nuclei, when only those are found)"),
             Port("nuclei", "labels", "Nuclei", optional=True)),
))


# ---- Detect + classify ------------------------------------------------------------------

DETECT_PARAMS = (
    Param("model", "Model", "text", "hair_cells", tip="hair_cells: inner and outer hair cells (HCAT)"),
    Param("stains", "Stains", "text", "", tip="What each channel is, in order, e.g. bundle, body (empty: the "
                                              "model's own order)"),
    Param("gpu", "Use GPU", "bool", True, tip="When there is one"),
    Param("pixel_size", "Pixel size", "float", None, optional=True, minimum=0.0, decimals=4, unit="µm",
          tip="Empty: the image's own"),
    Param("confidence", "Min confidence", "float", 0.8, minimum=0.0, maximum=1.0,
          tip="Lower finds more objects, and more that are not there"),
    Param("overlap", "Overlap allowed", "float", 0.3, minimum=0.0, maximum=1.0,
          tip="Of two boxes that overlap more than this (IoU), the less sure one is dropped"),
    Param("make", "Turn boxes into", "choice", "ellipse", options=("ellipse", "outline", "existing"),
          tip="ellipse: the ellipse in each box; outline: what is bright in each box; existing: name the objects "
              "of another segmentation"),
    Param("name", "Result name", "text", "", tip="The classes' columns: '<name> class', '<name> confidence' (empty: "
                                                 "the model's own, e.g. Hair cells)"),
)


def _prepare_detect(settings, ctx):
    from .. import _detect

    if ctx.backend is None:
        raise ValueError("Detect + classify needs its process")
    yield from _detect.ensure_weights(settings["model"])
    for message in ctx.backend.load(settings["model"], settings["gpu"]):
        if message:
            yield message


def _run_detect(inputs, settings, ctx):
    from .. import _detect

    if ctx.backend is None:
        raise ValueError("Detect + classify needs its process")
    channels = inputs["channels"]
    channels = np.stack([np.asarray(c) for c in (channels.values() if isinstance(channels, dict) else channels)])
    model, stains = settings["model"], settings["stains"]
    pixel_size = settings["pixel_size"] or (ctx.spacing[-1] if ctx.spacing else None)
    if settings["make"] == "existing" and inputs.get("objects") is None:
        raise ValueError("choose the objects to name")
    if pixel_size:
        tiles = _detect.tile_count(channels.shape, pixel_size, model)
        yield f"looking at {tiles} tile{'s' if tiles != 1 else ''}"
    found = yield from ctx.backend.call("segment", _detect.project(channels), model=model, stains=stains,
                                        gpu=settings["gpu"], pixel_size=pixel_size,
                                        confidence=settings["confidence"], overlap=settings["overlap"])
    offset = (0.0, 0.0)  # where the block starts in the image, in pixels
    if ctx.origin and ctx.spacing:
        offset = tuple(o / s for o, s in zip(ctx.origin[-2:], ctx.spacing[-2:]))
    labels, table = _detect.make_objects(found, channels, make=settings["make"], objects=inputs.get("objects"),
                                         model=model, stains=stains, offset=offset)
    labels = _keep_inside(labels, inputs.get("mask"))
    if inputs.get("mask") is not None:
        table = table[np.isin(table["label"], np.unique(labels))].reset_index(drop=True)
    return {"labels": labels, "classes": table, "found": len(found["boxes"])}


DETECT = register(Step(
    key="segment.detect", title="Detect + classify", section="Segmentation",
    description="Finds objects and names their class in one run (now: inner and outer hair cells)",
    run=_run_detect, prepare=_prepare_detect, params=DETECT_PARAMS, gpu=True,
    inputs=(Port("channels", "images", "Channels (the stains)"),
            Port("objects", "labels", "Objects to name", optional=True),
            Port("mask", "mask", "Painted region", optional=True)),
    outputs=(Port("labels", "labels", "Objects"), Port("classes", "table", "Class of each object")),
))
