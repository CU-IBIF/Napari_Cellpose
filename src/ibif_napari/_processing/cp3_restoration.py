"""Cellpose 3's image restoration (Stringer & Pachitariu 2025) as a Processing step.

Cellpose 3 trained 2D networks that denoise, deblur or upsample images (or do all three in
one, "one-click") so that Cellpose segments them better, each for one kind of image: cells
(cyto3, cyto2) or nuclei. They run plane by plane, here on every plane of every channel.
With Cellpose 4 installed they run on IBIF napari's copy of Cellpose 3 (`_cellpose3`).

The networks see each plane scaled from its 1st to 99th percentile to 0 to 1, and give
their result in those units; by default it is scaled back to the plane's own range, so it
looks like the image, but it is a network's estimate either way: measurement warns when an
image was restored this way (RQ-DL-05). Upsampling enlarges the planes for the network and
the result is brought back to the image's size, since Processing keeps the image's size.
"""
from __future__ import annotations

import numpy as np

from .. import _cellpose
from . import register
from .base import Param, StepSpec

KEY = "cp3_restoration"
TITLE = "Cellpose 3 restoration"
TASKS = {"denoise": "denoise", "deblur": "deblur", "upsample": "upsample",
         "one-click (denoise, deblur, upsample)": "oneclick"}
TRAINED_ON = {"cells (cyto3)": "cyto3", "nuclei": "nuclei", "cells (cyto2)": "cyto2"}
PLANE = "YX"
WARNING = ("Restored by a neural network: check the result against the raw image before "
           "measuring intensities")


def model_name(params):
    return _cellpose.restoration_model(TASKS[params["task"]], TRAINED_ON[params["trained_on"]])


def _resize(plane, shape):
    from skimage.transform import resize

    return resize(plane, shape, order=1, preserve_range=True, anti_aliasing=True).astype(np.float32)


def restore_plane(restorer, plane, diameter, rescale_back):
    """One 2D plane restored, as float32 of the plane's shape."""
    plane = np.asarray(plane, dtype=np.float32)
    out = np.asarray(restorer.eval(plane, channels=None, diameter=diameter), dtype=np.float32)
    out = out.reshape(out.shape[:2]) if out.ndim == 3 else out  # (Y, X, 1) -> (Y, X)
    if out.shape != plane.shape:  # upsampled: back to the image's size
        out = _resize(out, plane.shape)
    if rescale_back:
        low, high = np.percentile(plane, (1, 99))
        out = out * np.float32(high - low) + np.float32(low)
    return out.astype(np.float32, copy=False)


def restore_stack(stack, params, progress):
    """The Processing step: returns (stack, records, summary)."""
    if not _cellpose.cellpose3_available():
        raise ValueError("Cellpose 3 restoration needs Cellpose (pip install cellpose) with PyTorch and numba")
    if not all(a in stack.axes for a in PLANE):
        raise ValueError("Cellpose 3 restoration needs images with Y and X axes")
    progress = progress or (lambda f, m="": None)
    name = model_name(params)
    for message in _cellpose.ensure_restoration_weights(name):
        progress(0.0, message)
    gpu = bool(params["gpu"]) and _cellpose.gpu_available()
    progress(0.0, f"loading {name}")
    restorer = _cellpose.get_restorer(name, gpu)
    diameter = params["diameter"] or None  # 0: the model's training size
    axes = stack.axes
    yx = [axes.index(a) for a in PLANE]
    loops = [i for i, a in enumerate(axes) if a not in PLANE]
    order = loops + yx
    planes = list(np.ndindex(*[stack.shape[i] for i in loops]))
    total = len(planes) * len(stack.channels)
    out, records, done = {}, [], 0
    for channel, data in stack.channels.items():
        moved = np.transpose(np.asarray(data), order)
        result = np.empty(moved.shape, np.float32)
        for pos in planes:
            progress(done / total, f"{channel}: plane {done % len(planes) + 1} of {len(planes)}")
            result[pos] = restore_plane(restorer, moved[pos], diameter, params["rescale_back"])
            done += 1
        out[channel] = np.transpose(result, np.argsort(order))
        records.append({"channel": channel, "model": name, "engine": _cellpose.engine("cyto3"),
                        "diameter (px)": diameter, "planes": len(planes),
                        "scaled back to the image's range": bool(params["rescale_back"]),
                        "run on": "GPU" if gpu else "CPU"})
    progress(1.0, "done")
    size = f"cells of {diameter:g} px" if diameter else "the model's training size"
    summary = (f"Cellpose 3 '{name}' on the {'GPU' if gpu else 'CPU'}, plane by plane, for {size}; "
               f"{len(records)} channel{'s' if len(records) > 1 else ''}"
               f"{'' if params['rescale_back'] else ', in normalised units (0-1)'}. {WARNING}")
    return stack.with_channels(out), records, summary


STEP = register(StepSpec(
    key=KEY,
    title=TITLE,
    category="Restoration",
    run=restore_stack,
    description=(
        "Cellpose 3's restoration networks (Stringer & Pachitariu 2025): denoise, deblur or "
        "upsample each plane, or all three at once, so that Cellpose finds cells and nuclei "
        "more reliably in noisy or blurred images. Trained on cells (cyto3, cyto2) or on nuclei. "
        "Works plane by plane; runs on the GPU when there is one. The result is a network's "
        "estimate, made to help segmentation: segment the restored image, measure the raw one."),
    params=(
        Param("task", "Task", "choice", "denoise", "denoise: remove noise; deblur: sharpen; upsample: "
              "restore detail of small cells; one-click: all three", options=tuple(TASKS)),
        Param("trained_on", "Trained on", "choice", "cells (cyto3)", "The kind of image the model was "
              "trained on: cells (cyto3, the newest), or nuclei", options=tuple(TRAINED_ON)),
        Param("diameter", "Object diameter", "float", 0.0, "Typical diameter of the cells or nuclei; "
              "0 = the model's training size (30 px for cells, 17 px for nuclei)", minimum=0.0,
              maximum=1000.0, step=1.0, decimals=1, unit="px"),
        Param("rescale_back", "Keep the image's intensity range", "bool", True, "Scale the result back "
              "from 0-1 to each plane's 1st-99th percentile range (it is still not a measurement)"),
        Param("gpu", "Use the GPU", "bool", True, "Run on the GPU when PyTorch finds one"),
    ),
))
