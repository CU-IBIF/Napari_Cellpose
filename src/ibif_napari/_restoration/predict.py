"""Running a restoration model on an image (PyTorch).

`restore` normalises a Z stack to the percentiles the model was trained with, runs the
network in Y-X tiles (`rln.predict`) and maps the result back to the image's
intensities: negative values are cut and the total is set to that of the image above
its low percentile (the background), so sums over objects stay comparable with the
input's. `resample` brings a stack to the model's voxel size and back.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from . import rln

PERCENTILES = (0.2, 99.8)


def device_for(gpu=True):
    import torch
    if gpu and torch.cuda.is_available():
        return "cuda"
    if gpu and getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def restore(model, volume, device="cpu", tile=None, percentiles=PERCENTILES, progress=None):
    """The network's output for ZYX `volume`, in the image's intensity units."""
    volume = np.asarray(volume, np.float32)
    if volume.ndim != 3 or volume.shape[0] < 2:
        raise ValueError("deep-learning deconvolution needs a Z stack (at least 2 planes)")
    x, lo, _ = rln.normalise(volume, *percentiles)
    if tile is None:
        tile = rln.auto_tile(volume.shape, device)
    out = np.maximum(rln.predict(model, x, device=device, tile=tile, progress=progress), 0)
    flux = float(np.maximum(volume - lo, 0).sum(dtype=np.float64))
    total = float(out.sum(dtype=np.float64))
    return (out * (flux / total if total > 0 else 0.0)).astype(np.float32)


def resample(volume, from_spacing, to_spacing, shape=None):
    """Linear resampling of ZYX `volume` from one voxel size to another (or to `shape`)."""
    if shape is None:
        zoom = [f / t for f, t in zip(from_spacing, to_spacing)]
    else:
        zoom = [s / n for s, n in zip(shape, volume.shape)]
    if all(abs(z - 1) < 1e-6 for z in zoom):
        return np.asarray(volume, np.float32)
    out = ndimage.zoom(np.asarray(volume, np.float32), zoom, order=1, mode="nearest", grid_mode=True)
    if shape is not None and out.shape != tuple(shape):  # zoom can be one voxel off
        pads = [(0, max(0, s - o)) for s, o in zip(shape, out.shape)]
        out = np.pad(out, pads, mode="edge")[tuple(slice(0, s) for s in shape)]
    return out
