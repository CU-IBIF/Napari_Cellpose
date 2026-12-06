"""Running a restoration model on an image (PyTorch).

`restore` normalises a Z stack to the percentiles the model was trained with, runs the
network in Y-X tiles (`rln.predict`) and maps the result back to the image's
intensities with a fixed gain measured when the model was built (`calibrate`, stored in
its card): output x (high - low percentile) x gain, which gives the objects' light
without the background on the calibration scenes (VV-DL-01 reports how close it is on
others), while space the network leaves dark stays dark. (Forcing the total to match the input's instead would pour the light of pure
noise into whatever few voxels the network left, and make spots.) A network without
a gain falls back to that total-matching. `resample` brings a stack to the model's voxel size and back.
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
    x, lo, hi = rln.normalise(volume, *percentiles)
    if tile is None:
        tile = rln.auto_tile(volume.shape, device)
    out = np.maximum(rln.predict(model, x, device=device, tile=tile, progress=progress), 0)
    gain = getattr(model, "gain", None)
    if gain:
        return (out * ((hi - lo) * gain)).astype(np.float32)
    flux = float(np.maximum(volume - lo, 0).sum(dtype=np.float64))
    total = float(out.sum(dtype=np.float64))
    return (out * (flux / total if total > 0 else 0.0)).astype(np.float32)


def calibrate(model, gen, n=6, shape=(32, 96, 96), seed=500, device="cpu"):
    """The gain that maps the network's output to the input's intensities: the median,
    over `n` synthetic scenes, of the objects' true light (the target's total, which has
    no background) over the output's (normalised units x the percentile range)."""
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(n):
        raw, target = gen.pair(shape, rng)
        x, lo, hi = rln.normalise(raw, *PERCENTILES)
        out = np.maximum(rln.predict(model, x, device=device), 0)
        total = float(out.sum(dtype=np.float64)) * (hi - lo)
        if total > 0:
            ratios.append(float(target.sum(dtype=np.float64)) / total)
    return float(np.median(ratios)) if ratios else None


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
