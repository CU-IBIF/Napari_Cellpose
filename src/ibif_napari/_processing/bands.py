"""Lambda stacks in a pipeline: a layer with a wavelength axis "L" is handed to the steps as one
channel per band, so that every step (registration, illumination...) works on it, and put
together again afterwards when its bands are still there."""
from __future__ import annotations

import numpy as np

AXIS = "L"


def names_of(name, nms, n):
    """The channel names of a lambda stack's bands: "<name> 508 nm", or "<name> band 3"
    when the wavelengths are not known."""
    nms = list(nms or [])
    if len(nms) != n or any(v is None for v in nms):
        return [f"{name} band {i + 1}" for i in range(n)]
    return [f"{name} {v:.6g} nm" for v in nms]


def split(name, data, axes, nms=None):
    """({band name: array}, axes without L, {band name: nm}) of an array with an L axis."""
    at = axes.index(AXIS)
    n = data.shape[at]
    names = names_of(name, nms, n)
    nms = list(nms or [])
    known = len(nms) == n and all(v is not None for v in nms)
    channels = {b: data[(slice(None),) * at + (i,)] for i, b in enumerate(names)}
    return channels, axes.replace(AXIS, ""), dict(zip(names, map(float, nms))) if known else {}


def join(channels, name, nms, n):
    """The lambda stack again (L first) from a pipeline's channels, or None when its bands
    are no longer all there (they were unmixed)."""
    names = names_of(name, nms, n)
    if not all(b in channels for b in names):
        return None
    return np.stack([channels[b] for b in names])
