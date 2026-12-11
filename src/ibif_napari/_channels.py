"""Summed channels: segment on the sum of several channels (e.g. a nuclear and a
cytoplasm stain, to get the best picture of the whole cell).

The sum is made pixel by pixel in a type wide enough that it cannot overflow: two
uint16 channels at 65535 sum to 131070, not to 65534 (wrapped round). It is a lazy (dask)
array, so a long time series is added up one plane at a time as it is viewed or
segmented, with no copy of the whole data in memory.

This module needs neither napari nor Qt, except `sum_layer`, which adds the summed
image to a viewer; the panels' image picker is in `_channel_picker`.
"""
from __future__ import annotations

import uuid

import numpy as np

SUM_KEY = "ibif_summed"  # layer metadata: {"from": [layer names], "dtype": ..., "run": token}
_KEEP_META = ("ibif_axes",)  # what the summed layer takes over from its first channel


def sum_dtype(dtypes):
    """The type the sum is made in: float32 for 8- and 16-bit integers and float16 /
    float32 (exact for sums of up to 256 full-scale 16-bit channels), float64 for wider
    integers or float64, so no sum overflows or wraps round."""
    wide = False
    for dt in dtypes:
        dt = np.dtype(dt)
        if dt.kind == "b":
            continue
        if dt.kind in "iu" and dt.itemsize > 2:
            wide = True
        elif dt.kind == "f" and dt.itemsize > 4:
            wide = True
        elif dt.kind not in "iuf":
            raise TypeError(f"cannot sum channels of type {dt}")
    return np.dtype(np.float64 if wide else np.float32)


def _base(data):
    """Full-resolution data of a layer (a multiscale layer's first level)."""
    return data[0] if isinstance(data, (list, tuple)) else data


def shape_problem(names, shapes):
    """Why channels of these shapes cannot be summed, or None."""
    shapes = [tuple(s) for s in shapes]
    if len(set(shapes)) <= 1:
        return None
    listed = ", ".join(f"{n} is {s}" for n, s in zip(names, shapes))
    return f"The channels to sum must have the same shape: {listed}."


def sum_arrays(arrays):
    """The pixel-by-pixel sum of same-shaped arrays (NumPy or dask), as a lazy dask array
    in `sum_dtype` of the inputs."""
    import dask.array as da

    arrays = [_base(a) for a in arrays]
    if not arrays:
        raise ValueError("no channels to sum")
    problem = shape_problem([f"channel {i + 1}" for i in range(len(arrays))], [a.shape for a in arrays])
    if problem:
        raise ValueError(problem)
    dtype = sum_dtype([a.dtype for a in arrays])
    parts = [a if isinstance(a, da.Array) else da.from_array(a, chunks=_chunks(a.shape)) for a in arrays]
    total = parts[0].astype(dtype)
    for p in parts[1:]:
        total = total + p.astype(dtype)
    return total


def _chunks(shape):
    """One chunk per Y/X plane (the last two axes), so a plane is read and added on its own."""
    return tuple(1 for _ in shape[:-2]) + tuple(shape[-2:]) if len(shape) > 2 else tuple(shape)


def summed_name(names):
    return " + ".join(names) + " (sum)"


def sum_layer(viewer, layers):
    """The viewer's layer with the sum of `layers` (napari Image layers of the same shape):
    one made earlier from the same channels, or a new one added over the first channel's
    position (its scale and translate). Raises ValueError for channels of different shapes."""
    names = [l.name for l in layers]
    problem = shape_problem(names, [_base(l.data).shape for l in layers])
    if problem:
        raise ValueError(problem)
    first = layers[0]
    for l in viewer.layers:
        info = (l.metadata or {}).get(SUM_KEY)
        if isinstance(info, dict) and list(info.get("from") or []) == names \
                and tuple(l.data.shape) == tuple(_base(first.data).shape):
            return l
    data = sum_arrays([l.data for l in layers])
    meta = {k: first.metadata[k] for k in _KEEP_META if k in (first.metadata or {})}
    meta[SUM_KEY] = {"from": names, "dtype": str(data.dtype), "run": uuid.uuid4().hex[:12]}
    try:  # show it as bright as its channels together
        lo = float(sum(l.contrast_limits[0] for l in layers))
        hi = float(sum(l.contrast_limits[1] for l in layers))
        limits = [lo, hi] if hi > lo else None
    except Exception:
        limits = None
    kwargs = {"contrast_limits": limits} if limits else {}
    return viewer.add_image(data, name=summed_name(names), scale=list(first.scale),
                            translate=list(first.translate), metadata=meta, colormap="gray",
                            blending="additive", visible=False, **kwargs)


def resolve(viewer, names, summing=False):
    """(layer to segment, None) or (None, why not) for the chosen layer names: one name is
    that layer itself (as before Sum channels existed); several are the layer of their sum,
    made the first time it is needed. `summing`: Sum channels is ticked (for the message)."""
    names = [n for n in names if n in viewer.layers]
    if not names:
        return None, ("Tick the channels to sum first." if summing else "Choose an image layer first.")
    layers = [viewer.layers[n] for n in names]
    if len(layers) == 1:
        return layers[0], None
    try:
        return sum_layer(viewer, layers), None
    except (ValueError, TypeError) as e:
        return None, str(e)


__all__ = ["SUM_KEY", "sum_dtype", "sum_arrays", "shape_problem", "summed_name", "sum_layer", "resolve"]
