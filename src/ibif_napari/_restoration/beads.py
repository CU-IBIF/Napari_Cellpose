"""A PSF measured from an image of beads.

`average_beads` finds the isolated beads in an image of sub-resolution fluorescent beads,
brings each to the centre to a fraction of a voxel and averages them, so the noise of single
beads and their odd ones out (pairs, dust) do not end up in the PSF. `pack` / `unpack` keep a
PSF as plain JSON data, so it can be saved with a pipeline and sent to a server;
`psf.measured` then brings it to the voxel size of the image to deconvolve.
"""
from __future__ import annotations

import base64
import zlib

import numpy as np
from scipy import ndimage as ndi

from .psf import fwhm

MAX_SIDE, MAX_VOXELS = 257, 2_000_000
CONTRAST = 8.0  # a bead's peak above the background, in units of the noise
SIMILAR = (0.5, 1.6)  # brightness of a single bead relative to the median (two beads: 2)


def _odd(n):
    return max(3, int(n) | 1)


def _cut(a, at, half):
    if any(c - h < 0 or c + h >= n for c, h, n in zip(at, half, a.shape)):
        return None
    return a[tuple(slice(c - h, c + h + 1) for c, h in zip(at, half))]


def average_beads(image, spacing, max_beads=200):
    """(psf, info) from an image (ZYX or YX) of beads smaller than the resolution. The PSF
    sums to 1, is centred in an odd-sized array and keeps the image's voxel size. `info`:
    beads found and used, and the FWHM per axis in µm. An image of one centred bead works
    too."""
    a = np.asarray(image, np.float32)
    spacing = tuple(float(s) for s in spacing)
    if a.ndim not in (2, 3) or len(spacing) != a.ndim or min(spacing) <= 0:
        raise ValueError("a bead image must be a plane or a Z stack with its voxel size")
    if min(a.shape) < 5:
        raise ValueError("the bead image needs at least 5 pixels and planes along every axis")
    background = float(np.median(a))
    noise = 1.4826 * float(np.median(np.abs(a - background)))
    smooth = ndi.gaussian_filter(a, 1.0)
    window = 1 + 2 * np.minimum(3, (np.array(a.shape) - 1) // 2)
    peaks = (smooth == ndi.maximum_filter(smooth, size=tuple(window)))
    level = max(CONTRAST * 0.3 * noise, 0.1 * float(smooth.max() - background))
    at = np.argwhere(peaks & (smooth - background > level))
    if not len(at):
        raise ValueError("no beads stand out of the background")
    at = at[np.argsort(-smooth[tuple(at.T)])]
    # The box each bead needs, from the widths of the brighter ones.
    widths = []
    for p in at[:20]:
        half = [min(c, n - 1 - c, int(np.ceil(6 / s)) + 1) for c, n, s in zip(p, a.shape, spacing)]
        if min(half) >= 2:
            widths.append(fwhm(np.clip(_cut(smooth, p, half) - background, 0, None), spacing))
    if not widths:
        raise ValueError("the beads lie too close to the edge of the image")
    width = np.median(widths, axis=0)
    limit = (MAX_SIDE - 1) // 2
    half = [int(np.clip(np.ceil(f * w / s), 2, min(limit, (n - 1) // 2)))
            for f, w, s, n in zip((2.0, 3.0, 3.0)[-a.ndim:], width, spacing, a.shape)]
    apart = np.array(half) * np.array(spacing)
    good, brightness = [], []
    for p in at:
        near = np.all(np.abs(at - p) * np.array(spacing) < 1.5 * apart, axis=1)
        piece = _cut(a, p, half)
        if near.sum() > 1 or piece is None:
            continue
        piece = piece - _edge(piece)
        core = np.where(piece >= 0.2 * piece.max(), piece, 0)
        com = np.array(ndi.center_of_mass(core))
        if np.abs(com - half).max() > 1.5:
            continue
        good.append(ndi.shift(piece, np.array(half) - com, order=3, mode="nearest"))
        brightness.append(float(core.sum()))
    if not good:
        raise ValueError(f"none of the {len(at)} beads found is isolated: beads must be further apart than "
                         f"{' × '.join(f'{1.5 * v:.1f}' for v in apart)} µm and away from the edges")
    brightness = np.array(brightness)
    ratio = brightness / np.median(brightness)
    keep = np.flatnonzero((ratio >= SIMILAR[0]) & (ratio <= SIMILAR[1]))[:max_beads]
    mean = np.mean([good[i] / brightness[i] for i in keep], axis=0)
    mean = np.clip(mean - _edge(mean), 0, None)
    mean = (mean / mean.sum()).astype(np.float32)
    return mean, {"beads found": int(len(at)), "beads used": int(len(keep)),
                  "fwhm": [round(float(w), 4) for w in fwhm(mean, spacing)]}


def _edge(a):
    return float(np.median(np.concatenate(
        [np.moveaxis(a, ax, 0)[[0, -1]].ravel() for ax in range(a.ndim - 2, a.ndim)])))


def pack(psf, spacing, **about):
    """A PSF as plain data (16 bits per voxel, compressed)."""
    a = np.clip(np.asarray(psf, np.float64), 0, None)
    _check_shape(a.shape)
    small = np.round(a / a.max() * 65535).astype("<u2")
    return {"spacing": [float(s) for s in spacing], "shape": list(a.shape),
            "data": base64.b64encode(zlib.compress(small.tobytes(), 9)).decode("ascii"), **about}


def _check_shape(shape):
    if len(shape) not in (2, 3) or any(not isinstance(n, int) or n < 3 or n > MAX_SIDE or n % 2 == 0 for n in shape) \
            or int(np.prod(shape)) > MAX_VOXELS:
        raise ValueError("the measured PSF has a size that cannot be used")


def unpack(entry):
    """(psf summing to 1, spacing) from `pack`'s data, checked: it may come from a file or,
    on a server, from outside."""
    try:
        shape, spacing = tuple(entry["shape"]), tuple(float(s) for s in entry["spacing"])
        _check_shape(shape)
        size = 2 * int(np.prod(shape))
        raw = zlib.decompressobj().decompress(base64.b64decode(entry["data"], validate=True), size + 1)
    except (KeyError, TypeError, ValueError, zlib.error) as e:
        raise ValueError(f"the measured PSF cannot be read ({e})") from None
    if len(raw) != size or len(spacing) != len(shape) or not all(0 < s < 1000 for s in spacing):
        raise ValueError("the measured PSF cannot be read")
    a = np.frombuffer(raw, "<u2").reshape(shape).astype(np.float32)
    if a.sum() <= 0:
        raise ValueError("the measured PSF is empty")
    return a / a.sum(), spacing
