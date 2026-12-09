"""New objects from two segmentations with logic operators: AND, OR, NOT, XOR.

`combine(a, b, operator)` works on two labels arrays of the same shape, either pixel by
pixel or on whole objects:

- pixels:  AND keeps the pixels in both, OR the pixels in either, NOT the pixels of the
           first that are not in the second (first minus second), XOR the pixels in
           exactly one of them;
- objects: each object is kept or dropped whole. AND keeps the first layer's objects that
           overlap the second layer, NOT those that do not, OR all the first layer's objects
           plus the second's that overlap none of them, XOR the objects of either layer that
           overlap nothing in the other. How much overlap counts is `min_overlap`, a share
           of the object's own size (0 = any pixel).

Where the first layer is, the result takes the first layer's object, so its numbers are
kept and the result is a secondary object of it (nucleus 17 AND marker is still 17). The
pixels that come only from the second layer (OR, XOR) are numbered by `numbering`:

- "shared": keep the second layer's numbers. Right when both layers number the same
  objects (e.g. nuclei and the cells grown from them: nucleus 17 OR cell 17 is 17);
- "first":  the second layer's objects get new numbers after the first layer's largest,
            so unrelated objects never merge;
- "new":    every connected piece of the result is numbered 1...N: new primary objects,
            linked to neither layer;
- "auto":   "shared" when the layers number their objects alike (see `shared_numbering`),
            else "first".
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

OPERATORS = ("and", "or", "not", "xor")
LEVELS = ("pixels", "objects")
NUMBERINGS = ("auto", "shared", "first", "new")


def shared_numbering(a, b):
    """True when `a` and `b` number the same objects alike: most of the pixels where both
    have an object carry the same number in both (e.g. nuclei and the cells grown from them)."""
    a, b = np.asarray(a), np.asarray(b)
    both = (a > 0) & (b > 0)
    if not both.any():
        return False
    return bool(np.mean(a[both] == b[both]) > 0.5)


def resolve_numbering(numbering, a, b):
    if numbering not in NUMBERINGS:
        raise ValueError(f"unknown numbering {numbering!r}")
    if numbering == "auto":
        return "shared" if shared_numbering(a, b) else "first"
    return numbering


def combine(a, b, operator, level="pixels", numbering="auto", min_overlap=0.0):
    """`a` OPERATOR `b` (see the module's description). Returns the labels, in an integer
    type wide enough for the numbers."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f"the two layers differ in size ({a.shape} and {b.shape})")
    if operator not in OPERATORS:
        raise ValueError(f"unknown operator {operator!r}")
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}")
    if not 0.0 <= min_overlap <= 1.0:
        raise ValueError(f"min_overlap must be between 0 and 1, got {min_overlap}")
    numbering = resolve_numbering(numbering, a, b)
    a64, b64 = a.astype(np.int64), b.astype(np.int64)
    if level == "pixels":
        from_a, from_b = _pixels(a64 > 0, b64 > 0, operator)
    else:
        from_a, from_b = _objects(a64, b64, operator, min_overlap)
    out = np.where(from_a, a64, 0)
    if from_b.any():
        out[from_b] = _second_numbers(b64[from_b], numbering, int(a64.max()) if a64.size else 0)
    if numbering == "new":
        out = _number_pieces(out)
    return _fit(out, a.dtype)


def _pixels(in_a, in_b, operator):
    """(pixels that take the first layer's object, pixels that take the second's)."""
    if operator == "and":
        return in_a & in_b, np.zeros_like(in_a)
    if operator == "not":
        return in_a & ~in_b, np.zeros_like(in_a)
    if operator == "or":
        return in_a, in_b & ~in_a
    return in_a & ~in_b, in_b & ~in_a  # xor


def _objects(a, b, operator, min_overlap):
    """Like `_pixels`, keeping or dropping whole objects by their overlap with the other layer."""
    a_hits = _overlapping(a, b > 0, min_overlap)
    if operator == "and":
        return a_hits[a] & (a > 0), np.zeros(a.shape, bool)
    if operator == "not":
        return ~a_hits[a] & (a > 0), np.zeros(a.shape, bool)
    b_hits = _overlapping(b, a > 0, min_overlap)
    lone_b = ~b_hits[b] & (b > 0)
    if operator == "or":
        return a > 0, lone_b & (a == 0)
    return ~a_hits[a] & (a > 0), lone_b & (a == 0)  # xor


def _overlapping(labels, other, min_overlap):
    """For each label number, True when its object overlaps `other` (a mask) by more than
    `min_overlap` of its own size (any pixel when 0). Index 0 (background) is False."""
    size = np.bincount(labels.ravel())
    inside = np.bincount(labels[other].ravel(), minlength=size.size)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(size > 0, inside / np.maximum(size, 1), 0.0)
    hit = (inside > 0) & (share >= min_overlap - 1e-12) if min_overlap > 0 else inside > 0
    hit[0] = False
    return hit


def _second_numbers(values, numbering, first_max):
    if numbering == "shared":
        return values
    # "first" (and "new", which renumbers afterwards, so that an object of each layer with
    # the same number never become one): after the first layer's largest number, in order.
    ids, inverse = np.unique(values, return_inverse=True)
    return first_max + 1 + inverse.reshape(values.shape)


def _number_pieces(labels):
    """Every connected piece of every object numbered 1...N (pixels touching at a face, edge
    or corner are connected; touching objects stay apart)."""
    from skimage.segmentation import relabel_sequential

    mask = labels > 0
    if not mask.any():
        return labels
    full = ndi.generate_binary_structure(labels.ndim, labels.ndim)
    pieces, _ = ndi.label(mask, structure=full)
    keyed = np.where(mask, pieces.astype(np.int64) * (int(labels.max()) + 1) + labels, 0)
    return relabel_sequential(keyed)[0]


def _fit(labels, dtype):
    """`labels` in `dtype` when its numbers fit, else in the smallest unsigned type that holds them."""
    top = int(labels.max()) if labels.size else 0
    dtype = np.dtype(dtype)
    if dtype.kind in "iu" and top <= np.iinfo(dtype).max:
        return labels.astype(dtype, copy=False)
    for candidate in (np.uint16, np.uint32, np.uint64):
        if top <= np.iinfo(candidate).max:
            return labels.astype(candidate, copy=False)
    return labels


def count_objects(labels):
    labels = np.asarray(labels)
    return int(np.count_nonzero(np.unique(labels)))
