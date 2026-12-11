"""Secondary objects from a first segmentation (e.g. Cellpose nuclei).

- `expand`: grow every object by a distance, without overlapping its neighbours.
- `ring`: a band around every object (gap + width), or just inside its edge.
- `seeded_cells`: whole cells from seeds (nuclei) in another channel, by a seeded
  watershed inside a thresholded foreground (like CellProfiler's IdentifySecondaryObjects).
- `structures`: structures inside each object (vesicles, puncta, nucleoli, filaments,
  organelles), the *inclusions*, found in a channel. All the inclusions inside object 17
  together form object 17, so they link to it (and to everything else numbered 17) in the measurements.

Every secondary object keeps the label number of the object it came from, so nucleus 17
and cell 17 belong together. Distances are in physical units with per-axis `spacing`
(e.g. µm for Z, Y, X), so anisotropic 3D stacks are handled correctly.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

THRESHOLDS = ("otsu", "li", "triangle", "manual", "none")
CHANNEL_KINDS = ("membrane", "cytoplasm", "distance")
STRUCTURE_KINDS = ("spots", "filaments", "regions")
# How touching inclusions are told apart: not at all (each connected piece is one), or by
# a seeded watershed of the distance to their edge or of their intensity.
INCLUSION_SPLITS = ("distance", "intensity", "none")
# Weight of the distance term in the cytoplasm watershed (per pixel, gradient scaled to 0-1).
# Chosen with the V&V suite's synthetic cells on independent seeds (docs/vv/README.md).
CYTOPLASM_COMPACTNESS = 0.03


def _spacing(labels, spacing):
    if spacing is None:
        return (1.0,) * labels.ndim
    spacing = tuple(float(s) for s in spacing)
    if len(spacing) != labels.ndim:
        raise ValueError(f"spacing has {len(spacing)} values for a {labels.ndim}D image")
    return spacing


def nearest_object(labels, spacing=None):
    """(label of the nearest object, distance to it) for every pixel; objects map to
    themselves at distance 0."""
    background = labels == 0
    if not background.any():
        return labels.copy(), np.zeros(labels.shape)
    if background.all():
        return labels.copy(), np.full(labels.shape, np.inf)
    distance, index = ndi.distance_transform_edt(background, sampling=_spacing(labels, spacing),
                                                 return_indices=True)
    return labels[tuple(index)], distance


def expand(labels, distance, spacing=None):
    """Grow every object by `distance`; where two objects meet, each pixel goes to the
    nearer one (no overlap, no merging)."""
    labels = np.asarray(labels)
    nearest, dist = nearest_object(labels, spacing)
    out = np.where(dist <= distance, nearest, 0)
    return out.astype(labels.dtype, copy=False)


def ring(labels, width, gap=0.0, spacing=None, inside=False):
    """A band of `width` around each object, starting `gap` from its edge.

    With `inside=True` the band is inside each object instead: the pixels within `width`
    of its edge (a rim or shell), with `gap` ignored.
    """
    labels = np.asarray(labels)
    sp = _spacing(labels, spacing)
    if inside:
        from skimage.segmentation import find_boundaries

        # Distance inside each object to its own edge (background or another object).
        edge = find_boundaries(labels, mode="inner") & (labels > 0)
        if not edge.any():
            return np.zeros_like(labels)
        dist = ndi.distance_transform_edt(~edge, sampling=sp)
        return np.where((labels > 0) & (dist < width), labels, 0).astype(labels.dtype, copy=False)
    nearest, dist = nearest_object(labels, sp)
    band = (labels == 0) & (dist > gap) & (dist <= gap + width)
    return np.where(band, nearest, 0).astype(labels.dtype, copy=False)


def combine_channels(channels):
    """Average of the channels after scaling each to 0-1 (0.5th-99.8th percentile), so a
    dim and a bright stain count equally."""
    out = None
    for c in channels:
        c = np.asarray(c, dtype=np.float32)
        lo, hi = np.percentile(c, (0.5, 99.8))
        scaled = np.clip((c - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros_like(c)
        out = scaled if out is None else out + scaled
    if out is None:
        raise ValueError("choose at least one channel")
    return out / len(channels)


def foreground(image, method="otsu", value=None, factor=1.0):
    """Pixels belonging to cells: image above a threshold (times `factor`).
    `method` is otsu / li / triangle, manual (`value`), or none (everything)."""
    if method == "none":
        return np.ones(image.shape, bool), None
    if method == "manual":
        if value is None:
            raise ValueError("enter a threshold value")
        threshold = float(value)
    else:
        from skimage import filters

        func = {"otsu": filters.threshold_otsu, "li": filters.threshold_li,
                "triangle": filters.threshold_triangle}[method]
        threshold = float(func(image)) * factor
    return image > threshold, threshold


def seeded_cells(seeds, image, spacing=None, kind="membrane", threshold="otsu", value=None,
                 factor=1.0, max_distance=None, smooth=1.0):
    """Whole cells grown from `seeds` (e.g. nuclei labels) in `image` (one channel, or the
    combined channels), keeping each seed's label number.

    kind: "membrane" (bright cell borders: the watershed runs on the image; dark regions
          next to a seed are that cell's inside, other dark regions are outside the cells),
          "cytoplasm" (bright cell interior: a compact watershed on the image's gradient,
          with the seeds given the intensity of the cytoplasm next to them), or
          "distance" (ignore intensity: each foreground pixel goes to the nearest seed).
    The cells are limited to the foreground (`threshold`, see `foreground`; for membranes,
    plus the dark inside of each cell) and, if given, to `max_distance` from their seed. `smooth` is a Gaussian sigma in the same units as
    `spacing`. Returns (cells, threshold used).
    """
    from skimage import filters
    from skimage.segmentation import watershed

    seeds = np.asarray(seeds)
    image = np.asarray(image, dtype=np.float32)
    if image.shape != seeds.shape:
        raise ValueError(f"the channel ({image.shape}) and the seeds ({seeds.shape}) differ in size")
    if kind not in CHANNEL_KINDS:
        raise ValueError(f"unknown channel kind {kind!r}")
    sp = _spacing(seeds, spacing)
    if kind == "cytoplasm" and seeds.any() and not seeds.all():
        # Many cytoplasm stains leave the nucleus dark. Its edge would then be the steepest
        # gradient around each seed, and the first seed to cross its own edge would flood
        # the neighbouring cells. The seeds belong to their cells anyway, so give them the
        # intensity of the nearest cytoplasm before taking the gradient.
        _, index = ndi.distance_transform_edt(seeds > 0, sampling=sp, return_indices=True)
        image = image[tuple(index)]
    if smooth:
        image = ndi.gaussian_filter(image, sigma=[smooth / s for s in sp])
    fg, used = foreground(image, threshold, value, factor)
    fg |= seeds > 0
    nearest, dist = nearest_object(seeds, sp)
    within = dist <= max_distance if max_distance else None
    mask = fg if within is None else fg & within
    if not seeds.any():
        return np.zeros_like(seeds), used
    if kind == "distance":
        cells = np.where(mask, nearest, 0)
    elif kind == "membrane":
        cells = _membrane_watershed(image, seeds, fg, within)
    else:
        # Gradient scaled to ~0-1, plus a little distance from the seed (a compact
        # watershed, like CellProfiler's propagation): where neighbouring cells are about
        # equally bright, noise in the gradient no longer lets one cell flood the other.
        landscape = filters.sobel(image)
        top = float(np.percentile(landscape[mask], 99)) if mask.any() else 0.0
        if top > 0:
            landscape = landscape / top
        cells = watershed(landscape, markers=seeds, mask=mask, compactness=CYTOPLASM_COMPACTNESS)
    # A pixel is only kept if it is connected to its own seed (no stray islands).
    return _connected_to_seed(cells, seeds).astype(seeds.dtype, copy=False), used


def _membrane_watershed(image, seeds, foreground_mask, allowed=None):
    """Seeded watershed of a membrane image, with the dark outside flooded as well.

    In a membrane stain the inside of a cell is often as dark as the background, so the
    foreground holds little more than the bright membranes. A watershed limited to the
    foreground cannot cross the dark gap from a seed to its own membrane, while touching
    membranes still connect it to its neighbours' membranes, which it then takes. So here
    each dark region (outside the foreground) that touches a seed is taken as the inside of
    that cell, and every dark region that touches no seed is outside the cells and floods
    from its own marker (so an enclosed space with no seed, a lumen, stays background).
    Cells and outside meet on the ridge of the membrane, so the result hardly depends on the
    threshold; each cell then takes back the foreground pixels next to it on the outside of
    that ridge, one pixel deep, so its membrane is part of it. `allowed` (e.g. the maximum
    distance) limits where the cells may grow.
    """
    from skimage.segmentation import watershed

    dark, n = ndi.label(~foreground_mask)
    inside = np.zeros(n + 1, bool)
    inside[0] = True
    inside[np.unique(dark[ndi.binary_dilation(seeds > 0) & (dark > 0)])] = True
    outside = ~inside[dark]
    if allowed is not None:
        outside &= allowed
    if not outside.any():  # e.g. threshold "none", or no outside within the distance limit
        return watershed(image, markers=seeds, mask=allowed)
    markers = seeds.astype(np.int64)
    out_label = int(markers.max()) + 1
    markers[outside] = out_label
    cells = watershed(image, markers=markers, mask=allowed)
    cells[cells == out_label] = 0
    # The membrane itself is part of its cell: each foreground pixel the outside took next to
    # a cell (sharing a face with it) goes to that cell.
    if cells.any():
        dist, index = ndi.distance_transform_edt(cells == 0, return_indices=True)
        near = foreground_mask & (cells == 0) & (dist <= 1)
        if allowed is not None:
            near &= allowed
        cells[near] = cells[tuple(index)][near]
    return cells


def _connected_to_seed(cells, seeds):
    out = np.zeros_like(cells)
    for label, sl in enumerate(ndi.find_objects(cells), start=1):
        if sl is None:
            continue
        piece = cells[sl] == label
        parts, n = ndi.label(piece)
        if n > 1:
            keep = np.unique(parts[(seeds[sl] == label) & piece])
            piece = np.isin(parts, keep[keep > 0])
        out[sl][piece] = label
    return out


def cytoplasm(cells, nuclei):
    """Cells minus their nuclei."""
    return np.where(nuclei > 0, 0, cells).astype(cells.dtype, copy=False)


def structures(parents, image, spacing=None, kind="spots", size=1.0, threshold="otsu", value=None,
               factor=1.0, per_object=False, dark=False, smooth=0.0, min_size=0.0,
               split="distance", diameter=0.0, return_inclusions=False):
    """Structures inside each object of `parents` (e.g. vesicles in the cytoplasm, nucleoli
    in nuclei), found in `image`. Every structure pixel takes the number of the object it
    lies in, so all the inclusions inside object 17 are one object, numbered 17.

    kind: "spots" (small bright blobs: vesicles, puncta, nucleoli; the local background,
          a Gaussian blur of width `size`, is subtracted first, so `size` should be about
          the diameter of the largest spot),
          "filaments" (thin lines: a ridge filter (Sato) tuned to lines `size` wide), or
          "regions" (any area brighter than the rest of the object, e.g. organelles; the
          smoothed intensity is thresholded as it is).
    dark: look for structures darker than their surroundings instead (e.g. nucleoli in a
          DNA stain).
    threshold: otsu / li / triangle (times `factor`) or manual (`value`), computed from the
          pixels inside all the objects together, or inside each object on its own with
          `per_object` (better when objects differ in brightness, but an object with no
          structures still gets some).
    split: how touching inclusions are told apart (see `split_inclusions`): "distance"
          (the default), "intensity" or "none". Filaments are never split.
    diameter: typical inclusion diameter for the split, in the units of `spacing` (0 =
          the median size of the connected pieces); seeds closer than half of it merge.
    min_size: inclusions smaller than this (µm² / µm³ with `spacing`) are dropped.
    `size` and `smooth` are in the units of `spacing`. Returns (structures, thresholds
    used), and with `return_inclusions` also the inclusions numbered one by one (1...N),
    each inside one object (see `split_inclusions`).
    """
    from skimage import filters

    parents = np.asarray(parents)
    image = np.asarray(image, dtype=np.float32)
    if image.shape != parents.shape:
        raise ValueError(f"the channel ({image.shape}) and the objects ({parents.shape}) differ in size")
    if kind not in STRUCTURE_KINDS:
        raise ValueError(f"unknown structure kind {kind!r}")
    if threshold not in ("otsu", "li", "triangle", "manual"):
        raise ValueError("choose a threshold to find the structures")
    sp = _spacing(parents, spacing)
    inside = parents > 0
    if not inside.any():
        empty = np.zeros_like(parents)
        return (empty, [], np.zeros(parents.shape, np.uint32)) if return_inclusions else (empty, [])
    if split not in INCLUSION_SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if dark:
        image = image.max() - image
    if smooth:
        image = ndi.gaussian_filter(image, sigma=[smooth / s for s in sp])
    if kind == "spots":
        background = ndi.gaussian_filter(image, sigma=[size / s for s in sp])
        response = np.clip(image - background, 0, None)
    elif kind == "filaments":
        response = _ridges(image, size / 2.0, sp)
    else:
        response = image

    def cut(values):
        if threshold == "manual":
            if value is None:
                raise ValueError("enter a threshold value")
            return float(value)
        if values.size < 2 or values.min() == values.max():
            return None
        func = {"otsu": filters.threshold_otsu, "li": filters.threshold_li,
                "triangle": filters.threshold_triangle}[threshold]
        return float(func(values)) * factor

    found = np.zeros(parents.shape, bool)
    used = []
    if per_object:
        for label, sl in enumerate(ndi.find_objects(parents), start=1):
            if sl is None:
                continue
            own = parents[sl] == label
            t = cut(response[sl][own])
            if t is not None:
                found[sl] |= own & (response[sl] > t)
                used.append(t)
    else:
        t = cut(response[inside])
        if t is not None:
            found = inside & (response > t)
            used.append(t)
    out = np.where(found, parents, 0).astype(parents.dtype, copy=False)
    inclusions = split_inclusions(out, response, sp, "none" if kind == "filaments" else split, diameter)
    if min_size and found.any():
        counts = np.bincount(inclusions.ravel())
        small = counts * float(np.prod(sp)) < min_size
        small[0] = False
        if small.any():
            from skimage.segmentation import relabel_sequential

            inclusions = relabel_sequential(np.where(small[inclusions], 0, inclusions))[0]
            out[inclusions == 0] = 0
    if return_inclusions:
        return out, used, inclusions
    return out, used


SPOT_MODES = ("planes", "3d")  # a stack: 2D per plane, stitched (default), or true 3D flows
SPOT_STITCH = 0.25  # overlap (IoU) that joins a spot's masks on neighbouring planes
# Cellpose rescales the image by 30 / diameter (pixels): a diameter of 30 leaves it as it is,
# in Cellpose 3 and 4 alike (no diameter at all would make Cellpose 3 estimate one).
NATIVE_DIAMETER = 30.0


def cellpose_spot_params(spacing, diameter, model, gpu=False, cellprob=0.0, mode="planes", rescale=True):
    """The Cellpose settings for spots (Structures inside each object, Method: Cellpose):
    `diameter` (µm) as pixels; masks of 3 pixels or more (the panel's own minimum size is
    applied afterwards). In a stack, `mode` "planes" segments each plane and stitches the
    planes (the default), "3d" runs true 3D flows.

    Cellpose enlarges the image so that objects are about 30 pixels across (by 30 /
    diameter), and for true 3D also stretches Z by the anisotropy and runs the network
    along all three axes. Spots a few pixels across therefore make the image it works on
    many times larger than for nuclei; per plane, Z is neither stretched nor run along,
    which is far faster and suits spots, which span few planes.

    With `rescale` False the image is not enlarged at all (Cellpose runs at the image's own
    size, as the Segmentation tab does with an automatic diameter): far faster, but spots
    much smaller than Cellpose's usual 30 pixels may be missed."""
    spacing = tuple(float(s) for s in spacing)
    is_3d = len(spacing) == 3
    if mode not in SPOT_MODES:
        raise ValueError(f"unknown mode {mode!r}")
    true_3d = is_3d and mode == "3d"
    return dict(model=model, gpu=bool(gpu), do_3D=true_3d,
                anisotropy=spacing[0] / spacing[-1] if true_3d else None,
                diameter=float(diameter) / spacing[-1] if rescale else NATIVE_DIAMETER, flow_threshold=0.4,
                cellprob_threshold=float(cellprob),
                stitch_threshold=SPOT_STITCH if is_3d and not true_3d else 0.0, min_size=3)


def cellpose_work(shape, params):
    """How many voxels Cellpose works on for an image of `shape` with `params`, after its
    rescaling (30 / diameter; and in true 3D the anisotropy, times the three axes it runs
    along): to warn when it will be slow."""
    rescale = 30.0 / params["diameter"] if params.get("diameter") else 1.0
    if len(shape) == 3 and params.get("do_3D"):
        z, y, x = shape
        return 3 * (z * (params.get("anisotropy") or 1.0) * rescale) * (y * rescale) * (x * rescale), rescale
    planes = shape[0] if len(shape) == 3 else 1
    return planes * (shape[-2] * rescale) * (shape[-1] * rescale), rescale


# Bytes Cellpose holds per voxel of the image it works on (after its rescaling), at its peak,
# measured from Cellpose 3's code (3.1): true 3D keeps the resized image (2 channels), the
# summed flows (4) and, along each axis in turn, that axis's flows (3) and copies of them;
# per plane it keeps the flows of every plane (3) and one plane's copies.
CELLPOSE_BYTES_3D = 48
CELLPOSE_BYTES_PLANES = 16
# Share of the free memory one Cellpose call may use; IBIF_CELLPOSE_MEMORY_GB sets the
# budget in GiB instead (e.g. for a server with more memory than this computer).
CELLPOSE_MEMORY_SHARE = 0.5
CELLPOSE_MEMORY_FALLBACK = 8 * 2**30  # when the free memory cannot be read


def cellpose_memory(shape, params):
    """About how many bytes Cellpose needs for an image of `shape` with `params`: it enlarges
    the whole image (by 30 / diameter; in true 3D Z also by the anisotropy) before it runs,
    and keeps its flows for all of it at that size."""
    rescale = 30.0 / params["diameter"] if params.get("diameter") else 1.0
    if len(shape) == 3 and params.get("do_3D"):
        z, y, x = shape
        return CELLPOSE_BYTES_3D * (z * (params.get("anisotropy") or 1.0) * rescale) * (y * rescale) * (x * rescale)
    planes = shape[0] if len(shape) == 3 else 1
    return CELLPOSE_BYTES_PLANES * planes * (shape[-2] * rescale) * (shape[-1] * rescale)


def cellpose_memory_budget():
    """Bytes one Cellpose call may use: IBIF_CELLPOSE_MEMORY_GB (GiB) if set, else half of
    the memory free now."""
    import os

    value = os.environ.get("IBIF_CELLPOSE_MEMORY_GB", "").strip()
    if value:
        try:
            return float(value) * 2**30
        except ValueError:
            pass
    try:
        import psutil

        return CELLPOSE_MEMORY_SHARE * psutil.virtual_memory().available
    except Exception:  # psutil missing or failing: a modest fixed budget
        return CELLPOSE_MEMORY_FALLBACK


def _gib(n):
    return f"{n / 2**30:,.1f} GiB"


def cellpose_plans(parents, image, margin, params, budget=None, gap=2):
    """One `CellposePlan` for all the objects if Cellpose fits in `budget` bytes for it
    (`cellpose_memory`), else several, each for a group of objects packed side by side, that
    each fit. Each object (with its margin) is whole in one group, so the spots found are the
    same. Raises MemoryError, with what to change, if one object alone does not fit."""
    budget = cellpose_memory_budget() if budget is None else float(budget)
    image = np.asarray(image, np.float32)
    plan = CellposePlan(parents, image, margin, gap)
    if not plan.pieces or cellpose_memory(plan.image.shape, params) <= budget:
        return [plan]
    fill, nd = plan.fill, plan.image.ndim
    items = []  # (label, depth, height, width) of each piece with its margin
    for label, box, _ in plan.pieces:
        dims = tuple(s.stop - s.start for s in box)
        items.append((label, dims[0] if nd == 3 else 1, dims[-2], dims[-1]))

    def need(depth, area):  # a packed canvas wastes about a fifth of its area
        shape = ((depth,) if nd == 3 else ()) + (1, int(area * 1.25))
        return cellpose_memory(shape, params)

    groups, current, depth, area = [], [], 0, 0
    for label, d, h, w in items:
        a = (h + gap) * (w + gap)
        if current and need(max(depth, d), area + a) > budget:
            groups.append(current)
            current, depth, area = [], 0, 0
        current.append(label)
        depth, area = max(depth, d), area + a
    groups.append(current)

    plans, todo = [], groups
    while todo:
        group = todo.pop()
        part = CellposePlan(parents, image, margin, gap, pack=True, labels=group, fill=fill)
        if cellpose_memory(part.image.shape, params) <= budget:
            plans.append(part)
        elif len(group) > 1:
            todo += [group[: len(group) // 2], group[len(group) // 2:]]
        else:
            need_one = cellpose_memory(part.image.shape, params)
            raise MemoryError(
                f"Cellpose would need about {_gib(need_one)} for object {group[0]} alone "
                f"({_cellpose_scaling(params)}), more than the {_gib(budget)} it may use. Choose "
                "Cellpose in 3D: Per plane, or Cellpose scaling: No rescaling, or a larger spot diameter "
                "(or set IBIF_CELLPOSE_MEMORY_GB if this computer has more memory free).")
    plans.sort(key=lambda p: p.pieces[0][0])
    return plans


def _cellpose_scaling(params):
    rescale = 30.0 / params["diameter"] if params.get("diameter") else 1.0
    how = "true 3D" if params.get("do_3D") else "per plane"
    return f"{how}, enlarged {rescale:.1f}×" if rescale != 1 else f"{how}, not rescaled"


class CellposePlan:
    """What Cellpose is shown when it looks for spots inside objects: only the objects.

    Each object is cut out with a margin (about a spot across, so spots at its edge are
    whole); everything farther from it is set to a flat background (the median inside the
    objects), so Cellpose finds nothing outside the objects. When the objects cover much
    less than their bounding box, the pieces are packed side by side into one image, so
    Cellpose works on little more than the objects themselves, in one call. `unpack` puts
    the spots it found back in place, each on the pixels of the object it was cut for.
    """

    def __init__(self, parents, image, margin, gap=2, pack=None, labels=None, fill=None):
        """`labels`: only these objects (all by default); `fill`: the flat background (the
        median inside the objects by default), so plans for parts of the objects match."""
        parents = np.asarray(parents)
        image = np.asarray(image, np.float32)
        if image.shape != parents.shape:
            raise ValueError(f"the channel ({image.shape}) and the objects ({parents.shape}) differ in size")
        if labels is not None:
            parents = np.where(np.isin(parents, np.asarray(list(labels))), parents, 0)
        self.shape = parents.shape
        nd = parents.ndim
        margin = np.broadcast_to(np.asarray(margin, int), (nd,))
        self.inside = parents > 0
        if fill is None:
            fill = float(np.median(image[self.inside])) if self.inside.any() else 0.0
        self.fill = float(fill)
        self.pieces = []  # (label, slices in the image, own mask in the piece)
        if not self.inside.any():
            self.image = np.zeros((1,) * nd, np.float32)
            self.packed = False
            return
        for label, sl in enumerate(ndi.find_objects(parents), start=1):
            if sl is None:
                continue
            box = tuple(slice(max(0, s.start - m), min(n, s.stop + m)) for s, m, n in zip(sl, margin, self.shape))
            self.pieces.append((label, box, parents[box] == label))
        (whole,) = ndi.find_objects(self.inside.astype(np.uint8))
        whole = tuple(slice(max(0, s.start - m), min(n, s.stop + m)) for s, m, n in zip(whole, margin, self.shape))
        whole_area = np.prod([s.stop - s.start for s in whole[-2:]])
        layout, size = _shelf_pack([tuple(s.stop - s.start for s in box[-2:]) for _, box, _ in self.pieces], gap)
        self.packed = (len(self.pieces) > 1 and size[0] * size[1] < 0.7 * whole_area) if pack is None else pack
        if not self.packed:
            self.whole = whole
            near = ndi.binary_dilation(self.inside, structure=_ellipse(margin))
            self.image = np.where(near, image, self.fill)[whole].astype(np.float32)
            return
        depth = max(box[0].stop - box[0].start for _, box, _ in self.pieces) if nd == 3 else None
        canvas = np.full(((depth,) if nd == 3 else ()) + size, self.fill, np.float32)
        self.places = []
        for (label, box, own), (y, x) in zip(self.pieces, layout):
            near_own = ndi.binary_dilation(own, structure=_ellipse(margin))  # own object and margin only
            piece = np.where(near_own, image[box], self.fill)
            region = (slice(0, piece.shape[0]),) * (nd == 3) + (slice(y, y + piece.shape[-2]),
                                                               slice(x, x + piece.shape[-1]))
            canvas[region] = piece
            self.places.append(region)
        self.image = canvas

    @property
    def size(self):
        return self.image.size

    def unpack(self, masks, max_outside=0.5):
        """The spots Cellpose found (`masks`, for `self.image`) as labels of the whole image
        (1...n): each spot on the pixels of the object it was found in. A spot with more
        than `max_outside` (0-1) of itself outside that object is dropped."""
        masks = np.asarray(masks)
        if masks.shape != self.image.shape:
            raise ValueError(f"Cellpose gave {masks.shape} for an image of {self.image.shape}")
        out = np.zeros(self.shape, np.uint32)
        if not self.pieces:
            return out
        if not self.packed:
            region = np.zeros(self.shape, np.int64)
            region[self.whole] = masks
            return region.astype(np.uint32)  # assign_to_parents decides each spot's object
        top = 0
        for (label, box, own), place in zip(self.pieces, self.places):
            m = masks[place].astype(np.int64)
            if not m.any():
                continue
            ids, total = np.unique(m[m > 0], return_counts=True)
            inside_ids, inside = np.unique(m[(m > 0) & own], return_counts=True)
            share = dict(zip(inside_ids.tolist(), inside.tolist()))
            keep = np.array([share.get(int(i), 0) >= (1.0 - max_outside) * n - 1e-9 for i, n in zip(ids, total)])
            lut = np.zeros(int(m.max()) + 1, np.int64)
            kept = ids[keep]
            lut[kept] = np.arange(top + 1, top + 1 + len(kept))
            top += len(kept)
            mine = lut[m] * own
            target = out[box]
            target[mine > 0] = mine[mine > 0]
        return out


def _ellipse(radius):
    radius = [max(0, int(r)) for r in radius]
    if not any(radius):
        return np.ones((1,) * len(radius), bool)
    grids = np.ogrid[tuple(slice(-r, r + 1) for r in radius)]
    return sum((g / max(r, 1e-9)) ** 2 for g, r in zip(grids, radius)) <= 1.0


def _shelf_pack(sizes, gap):
    """Positions (y, x) for rectangles of `sizes` (h, w) packed in rows ("shelves"), and
    the size of the result, about square."""
    if not sizes:
        return [], (1, 1)
    area = sum((h + gap) * (w + gap) for h, w in sizes)
    width = max(max(w for _, w in sizes) + gap, int(np.ceil(np.sqrt(area) * 1.1)))
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i][0])
    places = [None] * len(sizes)
    x = y = shelf = 0
    for i in order:
        h, w = sizes[i]
        if x + w > width:
            y += shelf + gap
            x = shelf = 0
        places[i] = (y, x)
        x += w + gap
        shelf = max(shelf, h)
    return places, (y + shelf, width)


def assign_to_parents(parents, found, spacing=None, max_outside=0.5, min_size=0.0):
    """Objects found on their own (e.g. Cellpose spots: 1...n, 0 = background) as
    inclusions of `parents`. Each goes to the object holding most of its pixels and is
    cut to that object, so it lies in one object only. One with more than `max_outside`
    (0-1) of its pixels outside that object is dropped, as is one smaller than `min_size`
    (µm² / µm³ with `spacing`) once cut.

    Returns (inclusions numbered by their object, inclusions numbered one by one 1...N
    (uint32)), as `structures(..., return_inclusions=True)` does."""
    from skimage.segmentation import relabel_sequential

    parents = np.asarray(parents)
    found = np.asarray(found)
    if found.shape != parents.shape:
        raise ValueError(f"the spots ({found.shape}) and the objects ({parents.shape}) differ in size")
    sp = _spacing(parents, spacing)
    empty = (np.zeros_like(parents), np.zeros(parents.shape, np.uint32))
    spot = found > 0
    if not spot.any():
        return empty
    ids = found[spot].astype(np.int64)
    owners = parents[spot].astype(np.int64)
    sizes = np.bincount(ids)
    # Pixels of each spot in each object: the object with the most pixels owns it.
    inside = owners > 0
    pairs, counts = np.unique(np.stack([ids[inside], owners[inside]]), axis=1, return_counts=True)
    owner = np.zeros(sizes.size, np.int64)
    best = np.zeros(sizes.size, np.int64)
    for (i, p), c in zip(pairs.T, counts):
        if c > best[i] or (c == best[i] and p < owner[i]):
            owner[i], best[i] = p, c
    keep = (owner > 0) & (best >= (1.0 - max_outside) * sizes - 1e-9)
    if min_size:
        keep &= best * float(np.prod(sp)) >= min_size
    keep[0] = False
    kept = np.zeros(parents.shape, bool)
    kept[spot] = keep[ids] & (owners == owner[ids])  # cut to the owner
    if not kept.any():
        return empty
    single = relabel_sequential(np.where(kept, found.astype(np.int64), 0))[0].astype(np.uint32)
    return np.where(kept, parents, 0).astype(parents.dtype, copy=False), single


def split_inclusions(structures, image=None, spacing=None, split="distance", diameter=0.0):
    """The inclusions of `structures` (labelled with the number of the object they are
    in) numbered one by one, 1...N (uint32). Each inclusion lies inside a single object.

    split: "none": each connected piece (pixels touching at a face, edge or corner) is
          one inclusion;
          "distance": touching inclusions are cut along their neck by a seeded watershed
          of the distance to their edge (round spots that touch become two);
          "intensity": seeds at the brightest points of `image` (spots brighter in the
          middle).
    The watershed is the one of Segmentation -> Threshold + watershed. `diameter`
    (units of `spacing`; 0 = the median size of the connected pieces) sets how close two
    seeds may be: closer than half of it, they are one inclusion.
    """
    from skimage.segmentation import relabel_sequential

    from ._classic import Settings
    from ._classic import split as watershed_split

    structures = np.asarray(structures)
    if split not in INCLUSION_SPLITS:
        raise ValueError(f"unknown split {split!r}")
    sp = np.asarray(_spacing(structures, spacing), float)
    mask = structures > 0
    if not mask.any():
        return np.zeros(structures.shape, np.uint32)
    connectivity = structures.ndim
    if split == "none":
        pieces, _ = ndi.label(mask, structure=ndi.generate_binary_structure(structures.ndim, connectivity))
    else:
        if split == "intensity" and image is None:
            raise ValueError("splitting by intensity needs the image")
        xy = float(sp[-1]) or 1.0
        settings = Settings(split=split, diameter=float(diameter) / xy if diameter else 0.0)
        landscape = np.asarray(image, np.float32) if image is not None else None
        pieces = watershed_split(mask, landscape, settings, sp / xy, connectivity=connectivity)
    # A piece that spans two touching objects becomes one inclusion in each.
    pieces = np.where(mask, pieces.astype(np.int64) * (int(structures.max()) + 1) + structures, 0)
    return relabel_sequential(pieces)[0].astype(np.uint32)


def _ridges(image, radius, spacing):
    """Bright-line (ridge) response, Sato's filter at the line's radius. With voxels much
    longer in Z than across (Z step >= 2 x the pixel size) it runs per Z plane."""
    from skimage.filters import sato

    if image.ndim == 3 and spacing[0] >= 2 * max(spacing[1:]):
        sigma = max(radius / max(spacing[1:]), 0.5)
        return np.stack([sato(p, sigmas=[sigma], black_ridges=False) for p in image])
    sigma = max(radius / max(spacing), 0.5)
    return sato(image, sigmas=[sigma], black_ridges=False)


def count_inclusions(labels):
    """{label: number of separate inclusions}, e.g. vesicles per cell. Pixels that touch at
    a corner or edge belong to the same inclusion."""
    labels = np.asarray(labels)
    full = ndi.generate_binary_structure(labels.ndim, labels.ndim)
    out = {}
    for label, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is not None:
            out[label] = int(ndi.label(labels[sl] == label, structure=full)[1])
    return out


count_pieces = count_inclusions  # the name before 0.33 ("pieces" are now "inclusions")


def cells_from_masks(seeds, masks, min_overlap=0.0):
    """Whole cells found on their own by a model (e.g. Cellpose or StarDist run as the
    Segmentation tab is set: `masks`, 1...n, 0 = background) matched to `seeds` (e.g.
    nuclei), so each cell takes the number of its seed, as `seeded_cells` gives them.

    Each cell goes to the seed it overlaps most (a cell over no seed is dropped). When
    several cells go to one seed (a cell split in two), only the one overlapping that
    seed most is kept. `min_overlap` (0-1) is the share of the seed a cell must cover to
    count (0 = any pixel). The seed's own pixels that the model left out of its cell are
    added to it (where no other cell is), so a cell always holds its seed.

    Returns (cells, number of seeds that got no cell)."""
    seeds = np.asarray(seeds)
    masks = np.asarray(masks)
    if masks.shape != seeds.shape:
        raise ValueError(f"the cells ({masks.shape}) and the seeds ({seeds.shape}) differ in size")
    seed_ids = np.unique(seeds[seeds > 0])
    out = np.zeros_like(seeds)
    both = (seeds > 0) & (masks > 0)
    if not both.any():
        return out, int(seed_ids.size)
    cell_of, seed_of = masks[both].astype(np.int64), seeds[both].astype(np.int64)
    pairs, counts = np.unique(np.stack([cell_of, seed_of]), axis=1, return_counts=True)
    seed_size = dict(zip(*np.unique(seeds[seeds > 0], return_counts=True)))
    # Each cell: the seed it overlaps most (ties: the lower number).
    best = {}
    for (cell, seed), n in zip(pairs.T.tolist(), counts.tolist()):
        if n < min_overlap * seed_size[seed] - 1e-9:
            continue
        if cell not in best or n > best[cell][1] or (n == best[cell][1] and seed < best[cell][0]):
            best[cell] = (seed, n)
    # Each seed: the cell that overlaps it most (ties: the lower number).
    chosen = {}
    for cell, (seed, n) in sorted(best.items()):
        if seed not in chosen or n > chosen[seed][1]:
            chosen[seed] = (cell, n)
    if not chosen:
        return out, int(seed_ids.size)
    lut = np.zeros(int(masks.max()) + 1, np.int64)
    for seed, (cell, _) in chosen.items():
        lut[cell] = seed
    out = lut[masks].astype(seeds.dtype, copy=False)
    has_cell = np.zeros(int(seeds.max()) + 1, bool)
    has_cell[list(chosen)] = True
    own = (out == 0) & has_cell[seeds] & (seeds > 0)
    out[own] = seeds[own]
    return out, int(seed_ids.size - len(chosen))
