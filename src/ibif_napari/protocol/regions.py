"""Regions per dataset for a batch (RQ-BAT-09, 10): where a dataset's segmentation steps run.

A region is a mask on the dataset's pixel grid (Y X, or Z Y X when painted in 3D), however it
was made: drawn in the viewer, taken from a Labels or Shapes layer, or read from a file (a
region TIFF, or a shapes CSV as napari saves it). In a run it restricts each segmentation
step exactly as the Segmentation tabs do with a region: the step runs on the region's
bounding box, and with *drop objects mostly outside* objects with less than half their
pixels inside a painted region are dropped. A Shapes region uses its bounding box only, as
in the tabs. The objects are placed back at their position in the whole image.

Nothing here imports napari or Qt: a "layer" is anything with `data`, `scale`, `translate`
and `_type_string` ("labels" or "shapes"), which napari's layers have.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

WHOLE_IMAGE = "Whole image"
SUFFIXES = (".tif", ".tiff", ".csv")


class Region:
    """A region on a dataset's grid. `source` says where it came from (shown in the report)."""

    def __init__(self, mask, source="", spacing=None):
        self.mask = np.asarray(mask) != 0
        if self.mask.ndim not in (2, 3):
            raise ValueError("a region is a 2D (Y X) or 3D (Z Y X) mask")
        if not self.mask.any():
            raise ValueError("the region is empty")
        self.source = source
        self.spacing = tuple(spacing) if spacing is not None else None  # µm per axis of the mask

    def fingerprint(self):
        h = hashlib.sha256(str(self.mask.shape).encode())
        h.update(np.packbits(self.mask).tobytes())
        return h.hexdigest()[:16]

    def describe(self):
        return f"{self.source} ({int(self.mask.sum())} px, {'x'.join(map(str, self.mask.shape))})"

    def info(self, file=None):
        out = {"source": self.source, "fingerprint": self.fingerprint(), "shape": list(self.mask.shape),
               "pixels": int(self.mask.sum())}
        if file:
            out["file"] = file
        return out

    def save(self, path):
        from .._workspace import write_tiff

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        write_tiff(path, self.mask.astype(np.uint8))
        return path

    def thumbnail(self, size=64):
        """A small Y X picture of the region (bool), for the batch dialog."""
        yx = self.mask.any(axis=0) if self.mask.ndim == 3 else self.mask
        step = max(1, int(np.ceil(max(yx.shape) / size)))
        return yx[::step, ::step]


# ---- the dataset's grid ------------------------------------------------------------------------

def grid(dataset):
    """(shape, spacing) of a dataset's spatial axes (Z Y X as present)."""
    ch = dataset.channels[0]
    shape = tuple(int(n) for a, n in zip(ch.axes, ch.data.shape) if a in "ZYX")
    spacing = tuple(float(s) for a, s in zip(ch.axes, ch.scale) if a in "ZYX")
    return shape, spacing


def same_grid(a, b):
    """Can one region serve both datasets (same size and voxel size)?"""
    (sa, pa), (sb, pb) = grid(a), grid(b)
    return sa == sb and np.allclose(pa, pb, rtol=1e-6)


def fits(region, dataset):
    """None if the region fits the dataset's grid, else why not."""
    shape, _ = grid(dataset)
    want = shape[-region.mask.ndim:]
    if region.mask.ndim > len(shape) or tuple(region.mask.shape) != tuple(want):
        return (f"the region is {'x'.join(map(str, region.mask.shape))} pixels; "
                f"{dataset.name} is {'x'.join(map(str, shape))}")
    return None


def _image_on(dataset):
    shape, spacing = grid(dataset)
    return SimpleNamespace(data=SimpleNamespace(shape=shape), scale=spacing, translate=(0.0,) * len(shape))


def from_layer(layer, dataset, source=None):
    """The region a Labels (painted) or Shapes layer marks, on the dataset's grid, mapped
    through world coordinates as the Segmentation tabs do."""
    from .._region import painted_mask, region_crop

    image = _image_on(dataset)
    shape, spacing = grid(dataset)
    axes = "ZYX"[-len(shape):]
    crop = region_crop(image, axes, layer)
    if crop is None:
        raise ValueError(f"{getattr(layer, 'name', 'the layer')}: the region is empty or outside {dataset.name}")
    painted = painted_mask(image, layer, crop) if layer._type_string == "labels" else None
    n = 3 if ("Z" in crop and layer._type_string == "labels") else 2  # Z kept: the planes painted
    sub = axes[-n:]
    mask = np.zeros(shape[-n:], bool)
    index = tuple(slice(*crop[a]) if a in crop else slice(None) for a in sub)
    mask[index] = True if painted is None else painted
    return Region(mask, source or f"layer {getattr(layer, 'name', '')}".strip(), spacing[-n:])


def from_mask_file(path, dataset):
    """A region TIFF: a mask the size of the dataset (Y X or Z Y X), non-zero inside."""
    import tifffile

    mask = np.asarray(tifffile.imread(str(path)))
    shape, spacing = grid(dataset)
    while mask.ndim > 2 and mask.ndim > len(shape):  # e.g. a 1 x Y x X file
        if mask.shape[0] != 1:
            break
        mask = mask[0]
    region = Region(mask, f"file {Path(path).name}", spacing[-min(mask.ndim, len(spacing)):])
    problem = fits(region, dataset)
    if problem:
        raise ValueError(f"{Path(path).name}: {problem}")
    return region


def from_shapes_csv(path, dataset):
    """A region from a shapes CSV as napari saves it (index, shape-type, vertex-index,
    axis-0, axis-1, ...): the bounding box of the shapes, whose vertices are in the viewer's
    world units (µm when the image has a voxel size), as a Shapes layer drawn on the image."""
    import pandas as pd

    table = pd.read_csv(path)
    axes = sorted((c for c in table.columns if str(c).startswith("axis-")), key=lambda c: int(str(c)[5:]))
    if len(axes) < 2:
        raise ValueError(f"{Path(path).name}: not a shapes CSV (no axis-0, axis-1 columns)")
    data = [g[axes[-2:]].to_numpy(float) for _, g in table.groupby(table.columns[0])] \
        if "index" in table.columns else [table[axes[-2:]].to_numpy(float)]
    layer = SimpleNamespace(_type_string="shapes", data=data, scale=(1.0, 1.0), translate=(0.0, 0.0),
                            name=Path(path).name)
    return from_layer(layer, dataset, source=f"file {Path(path).name}")


def from_file(path, dataset):
    if Path(path).suffix.lower() == ".csv":
        return from_shapes_csv(path, dataset)
    return from_mask_file(path, dataset)


def find_file(folder, name):
    """The region file for dataset `name` in `folder`: `<name>.tif`, `<name> region.tif`,
    `<name>.csv`... (case is ignored), or None."""
    folder = Path(folder)
    if not folder.is_dir():
        return None
    want = {name.casefold(), f"{name} region".casefold(), f"{name}_region".casefold(), f"{name}.ome".casefold()}
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() in SUFFIXES and f.stem.casefold() in want:
            return f
    return None


# ---- in a run --------------------------------------------------------------------------------

def crop_and_mask(region, axes, block_shape, spacing):
    """Where a step runs on a block (spatial `axes`, e.g. "ZYX", of `block_shape`, voxel
    size `spacing`) restricted to `region`: (crop {axis: (start, stop)}, painted mask or
    None), computed exactly as the Segmentation tabs do. crop is None if the region misses
    the block."""
    from .._region import painted_mask, region_crop

    mask, rspacing = region.mask, region.spacing
    while mask.ndim > len(block_shape):  # a Z Y X region on a projection: its Y X outline
        mask = mask.any(axis=0)
        rspacing = rspacing[1:] if rspacing else None
    n = mask.ndim
    rspacing = rspacing or tuple(spacing[-n:])
    image = SimpleNamespace(data=SimpleNamespace(shape=tuple(block_shape)), scale=tuple(spacing),
                            translate=(0.0,) * len(block_shape))
    layer = SimpleNamespace(_type_string="labels", data=mask, scale=tuple(rspacing), translate=(0.0,) * n)
    crop = region_crop(image, axes, layer)
    if crop is None:
        return None, None
    return crop, painted_mask(image, layer, crop)


__all__ = ["Region", "WHOLE_IMAGE", "grid", "same_grid", "fits", "from_layer", "from_mask_file",
           "from_shapes_csv", "from_file", "find_file", "crop_and_mask"]
