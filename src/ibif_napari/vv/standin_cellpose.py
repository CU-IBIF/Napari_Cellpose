"""A stand-in for `ibif_napari._cellpose` (V&V and tests only): Cellpose's interface, with the
Threshold + watershed tab's segmentation behind it, so a protocol's Cellpose step can be run on
this computer, a facility server (in-process) and a fake cluster without Cellpose's weights,
and the results compared exactly. It checks how GPU steps are sent and brought back, not
Cellpose. Selected with `IBIF_NAPARI_CELLPOSE_BACKEND=ibif_napari.vv.standin_cellpose`."""
from __future__ import annotations

import numpy as np


def gpu_available():
    return False


def get_model(name, gpu=False):
    return name


def builtin_models():
    return ["standin"]


def segment(image, nuclei=None, **params):
    from .. import _classic

    image = np.asarray(image, np.float32)
    aniso = params.get("anisotropy") or 1.0
    spacing = (float(aniso), 1.0, 1.0)[-image.ndim:] if image.ndim == 3 else None
    min_size = int(params.get("min_size") or 15)
    labels, _ = _classic.segment(image, spacing, _classic.Settings(min_size=max(min_size, 0)))
    return labels.astype(np.uint32)
