"""InstanSeg segmentation (Goldsborough et al. 2024): nuclei and whole cells in one run, from
any number of fluorescence channels.

An optional install: ``pip install "ibif-napari[instanseg]"``. It runs in a process of its own
(`get_process`), like Cellpose and StarDist, so Cancel stops it at once.

Models (Apache-2.0, about 15-20 MB each, from InstanSeg's releases on GitHub):

* ``fluorescence_nuclei_and_cells``: nuclei and whole cells, from one or more channels in any
  order (it does not need to be told which one is the nuclear channel);
* ``single_channel_nuclei``: nuclei, from one channel;
* an InstanSeg model file (``instanseg.pt``, as InstanSeg exports after training).

The models are 2D and were trained at a fixed pixel size (0.5 µm), so the image's pixel size
matters: the image is resized to the model's. A Z stack is segmented plane by plane and the
planes stitched (objects on neighbouring planes that overlap enough get one number).

A nucleus has the number of the cell it lies in, as in Secondary objects.

InstanSeg's models are TorchScript files. PyTorch 2.16 removed the function that reads them
(``torch.jit.load``), so InstanSeg needs PyTorch 2.15 or older.
"""
from __future__ import annotations

import io
import os
import threading
import zipfile
from importlib.util import find_spec
from pathlib import Path

import numpy as np

_RELEASES = "https://github.com/instanseg/instanseg/releases/download/"
MODELS = {  # name -> (version, where to download it)
    "fluorescence_nuclei_and_cells": (
        "0.1.1", _RELEASES + "instanseg_models_v0.1.1/fluorescence_nuclei_and_cells.zip"),
    "single_channel_nuclei": ("0.1.2", _RELEASES + "instanseg_models_v0.1.2/single_channel_nuclei.zip"),
}
DEFAULT_MODEL = "fluorescence_nuclei_and_cells"
NUCLEI_ONLY = ("single_channel_nuclei",)
FIND = ("both", "cells", "nuclei")
STITCH = 0.3  # IoU joining an object's masks on neighbouring planes (as Cellpose's stitching)
PERCENTILES = (0.1, 99.9)  # what InstanSeg scales to 0-1 (its own normalisation)
TILE_ABOVE = 1500 * 1500  # pixels (after resizing) above which a plane is segmented in tiles
MAX_RESIZED = 20000 * 20000  # pixels: larger than this is a wrong pixel size, not an image
PROCESS_BACKEND = "ibif_napari._instanseg"
DOWNLOAD_TIMEOUT_S = 60
FILE = "instanseg.pt"

_models = {}
_lock = threading.Lock()


def available():
    """(True, "") when InstanSeg can run here, else (False, why)."""
    missing = [m for m in ("instanseg", "torch") if find_spec(m) is None]
    if missing:
        return False, 'InstanSeg is not installed: pip install "ibif-napari[instanseg]"'
    version = _torch_version()
    if version is not None and version >= (2, 16):
        return False, (f"InstanSeg cannot run with PyTorch {version[0]}.{version[1]}: its models are TorchScript "
                       'files, which PyTorch reads only up to version 2.15. Run pip install "torch<2.16" (with an '
                       "NVIDIA GPU, choose that version's CUDA build), then restart; see the user guide, 7.8.")
    return True, ""


def _torch_version():
    """(major, minor) of the installed PyTorch, without importing it (that takes seconds)."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return tuple(int(p) for p in version("torch").split("+")[0].split(".")[:2])
    except (PackageNotFoundError, ValueError):
        return None


def builtin_models():
    return list(MODELS)


def check_model(name):
    """ValueError unless `name` is a built-in model or an InstanSeg model file."""
    if name in MODELS:
        return
    if not Path(name).is_file():
        raise ValueError(f"{name!r} is neither an InstanSeg model ({', '.join(MODELS)}) nor a model file ({FILE})")


# ---- the models' files ----------------------------------------------------------------------

def models_dir():
    home = os.environ.get("IBIF_NAPARI_HOME")
    return (Path(home) if home else Path.home() / ".ibif-napari") / "instanseg-models"


def model_file(name):
    """Where a built-in model is kept (one folder per version); a model file is itself."""
    if name in MODELS:
        return models_dir() / name / MODELS[name][0] / FILE
    return Path(name)


def is_downloaded(name=DEFAULT_MODEL):
    return model_file(name).is_file()


def _fetch(name):
    """Download a built-in model (through a temporary file, so that a broken download leaves
    nothing behind). A stalled connection raises after DOWNLOAD_TIMEOUT_S."""
    from urllib.request import urlopen

    dst, url = model_file(name), MODELS[name][1]
    try:
        with urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        member = next(n for n in archive.namelist() if n.rsplit("/", 1)[-1] == FILE)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f"{FILE}.{os.getpid()}.part")
        tmp.write_bytes(archive.read(member))
        os.replace(tmp, dst)
    except Exception as e:
        if dst.is_file():  # downloaded meanwhile (by napari and InstanSeg's process at once)
            return dst
        raise RuntimeError(f"could not download the InstanSeg model '{name}' from {url} ({e}). Check the internet "
                           f"connection or proxy, or unzip that file by hand and copy its {FILE} to {dst}") from e
    return dst


def download(names=None, report=print):
    """Download built-in models (by default both) so they are ready offline; returns the names
    that failed."""
    failed = []
    for name in names or builtin_models():
        if is_downloaded(name):
            continue
        report(f"Downloading InstanSeg model {name} from {MODELS[name][1]} …")
        try:
            report(f"  ready, in {_fetch(name)}")
        except RuntimeError as e:
            report(f"  failed: {e}")
            failed.append(name)
    return failed


# ---- running ----------------------------------------------------------------------------------

def _device(gpu):
    import torch

    if gpu and torch.cuda.is_available():
        return "cuda"
    if gpu and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_model(name, gpu=False):
    """Load (once; downloading it if needed) and return an InstanSeg model."""
    key = (name, bool(gpu))
    with _lock:
        if key not in _models:
            check_model(name)
            ok, why = available()
            if not ok:
                raise RuntimeError(why)
            import torch
            from instanseg import InstanSeg

            path = model_file(name)
            if not path.is_file():
                _fetch(name)
            try:
                net = torch.jit.load(str(path), map_location="cpu")
                net.pixel_size, net.cells_and_nuclei  # what every InstanSeg model says of itself
            except (RuntimeError, AttributeError) as e:
                raise ValueError(f"{path} is not an InstanSeg model file ({FILE}): {e}") from None
            _models[key] = InstanSeg(net, device=_device(gpu), verbosity=0)
        return _models[key]


def info():
    """Where InstanSeg runs (the last loaded model's device) and with which PyTorch."""
    import torch

    device = "cpu"
    for m in _models.values():
        device = str(m.inference_device)
    name = {"cpu": "CPU", "mps": "GPU (Apple)"}.get(device)
    return {"device": name or f"GPU ({torch.cuda.get_device_name()})", "torch": torch.__version__}


def _normalize(channel):
    """One channel scaled to 0-1 between InstanSeg's percentiles. Over the whole stack, not
    plane by plane: a plane with no cells would have its noise stretched into objects."""
    channel = np.asarray(channel, np.float32)
    lo, hi = np.percentile(channel, PERCENTILES)
    return (channel - lo) / max(float(hi - lo), 1e-3)


def _predict(model, plane, pixel_size, target, thresholds):
    """The model on one plane (C, Y, X): labels (1 or 2 (nuclei, cells), Y, X)."""
    import warnings

    scale = pixel_size / float(model.instanseg.pixel_size)
    size = plane.shape[-2] * plane.shape[-1] * scale * scale
    if size > MAX_RESIZED:
        raise ValueError(f"with a pixel size of {pixel_size:g} µm this image would be enlarged {scale:.1f} times to "
                         "the model's pixel size: check the Pixel size")
    run = model.eval_medium_image if size > TILE_ABOVE else model.eval_small_image
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "CUDA is not available, disabling autocast" on every plane
        out = run(plane, pixel_size=pixel_size, normalise=False, return_image_tensor=False, target=target, **thresholds)
    return np.rint(out.detach().cpu().numpy()[0]).astype(np.int64)


def _pair(nuclei, cells):
    """(nuclei, cells) in which every nucleus has the number of the cell it lies mostly in.
    A nucleus in no cell becomes its own cell, so that nuclei and cells always correspond."""
    nuclei, cells = np.asarray(nuclei, np.int64), np.array(cells, np.int64)
    n = int(nuclei.max()) + 1
    if n == 1:
        return nuclei, cells
    lut = np.zeros(n, np.int64)
    both = (nuclei > 0) & (cells > 0)
    if both.any():
        pairs, count = np.unique(np.stack([nuclei[both], cells[both]]), axis=1, return_counts=True)
        order = np.argsort(count, kind="stable")  # the largest overlap is written last, and stays
        lut[pairs[0][order]] = pairs[1][order]
    alone = np.setdiff1d(np.unique(nuclei[nuclei > 0]), np.flatnonzero(lut))
    lut[alone] = int(cells.max()) + 1 + np.arange(alone.size)
    paired = lut[nuclei]
    if alone.size:
        new = np.isin(nuclei, alone)
        cells[new] = paired[new]
    return paired, cells


def _join(found, stitch_threshold):
    """Planes of labels (each a list: the objects, then what follows their numbers, i.e. the
    nuclei of cells) as volumes, with objects on neighbouring planes stitched."""
    from ._classic import _stitch

    volumes = [np.zeros((len(found),) + found[0][0].shape, np.uint32) for _ in found[0]]
    top = 0
    for z, layers in enumerate(found):
        layers = [np.where(a > 0, a + top, 0).astype(np.uint32) for a in layers]
        objects = layers[0]
        if objects.any():
            lut = np.arange(int(max(a.max() for a in layers)) + 1, dtype=np.uint32)
            if z and stitch_threshold > 0:
                lut[objects] = _stitch(volumes[0][z - 1], objects, stitch_threshold)
            layers = [lut[a] for a in layers]
            top = max(top, int(layers[0].max()), len(lut) - 1)
        for volume, a in zip(volumes, layers):
            volume[z] = a
    return volumes


def _finish(layers, min_size):
    """Objects under `min_size` pixels dropped (with their nuclei), then numbered 1, 2, 3..."""
    objects = layers[0]
    size = np.bincount(objects.ravel())
    keep = size >= max(int(min_size), 1)
    keep[0] = False
    lut = np.zeros(len(size), np.uint32)
    lut[keep] = np.arange(1, int(keep.sum()) + 1)
    return [lut[a] for a in layers]


def segment(images, nuclei=None, *, model=DEFAULT_MODEL, gpu=False, find="both", pixel_size=None,
            seed_threshold=None, mask_threshold=None, stitch_threshold=STITCH, min_size=0, **_):
    """Segment channels (C, Y, X) or (C, Z, Y, X); returns {"labels", "nuclei"} (uint32, the
    channels' shape). With `find` "both", "labels" are the whole cells and "nuclei" their
    nuclei, with the same numbers; with "cells" or "nuclei", and for a model that finds only
    nuclei, "labels" are those and "nuclei" is None.

    `nuclei` is the nuclear channel (Y, X or Z, Y, X), used with "both": the nuclei are then
    found in it alone, by `single_channel_nuclei`. Without it the model finds the nuclei from
    all the channels together, and where a cell has no nucleus in the plane (the top and
    bottom of a cell in a Z stack) it tends to take the cell body for one.
    `pixel_size` (µm) is that of the image: the models work at one pixel size.
    `seed_threshold` and `mask_threshold` of None are the model's own."""
    images = np.asarray(images)
    if images.ndim not in (3, 4):
        raise ValueError(f"expected channels of a 2D or 3D image (C, Y, X or C, Z, Y, X), got shape {images.shape}")
    if find not in FIND:
        raise ValueError(f"unknown choice {find!r}: find one of {', '.join(FIND)}")
    if not pixel_size or not np.isfinite(pixel_size) or pixel_size <= 0:
        raise ValueError("InstanSeg needs the image's pixel size (µm)")
    m = get_model(model, gpu)
    pairs = bool(m.instanseg.cells_and_nuclei)
    if model in NUCLEI_ONLY and len(images) != 1:
        raise ValueError(f"{model} takes one channel (the nuclei), not {len(images)}")
    if find == "cells" and not pairs:
        raise ValueError(f"{model} finds nuclei only: choose {DEFAULT_MODEL} for whole cells")
    if not (pairs and find == "both"):
        nuclei = None
    elif nuclei is not None and np.shape(nuclei) != images.shape[1:]:
        raise ValueError("the nuclear channel must have the same shape as the image")
    target = "all_outputs"
    if pairs and (find != "both" or nuclei is not None):
        target = "cells" if nuclei is not None else find
    settings = dict(pixel_size=float(pixel_size), stitch_threshold=stitch_threshold,
                    thresholds={k: float(v) for k, v in (("seed_threshold", seed_threshold),
                                                         ("mask_threshold", mask_threshold)) if v is not None})
    layers = _run(m, images, target, **settings)
    if nuclei is not None:
        found = _run(get_model(NUCLEI_ONLY[0], gpu), np.asarray(nuclei)[None], "all_outputs", **settings)
        nuc, cells = _pair(found[0], layers[0])
        layers = [cells, nuc]
    layers = _finish(layers, min_size)
    return {"labels": layers[0], "nuclei": layers[1] if len(layers) > 1 else None}


def _run(model, images, target, pixel_size, stitch_threshold, thresholds):
    """[objects] or [cells, nuclei] found by one model in channels (C, Y, X) or (C, Z, Y, X)."""
    images = np.stack([_normalize(c) for c in images])
    planes = np.moveaxis(images, 1, 0) if images.ndim == 4 else images[None]
    found = []
    for plane in planes:
        out = _predict(model, np.ascontiguousarray(plane), pixel_size, target, thresholds)
        if len(out) == 2:
            nuc, cells = _pair(out[0], out[1])
            found.append([cells, nuc])
        else:
            found.append([out[0]])
    return _join(found, stitch_threshold) if images.ndim == 4 else found[0]


_process = None


def get_process():
    """The InstanSeg process (started on first use), with the Cellpose process's API."""
    global _process
    if _process is None:
        from ._process import CellposeProcess

        _process = CellposeProcess(backend=PROCESS_BACKEND, label="InstanSeg")
    return _process


__all__ = ["available", "builtin_models", "check_model", "download", "get_model", "get_process", "is_downloaded",
           "segment", "MODELS", "DEFAULT_MODEL", "FIND"]
