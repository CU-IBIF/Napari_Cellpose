"""Detect + classify: networks that find objects and name their class in one run.

A detector gives a box, a class and a confidence per object. `segment` runs one (in a process
of its own, `get_process`, like Cellpose), and `make_objects` turns its boxes into a labels image
that Measurements and Cytometry can use, with one record (class, confidence, box) per object.

The model now: ``hair_cells`` (HCAT, Buswinka et al. 2023), inner and outer hair cells of the
cochlea in 2D maximum projections. Its weights (420 MB) are downloaded from its author at the
first use; they are not part of IBIF napari, and their author states no licence for them.

Nothing but PyTorch and torchvision, which Cellpose already needs, is required.
"""
from __future__ import annotations

import hashlib
import os
import threading
import time
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Stain:
    """A channel a model takes: its name in settings, in the tab, examples, and the words that
    recognise it in a layer's name."""

    key: str
    label: str
    examples: str
    words: tuple = ()


@dataclass(frozen=True)
class Model:
    title: str
    about: str
    objects: str  # what it finds: the name its classes get in tables ("Hair cells class")
    classes: tuple  # in the network's order (its label 1, 2, ...)
    class_titles: tuple
    colors: tuple
    stains: tuple  # of Stain
    pixel_size: float  # µm, that the network was trained at
    url: str
    sha256: str
    size: int  # bytes
    file: str
    tile: int = 256  # pixels, after resizing to `pixel_size`
    step: int = 192
    confidence: float = 0.8
    overlap: float = 0.3
    notes: str = ""


MODELS = {
    "hair_cells": Model(
        title="Hair cells (HCAT)",
        about="Inner and outer hair cells of the cochlea (Buswinka et al. 2023)",
        objects="Hair cells", classes=("OHC", "IHC"), class_titles=("outer hair cell", "inner hair cell"),
        colors=("#ff7f0e", "#4fc3f7"),
        stains=(Stain("bundle", "Bundle stain", "phalloidin or espin", ("phal", "espn", "espin", "actin")),
                Stain("body", "Cell-body stain", "MYO7A", ("myo7", "myosin 7", "myosin vii", "myo"))),
        pixel_size=0.28888,
        url="https://www.dropbox.com/s/opf43jwcbgz02vm/detection_trained_model.trch?dl=1",
        sha256="2ce3fcc130df9ceb662ff9c3a78615a43e674b4309680f85367be28fd80286a4", size=419_840_781,
        file="hcat_detection.trch",
        notes="It gives boxes, not outlines, around the hair bundle and the top of the cell. Its author states no "
              "licence for the weights: ask them before you pass the weights on or use them commercially."),
}
DEFAULT_MODEL = "hair_cells"
MAKE = ("ellipse", "outline", "existing")  # what the boxes become
PERCENTILE = 99.9  # each stain is divided by this percentile of itself
MIN_COVER = 0.25  # an existing object is named by a detection that shares this much of the smaller of the two
MAX_RESIZED = 40000 * 40000  # pixels: larger than this is a wrong pixel size, not an image
PROCESS_BACKEND = "ibif_napari._detect"
DOWNLOAD_TIMEOUT_S = 60
BATCH = 4  # tiles

_models = {}
_lock = threading.Lock()
_download_lock = threading.Lock()


def available():
    """(True, "") when detectors can run here, else (False, why)."""
    missing = [m for m in ("torch", "torchvision") if find_spec(m) is None]
    if missing:
        return False, f"{' and '.join(missing)} not installed (Cellpose installs them): pip install cellpose"
    return True, ""


def check_model(name):
    """The model called `name`; ValueError if there is none."""
    if name not in MODELS:
        raise ValueError(f"{name!r} is not a detection model (there {'are' if len(MODELS) > 1 else 'is'} "
                         f"{', '.join(MODELS)})")
    return MODELS[name]


# ---- the weights ------------------------------------------------------------------------------

def models_dir():
    home = os.environ.get("IBIF_NAPARI_HOME")
    return (Path(home) if home else Path.home() / ".ibif-napari") / "detection-models"


def model_file(name):
    return models_dir() / check_model(name).file


def is_downloaded(name=DEFAULT_MODEL):
    return model_file(name).is_file()


def ensure_weights(name=DEFAULT_MODEL):
    """Generator: download a model's weights if they are not here, yielding progress messages. The
    file is checked (sha256) before it is put in place, so a broken or changed download is
    never used."""
    yield from fetch_weights(check_model(name), model_file(name))


def fetch_weights(model, dst):
    """`ensure_weights` of any model with a title, url, size and sha256, into the file `dst`."""
    if dst.is_file():
        return
    while not _download_lock.acquire(timeout=0.5):
        yield "Waiting for another model's download…"
    try:
        if not dst.is_file():
            yield from _download(model, dst)
    finally:
        _download_lock.release()


def _download(model, dst):
    from urllib.request import urlopen

    yield f"Connecting to {model.url}…"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.part")
    try:
        digest, done, last = hashlib.sha256(), 0, 0.0
        with urlopen(model.url, timeout=DOWNLOAD_TIMEOUT_S) as response, open(tmp, "wb") as f:
            while chunk := response.read(1 << 20):
                f.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if done > 2 * model.size:
                    raise ValueError("the file is much larger than the published weights")
                if time.monotonic() - last > 0.5:
                    last = time.monotonic()
                    yield f"Downloading {model.title}: {done / 1e6:.0f} of {model.size / 1e6:.0f} MB"
        if digest.hexdigest() != model.sha256:
            raise ValueError("what arrived is not the published weights (its fingerprint differs)")
        os.replace(tmp, dst)
    except Exception as e:
        raise RuntimeError(f"could not download the weights of {model.title} from {model.url} ({e}). Check the "
                           f"internet connection or proxy, or download that file in a browser and save it as "
                           f"{dst}") from e
    finally:
        tmp.unlink(missing_ok=True)


def download(names=None, report=print):
    """Download models' weights so that they are ready offline; returns the names that failed."""
    failed = []
    for name in names or list(MODELS):
        try:
            for message in ensure_weights(name):
                report(message)
        except RuntimeError as e:
            report(str(e))
            failed.append(name)
    return failed


# ---- running a network ------------------------------------------------------------------------

def _device(gpu):
    import torch

    if gpu and torch.cuda.is_available():
        return "cuda"
    return "cpu"  # torchvision's detectors use operations Apple's GPUs do not have


def get_model(name=DEFAULT_MODEL, gpu=False):
    """Load (once) and return a network, ready to run."""
    device = _device(gpu)
    with _lock:
        if (name, device) not in _models:
            model, path = check_model(name), model_file(name)
            ok, why = available()
            if not ok:
                raise RuntimeError(why)
            for _message in ensure_weights(name):  # usually done already, by the panel or the step
                pass
            import torch

            from ._detection.convnext import hair_cell_network

            net = hair_cell_network()
            try:  # weights_only: the file can hold numbers, not code
                net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            except Exception as e:
                raise ValueError(f"{path} does not hold the weights of {model.title} ({type(e).__name__}): delete it "
                                 "and it will be downloaded again") from e
            _models[(name, device)] = net.to(device)
        return _models[(name, device)]


def info():
    """Where the last loaded model runs, and with which PyTorch."""
    import torch

    device = list(_models)[-1][1] if _models else "cpu"
    return {"device": "CPU" if device == "cpu" else f"GPU ({torch.cuda.get_device_name()})",
            "torch": torch.__version__}


def _starts(length, tile, step):
    """Where tiles start along an axis; the last one ends at the image's edge."""
    return [0] if length <= tile else sorted({*range(0, length - tile, step), length - tile})


def tile_count(shape, pixel_size, model=DEFAULT_MODEL):
    """How many tiles an image (Y, X) is run in, at the model's pixel size."""
    m = check_model(model)
    scale = float(pixel_size) / m.pixel_size
    return int(np.prod([len(_starts(max(round(n * scale), 1), m.tile, m.step)) for n in shape[-2:]]))


def _scaled(stain):
    """A stain between 0 and 1: divided by its 99.9th percentile over the whole image (not tile
    by tile, which would stretch the noise of an empty tile into cells)."""
    stain = np.asarray(stain, np.float32)
    return np.clip(stain / max(float(np.percentile(stain, PERCENTILE)), 1e-6), 0, 1)


def _given(stains, model):
    """{stain key: its place among the channels} from the setting ("bundle, body")."""
    known = [s.key for s in model.stains]
    keys = [k.strip() for k in stains.split(",") if k.strip()] if isinstance(stains, str) else list(stains or known)
    keys = keys or known
    if set(keys) - set(known) or len(set(keys)) != len(keys):
        raise ValueError(f"{model.title} takes the stains {', '.join(known)}, not {', '.join(keys)}")
    return keys


def project(channels):
    """Channels (C, Y, X) or (C, Z, Y, X) as (C, Y, X): the maximum over Z of a stack."""
    channels = np.asarray(channels)
    if channels.ndim not in (3, 4):
        raise ValueError(f"expected channels of a 2D or 3D image (C, Y, X or C, Z, Y, X), got shape {channels.shape}")
    return channels.max(axis=1) if channels.ndim == 4 else channels


def segment(channels, objects=None, *, model=DEFAULT_MODEL, stains="", gpu=False, pixel_size=None,
            confidence=None, overlap=None, **_):
    """Run a detector on channels (C, Y, X), or (C, Z, Y, X) whose maximum projection it takes.
    `stains` says which stain each channel is ("bundle, body"; empty: the model's order).
    Returns {"boxes": (N, 4) y0, x0, y1, x1 in the image's pixels, "classes": 1..k,
    "scores", "tiles"}, sorted from the top of the image down."""
    m = check_model(model)
    planes = project(channels)
    keys = _given(stains, m)
    if len(planes) != len(keys):
        raise ValueError(f"{len(planes)} channel{'s' if len(planes) != 1 else ''} given for "
                         f"{len(keys)} stain{'s' if len(keys) != 1 else ''} ({', '.join(keys)})")
    if not pixel_size or not np.isfinite(pixel_size) or pixel_size <= 0:
        raise ValueError(f"{m.title} needs the image's pixel size (µm)")
    scale = float(pixel_size) / m.pixel_size
    if planes[0].size * scale * scale > MAX_RESIZED:
        raise ValueError(f"with a pixel size of {pixel_size:g} µm this image would be enlarged {scale:.1f} times to "
                         "the model's pixel size: check the Pixel size")
    confidence = m.confidence if confidence is None else float(confidence)
    overlap = m.overlap if overlap is None else float(overlap)
    net = get_model(model, gpu)
    found = _run(net, {k: _scaled(p) for k, p in zip(keys, planes)}, m, scale, confidence, overlap)
    boxes, classes, scores, tiles = found
    order = np.lexsort((boxes[:, 1] + boxes[:, 3], boxes[:, 0] + boxes[:, 2]))
    return {"boxes": boxes[order], "classes": classes[order], "scores": scores[order], "tiles": tiles}


def _network_input(stains):
    """The hair cell network's three channels: the bundle stain, nothing, the cell-body stain. (On
    the public images this order found more cells than the channels as they were stored.)"""
    empty = np.zeros_like(next(iter(stains.values())))
    return np.stack([stains.get("bundle", empty), empty, stains.get("body", empty)])


def _run(net, stains, model, scale, confidence, overlap):
    import torch
    from torchvision.ops import nms
    from torchvision.transforms.functional import resize

    image = torch.from_numpy(_network_input(stains))
    height, width = image.shape[1:]
    size = [max(round(height * scale), 1), max(round(width * scale), 1)]
    if size != [height, width]:
        image = resize(image, size, antialias=True)
    t = model.tile
    places = [(y, x) for y in _starts(size[0], t, model.step) for x in _starts(size[1], t, model.step)]
    places = [(y, x) for y, x in places if image[:, y:y + t, x:x + t].max() > 0]
    device = next(net.parameters()).device
    boxes, scores, classes = [torch.zeros(0, 4)], [torch.zeros(0)], [torch.zeros(0, dtype=torch.long)]
    with torch.inference_mode():
        for k in range(0, len(places), BATCH):
            batch = places[k:k + BATCH]
            for (y, x), out in zip(batch, net([image[:, y:y + t, x:x + t].to(device) for y, x in batch])):
                sure = out["scores"] >= confidence
                boxes.append(out["boxes"][sure].cpu() + torch.tensor([x, y, x, y]))
                scores.append(out["scores"][sure].cpu())
                classes.append(out["labels"][sure].cpu())
        boxes, scores, classes = torch.cat(boxes), torch.cat(scores), torch.cat(classes)
        keep = nms(boxes, scores, overlap)  # a cell found twice, in two tiles or as two classes
    # x0, y0, x1, y1 of the resized image -> y0, x0, y1, x1 of the image
    back = np.array([height / size[0], width / size[1]] * 2)
    boxes = boxes[keep].numpy().astype(float)[:, [1, 0, 3, 2]] * back
    boxes = np.clip(boxes, 0, [height, width] * 2)
    return boxes, classes[keep].numpy().astype(np.int64), scores[keep].numpy().astype(float), len(places)


# ---- boxes to objects ---------------------------------------------------------------------------

def _window(box, shape):
    """The pixels a box covers, as slices (at least one pixel)."""
    out = []
    for lo, hi, n in ((box[0], box[2], shape[0]), (box[1], box[3], shape[1])):
        a = min(max(int(np.floor(lo)), 0), n - 1)
        out.append(slice(a, max(min(int(np.ceil(hi)), n), a + 1)))
    return tuple(out)


def ellipses(boxes, shape, size=1.0):
    """Labels (Y, X), 1..N: the ellipse that fits in each box (`size` times as large). A pixel in
    several goes to the one whose centre is nearest, for the size of the box."""
    labels = np.zeros(shape, np.uint32)
    nearest = np.full(shape, np.inf, np.float32)
    for n, box in enumerate(np.asarray(boxes, float).reshape(-1, 4), start=1):
        cy, cx = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        ry, rx = max((box[2] - box[0]) / 2 * size, 0.5), max((box[3] - box[1]) / 2 * size, 0.5)
        win = _window((cy - ry, cx - rx, cy + ry, cx + rx), shape)
        yy, xx = np.ogrid[win]
        d = (((yy + 0.5 - cy) / ry) ** 2 + ((xx + 0.5 - cx) / rx) ** 2).astype(np.float32)
        d[min(max(int(cy) - win[0].start, 0), d.shape[0] - 1), min(max(int(cx) - win[1].start, 0), d.shape[1] - 1)] \
            = 0  # the pixel at the centre, always
        mine = (d <= 1) & (d < nearest[win])
        labels[win][mine] = n
        nearest[win][mine] = d[mine]
    return labels


def outlines(boxes, image):
    """Labels (Y, X), 1..N: what is bright inside each box (an Otsu threshold of its own), with
    touching objects split by a watershed from the middle of each box. An object never
    leaves its box."""
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu
    from skimage.segmentation import watershed

    boxes = np.asarray(boxes, float).reshape(-1, 4)
    side = float(np.median(boxes[:, 2:] - boxes[:, :2])) if len(boxes) else 0.0
    smooth = ndi.gaussian_filter(np.asarray(image, np.float32), max(side * 0.06, 1))  # texture inside a cell goes
    seeds = ellipses(boxes, smooth.shape, 0.35)
    bright = seeds > 0
    for box in boxes:
        win = _window(box, smooth.shape)
        part = smooth[win]
        if part.min() < part.max():
            bright[win] |= part > threshold_otsu(part)
    grown = watershed(-smooth, seeds.astype(np.int32), mask=bright)
    labels = np.zeros(smooth.shape, np.uint32)
    for n, box in enumerate(boxes, start=1):
        win = _window(box, smooth.shape)
        labels[win][ndi.binary_fill_holes(grown[win] == n) & (labels[win] == 0)] = n
    return labels


def match_existing(objects, detections):
    """{object: detection}: the detection (labels, Y X) each object (labels, Y X or Z Y X) overlaps
    most, seen from above, when they share at least MIN_COVER of the smaller of the two."""
    objects, detections = np.asarray(objects), np.asarray(detections)
    if objects.shape[-2:] != detections.shape:
        raise ValueError(f"the objects ({objects.shape}) and the image ({detections.shape}) differ in size")
    where = np.nonzero(objects)
    if not len(where[0]):
        return {}
    flat = where[-2].astype(np.int64) * detections.shape[1] + where[-1]
    pairs = np.stack([objects[where].astype(np.int64), flat])
    if objects.ndim == 3:  # an object's pixels seen from above, once each
        pairs = np.unique(pairs, axis=1)
    ids, area = np.unique(pairs[0], return_counts=True)
    area = dict(zip(ids.tolist(), area.tolist()))
    size = np.bincount(detections.ravel())
    under = detections.ravel()[pairs[1]]
    both, shared = np.unique(np.stack([pairs[0][under > 0], under[under > 0].astype(np.int64)]), axis=1,
                             return_counts=True)
    best = {}
    for (obj, det), n in zip(both.T.tolist(), shared.tolist()):
        if n >= MIN_COVER * min(area[obj], int(size[det])) and n > best.get(obj, (0, 0))[1]:
            best[obj] = (det, n)
    return {obj: det for obj, (det, _) in best.items()}


COLUMNS = ("label", "class", "class name", "confidence", "box y min (px)", "box x min (px)", "box y max (px)",
           "box x max (px)")


def make_objects(found, channels, *, make="ellipse", objects=None, model=DEFAULT_MODEL, stains="", offset=(0, 0)):
    """(labels, table) from `segment`'s result. The labels have the shape of one channel: in a Z
    stack an object is the same on every plane, because the detector saw the projection. The
    table has a row per object with a class (COLUMNS); boxes are in the image's pixels, plus
    `offset` (Y, X), where the block starts in the image. With `make` "existing" the labels are `objects` (the
    same numbers), and only the objects a detection was found for have a row."""
    import pandas as pd

    m = check_model(model)
    if make not in MAKE:
        raise ValueError(f"unknown choice {make!r}: one of {', '.join(MAKE)}")
    channels = np.asarray(channels)
    shape, boxes = channels.shape[1:], found["boxes"]
    if make == "outline":
        keys = _given(stains, m)
        planes = project(channels)
        flat = outlines(boxes, planes[keys.index("body") if "body" in keys else 0])
    else:
        flat = ellipses(boxes, shape[-2:])
    if make == "existing":
        if objects is None:
            raise ValueError("choose the objects to name")
        labels = np.asarray(objects)
        if labels.shape != shape:
            raise ValueError(f"the objects ({labels.shape}) and the image ({shape}) differ in size")
        named = match_existing(labels, flat)
    else:
        labels = np.broadcast_to(flat, shape).copy() if len(shape) == 3 else flat
        named = {int(i): int(i) for i in np.unique(flat[flat > 0])}
    ids = np.array(sorted(named), np.int64)
    rows = np.array([named[i] - 1 for i in ids.tolist()], np.int64)
    classes = found["classes"][rows]
    table = pd.DataFrame({"label": ids, "class": classes, "class name": [m.classes[c - 1] for c in classes],
                          "confidence": np.round(found["scores"][rows], 4)}, columns=list(COLUMNS[:4]))
    for k, name in enumerate(COLUMNS[4:]):
        table[name] = np.round(boxes[rows, k] + offset[k % 2], 2)
    return labels, table


# ---- classes on their way to Measurements and Cytometry -----------------------------------------

CLASSES_KEY = "ibif_classes"  # layer metadata: what class each object of a labels layer is


def class_info(table, model=DEFAULT_MODEL, name=""):
    """What a labels layer carries in its metadata (plain JSON) so that its classes go into the
    measurements of these objects: `table` is `make_objects`' table, with T / P columns when
    there are several time points or positions."""
    m = check_model(model)
    return {"name": name or m.objects, "classes": list(m.classes), "colors": dict(zip(m.classes, m.colors)),
            "model": m.title, "objects": {str(c): table[c].tolist() for c in table.columns}}


def add_class_columns(table, info):
    """A measurement table with its objects' classes: "<name> class" (1, 2... in the model's
    order, 0 = none), "<name> class name" and "<name> confidence"."""
    import pandas as pd

    found, name = pd.DataFrame(info["objects"]), info["name"]
    keys = [c for c in found.columns if c in ("T", "P") or str(c).startswith("axis")] + ["label"]
    keys = [k for k in keys if k in table.columns]
    out = table.drop(columns=[c for c in class_columns(name) if c in table.columns])
    found = found[keys + ["class", "class name", "confidence"]].drop_duplicates(keys)
    found = found.rename(columns=dict(zip(("class", "class name", "confidence"), class_columns(name))))
    out = out.merge(found.astype({k: out[k].dtype for k in keys}), on=keys, how="left")
    code, text, _ = class_columns(name)
    out[code] = out[code].fillna(0).astype(np.int64)
    out[text] = out[text].astype(object).where(out[text].notna(), "")
    out.attrs = dict(table.attrs)
    return out


def class_set(found):
    """(classes, colours) for the class codes found in a table ({code: name}): a model's whole
    set when they are its classes (a class may have no object), else those found."""
    for m in MODELS.values():
        if found and all(0 < k <= len(m.classes) and m.classes[k - 1] == name for k, name in found.items()):
            return list(m.classes), dict(zip(m.classes, m.colors))
    return [str(found.get(k, f"class {k}")) for k in range(1, max(found, default=0) + 1)], {}


def class_columns(name):
    return f"{name} class", f"{name} class name", f"{name} confidence"


_process = None


def get_process():
    """The detectors' process (started on first use), with the Cellpose process's API."""
    global _process
    if _process is None:
        from ._process import CellposeProcess

        _process = CellposeProcess(backend=PROCESS_BACKEND, label="Detect + classify")
    return _process


__all__ = ["CLASSES_KEY", "DEFAULT_MODEL", "MAKE", "MODELS", "add_class_columns", "available", "check_model",
           "class_columns", "class_info", "download", "ensure_weights", "get_model", "get_process", "is_downloaded",
           "make_objects", "segment", "tile_count"]
