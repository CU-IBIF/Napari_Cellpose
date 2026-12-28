"""Click to segment: outline one object at a time by clicking on it (Segment Anything 2, with the
weights micro-sam 2 trained on microscopy images; Archit et al. 2026).

An optional install, ``pip install "ibif-napari[clicks]"``, which adds only Meta's `sam2` package:
micro-sam itself needs Python 3.12 and some 60 further packages, and its models run without it
(`_click_predictor`). It runs in a process of its own (`get_process`), like the other networks.

Preparing an image for clicks is the slow part (`encode`; seconds on a CPU) and is done once per
place looked at; each click after that takes a fraction of a second. The process therefore keeps
what it prepared, under a key the caller chooses. When it no longer has it (it was cancelled, or
much else was looked at since), it answers None, and the caller sends the pixels again.

The network looks at a square of the image, `view_window`: the whole image up to VIEW pixels, else
the VIEW x VIEW square whose middle the click is in, so that small objects are not shrunk away.
"""
from __future__ import annotations

import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from . import _detect

_HOST = "https://huggingface.co/computational-cell-analytics/micro-sam/resolve/2026.12.1/micro_sam2/"


@dataclass(frozen=True)
class Model:
    title: str
    about: str
    config: str  # the SAM 2 network it is
    percentiles: tuple  # the image's percentiles that become black and white, as in micro-sam
    url: str
    size: int  # bytes
    sha256: str


def _cells(net, title, about, **file):
    return Model(title, about, f"configs/sam2.1/sam2.1_hiera_{net}.yaml", (1.0, 99.5),
                 f"{_HOST}hvit_{net}_cells.pt", **file)


MODELS = {
    "hvit_t_cells": _cells("t", "Cells and nuclei, small and fast", "Light microscopy; the one to use without a GPU",
                           size=156006562, sha256="db5d41fdad7bf81572138beff4a83530b768b455ef577325094a7345d519d01b"),
    "hvit_s_cells": _cells("s", "Cells and nuclei, medium", "Light microscopy; a little slower",
                           size=184413618, sha256="6b886ba55044b710d0505e2430643ecf5dbc8a596340f982bb9856cd510311d2"),
    "hvit_l_cells": _cells("l", "Cells and nuclei, large", "Light microscopy; the most accurate, for an NVIDIA GPU",
                           size=898084018, sha256="f0c69bfc7b9b76f26232fc58e13ab6d40ce7043da73e3b5cbfccf4b04645288d"),
}
DEFAULT_MODEL = "hvit_t_cells"
VIEW, MARGIN = 768, 128  # pixels: the square looked at, and the rim around its middle (micro-sam's tiles)
KEEP = 160  # images and planes kept ready for clicks (8 MB each)
PROCESS_BACKEND = "ibif_napari._clicks"

_models = {}
_ready = OrderedDict()  # (model, gpu, key, z or None) -> features (of a single image: with its shape)
_stack = {}  # the last Z stack: {"key", "data", "bounds"}
_following = None  # the generator following an object through it
_lock = threading.Lock()


def available():
    """(True, "") when the tab can run here, else (False, why)."""
    if find_spec("torch") is None or find_spec("sam2") is None:
        return False, 'Click to segment is not installed: pip install "ibif-napari[clicks]"'
    return True, ""


def check_model(name):
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}: choose one of {', '.join(MODELS)}")
    return MODELS[name]


# ---- the models' files ------------------------------------------------------------------------

def models_dir():
    home = os.environ.get("IBIF_NAPARI_HOME")
    return (Path(home) if home else Path.home() / ".ibif-napari") / "click-models"


def model_file(name):
    return models_dir() / check_model(name).url.rsplit("/", 1)[-1]


def is_downloaded(name=DEFAULT_MODEL):
    return model_file(name).is_file()


def ensure_weights(name=DEFAULT_MODEL):
    """Generator: download a model if it is not here, yielding messages; the file is checked."""
    yield from _detect.fetch_weights(check_model(name), model_file(name))


def download(names=None, report=print):
    """Download models so that they are ready offline; returns the names that failed."""
    failed = []
    for name in names or [DEFAULT_MODEL]:
        try:
            for message in ensure_weights(name):
                report(message)
        except RuntimeError as e:
            report(str(e))
            failed.append(name)
    return failed


# ---- where to look ----------------------------------------------------------------------------

def view_window(shape, points, view=0):
    """((y0, y1), (x0, x1)): the part of an image of `shape` (Y, X) to look at for clicks at `points`
    (N, 2: y, x), the first of them first. `view` is its side in pixels (0: VIEW).

    The windows lie on a grid, so that clicks near each other use the same one, which is then
    ready. One that would not hold every click grows until it does."""
    view = int(view) or VIEW
    points = np.asarray(points, float).reshape(-1, 2)
    window = []
    for axis, n in enumerate(shape):
        margin = view * MARGIN // VIEW
        step = max(view - 2 * margin, 1)
        start = int(np.clip(points[0, axis], 0, n - 1)) // step * step - margin
        start = max(min(start, n - view), 0)
        stop = min(start + view, n)
        lo, hi = points[:, axis].min(), points[:, axis].max()
        if lo < start or hi > stop - 1:
            start, stop = max(int(min(lo - margin, start)), 0), min(int(max(hi + margin + 1, stop)), n)
        window.append((start, stop))
    return tuple(window)


def touches_edge(mask, window, shape):
    """Whether an object (…, Y, X in `window`) runs into a side of the window that is not a side of
    the image: there is more of it than was looked at."""
    sides = ((window[0][0] > 0, mask[..., 0, :]), (window[0][1] < shape[0], mask[..., -1, :]),
             (window[1][0] > 0, mask[..., :, 0]), (window[1][1] < shape[1], mask[..., :, -1]))
    return any(inner and side.any() for inner, side in sides)


def tidy(mask, points, labels):
    """The mask (Y, X) without what is not joined to a click on the object (all of it when no click is
    in it), and with its holes filled, except one that was clicked as not the object."""
    from scipy import ndimage

    if not mask.any():
        return mask
    at = np.clip(np.rint(np.asarray(points, float).reshape(-1, 2)).astype(int), 0, np.array(mask.shape) - 1)
    on = np.asarray(labels) == 1
    parts, n = ndimage.label(mask, np.ones((3, 3)))
    if n > 1:
        clicked = {int(parts[y, x]) for y, x in at[on]} - {0}
        if not clicked:
            clicked = {int(np.bincount(parts[parts > 0]).argmax())}
        mask = np.isin(parts, list(clicked))
    holes, n = ndimage.label(ndimage.binary_fill_holes(mask) & ~mask)
    if n:
        keep = {int(holes[y, x]) for y, x in at[~on]} | {0}
        mask = mask | ~np.isin(holes, list(keep))
    return mask


# ---- the network, in its own process ------------------------------------------------------------

def _device(gpu):
    import torch

    if gpu and torch.cuda.is_available():
        return "cuda"
    if gpu and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_model(name=DEFAULT_MODEL, gpu=False):
    """Load a model (once; downloading it if needed)."""
    key = (name, bool(gpu))
    with _lock:
        if key not in _models:
            model = check_model(name)
            ok, why = available()
            if not ok:
                raise RuntimeError(why)
            import torch

            from ._click_predictor import build

            for _ in ensure_weights(name):
                pass
            state = torch.load(model_file(name), map_location="cpu", weights_only=True)
            _models.clear()  # one at a time: the large one fills a small GPU
            _models[key] = build(model.config, state.get("model", state), _device(gpu))
        return _models[key]


def info():
    """Where it runs and with which PyTorch."""
    import torch

    device = next((m.device.type for m in _models.values()), "cpu")
    name = {"cpu": "CPU", "mps": "GPU (Apple)"}.get(device)
    return {"device": name or f"GPU ({torch.cuda.get_device_name()})", "torch": torch.__version__}


def segment(op, **kwargs):
    """What the process is asked for: "plane", "stack" or "next" (the functions below)."""
    return {"plane": plane, "stack": stack, "next": following}[op](**kwargs)


def _bounds(data, percentiles):
    lo, hi = np.percentile(np.asarray(data, np.float32), percentiles)
    return float(lo), float(hi)


def _normalized(data, bounds):
    lo, hi = bounds
    return np.clip((np.asarray(data, np.float32) - lo) / (hi - lo + 1e-7), 0, 1)


def _keep(key, features):
    _ready[key] = features
    while len(_ready) > KEEP:
        _ready.popitem(last=False)
    return features


def plane(key, points, labels, image=None, model=DEFAULT_MODEL, gpu=False):
    """The object clicked on in one image (Y, X): (mask, the network's own estimate of its IoU), or
    None when `key` is not ready and no `image` was given. `points` are (y, x) in the image."""
    net = get_model(model, gpu)
    at = (model, bool(gpu), key, None)
    if at not in _ready:
        if image is None:
            return None
        _keep(at, (net.encode(_normalized(image, _bounds(image, check_model(model).percentiles))),
                   np.shape(image)))
    _ready.move_to_end(at)
    points = np.asarray(points, float).reshape(-1, 2)
    features, shape = _ready[at]
    scores, sure = net.decode(features, points[:, ::-1], labels, shape)
    return tidy(scores > 0, points, labels), sure


def stack(key, clicks, data=None, model=DEFAULT_MODEL, gpu=False):
    """Start following the object clicked on through a Z stack (Z, Y, X); `clicks` is
    {z: (points (N, 2: y, x), labels)}. True, or None when `key` is not ready and no `data` was
    given. `following` then gives the planes one by one."""
    global _following
    net = get_model(model, gpu)
    if _stack.get("key") != key:
        if data is None:
            return None
        _stack.update(key=key, data=np.asarray(data), bounds=_bounds(data, check_model(model).percentiles))
    data, bounds = _stack["data"], _stack["bounds"]

    def features(z):
        at = (model, bool(gpu), key, z)
        if at not in _ready:
            _keep(at, net.encode(_normalized(data[z], bounds)))
        _ready.move_to_end(at)
        return _ready[at]

    prompts = {int(z): (np.asarray(p, float).reshape(-1, 2)[:, ::-1], list(l)) for z, (p, l) in clicks.items()}
    _following = _tidied(net.follow((features, len(data)), data.shape[1:], prompts), clicks)
    return True


def _tidied(planes, clicks):
    for z, scores in planes:
        mask = scores > 0
        yield z, tidy(mask, *clicks[z]) if z in clicks else mask


def following():
    """The next plane of the object being followed, (z, mask), or None when it is done."""
    return next(_following, None) if _following is not None else None


_process = None


def get_process():
    """The process of the Click to segment tab (started on first use)."""
    global _process
    if _process is None:
        from ._process import CellposeProcess

        _process = CellposeProcess(backend=PROCESS_BACKEND, label="Click to segment")
    return _process


# ---- asking the process (generators, for a worker) ------------------------------------------------

def ask_plane(process, key, image, points, labels, model=DEFAULT_MODEL, gpu=False):
    """`plane` in the process; `image` is a function that reads the pixels, called only when the
    process does not have them ready."""
    ask = dict(key=key, points=points, labels=labels, model=model, gpu=gpu)
    out = yield from process.call("segment", "plane", **ask)
    if out is None:
        yield "Preparing this part of the image…"
        out = yield from process.call("segment", "plane", image=image(), **ask)
    return out


def ask_stack(process, key, data, clicks, model=DEFAULT_MODEL, gpu=False):
    """Follow an object through a stack in the process, yielding (z, mask) and messages; `data` is a
    function that reads the stack."""
    ask = dict(key=key, clicks=clicks, model=model, gpu=gpu)
    if (yield from process.call("segment", "stack", **ask)) is None:
        yield "Reading the Z stack…"
        yield from process.call("segment", "stack", data=data(), **ask)
    while (found := (yield from process.call("segment", "next"))) is not None:
        yield found


__all__ = ["available", "check_model", "download", "ensure_weights", "get_model", "get_process", "is_downloaded",
           "segment", "tidy", "touches_edge", "view_window", "ask_plane", "ask_stack", "MODELS", "DEFAULT_MODEL"]
