"""Cellpose model loading (cached, so it can be preloaded) and 3D segmentation.

Works with Cellpose 3 (cyto3, nuclei, ... models) and Cellpose 4 (cpsam_v2, cpsam, ...).
"""
from __future__ import annotations

import inspect
import os
import threading
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.request import urlopen

import numpy as np

# Set by the launcher: "0" = don't preload a model when the panel opens, else a model name.
PRELOAD_ENV = "IBIF_NAPARI_PRELOAD"

# Cellpose 4 weights live here; Cellpose's own downloader has no timeout and reports
# progress only to the terminal, so a stalled download looks like a silent hang.
_CP4_URL = "https://huggingface.co/mouseland/cellpose-sam/resolve/main/"
DOWNLOAD_TIMEOUT_S = 60

_models = {}
_lock = threading.Lock()  # guards loading models into memory
_download_lock = threading.Lock()


def cellpose_major():
    try:
        return int(version("cellpose").split(".")[0])
    except (PackageNotFoundError, ValueError):
        return None


def builtin_models():
    major = cellpose_major()
    if major is None:
        return []
    if major >= 4:
        try:
            from cellpose import models

            names = list(models.MODEL_NAMES)
        except (ImportError, AttributeError):
            return ["cpsam"]
        # cpdino models need the separate dinov3 package; hide them without it.
        from importlib.util import find_spec

        if find_spec("dinov3") is None:
            names = [n for n in names if not n.startswith("cpdino")]
        return names
    return ["cyto3", "nuclei", "cyto2", "cyto"]


# Built-in model names of each Cellpose version, to say why a name typed for the other
# version cannot be used (Cellpose 4's networks are new; its models and Cellpose 3's
# cannot load each other's weights).
CELLPOSE3_MODELS = ("cyto3", "nuclei", "cyto2", "cyto", "cyto2_cp3", "tissuenet_cp3", "livecell_cp3",
                    "yeast_PhC_cp3", "yeast_BF_cp3", "bact_phase_cp3", "bact_fluor_cp3", "deepbacs_cp3",
                    "cyto2_omni", "tissuenet", "livecell")
CELLPOSE4_MODELS = ("cpsam_v2", "cpsam", "cpdino", "cpdino-vitb")


def _user_models():
    """Model names added to Cellpose's own model list (its GUI's custom models)."""
    try:
        from cellpose import models

        return list(models.get_user_models()) if hasattr(models, "get_user_models") else []
    except Exception:  # not installed, or a broken install: no extra names
        return []


def check_model(name):
    """ValueError unless `name` is a model the installed Cellpose can load: one of its
    built-in models, a model added to Cellpose's model list, or a model file.

    Cellpose itself does not refuse an unknown name: it warns in the terminal and loads its
    default model instead (Cellpose 4 cpsam_v2 for 'cyto3'), so a run would quietly use
    another model than the one chosen."""
    major = cellpose_major()
    if not name or major is None or os.path.exists(str(name)):
        return
    if name in builtin_models() or name in _user_models():
        return
    if major >= 4 and name in CELLPOSE3_MODELS:
        raise ValueError(
            f"'{name}' is a Cellpose 3 model; this computer has Cellpose {major}, which cannot run it "
            f"(it would quietly use cpsam_v2 instead). Use it from an environment with Cellpose 3 "
            f'(pip install "cellpose<4"), or from a server that has it: see the user guide, 7.1.')
    if major < 4 and name in CELLPOSE4_MODELS:
        raise ValueError(
            f"'{name}' is a Cellpose 4 model; this computer has Cellpose {major}: install Cellpose 4 "
            f"(pip install --upgrade cellpose), or use a server that has it: see the user guide, 7.1.")
    raise ValueError(f"'{name}' is not a Cellpose {major} model ({', '.join(builtin_models())}) nor a "
                     f"model file on this computer.")


def default_model():
    models = builtin_models()
    return models[0] if models else None


def gpu_available():
    try:
        from cellpose import core

        return bool(core.use_gpu())
    except Exception:
        return False


def is_loaded(name, gpu=False):
    return (name, bool(gpu)) in _models


def ensure_weights(name):
    """Download a Cellpose 4 built-in model's weights if missing, yielding status messages.

    A stalled connection raises an error after DOWNLOAD_TIMEOUT_S instead of hanging.
    Cellpose 3 models and model files on disk are left to Cellpose.
    """
    if (cellpose_major() or 0) < 4 or os.path.exists(name) or name not in builtin_models():
        return
    from cellpose import models

    dst = Path(models.MODEL_DIR) / name
    if dst.exists():
        return
    while not _download_lock.acquire(timeout=0.5):
        yield f"Waiting for the '{name}' download that is already running…"
    try:
        if dst.exists():
            return
        url = getattr(models, "_MODEL_URL", _CP4_URL) + name
        yield from _download(url, dst, name)
    finally:
        _download_lock.release()


def _download(url, dst, name):
    """Download `url` to `dst` (through a temporary file, so a broken download leaves
    nothing behind), yielding progress messages; a stalled connection raises after
    DOWNLOAD_TIMEOUT_S."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    yield f"Connecting to {url}…"
    tmp = dst.with_name(dst.name + ".part")
    try:
        with urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as response, open(tmp, "wb") as f:
            total = int(response.headers.get("Content-Length") or 0)
            done, last = 0, 0.0
            while chunk := response.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if time.monotonic() - last > 0.5:
                    last = time.monotonic()
                    size = f" of {total / 1e6:.0f} MB" if total else " MB"
                    yield f"Downloading Cellpose model '{name}': {done / 1e6:.0f}{size}"
        os.replace(tmp, dst)
    except BaseException as e:
        tmp.unlink(missing_ok=True)
        if isinstance(e, Exception):
            raise RuntimeError(
                f"could not download Cellpose model '{name}' from {url} ({e}). "
                f"Check the internet connection/proxy, or copy the file to {dst}."
            ) from e
        raise


# ---- Cellpose 3's models, wherever they will be used --------------------------------------

# Cellpose 3 downloads each model (network and size model) from here, by these file names,
# into the same folder as Cellpose 4 (~/.cellpose/models, or CELLPOSE_LOCAL_MODELS_PATH).
CP3_URL = "https://www.cellpose.org/models/"
CP3_FILES = {
    "cyto3": ("cyto3", "size_cyto3.npy"),
    "nuclei": ("nucleitorch_0", "size_nucleitorch_0.npy"),
    "cyto2": ("cyto2torch_0", "size_cyto2torch_0.npy"),
    "cyto": ("cytotorch_0", "size_cytotorch_0.npy"),
}


def models_dir():
    """Where Cellpose (3 and 4 alike) keeps its models."""
    env = os.environ.get("CELLPOSE_LOCAL_MODELS_PATH")
    return Path(env) if env else Path.home() / ".cellpose" / "models"


def cellpose3_missing(names=None):
    """The Cellpose 3 models (of `names`, by default all four) not yet downloaded."""
    folder = models_dir()
    return [n for n in (names or CP3_FILES) if not all((folder / f).exists() for f in CP3_FILES[n])]


def download_cellpose3(names=None):
    """Generator: download Cellpose 3's models (cyto3, nuclei, cyto2, cyto; about 100 MB) into
    Cellpose's model folder, yielding progress messages. They do not need Cellpose 3 here:
    an environment with Cellpose 3 on this computer then finds them, also offline (Cellpose 4
    cannot run them). Models already there are skipped; returns the names downloaded."""
    folder = models_dir()
    done = []
    for name in cellpose3_missing(names):
        for basename in CP3_FILES[name]:
            dst = folder / basename
            if not dst.exists():
                yield from _download(CP3_URL + basename, dst, name)
        done.append(name)
    return done


def load_model(name, gpu=False):
    """Download (if needed) and load a model, yielding status messages; returns the model."""
    yield from ensure_weights(name)
    while not _lock.acquire(timeout=0.5):
        yield f"Waiting for Cellpose model '{name}' to finish loading…"
    _lock.release()
    if not is_loaded(name, gpu):
        yield f"Loading Cellpose model '{name}' ({'GPU' if gpu else 'CPU'})…"
    return get_model(name, gpu)


def get_model(name, gpu=False):
    """Return a cached Cellpose model (loading it, and letting Cellpose download it, if needed).

    `name` is a built-in model name or a path to a custom model file.
    """
    key = (name, bool(gpu))
    with _lock:
        if key not in _models:
            check_model(name)  # Cellpose would load its default model instead of an unknown one
            from cellpose import models

            if cellpose_major() >= 4 or name not in builtin_models():
                kwargs = {}
                params = inspect.signature(models.CellposeModel).parameters
                if "use_bfloat16" in params:
                    # bfloat16 is fast on GPUs but very slow on most CPUs.
                    kwargs["use_bfloat16"] = bool(gpu)
                _models[key] = models.CellposeModel(gpu=gpu, pretrained_model=name, **kwargs)
            else:
                # Cellpose 3's wrapper adds the size model, so diameter=0 estimates it.
                _models[key] = models.Cellpose(gpu=gpu, model_type=name)
        return _models[key]


def _cellpose3_diameter(m, x, channels, channel_axis, planes=3):
    """Cellpose 3's automatic diameter for a Z stack: its size model run on the brightest
    `planes` single planes (it takes 2D images only), and the median of those."""
    signal = x[:, 0] if channel_axis == 1 else x  # the channel segmented
    order = np.argsort([-float(np.mean(p)) for p in signal])[:planes]
    estimates = []
    for z in sorted(order):
        diam, _ = m.sz.eval(np.asarray(x[z]), channels=channels,
                            channel_axis=0 if channel_axis == 1 else None)
        diam = float(np.ravel(diam)[0])
        if np.isfinite(diam) and diam > 0:
            estimates.append(diam)
    return float(np.median(estimates)) if estimates else float(getattr(m.sz, "diam_mean", 30.0))


def segment(
    image,
    nuclei=None,
    *,
    model=None,
    gpu=False,
    do_3D=True,
    anisotropy=None,
    diameter=None,
    flow_threshold=0.4,
    cellprob_threshold=0.0,
    stitch_threshold=0.0,
    min_size=15,
):
    """Segment a 2D (Y, X) or 3D (Z, Y, X) image; returns integer labels of the same shape.

    `nuclei` is an optional second channel of the same shape. In 3D, `do_3D=True` runs
    Cellpose's true 3D flows; `do_3D=False` segments each plane and links planes whose
    masks overlap by more than `stitch_threshold`.
    """
    image = np.asarray(image)
    is_3d = image.ndim == 3
    if image.ndim not in (2, 3):
        raise ValueError(f"expected a 2D or 3D image, got shape {image.shape}")
    if nuclei is not None:
        nuclei = np.asarray(nuclei)
        if nuclei.shape != image.shape:
            raise ValueError("the nuclear channel must have the same shape as the image")
        x = np.stack([image, nuclei], axis=1 if is_3d else 0)
        channel_axis = 1 if is_3d else 0
    else:
        x = image
        channel_axis = None

    kwargs = dict(
        channel_axis=channel_axis,
        z_axis=0 if is_3d else None,
        do_3D=is_3d and do_3D,
        anisotropy=anisotropy if is_3d else None,
        diameter=diameter or None,
        flow_threshold=flow_threshold,
        cellprob_threshold=cellprob_threshold,
        stitch_threshold=stitch_threshold if (is_3d and not do_3D) else 0.0,
        min_size=min_size,
    )
    m = get_model(model or default_model(), gpu)
    if cellpose_major() < 4:
        # Cellpose 3 picks channels by 1-based index; 0 means grayscale / none.
        kwargs["channels"] = [1, 2] if nuclei is not None else [0, 0]
        if kwargs["diameter"] is None:
            if not hasattr(m, "sz"):  # no size model (e.g. a custom model): its training size
                kwargs["diameter"] = float(getattr(m, "diam_mean", 30.0) or 30.0)
            elif is_3d:
                # Cellpose 3's size model takes 2D images only: on a Z stack it fails (per
                # plane) or is skipped for 30 px (true 3D). Estimate it on 2D planes instead.
                kwargs["diameter"] = _cellpose3_diameter(m, x, kwargs["channels"], channel_axis)
            else:
                kwargs["diameter"] = 0  # the Cellpose wrapper estimates it when given 0
    if kwargs["do_3D"]:
        kwargs["stitch_threshold"] = 0.0
    masks = m.eval(x, **kwargs)[0]
    masks = np.asarray(masks)
    return masks.astype(np.uint32 if masks.max() > np.iinfo(np.uint16).max else np.uint16)
