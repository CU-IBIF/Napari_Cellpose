"""Cellpose model loading (cached, so it can be preloaded) and 3D segmentation.

Works with Cellpose 3 (cyto3, nuclei, ... models) and Cellpose 4 (cpsam_v2, cpsam, ...).
With Cellpose 4 installed, Cellpose 3's models run too, by IBIF napari's own copy of
Cellpose 3.1.1.3 (`_cellpose3`): Cellpose 3 or 4 is chosen per model (`uses_cellpose3`).
"""
from __future__ import annotations

import inspect
import os
import threading
import time
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
import importlib.util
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
        if importlib.util.find_spec("dinov3") is None:
            names = [n for n in names if not n.startswith("cpdino")]
        if cellpose3_copy_available():
            names += [n for n in CELLPOSE3_LISTED if n not in names]
        return names
    return list(CELLPOSE3_LISTED)


# Built-in model names of each Cellpose version, to say why a name typed for the other
# version cannot be used (Cellpose 4's networks are new; its models and Cellpose 3's
# cannot load each other's weights).
CELLPOSE3_MODELS = ("cyto3", "nuclei", "cyto2", "cyto", "cyto2_cp3", "tissuenet_cp3", "livecell_cp3",
                    "yeast_PhC_cp3", "yeast_BF_cp3", "bact_phase_cp3", "bact_fluor_cp3", "deepbacs_cp3",
                    "cyto2_omni", "tissuenet", "livecell")
CELLPOSE4_MODELS = ("cpsam_v2", "cpsam", "cpdino", "cpdino-vitb")
# Cellpose 3's models listed under Model (those with a size model, so with an automatic
# diameter), and the others its copy can also run when typed in.
CELLPOSE3_LISTED = ("cyto3", "nuclei", "cyto2", "cyto")
CELLPOSE3_BUILTIN = CELLPOSE3_LISTED + ("cyto2_cp3", "tissuenet_cp3", "livecell_cp3", "yeast_PhC_cp3",
                                        "yeast_BF_cp3", "bact_phase_cp3", "bact_fluor_cp3", "deepbacs_cp3")
CELLPOSE3_COPY_VERSION = "3.1.1.3"


def cellpose3_copy_available():
    """True when Cellpose 3's models run by IBIF napari's copy of Cellpose 3 (`_cellpose3`):
    Cellpose 4 is installed (it brings PyTorch and the rest), and numba. With Cellpose 3
    installed, Cellpose 3 itself runs them."""
    if (cellpose_major() or 0) < 4:
        return False
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "numba"))


def _model_file(name):
    """The file of a model given by path, or by a name in Cellpose's own model list."""
    if not name:
        return None
    if os.path.isfile(str(name)):
        return str(name)
    if name in _user_models():
        path = models_dir() / str(name)
        return str(path) if path.is_file() else None
    return None


@lru_cache(maxsize=64)
def _holds_cellpose3_weights(path, mtime, size):
    """Whether a model file holds a Cellpose 3 network (a residual U-Net: 'downsample.' keys)
    rather than a Cellpose 4 one (which has a 'W2' key; Cellpose 4 checks the same)."""
    import torch

    try:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            return False
    keys = list(state.keys()) if hasattr(state, "keys") else []
    return "W2" not in keys and any(str(k).startswith("downsample.") for k in keys)


def uses_cellpose3(name):
    """True when model `name` runs on Cellpose 3's code: always with Cellpose 3 installed;
    with Cellpose 4, for Cellpose 3's built-in models and Cellpose 3 model files, through the
    copy of Cellpose 3 (when it can run here)."""
    major = cellpose_major()
    if major is None:
        return False
    if major < 4:
        return True
    if not cellpose3_copy_available():
        return False
    if name in CELLPOSE3_BUILTIN:
        return True
    path = _model_file(name)
    if path is None:
        return False
    st = os.stat(path)
    return _holds_cellpose3_weights(path, st.st_mtime, st.st_size)


def _cellpose3_models():
    """Cellpose 3's `models` module: the installed Cellpose 3, else IBIF napari's copy."""
    if (cellpose_major() or 0) >= 4:
        from ._cellpose3 import models
    else:
        from cellpose import models
    return models


def engine(name):
    """'Cellpose 3.1.1.3 (built into IBIF napari)', 'Cellpose 4.3', ... : what runs `name`."""
    major = cellpose_major()
    if major is None:
        return None
    if major >= 4 and uses_cellpose3(name):
        return f"Cellpose {CELLPOSE3_COPY_VERSION} (built into IBIF napari)"
    return f"Cellpose {version('cellpose')}"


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
    if name in CELLPOSE3_BUILTIN and (major < 4 or cellpose3_copy_available()):
        return  # Cellpose 3's other built-in models, typed in
    if major >= 4 and name in CELLPOSE3_MODELS and cellpose3_copy_available():
        raise ValueError(
            f"'{name}' is a Cellpose 3 model that IBIF napari's built-in Cellpose 3 does not include. "
            f"Use it from an environment with Cellpose 3 (pip install \"cellpose<4\"), or from a server "
            f"that has it: see the user guide, 7.1.")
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
    Cellpose 3's models with a size model (cyto3, nuclei, cyto2, cyto) come from cellpose.org
    the same way; its other models and model files on disk are left to Cellpose.
    """
    if name in CP3_FILES and uses_cellpose3(name):
        if not cellpose3_missing([name]):
            return
        while not _download_lock.acquire(timeout=0.5):
            yield f"Waiting for the '{name}' download that is already running…"
        try:
            yield from download_cellpose3([name])
        finally:
            _download_lock.release()
        return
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


# ---- Cellpose 3's image restoration models ----------------------------------------------------

# Cellpose 3 (Stringer & Pachitariu 2025) restores 2D images before segmentation: each model
# is trained for one task on one kind of image, file name "<task>_<type>" on cellpose.org.
RESTORATION_TASKS = ("denoise", "deblur", "upsample", "oneclick")
RESTORATION_TYPES = ("cyto3", "nuclei", "cyto2")
_restorers = {}


def cellpose3_available():
    """True when Cellpose 3's code runs here: Cellpose 3 itself, or IBIF napari's copy next
    to Cellpose 4."""
    return cellpose_major() == 3 or cellpose3_copy_available()


def restoration_model(task, trained_on):
    """The name of Cellpose 3's restoration model for `task` on images like `trained_on`."""
    if task not in RESTORATION_TASKS or trained_on not in RESTORATION_TYPES:
        raise ValueError(f"no Cellpose 3 restoration model for {task!r} on {trained_on!r}")
    return f"{task}_{trained_on}"


def ensure_restoration_weights(name):
    """Download a Cellpose 3 restoration model (about 26 MB) into Cellpose's model folder if it
    is missing, yielding progress messages; a stalled connection raises an error."""
    dst = models_dir() / name
    if dst.exists():
        return
    while not _download_lock.acquire(timeout=0.5):
        yield f"Waiting for the '{name}' download that is already running…"
    try:
        if not dst.exists():
            yield from _download(CP3_URL + name, dst, name)
    finally:
        _download_lock.release()


def get_restorer(name, gpu=False):
    """A cached Cellpose 3 `DenoiseModel` for restoration model `name` (its weights must be
    downloaded first: `ensure_restoration_weights`)."""
    key = (name, bool(gpu))
    with _lock:
        if key not in _restorers:
            if not cellpose3_available():
                raise ValueError("Cellpose 3's restoration models need Cellpose (pip install cellpose), "
                                 "with PyTorch and numba")
            if (cellpose_major() or 0) >= 4:
                from ._cellpose3 import denoise
            else:
                from cellpose import denoise
            path = models_dir() / name
            if not path.exists():
                raise FileNotFoundError(f"Cellpose 3's restoration model '{name}' is not downloaded ({path})")
            # Given as a file, so the model folder is the one IBIF napari downloads to; its
            # training size is then given too (17 px for nuclei, as Cellpose 3 sets it).
            _restorers[key] = denoise.DenoiseModel(gpu=gpu, pretrained_model=str(path), nchan=1,
                                                   diam_mean=17.0 if "nuclei" in name else 30.0)
        return _restorers[key]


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
            if uses_cellpose3(name):
                models = _cellpose3_models()
                if name in CP3_FILES:
                    # Cellpose 3's wrapper adds the size model, so diameter=0 estimates it.
                    _models[key] = models.Cellpose(gpu=gpu, model_type=name)
                elif name in CELLPOSE3_BUILTIN:
                    _models[key] = models.CellposeModel(gpu=gpu, model_type=name)
                else:
                    _models[key] = models.CellposeModel(gpu=gpu, pretrained_model=_model_file(name) or name)
            else:
                from cellpose import models

                kwargs = {}
                params = inspect.signature(models.CellposeModel).parameters
                if "use_bfloat16" in params:
                    # bfloat16 is fast on GPUs but very slow on most CPUs.
                    kwargs["use_bfloat16"] = bool(gpu)
                _models[key] = models.CellposeModel(gpu=gpu, pretrained_model=name, **kwargs)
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
    name = model or default_model()
    m = get_model(name, gpu)
    if uses_cellpose3(name):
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
