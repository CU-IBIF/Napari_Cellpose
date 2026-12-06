"""StarDist segmentation (Schmidt et al. 2018; Weigert et al. 2020): star-convex objects
(nuclei, and round inclusions such as nucleoli, lipid droplets or vesicles) in 2D and 3D.

An optional install (it needs TensorFlow): ``pip install "ibif-napari[stardist]"``. It runs
in a process of its own (`get_process`), like Cellpose, so Cancel stops it at once and
TensorFlow never shares a process with PyTorch.

Models:

* StarDist's pretrained 2D models (``2D_versatile_fluo`` for fluorescent nuclei, ...);
* ``3D_demo``, StarDist's only pretrained 3D model, trained on synthetic data: a
  demonstration, not for real images;
* a model folder (one with ``config.json``, as StarDist saves after training), 2D or 3D,
  for example your own 3D model or one from the BioImage Model Zoo exported for StarDist.

A Z stack is segmented with a 2D model plane by plane and the planes stitched (objects on
neighbouring planes that overlap enough get one number), or with a 3D model in 3D.
"""
from __future__ import annotations

import json
import os
import threading
from importlib.util import find_spec
from pathlib import Path

import numpy as np

PRETRAINED_2D = ("2D_versatile_fluo", "2D_versatile_he", "2D_paper_dsb2018")
PRETRAINED_3D = ("3D_demo",)
DEFAULT_MODEL = "2D_versatile_fluo"
MODES = ("planes", "3d")
STITCH = 0.3  # IoU joining an object's masks on neighbouring planes (as Cellpose's stitching)
PROCESS_BACKEND = "ibif_napari._stardist"

_models = {}
_lock = threading.Lock()


def available():
    """(True, "") when StarDist and TensorFlow are installed, else (False, why)."""
    missing = [m for m in ("stardist", "tensorflow") if find_spec(m) is None]
    if missing:
        return False, (f"StarDist is not installed ({' and '.join(missing)} missing): "
                       f'pip install "ibif-napari[stardist]"')
    return True, ""


def builtin_models():
    return list(PRETRAINED_2D + PRETRAINED_3D)


def model_dims(name):
    """2 or 3: the dimensions a model segments (from its name, or its folder's config)."""
    if name in PRETRAINED_2D:
        return 2
    if name in PRETRAINED_3D:
        return 3
    config = Path(name) / "config.json"
    if not config.is_file():
        raise ValueError(f"{name!r} is neither a StarDist pretrained model nor a model folder "
                         f"(a folder with config.json)")
    try:
        n_dim = int(json.loads(config.read_text()).get("n_dim", 0))
    except (ValueError, OSError) as e:
        raise ValueError(f"cannot read {config}: {e}") from None
    if n_dim not in (2, 3):
        raise ValueError(f"{config} does not say whether the model is 2D or 3D")
    if not any(Path(name).glob("weights*.h5")):
        raise ValueError(f"{name} has no trained weights (weights_best.h5): train the model first")
    return n_dim


def get_model(name, gpu=False):
    """Load (once) and return a StarDist model: a pretrained name or a model folder."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # TensorFlow's start-up messages
    with _lock:
        if name not in _models:
            from stardist.models import StarDist2D, StarDist3D

            cls = StarDist2D if model_dims(name) == 2 else StarDist3D
            if name in PRETRAINED_2D + PRETRAINED_3D:
                _models[name] = _load_pretrained(cls, name)
            else:
                path = Path(name)
                _models[name] = cls(None, name=path.name, basedir=str(path.parent))
        return _models[name]


def _downloaded_folder(name):
    """The unpacked folder of a downloaded pretrained model (config.json and weights), or
    None. Keras 3.6+ unpacks into '<name>_extracted'; older Keras into '<name>'."""
    root = cache_folder(name)
    if not root.is_dir():
        return None
    for config in sorted(root.rglob("config.json")):
        folder = config.parent
        if any(folder.glob("weights*.h5")):
            return folder
    return None


def _load_pretrained(cls, name):
    """A pretrained model, from its downloaded folder when there is one.

    StarDist (csbdeep) downloads and unpacks the model, then, with Keras 3.6 or later, links
    '<name>' to the unpacked '<name>_extracted' folder. On Windows a link needs
    administrator rights or Developer Mode ("WinError 1314: A required privilege is not held
    by the client"), although the model is already there. So the unpacked folder is used
    directly: before downloading when it is already on the computer, and after the download
    if linking fails."""
    folder = _downloaded_folder(name)
    if folder is None:
        try:
            return cls.from_pretrained(name)
        except OSError:  # e.g. WinError 1314: the link failed, the download did not
            folder = _downloaded_folder(name)
            if folder is None:
                raise
    return cls(None, name=folder.name, basedir=str(folder.parent))


def info():
    """Where StarDist runs (TensorFlow's device) and with which TensorFlow."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            names = [tf.config.experimental.get_device_details(g).get("device_name") or g.name for g in gpus]
        except Exception:
            names = [g.name for g in gpus]
        device = "GPU (" + ", ".join(names) + ")"
    else:
        device = "CPU"
    return {"device": device, "tensorflow": tf.__version__}


def _normalize(image):
    """Percentile normalisation (1-99.8 %), as StarDist's models were trained with."""
    image = np.asarray(image, np.float32)
    lo, hi = np.percentile(image, (1.0, 99.8))
    return (image - lo) / (hi - lo + 1e-20)


def _predict(model, image, prob_thresh, nms_thresh, scale):
    kwargs = {"show_tile_progress": False}
    if prob_thresh:
        kwargs["prob_thresh"] = float(prob_thresh)
    if nms_thresh:
        kwargs["nms_thresh"] = float(nms_thresh)
    if scale and scale != 1:
        kwargs["scale"] = scale
    guess = getattr(model, "_guess_n_tiles", None)  # large images in tiles, to fit in memory
    if guess is not None:
        try:
            kwargs["n_tiles"] = guess(image)
        except Exception:  # an older StarDist: let it decide
            pass
    labels, _ = model.predict_instances(image, **kwargs)
    return np.asarray(labels)


def segment(image, nuclei=None, *, model=DEFAULT_MODEL, gpu=False, mode="planes", prob_thresh=0.0,
            nms_thresh=0.0, scale=1.0, stitch_threshold=STITCH, min_size=0, anisotropy=None, **_):
    """Labels (uint32) of a 2D (Y, X) or 3D (Z, Y, X) image. A stack is segmented with a 2D
    model plane by plane and stitched (`mode` "planes"), or with a 3D model ("3d").
    `prob_thresh` and `nms_thresh` of 0 use the model's own (optimised) values; `scale`
    resizes the image first (above 1 for objects smaller than those the model was trained
    on). `anisotropy` (Z step / pixel size) is applied to a 3D model as a scale in Z.
    `nuclei` is ignored (StarDist uses one channel)."""
    image = np.asarray(image)
    if image.ndim not in (2, 3):
        raise ValueError(f"expected a 2D or 3D image, got shape {image.shape}")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    m = get_model(model, gpu)
    dims = model_dims(model)
    norm = _normalize(image)
    if image.ndim == 2:
        if dims != 2:
            raise ValueError(f"{model} is a 3D model; this image is 2D: choose a 2D model")
        labels = _predict(m, norm, prob_thresh, nms_thresh, scale)
    elif mode == "3d":
        if dims != 3:
            raise ValueError(f"{model} is a 2D model: choose a 3D model for true 3D, or segment "
                             f"plane by plane")
        z_scale = (scale or 1.0) * (anisotropy or 1.0) / _trained_anisotropy(m)
        per_axis = (z_scale, scale or 1.0, scale or 1.0)
        labels = _predict(m, norm, prob_thresh, nms_thresh, per_axis if any(s != 1 for s in per_axis) else None)
    else:
        if dims != 2:
            raise ValueError(f"{model} is a 3D model: choose True 3D, or a 2D model per plane")
        from ._classic import _stitch

        labels = np.zeros(image.shape, np.uint32)
        top = 0
        for z, plane in enumerate(norm):
            found = _predict(m, plane, prob_thresh, nms_thresh, scale).astype(np.uint32)
            if found.any():
                found = np.where(found > 0, found + top, 0).astype(np.uint32)
                if z and stitch_threshold > 0:
                    found = _stitch(labels[z - 1], found, stitch_threshold)
                top = max(top, int(found.max()))
            labels[z] = found
    labels = np.asarray(labels).astype(np.uint32)
    if min_size and labels.any():
        sizes = np.bincount(labels.ravel())
        small = sizes < int(min_size)
        small[0] = False
        labels[small[labels]] = 0
    from skimage.segmentation import relabel_sequential

    return relabel_sequential(labels)[0].astype(np.uint32)


def _trained_anisotropy(model):
    """The Z / XY voxel ratio a 3D model was trained on (1 when it does not say)."""
    a = getattr(getattr(model, "config", None), "anisotropy", None)
    try:
        return float(a[0]) / float(a[-1]) if a else 1.0
    except (TypeError, ValueError, ZeroDivisionError, IndexError):
        return 1.0


RELEASES = "https://github.com/stardist/stardist-models/releases/download/v0.1/"


def model_url(name):
    """Where StarDist downloads a pretrained model from (a zip of its model folder)."""
    return f"{RELEASES}python_{name}.zip"


def cache_folder(name):
    """Where a downloaded pretrained model is kept: Keras's cache (KERAS_HOME, by default
    ~/.keras), under models/StarDist2D/<name> or models/StarDist3D/<name>."""
    home = Path(os.environ.get("KERAS_HOME") or Path.home() / ".keras")
    return home / "models" / ("StarDist3D" if name in PRETRAINED_3D else "StarDist2D") / name


def is_downloaded(name=DEFAULT_MODEL):
    """Whether a pretrained model is already in the cache (so using it needs no internet)."""
    return _downloaded_folder(name) is not None


def download(names=None, report=print):
    """Download pretrained models (by default 2D_versatile_fluo) so they are ready offline;
    returns the names that failed. `names` may include "all"."""
    names = list(names or [DEFAULT_MODEL])
    if "all" in names:
        names = builtin_models()
    failed = []
    for name in names:
        if name not in PRETRAINED_2D + PRETRAINED_3D:
            report(f"{name}: not a pretrained StarDist model ({', '.join(builtin_models())})")
            failed.append(name)
            continue
        report(f"Downloading StarDist model {name} from {model_url(name)} …")
        try:
            get_model(name)
        except Exception as e:  # no internet, a proxy, a firewall
            report(f"  failed: {e}")
            failed.append(name)
            continue
        report(f"  ready, in {cache_folder(name)}")
    return failed


_process = None


def get_process():
    """The StarDist process (started on first use), with the Cellpose process's API."""
    global _process
    if _process is None:
        from ._process import CellposeProcess

        _process = CellposeProcess(backend=PROCESS_BACKEND, label="StarDist")
    return _process


__all__ = ["available", "builtin_models", "get_model", "segment", "get_process", "model_dims", "MODES"]
