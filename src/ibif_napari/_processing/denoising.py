"""Noise2Void denoising as a Processing step.

Trains a small network on the noisy images themselves, with no clean images
(`_restoration/n2v.py`), one network per channel, and gives each image without its
pixel-to-pixel noise. In 3D the network also uses the planes above and below. A trained
network can be saved on this computer and used on other images of the same kind, taken with
the same settings.

As with every network's output, measurement warns (RQ-DL-05): the averages of objects stay
close to the raw image's, but details are the network's estimate.
"""
from __future__ import annotations

import re

import numpy as np

from .. import _restoration as R
from . import REFRESH, STEPS, register
from .base import Param, StepSpec
from .dl_deconvolution import has_torch

KEY = "n2v_denoising"
TITLE = "Denoising (Noise2Void)"
TRAIN = "train on these images"
PLANES, STACKS = "2D (plane by plane)", "3D (uses neighbouring planes)"
MAX_TRAIN = {2: 64, 3: 8}  # planes / stacks read for training
MAX_TRAIN_PX = 1024  # a side: larger images train on their middle
WARNING = ("Restored by a neural network: check the result against the raw image before "
           "measuring intensities")


def _names():
    return (TRAIN, *sorted(R.models.available("N2V")))


def model_file(name):
    """Where a network called `name` is saved, or ValueError for a name that is no file name."""
    name = name.strip()
    if not re.fullmatch(r"[\w][\w .\-]{0,79}", name) or name.endswith("."):
        raise ValueError(f"'{name}' cannot be a model name: use letters, numbers, spaces, - and _")
    return R.models.user_folder() / (name.replace(" ", "_") + R.models.SUFFIX)


def _middle(a):
    cut = []
    for n in a.shape[-2:]:
        start = max(0, (n - MAX_TRAIN_PX) // 2)
        cut.append(slice(start, start + min(n, MAX_TRAIN_PX)))
    return a[(..., *cut)]


def _card(name, channel, model, history, spacing, steps, n_images):
    return {
        "name": name,
        "architecture": {"name": "N2V", "config": model.config},
        "microscope": {"voxel_size_um": [float(spacing.get(a) or 1.0) for a in "ZYX"], "channel": channel},
        "normalisation": {"mean_sd": list(model.scale)},
        "training": {"data": "the noisy images themselves", "images": n_images, "steps": steps,
                     "final_loss": round(history[-1][1], 5)},
        "credit": "Noise2Void: Krull A. et al., CVPR 2019; Noise2Void2: Hoeck E. et al., ECCV Workshops 2022",
    }


def denoise_stack(stack, params, progress):
    """The Processing step: returns (stack, records, summary)."""
    if not has_torch():
        raise ValueError("Noise2Void denoising needs PyTorch: pip install torch")
    from .._restoration import n2v
    from .._restoration.predict import device_for

    axes = stack.axes
    if "Y" not in axes or "X" not in axes:
        raise ValueError("Noise2Void denoising needs images with Y and X axes")
    progress = progress or (lambda f, m="": None)
    trained = params["model"] == TRAIN
    model = None
    if not trained:
        model = R.models.get(params["model"]).network()
    dims = model.dims if model is not None else (3 if params["mode"] == STACKS else 2)
    if dims == 3 and "Z" not in axes:
        raise ValueError(f"3D denoising needs a Z stack; choose {PLANES}")
    if dims == 3 and stack.shape[axes.index("Z")] < n2v.MIN_PLANES:
        raise ValueError(f"3D denoising needs at least {n2v.MIN_PLANES} planes; choose {PLANES}")
    save_as = params["save_as"].strip() if trained else ""
    targets = {}
    if save_as:  # before training, so a bad name does not cost a training run
        for channel in stack.channels:
            plain = re.sub(r"[^\w.-]+", " ", channel).strip()
            label = save_as if len(stack.channels) == 1 else f"{save_as} {plain}"
            path = model_file(label)
            if label in R.models.available() or path.exists() or path in [p for _, p in targets.values()]:
                raise ValueError(f"there is already a model called {label}; choose another name")
            targets[channel] = (label, path)
    device = device_for(params["gpu"])
    inner = [axes.index(a) for a in ("ZYX" if dims == 3 else "YX")]
    loops = [i for i in range(len(axes)) if i not in inner]
    order = loops + inner
    share = 0.8 if trained else 0.0  # of the time, for training
    out, records = {}, []
    for c, (channel, data) in enumerate(stack.channels.items()):
        def tell(f, m, c=c, channel=channel):
            progress((c + f) / len(stack.channels), f"{channel}: {m}")

        moved = np.transpose(np.asarray(data), order)
        items = list(np.ndindex(*moved.shape[:len(loops)]))
        row = {"channel": channel, "network": params["model"] if model is not None else "trained on this channel",
               "mode": f"{dims}D", "run on": device}
        net = model
        if trained:
            pick = np.unique(np.linspace(0, len(items) - 1, min(len(items), MAX_TRAIN[dims])).astype(int))
            images = [_middle(moved[items[k]]).astype(np.float32) for k in pick]
            net, history = n2v.train(images, dims, params["steps"], device=device,
                                     progress=lambda f, m: tell(share * f, m))
            row.update({"images trained on": len(images), "training steps": params["steps"],
                        "final loss": round(history[-1][1], 5)})
            if save_as:
                label, path = targets[channel]
                R.models.save(path, n2v.state_arrays(net),
                              _card(label, channel, net, history, stack.spacing, params["steps"], len(images)))
                row["saved as"] = label
        result = np.empty(moved.shape, np.float32)
        for n, pos in enumerate(items):
            result[pos] = n2v.predict(net, moved[pos], device=device, progress=lambda f, n=n: tell(
                share + (1 - share) * (n + f) / len(items), f"denoising {n + 1} of {len(items)}"))
        out[channel] = np.transpose(result, np.argsort(order))
        records.append(row)
    progress(1.0, "done")
    how = "a network trained on each channel" if trained else f"the network {params['model']}"
    summary = f"{how}, {dims}D, on the {'GPU' if device != 'cpu' else 'CPU'}"
    if targets:
        summary += f"; saved as {', '.join(label for label, _ in targets.values())}"
    return stack.with_channels(out), records, f"{summary}. {WARNING}"


def _spec():
    return StepSpec(
        key=KEY,
        title=TITLE,
        category="Restoration",
        run=denoise_stack,
        here_only=("save_as",),
        description=(
            "Removes noise with a small network trained on the noisy images themselves (Noise2Void, Krull "
            "et al. 2019), so it needs no clean images and suits any structure. It removes noise that "
            "differs from pixel to pixel; stripes and camera patterns stay. Put it before steps that "
            "move, smooth or deconvolve the image. Training takes a few minutes per channel on a CPU, "
            "much less on a GPU. The result is a network's estimate: segment it, measure the raw image."),
        params=(
            Param("model", "Network", "choice", TRAIN, "Train a new network on these images, or use one "
                  "saved before (for images taken with the same settings)", options=_names()),
            Param("mode", "Mode", "choice", PLANES, "For training: 3D uses the planes above and below too, "
                  "which helps when planes are close together; it is slower", options=(PLANES, STACKS)),
            Param("steps", "Training steps", "int", 400, "More steps can recover finer detail and take "
                  "longer", minimum=50, maximum=20000, step=50),
            Param("save_as", "Save the network as", "text", "", "A name, to use the network again on other "
                  "images (kept on this computer); empty: do not keep it"),
            Param("gpu", "Use the GPU", "bool", True, "Run on the GPU when PyTorch finds one"),
        ),
    )


def _refresh():
    """Offer the networks saved now."""
    spec = STEPS.get(KEY)
    if spec is None or spec.params[0].options != _names():
        register(_spec())


STEP = register(_spec())
REFRESH.append(_refresh)
