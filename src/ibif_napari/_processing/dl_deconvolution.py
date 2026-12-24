"""Deep-learning deconvolution (RLN) as a Processing step.

Runs a Richardson-Lucy Network (`_restoration/rln.py`) on every Z stack of every channel.
The model is chosen from those installed (`_restoration/models.py`: the bundled ones,
trained on synthetic data, and any in the user's folder). A model is made for one
microscope and voxel size; the step resamples the stack to the model's voxel size and
back (unless told not to) and warns when the voxel size or the channel's emission
wavelength is far from the model's, since the network then sees blur it was not trained
on. Network output is never a measurement in itself: the summary says so, and
measurement shows a warning when the image was restored this way (RQ-DL-05; the plan is
docs/dl-restoration-plan.md, milestone D2).
"""
from __future__ import annotations

import importlib.util

import numpy as np

from .. import _restoration as R
from . import REFRESH, STEPS, register
from .base import Param, StepSpec

KEY = "dl_deconvolution"
NO_MODEL = "(no model installed)"
SPATIAL = "ZYX"
SPACING_TOLERANCE = 0.10  # relative difference from the model's voxel size that is fine
EMISSION_TOLERANCE = 40.0  # nm
WARNING = ("Restored by a neural network: check the result against the raw image before "
           "measuring intensities")


def has_torch():
    return importlib.util.find_spec("torch") is not None


def _model_names():
    names = sorted(R.models.available("RLN"))
    return tuple(names) or (NO_MODEL,)


def _mismatch(model, spacing, emission):
    """Warnings for a stack of `spacing` (ZYX µm) and `emission` (nm or None)."""
    out = []
    for axis, have, want in zip(SPATIAL, spacing, model.spacing):
        if abs(have - want) > SPACING_TOLERANCE * want:
            out.append(f"{axis} voxel {have:g} µm vs the model's {want:g} µm")
    if emission and model.emission and abs(emission - model.emission) > EMISSION_TOLERANCE:
        out.append(f"emission {emission:g} nm vs the model's {model.emission:g} nm")
    return out


def restore_stack(stack, params, progress):
    """The Processing step: returns (stack, records, summary)."""
    if params["model"] == NO_MODEL:
        raise ValueError("no restoration model is installed; see the manual (Deep-learning deconvolution)")
    if not has_torch():
        raise ValueError("deep-learning deconvolution needs PyTorch: pip install torch")
    from .._restoration import predict as Pr

    model = R.models.get(params["model"])
    axes = stack.axes
    if not all(a in axes for a in SPATIAL):
        raise ValueError("deep-learning deconvolution needs a Z stack (Z, Y and X axes)")
    missing = [a for a in SPATIAL if a not in stack.spacing]
    if missing:
        raise ValueError(f"the voxel size along {', '.join(missing)} is not known; the model needs it")
    spacing = tuple(float(stack.spacing[a]) for a in SPATIAL)
    progress(0.0, f"loading {model.name}")
    net = model.network()
    device = Pr.device_for(params["gpu"])
    sha = model.sha256()
    sp_index = [axes.index(a) for a in SPATIAL]
    loops = [i for i, a in enumerate(axes) if a not in SPATIAL]
    order = loops + sp_index
    series = list(np.ndindex(*[stack.shape[i] for i in loops]))
    total = len(series) * len(stack.channels)
    resample = params["resample"] and any(abs(h - w) > SPACING_TOLERANCE * w
                                          for h, w in zip(spacing, model.spacing))
    records, out, notes, done = [], {}, [], 0
    for name, data in stack.channels.items():
        emission = stack.emission.get(name)
        warnings = _mismatch(model, model.spacing if resample else spacing, emission)
        moved = np.transpose(np.asarray(data), order)
        result = np.empty(moved.shape, np.float32)
        for pos in series:
            def tick(f, msg, done=done):
                progress((done + f) / total, f"{name}: {msg}" if msg else name)
            vol = moved[pos].astype(np.float32)
            if resample:
                small = Pr.resample(vol, spacing, model.spacing)
                restored = Pr.restore(net, small, device=device, tile=params["tile"] or None, progress=tick)
                back = Pr.resample(restored, model.spacing, spacing, shape=vol.shape)
                back *= float(restored.sum(dtype=np.float64)) / max(float(back.sum(dtype=np.float64)), 1e-12) \
                    * (np.prod(model.spacing) / np.prod(spacing))
                result[pos] = back
            else:
                result[pos] = Pr.restore(net, vol, device=device, tile=params["tile"] or None, progress=tick)
            done += 1
        out[name] = np.transpose(result, np.argsort(order))
        records.append({"channel": name, "model": model.name, "model sha256": sha[:16],
                        "model voxel (µm)": "x".join(f"{s:g}" for s in model.spacing),
                        "image voxel (µm)": "x".join(f"{s:g}" for s in spacing),
                        "resampled": bool(resample), "emission (nm)": emission,
                        "model emission (nm)": model.emission or None,
                        "warnings": "; ".join(warnings), "run on": device})
        notes += [f"{name}: {w}" for w in warnings]
    progress(1.0, "done")
    summary = f"{model.name} on the {'GPU' if device != 'cpu' else 'CPU'}"
    if resample:
        summary += f", resampled to the model's voxel size ({'x'.join(f'{s:g}' for s in model.spacing)} µm) and back"
    summary += f"; {len(records)} channel{'s' if len(records) > 1 else ''}"
    if notes:
        summary += ". Outside what the model was trained for: " + "; ".join(notes)
    summary += ". " + WARNING
    return stack.with_channels(out), records, summary


def _spec(options):
    default = "RLN 60x oil confocal" if "RLN 60x oil confocal" in options else options[0]
    return StepSpec(
        key=KEY,
        title="Deep-learning deconvolution (RLN)",
        category="Restoration",
        run=restore_stack,
        description=(
            "Sharpens a Z stack with a Richardson–Lucy Network (Li et al. 2022), a small network "
            "that learned the steps of Richardson–Lucy deconvolution: one pass instead of many "
            "iterations, and less noise. Each model is made for one microscope and voxel size; "
            "the bundled ones were trained on synthetic images. Needs PyTorch; runs on the GPU "
            "when there is one. The result is a network's estimate: check it before measuring."),
        params=(
            Param("model", "Model", "choice", default, "Installed models: the microscope, objective "
                  "and voxel size each was trained for are in the manual and the model's card",
                  options=options),
            Param("resample", "Match the model's voxel size", "bool", True, "Resample the stack to "
                  "the model's voxel size and back when they differ by more than 10 %"),
            Param("tile", "Tile size", "int", 0, "0 = automatic (from the memory available); tiles "
                  "are Y × X pixels and overlap", minimum=0, maximum=16384, step=64, unit="px", decimals=0),
            Param("gpu", "Use the GPU", "bool", True, "Run on the GPU when PyTorch finds one"),
        ),
    )


def refresh():
    """Re-register the step when the installed models change."""
    options = _model_names()
    spec = STEPS.get(KEY)
    if spec is None or spec.params[0].options != options:
        register(_spec(options))


STEP = register(_spec(_model_names()))
REFRESH.append(refresh)
