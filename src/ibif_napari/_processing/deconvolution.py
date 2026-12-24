"""Deconvolution (Richardson-Lucy) as a Processing step.

Builds the PSF of each channel from the objective, the microscope (confocal, spinning
disk, widefield, two-photon), the channel's emission wavelength (from the file, or set
here) and the voxel size, then deconvolves every time point and position of every
channel with `_restoration.deconvolve`. The PSF and the algorithm are described in
`_restoration/psf.py` and `_restoration/richardson_lucy.py`; the plan is
docs/dl-restoration-plan.md (milestone D1).
"""
from __future__ import annotations

import numpy as np

from .. import _restoration as R
from . import register
from .base import Param, StepSpec

CUSTOM = "Custom (NA and immersion below)"
OBJECTIVES = tuple(R.psf.OBJECTIVES) + (CUSTOM,)
MODALITIES = {"Confocal (point scanning)": "confocal", "Spinning disk": "spinning disk",
              "Widefield": "widefield", "Two-photon": "two-photon"}
METHODS = {"Richardson–Lucy": "richardson-lucy", "Wiener–Butterworth (fast)": "wiener-butterworth"}
SPATIAL = "ZYX"
EVERY = "*"  # a measured PSF for every channel


def optics_of(params, emission_nm):
    """The `Optics` these settings describe for one channel, and the objective's
    magnification (for the spinning disk's pinhole)."""
    if params["objective"] == CUSTOM:
        na, immersion, mag = params["na"], params["immersion"], params["magnification"]
    else:
        spec = R.psf.OBJECTIVES[params["objective"]]
        na, immersion, mag = spec["na"], spec["immersion"], spec["magnification"]
    modality = MODALITIES[params["modality"]]
    pinhole, crosstalk = params["pinhole"], 0.0
    if modality == "spinning disk":
        pinhole = R.psf.disk_pinhole_au(params["disk_pinhole"], mag, emission_nm, na)
        crosstalk = R.psf.disk_crosstalk(params["disk_pinhole"], params["disk_pitch"])
    return R.psf.Optics(na=na, immersion=immersion, sample=params["sample_index"], emission=emission_nm,
                        excitation=params["excitation"], modality=modality, pinhole=pinhole,
                        crosstalk=crosstalk, depth=params["depth"])


def _emission(stack, name, params):
    if params["wavelength"] > 0:
        return float(params["wavelength"])
    nm = stack.emission.get(name)
    if not nm:
        raise ValueError(f"the file does not give the emission wavelength of {name}; set Emission "
                         f"wavelength in the step's settings")
    return float(nm)


def measured_name(given, channel):
    """The entry of the measured PSFs that belongs to `channel`: its own name, the only one
    ending in the same word ("beads GFP" for "cells GFP"), or the one for every channel;
    None when there is none (its PSF is then computed)."""
    from .illumination import match_field

    named = {k: v for k, v in given.items() if k != EVERY}
    if named:
        try:
            return match_field(named, channel)
        except ValueError:
            pass
    return EVERY if EVERY in given else None


def _measured(entry, spacing, shape):
    """A measured PSF on the image's voxels, no larger than the image."""
    h, own = R.beads.unpack(entry)
    if h.ndim < len(spacing):
        raise ValueError("the measured PSF is a single plane; a Z stack needs a Z stack of beads")
    if h.ndim > len(spacing):  # a plane is deconvolved with the PSF in focus
        h, own = h[h.shape[0] // 2], own[1:]
    out = R.psf.measured(h, own, target_spacing=spacing)
    fits = tuple(min(n, m if m % 2 else m - 1) for n, m in zip(out.shape, shape))
    if fits != out.shape:
        out = R.psf._crop_or_pad(out, fits)
        out = out / out.sum()
    return out


def deconvolve_stack(stack, params, progress):
    """The Processing step: returns (stack, records, summary)."""
    axes = stack.axes
    spatial = [a for a in axes if a in SPATIAL]
    if "Y" not in spatial or "X" not in spatial:
        raise ValueError("deconvolution needs Y and X axes")
    missing = [a for a in spatial if a not in stack.spacing]
    if missing:
        raise ValueError(f"the voxel size along {', '.join(missing)} is not known; deconvolution needs it")
    spacing = tuple(float(stack.spacing[a]) for a in spatial)
    sp_index = [axes.index(a) for a in spatial]
    loops = [i for i, a in enumerate(axes) if a not in SPATIAL]
    method = METHODS[params["method"]]
    be = R.backend(gpu=params["gpu"])
    shape = tuple(stack.shape[i] for i in sp_index)
    series = list(np.ndindex(*[stack.shape[i] for i in loops]))
    total = len(series) * len(stack.channels)
    psfs, records, out = {}, [], {}
    given = params["measured_psf"] or {}
    from_beads = {name: measured_name(given, name) for name in stack.channels} if given else {}
    if given and not any(from_beads.values()):
        raise ValueError(f"the measured PSF is for {', '.join(given)}, none of the channels chosen; clear it to "
                         f"compute the PSF")
    done = 0
    for name, data in stack.channels.items():
        o, beads = None, from_beads.get(name)
        if beads:
            nm = stack.emission.get(name)
            h = _measured(given[beads], spacing, shape)
        else:
            nm = _emission(stack, name, params)
            o = optics_of(params, nm)
            if o not in psfs:
                progress(done / total, f"computing the PSF of {name}")
                psfs[o] = R.psf.compute(spacing, o, max_shape=shape)
            h = psfs[o]
        data = np.asarray(data)
        # The spatial axes last, in Z Y X order, for the deconvolution.
        order = loops + sp_index
        moved = np.transpose(data, order)
        result = np.empty(moved.shape, np.float32)
        for pos in series:
            def tick(f, msg, done=done):
                progress((done + f) / total, f"{name}: {msg}" + (f" ({series.index(pos) + 1} of {len(series)})"
                                                                 if len(series) > 1 else ""))
            result[pos] = R.deconvolve(moved[pos], h, method, params["iterations"] or None,
                                       tv=params["regularization"], background=params["background"],
                                       spacing=spacing, be=be, tile=params["tile"] or None, progress=tick)
            done += 1
        out[name] = np.transpose(result, np.argsort(order))
        widths = R.psf.fwhm(h, spacing)
        if beads:
            optics = {"PSF": f"measured from {given[beads].get('source', 'beads')}",
                      "beads averaged": given[beads].get("beads")}
        else:
            optics = {"excitation (nm)": o.excitation_nm, "modality": o.modality, "NA": o.na,
                      "immersion index": o.immersion, "sample index": o.sample, "depth (µm)": o.depth,
                      "pinhole (AU)": round(o.pinhole, 3) if o.modality in ("confocal", "spinning disk") else None,
                      "crosstalk": round(o.crosstalk, 4) if o.modality == "spinning disk" else None}
            if given:
                optics["PSF"] = "computed"
        row = {"channel": name, "emission (nm)": nm, **optics,
               "PSF size (voxels)": "x".join(map(str, h.shape)),
               "PSF FWHM lateral (µm)": round(float(widths[-1]), 4),
               "method": method,
               "iterations": int(params["iterations"] or R.richardson_lucy.DEFAULT_ITERATIONS[method]),
               "run on": be.label}
        if len(spatial) == 3:
            row["PSF FWHM axial (µm)"] = round(float(widths[0]), 4)
        records.append(row)
    progress(1.0, "done")
    first = records[0]
    summary = (f"{params['method']}, {first['iterations']} iterations on the {be.label}; "
               f"{len(records)} channel{'s' if len(records) > 1 else ''}; PSF FWHM "
               + "; ".join(f"{r['channel']} {'(' + r['PSF'] + ') ' if 'PSF' in r else ''}{r['PSF FWHM lateral (µm)']:.3f} µm lateral"
                           + (f", {r['PSF FWHM axial (µm)']:.3f} µm axial" if "PSF FWHM axial (µm)" in r else "")
                           for r in records))
    if all(abs(stack.spacing.get(a, 0) - 1.0) < 1e-9 for a in "YX"):
        summary += ". The pixel size is 1 µm: check it is the real one, the PSF depends on it"
    return stack.with_channels(out), records, summary


STEP = register(StepSpec(
    key="deconvolution",
    title="Deconvolution (Richardson–Lucy)",
    category="Restoration",
    run=deconvolve_stack,
    description=(
        "Undoes the blur of the microscope with a point spread function computed from the "
        "objective, the microscope type, each channel's emission wavelength and the voxel size, or "
        "measured from beads. "
        "Richardson–Lucy is the standard method; Wiener–Butterworth (Guo et al. 2020) reaches the "
        "same sharpness in fewer iterations. Runs on the GPU when PyTorch finds one. Intensities "
        "are kept in total, but the result is sharper and noisier: check it before measuring."),
    params=(
        Param("objective", "Objective", "choice", OBJECTIVES[0], "Its NA and immersion are used; "
              "Custom uses the fields below", options=OBJECTIVES),
        Param("modality", "Microscope", "choice", "Confocal (point scanning)", options=tuple(MODALITIES)),
        Param("wavelength", "Emission wavelength", "float", 0.0, "0 = from the file, per channel",
              minimum=0.0, maximum=1100.0, step=5.0, unit="nm", decimals=0),
        Param("excitation", "Excitation wavelength", "float", 0.0, "0 = automatic: 30 nm below the "
              "emission (two-photon: 920 nm)", minimum=0.0, maximum=1400.0, step=5.0, unit="nm", decimals=0),
        Param("pinhole", "Pinhole", "float", 1.0, "Confocal: pinhole diameter in Airy units",
              minimum=0.0, maximum=10.0, step=0.1, unit="AU"),
        Param("disk_pinhole", "Disk pinhole", "float", R.psf.DISK_PINHOLE_UM, "Spinning disk: "
              "pinhole diameter on the disk (Yokogawa CSU: 50 µm)", minimum=1.0, maximum=200.0,
              step=1.0, unit="µm", decimals=0),
        Param("disk_pitch", "Disk pinhole spacing", "float", R.psf.DISK_PITCH_UM, "Spinning disk: "
              "distance between pinholes (CSU-X1: 253 µm); check your disk", minimum=10.0,
              maximum=2000.0, step=1.0, unit="µm", decimals=0),
        Param("sample_index", "Sample refractive index", "float", 1.45, "Medium the sample is in: "
              "water / live cells 1.33, glycerol 1.47, hardening mountants about 1.45-1.52",
              minimum=1.0, maximum=1.6, step=0.005, decimals=3),
        Param("depth", "Depth below coverslip", "float", 0.0, "Where the stack is, for the "
              "aberration of a refractive-index mismatch (0 = at the coverslip)", minimum=0.0,
              maximum=2000.0, step=1.0, unit="µm", decimals=1),
        Param("na", "Numerical aperture", "float", 1.4, "Custom objective only",
              minimum=0.1, maximum=1.7, step=0.05),
        Param("immersion", "Immersion refractive index", "float", 1.515, "Custom objective only",
              minimum=1.0, maximum=1.6, step=0.005, decimals=3),
        Param("magnification", "Magnification", "float", 60.0, "Custom objective only (spinning "
              "disk: include any relay lens)", minimum=1.0, maximum=200.0, step=1.0, decimals=1),
        Param("measured_psf", "Measured PSF", "mapping", {}, "A PSF from an image of beads, instead of the "
              "computed one (chosen under Measured PSF below); the optics above are then not used",
              unset="None: computed from the settings above"),
        Param("method", "Method", "choice", "Richardson–Lucy", options=tuple(METHODS)),
        Param("iterations", "Iterations", "int", 0, "0 = automatic: 20 (Richardson–Lucy) or 2 "
              "(Wiener–Butterworth). More = sharper but noisier", minimum=0, maximum=500, step=1, decimals=0),
        Param("regularization", "Regularization (TV)", "float", 0.0, "Total variation: keeps noise "
              "from turning into speckle; 0.001-0.005 for noisy images", minimum=0.0, maximum=0.1,
              step=0.001, decimals=4),
        Param("background", "Background", "float", 0.0, "Camera offset taken off first (counts)",
              minimum=0.0, maximum=65535.0, step=1.0, decimals=1),
        Param("tile", "Tile size", "int", 0, "0 = automatic (from the memory available); tiles "
              "are Y × X pixels and overlap", minimum=0, maximum=16384, step=64, unit="px", decimals=0),
        Param("gpu", "Use the GPU", "bool", True, "Run on the GPU when PyTorch finds one"),
    ),
))
