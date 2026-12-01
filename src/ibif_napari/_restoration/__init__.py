"""Image restoration: point spread functions and deconvolution.

This package has no Qt or napari imports, so it can be used from scripts, the server and
the cluster, and can later become a package of its own (docs/dl-restoration-plan.md,
RQ-DL-07). The Processing step that uses it is `_processing/deconvolution.py`.

    from ibif_napari import _restoration as R
    psf = R.psf.compute((0.2, 0.065, 0.065), R.psf.Optics(na=1.4, immersion=1.515,
                        sample=1.45, emission=520, modality="confocal"))
    sharp = R.deconvolve(volume, psf, method="wiener-butterworth")

`psf` computes model PSFs (widefield, confocal, spinning disk, two-photon) and prepares
measured ones; `richardson_lucy.deconvolve` (also `deconvolve` here) runs Richardson-Lucy with the classic or the
Wiener-Butterworth back projector (Guo et al. 2020), optionally with total variation
regularisation, on the CPU (NumPy) or the GPU (PyTorch), in tiles when the volume is
large.
"""
from __future__ import annotations

from . import psf  # noqa: F401
from .richardson_lucy import (  # noqa: F401
    Backend,
    backend,
    back_projector,
    deconvolve,
    gpu_available,
)
