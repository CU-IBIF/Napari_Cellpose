"""Image restoration: point spread functions and deconvolution.

This package has no Qt or napari imports, so it can be used from scripts, the server and
the cluster, and can later become a package of its own (docs/dl-restoration-plan.md,
RQ-DL-07). The Processing step that uses it is `_processing/deconvolution.py`.

    from ibif_napari import _restoration as R
    psf = R.psf.compute((0.2, 0.065, 0.065), R.psf.Optics(na=1.4, immersion=1.515,
                        sample=1.45, emission=520, modality="confocal"))
    sharp = R.deconvolve(volume, psf, method="wiener-butterworth")

`psf` computes model PSFs (widefield, confocal, spinning disk, two-photon) and prepares
measured ones (`beads` averages the beads of an image into one); `richardson_lucy.deconvolve` (also `deconvolve` here) runs Richardson-Lucy with the classic or the
Wiener-Butterworth back projector (Guo et al. 2020), optionally with total variation
regularisation, on the CPU (NumPy) or the GPU (PyTorch), in tiles when the volume is
large.

Deep-learning restoration (milestone D2): `rln` is the Richardson-Lucy Network
(PyTorch), `predict` runs a model on a stack, `training` fits one, `synthetic` makes
training data, `models` reads and lists model files (no PyTorch needed), and `bundled`
is the recipe of the models shipped in `models/`. The modules that need PyTorch are
imported only when used.
"""
from __future__ import annotations

from . import beads, models, psf, synthetic  # noqa: F401
from .richardson_lucy import (  # noqa: F401
    Backend,
    backend,
    back_projector,
    deconvolve,
    gpu_available,
)
