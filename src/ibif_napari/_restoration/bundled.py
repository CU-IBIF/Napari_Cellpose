"""The recipe for the bundled RLN models, and how they are scored.

The bundled models are trained on synthetic data only (`synthetic.Generator`), for the
objectives and microscopes of milestone D1 at the voxel sizes these are usually used
with (Nyquist or close to it; a 6.5 µm camera pixel for the spinning disks). They are
a starting point: a model trained on your own data (milestone D3) will do better.

Rebuild them (about 30 min each on 4 CPU cores, a minute or two on a GPU) with

    python -m ibif_napari._restoration.bundled            # all
    python -m ibif_napari._restoration.bundled "RLN 60x oil confocal"

`score` compares a model with Richardson-Lucy on synthetic volumes it was not trained
on, with structures it never saw (`synthetic.HELD_OUT`); the scores go in the card and
VV-DL-01 checks them.
"""
from __future__ import annotations

import sys
import time

import numpy as np

from . import models as M
from . import psf as P
from . import synthetic as S

SAMPLE_INDEX = 1.45
EMISSION = 520.0
SPECS = {
    "RLN 60x oil confocal": dict(objective="60× / 1.4 oil", modality="confocal", spacing=(0.25, 0.08, 0.08)),
    "RLN 60x oil spinning disk": dict(objective="60× / 1.4 oil", modality="spinning disk",
                                      spacing=(0.3, 0.108, 0.108)),
    "RLN 20x air confocal": dict(objective="20× / 0.75 air", modality="confocal", spacing=(0.8, 0.2, 0.2)),
    "RLN 20x air spinning disk": dict(objective="20× / 0.75 air", modality="spinning disk",
                                      spacing=(1.0, 0.325, 0.325)),
}
TRAINING = dict(steps=2400, crop=(32, 64, 64), pool=48, pool_shape=(40, 96, 96), seed=1)


def optics(spec, emission=EMISSION):
    kw = dict(modality=spec["modality"], emission=emission, sample=SAMPLE_INDEX)
    if spec["modality"] == "spinning disk":
        kw.update(disk_pinhole_um=P.DISK_PINHOLE_UM,
                  crosstalk=P.disk_crosstalk(P.DISK_PINHOLE_UM, P.DISK_PITCH_UM))
    return P.optics_for(spec["objective"], **kw)


def generator(spec):
    return S.Generator(tuple(spec["spacing"]), optics(spec))


def card(name, spec, gen, history, seconds, config):
    o = gen.optics
    return {
        "name": name,
        "version": 1,
        "architecture": {"name": "RLN", "config": config},
        "microscope": {"objective": spec["objective"], "na": o.na, "immersion": o.immersion,
                       "sample_index": o.sample, "modality": o.modality,
                       "pinhole_au": round(o.pinhole, 3), "crosstalk": round(o.crosstalk, 4),
                       "emission_nm": o.emission, "voxel_size_um": list(spec["spacing"])},
        "noise": {"peak_photons": list(gen.photons), "background_photons": list(gen.background),
                  "read_noise_e": list(gen.read_noise)},
        "normalisation": {"input_percentiles": [0.2, 99.8]},
        "training": {"data": "synthetic", "structures": list(gen.structures),
                     "target": f"phantom blurred to {gen.sharpen:g} × the PSF's width",
                     "steps": TRAINING["steps"], "crop": list(TRAINING["crop"]), "seed": TRAINING["seed"],
                     "seconds": round(seconds), "final_loss": round(history[-1][1], 4) if history else None},
        "licence": "BSD-3-Clause (this repository); network after the MIT-licensed RLN-package",
    }


# ---- scoring ---------------------------------------------------------------------------------


def _affine(pred, target):
    """`pred` scaled and offset to fit `target` best (least squares): scores then measure
    shape, not brightness."""
    p, t = pred.ravel().astype(np.float64), target.ravel().astype(np.float64)
    a = np.vstack([p, np.ones_like(p)]).T
    (k, c), *_ = np.linalg.lstsq(a, t, rcond=None)
    return (k * pred + c).astype(np.float32)


def metrics(pred, target):
    from skimage.metrics import structural_similarity
    fitted = _affine(pred, target)
    rng = float(target.max() - target.min()) or 1.0
    mse = float(np.mean((fitted - target) ** 2))
    psnr = 10 * np.log10(rng ** 2 / max(mse, 1e-12))
    ssim = structural_similarity(fitted, target, data_range=rng)
    return {"psnr": round(float(psnr), 2), "ssim": round(float(ssim), 4)}


def score(model, gen, n=4, shape=(32, 96, 96), seed=1000, structures=S.HELD_OUT, photons=None,
          device="cpu"):
    """Mean PSNR / SSIM against the target for the raw image, Richardson-Lucy (20
    iterations) and the model, on `n` fresh volumes. Returns {method: {psnr, ssim}}."""
    from . import richardson_lucy as RL
    from .predict import restore
    rng = np.random.default_rng(seed)
    out = {"raw": [], "richardson-lucy": [], "model": []}
    flux = []
    be = RL.backend(gpu=False)
    for _ in range(n):
        raw, target = gen.pair(shape, rng, structures=structures, photons=photons)
        out["raw"].append(metrics(raw, target))
        bg = float(np.percentile(raw, 1))
        dec = RL.deconvolve(raw, gen.psf, "richardson-lucy", 20, background=bg, be=be)
        out["richardson-lucy"].append(metrics(dec, target))
        restored = restore(model, raw, device=device)
        out["model"].append(metrics(restored, target))
        flux.append(float(restored.sum(dtype=np.float64) / max(float(target.sum(dtype=np.float64)), 1e-9)))
    scores = {k: {m: round(float(np.mean([s[m] for s in v])), 4) for m in ("psnr", "ssim")}
              for k, v in out.items()}
    scores["model"]["flux"] = [round(f, 3) for f in flux]  # model's total light / the objects'
    return scores


def build(name, folder=None, device=None, progress=print):
    """Train the bundled model `name` and save it (to the bundled folder by default)."""
    import torch

    from . import rln
    from . import training as T
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    spec = SPECS[name]
    gen = generator(spec)
    t0 = time.time()
    data = T.pool(gen, TRAINING["pool"], TRAINING["pool_shape"], seed=TRAINING["seed"])
    model, history = T.train(data, steps=TRAINING["steps"], crop=TRAINING["crop"], seed=TRAINING["seed"],
                             device=device, progress=lambda f, m: progress(f"{name}: {m}"), log_every=100)
    seconds = time.time() - t0
    model = model.cpu()
    from .predict import calibrate
    model.gain = calibrate(model, gen)
    c = card(name, spec, gen, history, seconds, model.config)
    c["normalisation"]["gain"] = model.gain
    c["validation"] = {
        "held_out": score(model, gen),
        "training_structures": score(model, gen, structures=S.STRUCTURES, seed=2000),
        "note": "PSNR (dB) and SSIM against the target, after a least-squares gain and offset; "
                "4 synthetic volumes of 32 x 96 x 96; Richardson-Lucy: 20 iterations",
    }
    path = M.save((folder or M.BUNDLED) / (name.replace(" ", "_") + M.SUFFIX), rln.state_arrays(model), c)
    progress(f"{name}: saved {path} ({seconds / 60:.0f} min); {c['validation']['held_out']}")
    return path


def main(argv=None):
    import torch
    torch.set_num_threads(max(1, torch.get_num_threads()))
    names = (argv if argv is not None else sys.argv[1:]) or list(SPECS)
    for name in names:
        build(name)


if __name__ == "__main__":
    main()
