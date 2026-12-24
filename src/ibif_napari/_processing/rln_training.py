"""Training a Richardson-Lucy Network for your own microscope.

The bundled models are made for a few objectives and voxel sizes. `train_model` makes one
for others from a *recipe*: the microscope and voxel size (or a PSF measured from beads), the
light the images have, and how long to train. The training images are synthetic, drawn and
blurred with that PSF (`_restoration/synthetic.py`), so no data are needed. Volumes of your
own can be added: their targets are their Richardson-Lucy deconvolutions, which teaches the
network what your samples look like, not how to beat Richardson-Lucy on them.

Every model is scored on synthetic structures it never saw, next to Richardson-Lucy, and the
scores go in its card. It runs here, on a server or cluster job (`encode_request`,
`run_payload`), or from the command line (`ibif-napari-train-restoration`), all the same way.
"""
from __future__ import annotations

import io
import json
import time

import numpy as np

from .. import _restoration as R
from .base import Cancelled, Param  # noqa: F401
from .deconvolution import STEP as DECONVOLUTION
from .deconvolution import optics_of
from .denoising import model_file

OP = "train_rln"
POOL, POOL_SHAPE, CROP = 48, (40, 96, 96), (32, 64, 64)
MAX_VOLUMES = 24  # of your own
SCORED = 4
_OPTICS = ("objective", "modality", "wavelength", "excitation", "pinhole", "disk_pinhole", "disk_pitch",
           "sample_index", "depth", "na", "immersion", "magnification")

PARAMS = (
    Param("name", "Model name", "text", "", "What it is called in the Deep-learning deconvolution step"),
    Param("voxel_z", "Z step", "float", 0.25, "Distance between planes of the images it is for",
          minimum=0.02, maximum=10.0, step=0.05, unit="µm", decimals=3),
    Param("voxel_xy", "Pixel size", "float", 0.08, "Pixel size of the images it is for",
          minimum=0.01, maximum=5.0, step=0.01, unit="µm", decimals=4),
    *(p for p in DECONVOLUTION.params if p.name in _OPTICS),
    Param("measured_psf", "Measured PSF", "mapping", {}, "A PSF from beads, instead of the computed one",
          unset="None: computed from the settings above"),
    Param("photons_min", "Dimmest objects", "float", 20.0, "Photons at the peak of the dimmest images",
          minimum=1.0, maximum=1e5, step=5.0, unit="photons", decimals=0),
    Param("photons_max", "Brightest objects", "float", 500.0, "Photons at the peak of the brightest images",
          minimum=2.0, maximum=1e6, step=50.0, unit="photons", decimals=0),
    Param("steps", "Training steps", "int", 2400, "About 25 minutes on four CPU cores, a few on a GPU",
          minimum=20, maximum=50000, step=100),
    Param("seed", "Random seed", "int", 1, "The same seed gives the same model on a CPU",
          minimum=0, maximum=2**31 - 1),
)


def check_recipe(recipe):
    """The recipe with its defaults filled in, or ValueError naming what does not fit."""
    if not isinstance(recipe, dict):
        raise ValueError("a recipe must be a set of settings")
    known = {p.name: p for p in PARAMS}
    unknown = sorted(set(recipe) - set(known))
    if unknown:
        raise ValueError(f"unknown setting(s) in the recipe: {', '.join(unknown)}")
    out = {n: p.check(recipe[n]) if n in recipe else p.default for n, p in known.items()}
    model_file(out["name"])  # a name that can be a file
    if out["photons_min"] >= out["photons_max"]:
        raise ValueError("the brightest objects must be brighter than the dimmest")
    if out["wavelength"] <= 0:
        raise ValueError("set the emission wavelength")
    return out


def generator(recipe):
    """The synthetic images' source for a checked recipe."""
    spacing = (recipe["voxel_z"], recipe["voxel_xy"], recipe["voxel_xy"])
    psf = None
    if recipe["measured_psf"]:
        h, own = R.beads.unpack(next(iter(recipe["measured_psf"].values())))
        if h.ndim != 3:
            raise ValueError("the measured PSF is a single plane; training needs a Z stack of beads")
        psf = R.psf.measured(h, own, target_spacing=spacing)
    return R.synthetic.Generator(spacing, optics_of(recipe, recipe["wavelength"]),
                                 photons=(recipe["photons_min"], recipe["photons_max"]), _psf=psf)


def volumes_of(data, axes, n=MAX_VOLUMES, seed=0):
    """Up to `n` pieces of an image (any axes with Z, Y, X) for training: the brighter ones of
    a random draw, as raw values."""
    if not all(a in axes for a in "ZYX"):
        raise ValueError("training needs Z stacks")
    loops = [i for i, a in enumerate(axes) if a not in "ZYX"]
    moved = np.transpose(np.asarray(data), loops + [axes.index(a) for a in "ZYX"])
    shape = tuple(min(p, s) // 2 * 2 for p, s in zip(POOL_SHAPE, moved.shape[-3:]))
    if shape[0] < 8 or min(shape[1:]) < 32:
        raise ValueError("the images are too small to train on (at least 8 planes of 32 × 32 px)")
    rng = np.random.default_rng(seed)
    pieces = []
    for _ in range(3 * n):
        at = tuple(rng.integers(0, s) for s in moved.shape[:-3])
        cut = tuple(slice(a, a + p) for a, p in zip(
            [rng.integers(0, s - p + 1) for s, p in zip(moved.shape[-3:], shape)], shape))
        pieces.append(moved[at + cut].astype(np.float32))
    pieces.sort(key=lambda a: -float(np.percentile(a, 99) - np.percentile(a, 5)))
    return np.stack(pieces[:n])


def _pairs(volumes, gen, be, progress):
    """Your own volumes, normalised, with their deconvolutions as targets."""
    from .._restoration import rln
    from .._restoration import training as T

    xs, ys = [], []
    for i, raw in enumerate(volumes):
        progress(i / len(volumes), f"deconvolving your volume {i + 1} of {len(volumes)}")
        target = R.deconvolve(raw, gen.psf, "richardson-lucy", 20, tv=0.002,
                              background=float(np.percentile(raw, 1)), spacing=gen.spacing, be=be)
        xs.append(rln.normalise(raw, *T.TRAIN_PERCENTILES)[0])
        ys.append(T.normalise_target(target))
    return np.stack(xs), np.stack(ys)


def train_model(recipe, volumes=None, gpu=True, progress=None):
    """(weights, card) of a network trained from `recipe`. `volumes` (N, Z, Y, X; see
    `volumes_of`) are added to the synthetic images. `progress(fraction, message)` may raise
    `Cancelled`."""
    from .._restoration import bundled, predict, rln
    from .._restoration import training as T

    recipe = check_recipe(recipe)
    progress = progress or (lambda f, m="": None)
    device = predict.device_for(gpu)
    start = time.time()
    progress(0.0, "computing the PSF")
    gen = generator(recipe)
    shape = POOL_SHAPE if volumes is None else tuple(volumes.shape[1:])
    if any(n % 2 for n in shape) or shape[0] < 8 or min(shape[1:]) < 32:
        raise ValueError("training volumes need even sizes of at least 8 planes of 32 × 32 px")
    xs, ys = T.pool(gen, POOL, shape, seed=recipe["seed"], progress=lambda f, m: progress(0.08 * f, m))
    if volumes is not None:
        own = _pairs(volumes, gen, R.backend(gpu=gpu), lambda f, m: progress(0.08 + 0.04 * f, m))
        xs, ys = np.concatenate([xs, own[0]]), np.concatenate([ys, own[1]])
    model, history = T.train((xs, ys), steps=recipe["steps"], crop=CROP, seed=recipe["seed"], device=device,
                             progress=lambda f, m: progress(0.12 + 0.78 * f, m), log_every=10)
    if not history or not np.isfinite(history[-1][1]):
        raise ValueError("the training did not converge; try another seed")
    model = model.cpu()
    progress(0.9, "measuring its brightness")
    model.gain = predict.calibrate(model, gen)
    progress(0.94, "comparing it with Richardson–Lucy on structures it has not seen")
    scores = bundled.score(model, gen, n=SCORED)
    measured = bool(recipe["measured_psf"])
    card = bundled.card(recipe["name"].strip(), {"objective": recipe["objective"], "spacing": gen.spacing}, gen,
                        history, time.time() - start, model.config)
    card["normalisation"]["gain"] = model.gain
    card["microscope"]["psf"] = "measured from beads" if measured else "computed"
    card["training"].update({
        "data": "synthetic" if volumes is None else f"synthetic and {len(volumes)} volumes of images with their "
        "Richardson-Lucy deconvolution as target", "steps": recipe["steps"], "crop": list(CROP),
        "seed": recipe["seed"], "run on": device})
    card["recipe"] = {k: v for k, v in recipe.items() if k != "measured_psf"}
    card["validation"] = {"held_out": scores, "note": f"PSNR (dB) and SSIM against the target on {SCORED} "
                          "synthetic volumes with structures not trained on; Richardson-Lucy: 20 iterations"}
    card["licence"] = "network after the MIT-licensed RLN-package; the weights are yours"
    progress(1.0, "done")
    return rln.state_arrays(model), card


def verdict(card):
    """The scores in words: whether the model is worth using instead of Richardson-Lucy."""
    s = card["validation"]["held_out"]
    ours, rl = s["model"], s["richardson-lucy"]
    better = ours["ssim"] >= rl["ssim"] and ours["psnr"] >= rl["psnr"]
    return (f"similarity to the truth (SSIM) {ours['ssim']:.2f}, Richardson–Lucy {rl['ssim']:.2f}; PSNR "
            f"{ours['psnr']:.1f} and {rl['psnr']:.1f} dB. "
            + ("It does better than Richardson–Lucy on unseen synthetic structures."
               if better else "It does NOT do better than Richardson–Lucy: train it longer, or use Richardson–Lucy."))


def save_model(weights, card):
    """Save in your models folder, never over another model; returns the path."""
    path = model_file(card["name"])
    if path.exists() or card["name"] in R.models.available():
        raise ValueError(f"there is already a model called {card['name']}; choose another name")
    return R.models.save(path, weights, card)


# ---- on a server ---------------------------------------------------------------------------------


def encode_request(recipe, volumes=None):
    arrays = {} if volumes is None else {"volumes": np.asarray(volumes, np.float32)}
    buf = io.BytesIO()
    np.savez_compressed(buf, training=_blob(check_recipe(recipe)), **arrays)
    return buf.getvalue()


def is_request(arrays):
    return "training" in arrays


def check_request(arrays):
    """(recipe, volumes) from an upload, or ValueError."""
    try:
        recipe = json.loads(np.asarray(arrays["training"], np.uint8).tobytes().decode())
    except Exception:
        raise ValueError("the training recipe is not JSON") from None
    recipe = check_recipe(recipe)
    generator_checks = recipe["measured_psf"]
    if generator_checks:
        R.beads.unpack(next(iter(generator_checks.values())))
    volumes = arrays.get("volumes")
    if volumes is not None and (volumes.ndim != 4 or volumes.dtype.kind != "f" or not 1 <= len(volumes) <= MAX_VOLUMES
                                or any(n > p for n, p in zip(volumes.shape[1:], POOL_SHAPE))
                                or not np.isfinite(volumes).all()):
        raise ValueError("bad training volumes")
    return recipe, volumes


def run_payload(recipe, volumes=None):
    """In the server's worker process: the model as bytes."""
    weights, card = train_model(recipe, volumes)
    buf = io.BytesIO()
    np.savez_compressed(buf, card=_blob(card), **{f"w_{k}": v for k, v in weights.items()})
    return buf.getvalue()


def decode_result(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return ({k[2:]: z[k] for k in z.files if k.startswith("w_")},
                json.loads(z["card"].tobytes().decode()))


def _blob(obj):
    return np.frombuffer(json.dumps(obj).encode(), np.uint8)


# ---- command line ----------------------------------------------------------------------------------


def main(argv=None):
    import argparse
    import sys
    from pathlib import Path

    p = argparse.ArgumentParser(
        prog="ibif-napari-train-restoration",
        description="Train a deep-learning deconvolution (RLN) model for your microscope from a recipe. "
                    "Write a recipe to fill in with --template, or save one from the panel.")
    p.add_argument("recipe", nargs="?", help="recipe file (JSON)")
    p.add_argument("--template", action="store_true", help="print a recipe with the defaults, and stop")
    p.add_argument("--images", help="a TIFF of your own Z stack(s) (ZYX or TZYX, at the recipe's voxel size) to "
                                    "add to the training")
    p.add_argument("--cpu", action="store_true", help="do not use the GPU")
    p.add_argument("--out", help="folder to save the model in (default: your models folder)")
    args = p.parse_args(argv)
    if args.template:
        print(json.dumps({q.name: q.default for q in PARAMS}, indent=2, ensure_ascii=False))
        return 0
    if not args.recipe:
        p.error("give a recipe file, or --template")
    said = [None]

    def progress(fraction, message=""):
        line = f"{int(100 * fraction):3d} %  {message.split(',')[0]}"
        if line.split("%")[0] != said[0]:
            said[0] = line.split("%")[0]
            print(line, flush=True)

    try:
        recipe = check_recipe(json.loads(Path(args.recipe).read_text(encoding="utf-8")))
        target = Path(args.out) / model_file(recipe["name"]).name if args.out else model_file(recipe["name"])
        if target.exists():
            raise ValueError(f"{target} is already there; choose another name")
        volumes = None
        if args.images:
            import tifffile

            image = tifffile.imread(args.images)
            volumes = volumes_of(image, "TZYX"[-image.ndim:], seed=recipe["seed"])
        weights, card = train_model(recipe, volumes, gpu=not args.cpu, progress=progress)
        path = R.models.save(target, weights, card)
    except (ValueError, OSError) as e:
        print(f"ibif-napari-train-restoration: {e}", file=sys.stderr)
        return 1
    print(f"Saved {path}\n{verdict(card)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
