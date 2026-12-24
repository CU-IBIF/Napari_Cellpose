"""Shared cases for checking IBIF napari's copy of Cellpose 3 against real Cellpose 3.1.1.3.

`run_cases(package)` runs the same networks on the same images with either package (real
`cellpose` 3.1.1.3, or `ibif_napari._cellpose3`) and returns what is compared:

- the masks of 2D, per-plane + stitch and true 3D segmentation, and
- for the flows, cell probability and a restored stack, their sums and values at fixed
  positions, which keeps the saved reference small.

The real models cannot be downloaded in CI, so the networks have fixed pseudo-random
weights from NumPy (not from torch, whose random numbers may change between releases).
Every step after the weights is Cellpose's own code.
"""
from __future__ import annotations

import importlib
import zlib
from pathlib import Path

import numpy as np

SAMPLES = 400  # values kept from each float array


def weights(net, seed, scale=0.05):
    """Fill `net` (a Cellpose 3 CPnet) with fixed pseudo-random weights (seed 3, scale 0.12
    give objects in every segmentation case)."""
    import torch

    rng = np.random.default_rng(seed)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if name in ("diam_mean", "diam_labels"):
                p.fill_(30.0)
            else:
                p.copy_(torch.from_numpy(scale * rng.standard_normal(tuple(p.shape)).astype(np.float32)))
    return net


def images():
    """A 128 x 128 image of 12 blurred blobs, and a 9-plane stack made from it."""
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[:128, :128]
    img = np.zeros((128, 128), "float32")
    for cy, cx in rng.integers(15, 113, (12, 2)):
        img += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 60.0)
    img += 0.05 * rng.random(img.shape).astype("float32")
    stack = np.stack([img * (1 - abs(z - 4) / 6) for z in range(9)]).astype("float32")
    return img, stack


def _sample(a, key):
    a = np.asarray(a, dtype=np.float64).ravel()
    idx = np.random.default_rng(zlib.crc32(key.encode())).integers(0, a.size, SAMPLES)
    return {f"{key}_sum": np.array(a.sum()), f"{key}_abs": np.array(np.abs(a).sum()), f"{key}_at": a[idx]}


def run_cases(package, folder):
    """Run every case with `package` ("cellpose" or "ibif_napari._cellpose3"); network
    files are written to `folder`. Returns {name: array}."""
    models = importlib.import_module(f"{package}.models")
    resnet = importlib.import_module(f"{package}.resnet_torch")
    denoise = importlib.import_module(f"{package}.denoise")
    folder = Path(folder)
    seg_file, rest_file = str(folder / "cp3_seg_net"), str(folder / "cp3_restore_net")
    weights(resnet.CPnet([2, 32, 64, 128, 256], 3, 3), seed=3, scale=0.12).save_model(seg_file)
    weights(resnet.CPnet([1, 32, 64, 128, 256], 1, 3), seed=1).save_model(rest_file)

    img, stack = images()
    out = {}
    model = models.CellposeModel(gpu=False, pretrained_model=seg_file)
    cases = [
        ("2d", img, {}),
        ("stitch", stack, dict(do_3D=False, z_axis=0, stitch_threshold=0.2)),
        ("3d", stack, dict(do_3D=True, z_axis=0)),
    ]
    for name, x, kwargs in cases:
        # flow_threshold=0 keeps the masks that random weights give (their flows are poor).
        masks, flows, _ = model.eval(x, channels=[0, 0], diameter=30, cellprob_threshold=-6,
                                     flow_threshold=0, **kwargs)
        out[f"{name}_masks"] = np.asarray(masks).astype(np.uint32)
        out.update(_sample(flows[1], f"{name}_dP"))
        out.update(_sample(flows[2], f"{name}_prob"))

    restorer = denoise.DenoiseModel(gpu=False, pretrained_model=rest_file, nchan=1)
    restored = restorer.eval(stack[:5], channels=None, z_axis=0, diameter=30)
    out.update(_sample(restored, "restored"))
    out["restored_shape"] = np.array(np.shape(restored))
    return out
