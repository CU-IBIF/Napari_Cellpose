"""Training restoration networks (PyTorch).

`train` fits an RLN to (raw, target) pairs: synthetic ones from a `synthetic.Generator`
(the bundled models) or measured ones (milestone D3). It follows the RLN authors'
recipe: Adam at a learning rate of 0.025, multiplied by 0.95 every 200 steps; inputs
normalised to their 0.2 and 99.8 % percentiles, targets to 0 and their 99.9 %
percentile; random crops, flips and 90° turns in the plane.

Volumes are drawn once into a pool and cropped at random for each step, so a step costs
one forward and backward pass. On 4 CPU cores a 32 x 64 x 64 crop takes about half a
second; a GPU is about 50 times faster.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from . import rln

TRAIN_PERCENTILES = (0.2, 99.8)
TARGET_PERCENTILES = (0.0, 99.9)


def normalise_target(t):
    lo, hi = np.percentile(t, TARGET_PERCENTILES)
    if hi - lo <= 1e-6:  # an empty volume: nothing to restore
        return np.zeros_like(t, dtype=np.float32)
    return np.clip((t - lo) / (hi - lo), 0, None).astype(np.float32)


EMPTY_FRACTION = 0.10   # volumes of background and noise only, normalised on their own
DIM_EMPTY_FRACTION = 0.15  # the same, scaled as an empty tile of a bright image would be
SPARSE_FRACTION = 0.25  # volumes with few objects and much empty space


def pool(generator, n, shape, seed=0, structures=None, progress=None):
    """`n` normalised (input, target) pairs of `shape` from a synthetic generator. Some
    are empty or sparse: the network normalises each tile on its own, so it must learn
    that noise with nothing behind it stays dark (VV-DL-02)."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    n_dim = round(DIM_EMPTY_FRACTION * n)
    n_empty, n_sparse = round(EMPTY_FRACTION * n) + n_dim, round(SPARSE_FRACTION * n)
    for i in range(n):
        density = 0.0 if i < n_empty else (float(rng.uniform(0.05, 0.2)) if i < n_empty + n_sparse else 1.0)
        raw, target = generator.pair(shape, rng, structures=structures, density=density)
        x, lo, hi = rln.normalise(raw, *TRAIN_PERCENTILES)
        if i < n_dim:  # as if objects elsewhere in the image set the scale
            peak = float(np.exp(rng.uniform(*np.log(generator.photons))))
            x = ((raw - lo) / max(peak, hi - lo)).astype(np.float32)
        xs.append(x)
        ys.append(normalise_target(target))
        if progress:
            progress((i + 1) / n, f"training data {i + 1} of {n}")
    return np.stack(xs), np.stack(ys)


def _crop(xs, ys, crop, rng):
    i = rng.integers(len(xs))
    x, y = xs[i], ys[i]
    starts = [rng.integers(0, s - c + 1) for s, c in zip(x.shape, crop)]
    sl = tuple(slice(a, a + c) for a, c in zip(starts, crop))
    x, y = x[sl], y[sl]
    k = rng.integers(4)
    x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k, axes=(1, 2))
    for ax in (0, 1):
        if rng.random() < 0.5:
            x, y = np.flip(x, ax + 1), np.flip(y, ax + 1)
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


def train(data, steps=2000, crop=(32, 64, 64), batch=1, lr=0.025, seed=0, device="cpu",
          model=None, progress=None, log_every=50):
    """Fit an RLN to `data` = (inputs, targets), arrays (N, Z, Y, X) normalised as above.
    Returns (model, history) with history a list of (step, loss)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    xs, ys = data
    crop = tuple(min(c, s) - (min(c, s) % 2) for c, s in zip(crop, xs.shape[1:]))
    model = (model or rln.RLN()).to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=200, gamma=0.95)
    history, running, t0 = [], [], time.time()
    for step in range(1, steps + 1):
        pairs = [_crop(xs, ys, crop, rng) for _ in range(batch)]
        x = torch.as_tensor(np.stack([p[0] for p in pairs])[:, None], device=device)
        y = torch.as_tensor(np.stack([p[1] for p in pairs])[:, None], device=device)
        opt.zero_grad(set_to_none=True)
        out = model(x)
        loss = rln.loss(out, x, y)
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
        running.append(float(loss.detach()))
        if step % log_every == 0 or step == steps:
            history.append((step, float(np.mean(running))))
            running = []
            if progress:
                el = time.time() - t0
                progress(step / steps, f"step {step} of {steps}, loss {history[-1][1]:.4f}, "
                                       f"{el / step * (steps - step) / 60:.0f} min left")
    model.eval()
    return model, history
