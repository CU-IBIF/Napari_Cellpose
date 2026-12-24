"""BaSiC's estimate of uneven illumination, in NumPy and SciPy.

BaSiC (Peng et al., Nat Commun 8:14836, 2017) splits a set of images of the same camera
field into a shading pattern they share, how bright each image is, and what differs from
image to image (the cells). `fit` is a port of the "approximate" fit of BaSiCPy 2.0.0
(github.com/peng-lab/BaSiCPy) with its default settings, and gives its result to float32
round-off (tests/test_illumination.py, against a reference made with BaSiCPy). It is a port
rather than a dependency because BaSiCPy 2.0.0 requires SciPy below 1.13 and napari 0.7
requires 1.14 or later. It needs no PyTorch: at the 128 x 128 working size the fit takes
about a second on the CPU.

BaSiCPy is under the MIT licence:

    Copyright 2022 BaSiCPy developing collaboration group

    Permission is hereby granted, free of charge, to any person obtaining a copy of this
    software and associated documentation files (the "Software"), to deal in the Software
    without restriction, including without limitation the rights to use, copy, modify, merge,
    publish, distribute, sublicense, and/or sell copies of the Software, and to permit
    persons to whom the Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all copies or
    substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
    INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
    PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
    FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
    OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
    DEALINGS IN THE SOFTWARE.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import dctn, idctn

EPSILON = 0.1
RHO = 1.5
MU_COEF = 12.5
MAX_MU_COEF = 1e7
TOLERANCE = 1e-3
REWEIGHT_TOLERANCE = 1e-2
MAX_ITERATIONS = 500
MAX_REWEIGHT = 10


def _shrink(x, threshold):
    return np.sign(x) * np.clip(np.abs(x) - threshold, 0, None)


def _dct(x):
    return dctn(x, norm="ortho")


def _idct(x):
    return idctn(x, norm="ortho")


def _dark(flat, base, rest, d_max, smooth, mu):
    """The dark-field of one iteration, from the images dimmer than average: (its pattern,
    its constant part as a multiple of the flat-field)."""
    dim = base < 1
    if not dim.any():
        return np.zeros_like(flat), 0.0
    s = flat.ravel()
    bright, faint = s >= s.mean(), s < s.mean()
    r, b = rest[dim], base[dim]
    if bright.any() and faint.any():
        slope = (r[:, bright].mean(1) - r[:, faint].mean(1)) / (rest.mean() + 1e-6)
    else:
        slope = np.zeros_like(b)
    t1, t2, t3, t4 = (b ** 2).sum(), b.sum(), slope.sum(), (b * slope).sum()
    t5 = t2 * t3 - len(b) * t4
    dz = 0.0 if t5 == 0 else float((t1 * t3 - t2 * t4) / t5)
    dz = min(max(dz, 0.0), d_max / s.mean())
    z = dz * s.mean() - dz * s
    offset = r.mean(0) - b.mean() * s
    offset = offset - offset.mean()
    dark = _dct((offset - offset.mean() - z).reshape(flat.shape))
    dark = _shrink(_idct(_shrink(dark, smooth / (10.0 * mu))), smooth / (10.0 * mu))
    return dark + z.reshape(flat.shape), dz


def _solve(im, weight, smooth, smooth_dark, darkfield, mu, d_max, norm):
    n, h, w = im.shape
    flat_im = im.reshape(n, -1)
    weight = weight.reshape(n, -1)
    s_hat = _dct(np.ones((h, w), im.dtype))
    dark = np.zeros((h, w), im.dtype)
    base = flat_im.mean(1) / flat_im.mean()
    rest = np.zeros_like(flat_im)
    y = np.zeros_like(flat_im)
    max_mu, dz = mu * MAX_MU_COEF, 0.0
    for _ in range(MAX_ITERATIONS):
        s = _idct(s_hat)
        model = np.outer(base, s.ravel()) + dark.ravel()
        s_hat = s_hat + _dct((flat_im - rest - model + y / mu).mean(0).reshape(h, w))
        s_hat = _shrink(s_hat, smooth / mu)
        s = _idct(s_hat)
        model = np.outer(base, s.ravel()) + dark.ravel()
        rest = _shrink(flat_im - model + y / mu, weight / mu)
        r = flat_im - rest
        base = np.clip(r.mean(1) / r.mean(), 0, None)
        model = np.outer(base, s.ravel()) + dark.ravel()
        if darkfield:
            dark, dz = _dark(s, base, r, d_max, smooth_dark, mu)
        residual = flat_im - model - rest
        y = y + mu * residual
        mu = min(mu * RHO, max_mu)
        if np.linalg.norm(residual) / norm <= TOLERANCE:
            break
    return model, rest, dark + dz * s


def fit(images, smoothness=1.0, darkfield=False):
    """(flat, dark) of `images` (N, Y, X), all of one camera field at the working size: the
    flat-field has mean 1; the dark-field is 0 unless asked for. `smoothness` multiplies the
    smoothing BaSiC chooses from the images."""
    im = np.asarray(images, dtype=np.float64)
    if im.ndim != 3 or len(im) < 2:
        raise ValueError("BaSiC needs at least two images of the same field")
    if not np.isfinite(im).all() or im.mean() <= 0:
        raise ValueError("the images are empty")
    mean = im.mean(0)
    smooth = np.abs(_dct(mean / mean.mean())).sum() / 400 * 0.5 * float(smoothness)
    flat_im = im.reshape(len(im), -1)
    mu = MU_COEF / np.linalg.norm(flat_im, 2)
    norm = np.linalg.norm(flat_im)
    weight = np.ones_like(im)
    last = None
    for _ in range(MAX_REWEIGHT):
        model, rest, dark = _solve(im, weight, smooth, smooth * 0.1, darkfield, mu, float(im.min()), norm)
        flat = model.mean(0).reshape(mean.shape) - dark
        if flat.max() <= 0:
            raise ValueError("the illumination could not be estimated; try a lower smoothness")
        flat = flat / flat.mean()
        weight = 1.0 / (np.abs(rest / (model.mean(1)[:, None] + 1e-6)) + EPSILON)
        weight = (weight * weight.size / weight.sum()).reshape(im.shape)
        if last is not None and np.abs(flat - last).sum() / np.abs(last).sum() <= REWEIGHT_TOLERANCE:
            break
        last = flat
    return flat.astype(np.float32), dark.astype(np.float32)
