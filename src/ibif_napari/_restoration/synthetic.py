"""Synthetic training data for restoration networks.

A phantom (points, solid and hollow spheres, filaments) is drawn on the voxel grid of the
microscope, blurred with the PSF from `psf.compute`, scaled to a random number of photons,
offset by a background and given shot (Poisson) and camera read (Gaussian) noise. The
target is the phantom blurred with a narrow Gaussian whose width is a fraction
(`sharpen`, 0.5 by default) of the PSF's: the resolution a good deconvolution reaches,
not an infinitely sharp object, so the network is not asked to invent detail the optics
did not pass. Everything is NumPy; a volume of 32 x 96 x 96 takes a few tens of ms.

    gen = Generator(spacing=(0.25, 0.08, 0.08), optics=psf.optics_for("60× / 1.4 oil"))
    raw, target = gen.pair((32, 64, 64), rng)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from . import psf as P

STRUCTURES = ("points", "spheres", "shells", "filaments")
HELD_OUT = ("ellipsoids",)  # never in training: for checking that a model generalises


def _fft_blur(volume, kernel):
    """Circular convolution of `volume` with a centred `kernel` (padded to fit)."""
    shape = [max(a, b) for a, b in zip(volume.shape, kernel.shape)]
    k = np.zeros(shape, np.float32)
    sl = tuple(slice(0, n) for n in kernel.shape)
    k[sl] = kernel
    k = np.roll(k, [-(n // 2) for n in kernel.shape], axis=(0, 1, 2))
    v = np.zeros(shape, np.float32)
    v[tuple(slice(0, n) for n in volume.shape)] = volume
    out = np.fft.irfftn(np.fft.rfftn(v) * np.fft.rfftn(k), s=shape)
    return np.maximum(out[tuple(slice(0, n) for n in volume.shape)], 0).astype(np.float32)


def _points(shape, rng, density):
    v = np.zeros(shape, np.float32)
    n = max(1, int(density * np.prod(shape) / 4000))
    idx = tuple(rng.integers(0, s, n) for s in shape)
    np.add.at(v, idx, rng.uniform(0.3, 1.0, n).astype(np.float32))
    return v


def _balls(shape, rng, spacing, density, hollow):
    v = np.zeros(shape, np.float32)
    zz, yy, xx = [np.arange(s, dtype=np.float32) * d for s, d in zip(shape, spacing)]
    extent = np.array(shape) * np.array(spacing)
    n = max(1, int(density * np.prod(extent) / 40))
    for _ in range(n):
        c = rng.uniform(0, 1, 3) * extent
        r = rng.uniform(0.15, 1.2)
        shell = rng.uniform(0.06, 0.2)
        lo = [max(0, int((c[i] - r - 0.5) / spacing[i])) for i in range(3)]
        hi = [min(shape[i], int((c[i] + r + 0.5) / spacing[i]) + 1) for i in range(3)]
        if any(h <= l for l, h in zip(lo, hi)):
            continue
        d = np.sqrt((zz[lo[0]:hi[0], None, None] - c[0]) ** 2 + (yy[None, lo[1]:hi[1], None] - c[1]) ** 2
                    + (xx[None, None, lo[2]:hi[2]] - c[2]) ** 2)
        inside = (d <= r) & (d >= r - shell) if hollow else d <= r
        v[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] += inside * rng.uniform(0.2, 1.0)
    return v


def _ellipsoids(shape, rng, spacing, density):
    """Filled, randomly oriented ellipsoids with a smooth (Gaussian-edged) rim and an
    uneven interior: a shape none of the training structures has."""
    v = np.zeros(shape, np.float32)
    grids = [np.arange(s, dtype=np.float32) * d for s, d in zip(shape, spacing)]
    extent = np.array(shape) * np.array(spacing)
    n = max(1, int(density * np.prod(extent) / 60))
    for _ in range(n):
        c = rng.uniform(0, 1, 3) * extent
        axes = rng.uniform(0.25, 1.5, 3)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        r = axes.max() + 0.5
        lo = [max(0, int((c[i] - r) / spacing[i])) for i in range(3)]
        hi = [min(shape[i], int((c[i] + r) / spacing[i]) + 1) for i in range(3)]
        if any(h <= l for l, h in zip(lo, hi)):
            continue
        z, y, x = np.meshgrid(*[g[a:b] - c[i] for i, (g, a, b) in enumerate(zip(grids, lo, hi))], indexing="ij")
        p = np.stack([z, y, x], -1) @ q
        d = np.sqrt(((p / axes) ** 2).sum(-1))
        inside = 1.0 / (1.0 + np.exp((d - 1.0) / 0.08))
        texture = 1.0 + 0.4 * np.sin(rng.uniform(2, 8) * p[..., 1] + rng.uniform(0, 6.3))
        v[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] += (inside * texture * rng.uniform(0.2, 1.0)).astype(np.float32)
    return v


def _filaments(shape, rng, spacing, density):
    """Smooth random curves (persistence a few µm), one voxel thick before blurring."""
    v = np.zeros(shape, np.float32)
    extent = np.array(shape) * np.array(spacing)
    n = max(1, int(density * np.prod(extent) / 60))
    step = 0.5 * min(spacing)
    for _ in range(n):
        p = rng.uniform(0, 1, 3) * extent
        d = rng.normal(size=3)
        d[0] *= 0.3  # mostly in the plane, like most cell filaments
        d /= np.linalg.norm(d) + 1e-9
        length = rng.uniform(2.0, 3.0 * extent[1:].max())
        w = rng.uniform(0.3, 1.0)
        for _ in range(int(length / step)):
            idx = np.floor(p / spacing).astype(int)
            if np.all(idx >= 0) and np.all(idx < shape):
                v[tuple(idx)] = max(v[tuple(idx)], w)
            d += rng.normal(scale=0.08, size=3)
            d[0] *= 0.9
            d /= np.linalg.norm(d) + 1e-9
            p = p + step * d
    return v


def phantom(shape, spacing, rng, structures=STRUCTURES, density=1.0):
    """A random object made of `structures` on a grid of `shape` voxels of `spacing` µm."""
    v = np.zeros(shape, np.float32)
    for s in structures:
        f = density * rng.uniform(0.3, 1.5)
        if s == "points":
            v += _points(shape, rng, f)
        elif s == "spheres":
            v += _balls(shape, rng, spacing, f, hollow=False)
        elif s == "shells":
            v += _balls(shape, rng, spacing, f, hollow=True)
        elif s == "filaments":
            v += _filaments(shape, rng, spacing, f)
        elif s == "ellipsoids":
            v += _ellipsoids(shape, rng, spacing, f)
        else:
            raise ValueError(f"unknown structure {s!r}")
    return v


@dataclass
class Generator:
    """Pairs of (raw, target) for one microscope: `optics` and `spacing` (µm, ZYX)."""

    spacing: tuple
    optics: P.Optics
    structures: tuple = STRUCTURES
    photons: tuple = (20.0, 500.0)      # peak photons of the blurred image, sampled log-uniform
    background: tuple = (0.0, 10.0)     # photons per voxel
    read_noise: tuple = (0.0, 3.0)      # electrons, standard deviation
    sharpen: float = 0.5                # target resolution as a fraction of the PSF's
    _psf: np.ndarray = field(default=None, repr=False)
    _sigma: tuple = field(default=None, repr=False)

    def __post_init__(self):
        self.spacing = tuple(float(s) for s in self.spacing)
        if self._psf is None:  # else one measured from beads, on voxels of `spacing`
            self._psf = P.compute(self.spacing, self.optics).astype(np.float32)
        widths = P.fwhm(self._psf, self.spacing)
        self._sigma = tuple(max(0.35, self.sharpen * w / d / 2.355) for w, d in zip(widths, self.spacing))

    @property
    def psf(self):
        return self._psf

    @property
    def target_sigma(self):
        """Width (voxels, ZYX) of the Gaussian that makes the target."""
        return self._sigma

    def pair(self, shape, rng, structures=None, photons=None, density=1.0):
        """One (raw, target) pair of `shape` voxels; raw in photons, target scaled to the
        same total as the noise-free image. `density` 0 gives background and noise only
        (target all zero), small values a sparse scene with empty space."""
        pad = [min(s // 4, 16) for s in self._psf.shape]
        big = tuple(n + 2 * p for n, p in zip(shape, pad))
        if density <= 0:
            bg = rng.uniform(*self.background) + (photons or float(np.exp(rng.uniform(*np.log(self.photons))))) * 0.02
            raw = rng.poisson(np.full(shape, bg, np.float32)).astype(np.float32)
            raw += rng.normal(0.0, rng.uniform(*self.read_noise), raw.shape).astype(np.float32)
            return raw, np.zeros(shape, np.float32)
        obj = phantom(big, self.spacing, rng, structures or self.structures, density=density)
        if obj.max() <= 0:
            obj[tuple(n // 2 for n in big)] = 1.0
        clean = _fft_blur(obj, self._psf)
        target = ndimage.gaussian_filter(obj, self._sigma, mode="wrap").astype(np.float32)
        crop = tuple(slice(p, p + n) for p, n in zip(pad, shape))
        clean, target = clean[crop], target[crop]
        peak = photons if photons is not None else float(np.exp(rng.uniform(*np.log(self.photons))))
        scale = peak / max(float(clean.max()), 1e-9)
        clean *= scale
        target *= float(clean.sum()) / max(float(target.sum()), 1e-9)
        bg = rng.uniform(*self.background)
        raw = rng.poisson(clean + bg).astype(np.float32)
        raw += rng.normal(0.0, rng.uniform(*self.read_noise), raw.shape).astype(np.float32)
        return raw, target.astype(np.float32)
