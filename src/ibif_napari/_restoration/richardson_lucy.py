"""Richardson-Lucy deconvolution, with the classic or the Wiener-Butterworth back
projector, on the CPU (NumPy / SciPy FFT) or the GPU (PyTorch), in tiles when needed.

Richardson-Lucy (Richardson 1972, Lucy 1974) updates the estimate x of the object from
the image y and the PSF h:

    x <- x · b ⊛ ( y / (h ⊛ x + background) )

The classic back projector b is h mirrored. Guo et al. (Nat Biotechnol 2020) showed
that an *unmatched* back projector converges in one or two iterations instead of tens:
the Wiener-Butterworth filter

    B(k) = H*(k) / (|H(k)|² + α) · 1 / sqrt(1 + ε² (Σ (k_i / kc_i)²)^n),  ε² = 1/β² - 1

(H the PSF's transfer function, kc_i the resolution limit along each axis, here 1 / the
PSF's FWHM, n the filter's order, and ε chosen so the whole filter's gain at kc is β,
by default the classic back projector's gain there), scaled so B(0) = 1. The defaults
(α 0.05, n 10, β automatic) are those Guo et al. describe. This is a new implementation
from the paper; their MATLAB code is under an NIH research-only licence and is not used.

The update is unchanged by scaling the estimate, so an unmatched back projector need
not keep the total intensity; the result is scaled once at the end so its total equals
the image's (less the background).

Optional total-variation regularisation (Dey et al. 2006) divides each update by
1 - λ div(∇x / |∇x|), which keeps noise from being sharpened into speckle.

The image is padded by mirroring (to a fast FFT size, at least half the PSF on each
side) so its edges do not wrap around. A volume too large for the memory budget is cut
into tiles in Y and X with an overlap of twice the PSF's half-width; each tile is
deconvolved with its overlap and only its core is kept.
"""
from __future__ import annotations

import math
import os

import numpy as np
from scipy import fft as sfft

METHODS = ("wiener-butterworth", "richardson-lucy")
DEFAULT_ITERATIONS = {"wiener-butterworth": 2, "richardson-lucy": 20}
EPS = 1e-6
BYTES_PER_VOXEL = 48  # working memory per voxel of a padded block (float32 + complex spectra)


# ---- backends ----------------------------------------------------------------------------------


class Backend:
    """The array library the iterations run on: NumPy on the CPU, or PyTorch (CUDA, Apple
    MPS or CPU)."""

    def __init__(self, name="numpy", device=None):
        self.name = name
        self.device = device
        if name == "torch":
            import torch

            self.torch = torch

    @property
    def label(self):
        return "CPU" if self.name == "numpy" else (
            "GPU (CUDA)" if str(self.device).startswith("cuda") else
            "GPU (Apple)" if str(self.device) == "mps" else "CPU (PyTorch)")

    @property
    def is_gpu(self):
        return self.name == "torch" and str(self.device) != "cpu"

    def asarray(self, a, dtype="float32"):
        if self.name == "numpy":
            return np.asarray(a, dtype=np.complex64 if np.iscomplexobj(a) else dtype)
        t = self.torch
        if isinstance(a, np.ndarray):
            if np.iscomplexobj(a):
                return t.as_tensor(a.astype(np.complex64), device=self.device)
            return t.as_tensor(np.ascontiguousarray(a, dtype=np.float32), device=self.device)
        return a

    def numpy(self, x):
        return x if self.name == "numpy" else x.detach().cpu().numpy()

    def rfftn(self, x):
        if self.name == "numpy":
            return sfft.rfftn(x, workers=-1)
        return self.torch.fft.rfftn(x)

    def irfftn(self, X, shape):
        if self.name == "numpy":
            return sfft.irfftn(X, s=shape, workers=-1).astype(np.float32, copy=False)
        return self.torch.fft.irfftn(X, s=tuple(shape))

    def clamp_min(self, x, v):
        return np.maximum(x, v) if self.name == "numpy" else self.torch.clamp_min(x, v)

    def roll(self, x, shift, axis):
        return np.roll(x, shift, axis) if self.name == "numpy" else self.torch.roll(x, shift, axis)

    def sqrt(self, x):
        return np.sqrt(x) if self.name == "numpy" else self.torch.sqrt(x)

    def free_bytes(self):
        """Memory the iterations may use."""
        if self.name == "torch" and str(self.device).startswith("cuda"):
            free, _ = self.torch.cuda.mem_get_info(self.device)
            return int(0.6 * free)
        try:
            avail = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError, AttributeError):
            avail = 8 * 2 ** 30
        return int(min(0.4 * avail, 8 * 2 ** 30))


def _torch_device():
    try:
        import torch
    except Exception:
        return None
    try:
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            x = torch.ones(8, 8, device="mps")
            torch.fft.irfftn(torch.fft.rfftn(x), s=(8, 8))  # FFTs work there
            return "mps"
    except Exception:
        return None
    return None


def gpu_available():
    """'cuda' or 'mps' when PyTorch can run the deconvolution on a GPU, else None."""
    return _torch_device()


def backend(gpu=True, name=None):
    """The backend to use: a GPU through PyTorch when `gpu` and one is available,
    otherwise NumPy. `name` forces one: 'numpy', 'torch' (best torch device) or
    'torch-cpu'."""
    if name == "numpy":
        return Backend("numpy")
    if name == "torch-cpu":
        return Backend("torch", "cpu")
    if name == "torch":
        return Backend("torch", _torch_device() or "cpu")
    if gpu:
        device = _torch_device()
        if device is not None:
            return Backend("torch", device)
    return Backend("numpy")


# ---- transfer functions ------------------------------------------------------------------------


def otf(psf, shape):
    """The PSF's transfer function for an FFT of `shape` (real FFT layout): the PSF placed
    with its centre voxel at the origin."""
    psf = np.asarray(psf, np.float64)
    if any(p > s for p, s in zip(psf.shape, shape)):
        raise ValueError(f"the PSF {psf.shape} is larger than the padded image {tuple(shape)}")
    big = np.zeros(shape)
    big[tuple(slice(0, p) for p in psf.shape)] = psf / psf.sum()
    big = np.roll(big, [-(p // 2) for p in psf.shape], axis=tuple(range(psf.ndim)))
    return sfft.rfftn(big)


def _freq_radius2(shape, kc):
    """Σ (k_i / kc_i)² on the real-FFT grid of `shape` (k in cycles per voxel)."""
    grids = [sfft.fftfreq(n) for n in shape[:-1]] + [sfft.rfftfreq(shape[-1])]
    r2 = 0.0
    for axis, (g, c) in enumerate(zip(grids, kc)):
        sh = [1] * len(shape)
        sh[axis] = len(g)
        r2 = r2 + (g.reshape(sh) / c) ** 2
    return r2


def cutoff_frequencies(psf, cutoff="fwhm"):
    """The resolution limit along each axis, cycles per voxel: 1 / the PSF's FWHM
    (cutoff "fwhm", as Guo et al.), or where the transfer function falls below that
    fraction of its peak (a number, `otf_support`)."""
    if cutoff == "fwhm":
        from .psf import fwhm

        return [min(0.5, 1.0 / max(w, 1.0)) for w in fwhm(psf, (1.0,) * np.ndim(psf))]
    return otf_support(psf, float(cutoff))


def otf_support(psf, cutoff=0.01):
    """The highest frequency (cycles per voxel) along each axis at which the PSF's
    transfer function is still above `cutoff` of its value at 0: where the microscope
    stops passing detail. Computed on the PSF zero-padded to at least 128 voxels per axis
    (finer frequency steps). Never above Nyquist (0.5)."""
    psf = np.asarray(psf, np.float64)
    shape = tuple(max(128, sfft.next_fast_len(2 * n)) for n in psf.shape)
    H = np.abs(otf(psf, shape))
    H /= H.flat[0]
    out = []
    for axis, n in enumerate(shape):
        index = [0] * len(shape)
        index[axis] = slice(None)
        line = H[tuple(index)]
        freqs = sfft.rfftfreq(n) if axis == len(shape) - 1 else sfft.fftfreq(n)[: n // 2 + 1]
        line = line[: len(freqs)]
        above = np.nonzero(line >= cutoff)[0]
        out.append(float(min(0.5, max(freqs[above[-1]] if len(above) else freqs[1], freqs[1]))))
    return out


def back_projector(psf, shape, method="wiener-butterworth", alpha=0.05, beta=None, order=10,
                   cutoff="fwhm"):
    """The back projector's transfer function for an FFT of `shape`: the mirrored PSF
    (classic Richardson-Lucy) or the Wiener-Butterworth filter (Guo et al. 2020)."""
    H = otf(psf, shape)
    if method == "richardson-lucy":
        return np.conj(H)
    if method != "wiener-butterworth":
        raise ValueError(f"unknown method {method!r}; one of {', '.join(METHODS)}")
    kc = cutoff_frequencies(psf, cutoff)  # resolution limit along each axis, cycles per voxel
    r2 = _freq_radius2(shape, kc)
    wiener = np.conj(H) / (np.abs(H) ** 2 + alpha)
    near = np.abs(r2 - 1.0) < 0.05  # the frequencies at the cutoff
    if not near.any():
        near = np.abs(r2 - 1.0) <= np.abs(r2 - 1.0).min() + 1e-12
    if beta is None:  # the classic back projector's gain at the cutoff
        beta = float(np.clip(np.mean(np.abs(H[near])), 1e-4, 0.5))
    gain = float(np.mean(np.abs(wiener[near])))  # the Wiener filter's own gain there
    eps2 = max(gain / beta ** 2 - 1.0, 0.0)  # so the product has gain beta at the cutoff
    butter = 1.0 / np.sqrt(1.0 + eps2 * r2 ** order)
    B = wiener * butter
    return B / B.flat[0].real


# ---- the iterations ----------------------------------------------------------------------------


def _tv_factor(be, x, weight, spacing):
    """1 - λ div(∇x / |∇x|), with forward differences for the gradient and backward ones
    for the divergence; axes weighted by the voxel size (finer axes count more)."""
    nd = x.ndim
    step = [1.0] * nd if spacing is None else [s / min(spacing) for s in spacing]
    grads = [(be.roll(x, -1, a) - x) / step[a] for a in range(nd)]
    norm = be.sqrt(sum(g * g for g in grads) + 1e-8)
    div = 0.0
    for a, g in enumerate(grads):
        n = g / norm
        div = div + (n - be.roll(n, 1, a)) / step[a]
    return be.clamp_min(1.0 - weight * div, 0.05)


def _pad_widths(shape, psf_shape):
    widths, fast = [], []
    for n, p in zip(shape, psf_shape):
        want = n + 2 * (p // 2)
        m = sfft.next_fast_len(want, real=True)
        before = p // 2
        widths.append((before, m - n - before))
        fast.append(m)
    return widths, tuple(fast)


def _block(y, psf, be, method, iterations, tv, background, spacing, filters, tick):
    """Deconvolve one block (whole image or a tile with its overlap)."""
    widths, fft_shape = _pad_widths(y.shape, psf.shape)
    key = (fft_shape, method)
    if key not in filters:
        filters[key] = (be.asarray(otf(psf, fft_shape).astype(np.complex64)),
                        be.asarray(back_projector(psf, fft_shape, method, **filters["_wb"]).astype(np.complex64)))
    H, B = filters[key]
    floor = filters["_floor"]
    padded = np.pad(np.asarray(y, np.float32), widths, mode="symmetric")
    data = be.clamp_min(be.asarray(padded) - float(background), 0.0)
    if filters["_start"] == "flat":
        est = data * 0 + max(float(padded.mean()) - float(background), EPS)
    else:  # the image itself
        est = be.clamp_min(data, floor)
    for k in range(iterations):
        blurred = be.irfftn(be.rfftn(est) * H, fft_shape)
        ratio = data / be.clamp_min(blurred, floor)
        update = be.irfftn(be.rfftn(ratio) * B, fft_shape)
        est = est * be.clamp_min(update, 0.0)
        if tv > 0:
            est = est / _tv_factor(be, est, tv, spacing)
        est = be.clamp_min(est, 0.0)
        tick(k + 1)
    core = tuple(slice(b, b + n) for (b, _), n in zip(widths, y.shape))
    return be.numpy(est[core]).astype(np.float32, copy=False)


def _tiles(shape, tile, overlap):
    """(read, write, keep) slices along Y and X: the region read (core + overlap), where
    its core goes in the output, and the core within the region read."""
    out = []
    ny, nx = shape[-2:]
    for y0 in range(0, ny, tile):
        for x0 in range(0, nx, tile):
            y1, x1 = min(ny, y0 + tile), min(nx, x0 + tile)
            ry0, rx0 = max(0, y0 - overlap), max(0, x0 - overlap)
            ry1, rx1 = min(ny, y1 + overlap), min(nx, x1 + overlap)
            read = (slice(ry0, ry1), slice(rx0, rx1))
            write = (slice(y0, y1), slice(x0, x1))
            keep = (slice(y0 - ry0, y1 - ry0), slice(x0 - rx0, x1 - rx0))
            out.append((read, write, keep))
    return out


def auto_tile(shape, psf_shape, be, budget=None):
    """Edge (pixels, Y and X) of the tiles that fit the memory budget, or 0 when the
    whole image fits."""
    budget = be.free_bytes() if budget is None else budget
    _, fft_shape = _pad_widths(shape, psf_shape)
    if math.prod(fft_shape) * BYTES_PER_VOXEL <= budget:
        return 0
    depth = fft_shape[0] if len(shape) == 3 else 1
    overlap = 2 * max(psf_shape[-2] // 2, psf_shape[-1] // 2)
    side = math.sqrt(budget / BYTES_PER_VOXEL / depth) - 2 * overlap - max(psf_shape[-2:])
    return max(32, int(side) // 16 * 16)


def deconvolve(image, psf, method="wiener-butterworth", iterations=None, tv=0.0, background=0.0,
               spacing=None, be=None, tile=None, alpha=0.05, beta=None, order=10, progress=None,
               start="image"):
    """Deconvolve `image` (ZYX or YX) with `psf` (same number of dimensions, odd sizes,
    voxels as the image's). `iterations` defaults to 2 (Wiener-Butterworth) or 20
    (classic). `tv` is the total-variation weight (0: none); `background` a constant
    (camera offset) taken off before deconvolving. `spacing` (µm per axis) weights the TV
    term. `be` is a `Backend` (default: GPU if available). `tile` is the tile edge in
    pixels (0 or None: automatic, from the memory available). `progress(fraction,
    message)` is called after every iteration. `start` is the first estimate: "image"
    (as Guo et al.) or "flat" (the image's mean). Returns float32, scaled so its total
    equals the image's less the background."""
    image = np.asarray(image)
    psf = np.asarray(psf, np.float32)
    if image.ndim not in (2, 3) or psf.ndim != image.ndim:
        raise ValueError(f"image ({image.ndim}D) and PSF ({psf.ndim}D) must both be 2D or 3D")
    if any(n % 2 == 0 for n in psf.shape):
        raise ValueError("the PSF size must be odd along every axis")
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; one of {', '.join(METHODS)}")
    iterations = int(DEFAULT_ITERATIONS[method] if not iterations else iterations)
    be = be or backend()
    tile = int(tile or 0) or auto_tile(image.shape, psf.shape, be)
    # Where the blurred estimate is (nearly) zero, dividing by it would blow up faint
    # tails: the denominator is kept above a small fraction of the image's brightest value
    # (the same for every tile).
    top = float(np.max(image)) - float(background) if image.size else 0.0
    filters = {"_wb": {"alpha": alpha, "beta": beta, "order": order}, "_floor": max(EPS, 1e-3 * top),
               "_start": start}
    overlap = 2 * max(psf.shape[-2] // 2, psf.shape[-1] // 2)
    if tile <= 0 or (tile >= image.shape[-2] and tile >= image.shape[-1]):
        pieces = [((slice(None), slice(None)),) * 3]
    else:
        pieces = _tiles(image.shape, tile, overlap)
    out = np.empty(image.shape, np.float32)
    total = len(pieces) * iterations
    for n, (read, write, keep) in enumerate(pieces):
        lead = (slice(None),) * (image.ndim - 2)

        def tick(k, n=n):
            if progress is not None:
                progress((n * iterations + k) / total, f"iteration {k} of {iterations}" + (
                    f", tile {n + 1} of {len(pieces)}" if len(pieces) > 1 else ""))

        block = _block(image[lead + read], psf, be, method, iterations, tv, background, spacing, filters, tick)
        out[lead + write] = block[lead + keep]
    total_in = float(np.clip(image.astype(np.float64) - float(background), 0, None).sum())
    total_out = float(out.sum(dtype=np.float64))
    if total_out > 0 and total_in > 0:
        out *= np.float32(total_in / total_out)
    return out
