"""Spectral unmixing as a Processing step.

Dyes emit over a wide band, so each one is seen in several channels. The mixing is linear:

    measured channels = mixing matrix × amount of each dye + noise

The mixing matrix has one column per dye: how bright the dye is in every channel, relative to
its brightest one. It is measured from single-stained controls or from places in the image
where only one dye is present (`reference`), estimated from the mixed image itself
(`estimate`), or typed in. The step solves for the amounts:

* *Poisson* (the default): the most likely non-negative amounts for photon noise, found by
  the Richardson-Lucy / expectation-maximisation iteration (Shepp & Vardi 1982; for spectral
  unmixing Kumar et al. 2025), x <- x · Mᵀ(y / Mx) / Mᵀ1.
* *Least squares*: the pseudo-inverse of the matrix. Exact and instant; noise gives negative
  amounts, which are kept so that averages stay right.

The channels are separate images (filters), or the bands of a lambda stack: one layer with a
wavelength axis "L", which `bands.py` turns into one channel per band for the pipeline.

The step replaces the channels it unmixes by one channel per dye. An amount is in the
intensity units of the dye's brightest channel.
"""
from __future__ import annotations

import re

import numpy as np
from scipy import ndimage as ndi

from . import register
from .base import Param, StepSpec

KEY = "unmixing"
TITLE = "Spectral unmixing"
POISSON, LEAST_SQUARES = "Poisson (Richardson–Lucy)", "Least squares"
UNEXPLAINED = "unexplained"
NO_MATRIX = ("spectral unmixing needs a mixing matrix: add the dyes under Mixing matrix, estimated from the image, "
             "from marked regions or from single-stained controls")
CHUNK = 1 << 20  # pixels solved at a time
TOLERANCE = 1e-4  # relative change of the amounts per iteration at which Poisson stops
NM_TOLERANCE = 3.0  # nm: bands of a lambda stack further from the matrix's are not the same
HARD, SAME = 15.0, 0.98  # condition number that is hard to invert; spectra too alike to separate
SATURATED_SHARE = 0.001
DIM_SNR = 3.0
MIN_STAINED = 20  # pixels that a control must show its dye in
MISSING_SHARE = 0.10  # of the signal of a channel that the matrix does not explain


# ---- the mixing matrix ------------------------------------------------------------------------
#
# Plain data, saved with the pipeline:
#   {"channels": [names], "nm": [wavelength or None per channel], "lambda": bool,
#    "dyes": [names], "values": [[per dye] per channel]}

def make_matrix(channels, dyes, values, nm=None, is_lambda=False):
    values = np.asarray(values, np.float64).reshape(len(channels), len(dyes))
    return {"channels": [str(c) for c in channels],
            "nm": [None if v is None else float(v) for v in (nm or [None] * len(channels))],
            "lambda": bool(is_lambda), "dyes": [clean_name(d) for d in dyes],
            "values": [[round(float(v), 6) for v in row] for row in values]}


def clean_name(name):
    """A dye's name as it is used for layers and protocol outputs (which split at ":")."""
    return re.sub(r"\s+", " ", str(name).replace(":", " ")).strip()


def short_name(channel):
    """The last word of a layer's name, which is its channel's ("sample GFP": "GFP"); two when
    the last alone says little ("Alexa 488")."""
    words = clean_name(channel).replace(" [processed]", "").split()
    if not words:
        return str(channel)
    return " ".join(words[-2:]) if len(words) > 2 and len(words[-1]) < 4 and words[-1].isdigit() else words[-1]


def check_matrix(matrix):
    """The matrix as an array (channels × dyes), or ValueError naming what is wrong."""
    try:
        channels, dyes = list(matrix["channels"]), list(matrix["dyes"])
        nm = list(matrix.get("nm") or [None] * len(channels))
        values = np.asarray(matrix["values"], np.float64)
    except (TypeError, KeyError, ValueError, AttributeError):
        raise ValueError("the mixing matrix cannot be read") from None
    if not dyes:
        raise ValueError("the mixing matrix has no dyes: add one from a control, or by hand")
    if values.shape != (len(channels), len(dyes)) or len(nm) != len(channels):
        raise ValueError("the mixing matrix does not have one value per channel and dye")
    names = [clean_name(d) for d in dyes]
    if not all(names) or len({n.casefold() for n in names}) != len(names):
        raise ValueError("every dye of the mixing matrix needs its own name")
    if UNEXPLAINED in {n.casefold() for n in names}:
        raise ValueError(f"a dye cannot be called {UNEXPLAINED!r}")
    if not np.isfinite(values).all() or values.min() < 0:
        raise ValueError("the mixing matrix's values must be numbers of 0 or more")
    empty = [d for d, col in zip(dyes, values.T) if col.max() <= 0]
    if empty:
        raise ValueError(f"{', '.join(empty)}: no brightness in any channel of the mixing matrix")
    if len(dyes) > len(channels):
        raise ValueError(f"{len(dyes)} dyes cannot be told apart in {len(channels)} channel(s): "
                         "unmixing needs at least as many channels as dyes")
    if np.linalg.matrix_rank(values, tol=1e-3 * np.linalg.norm(values, 2)) < len(dyes):
        raise ValueError("two or more dyes have the same spectrum in these channels, so they cannot be told apart")
    return values


def condition(values):
    """How hard the matrix is to invert (1: no overlap), with each dye's column at length 1."""
    values = np.asarray(values, np.float64)
    return float(np.linalg.cond(values / np.linalg.norm(values, axis=0)))


def alike(matrix):
    """[(dye, dye, similarity)]: the pairs whose spectra are nearly the same."""
    v = np.asarray(matrix["values"], np.float64)
    v = v / np.linalg.norm(v, axis=0)
    s = v.T @ v
    d = matrix["dyes"]
    return [(d[i], d[j], float(s[i, j])) for i in range(len(d)) for j in range(i + 1, len(d)) if s[i, j] > SAME]


def rename_channels(matrix, names):
    """The matrix with its channels renamed ({old: new}; others stay), e.g. for a protocol."""
    return {**matrix, "channels": [names.get(c, c) for c in matrix["channels"]]}


# ---- which channel is which -------------------------------------------------------------------

def _shared_words(a, b):
    n = 0
    for x, y in zip(reversed(a.casefold().split()), reversed(b.casefold().split())):
        if x != y:
            break
        n += 1
    return n


def match_channels(matrix, names, emission=None):
    """The name in `names` for each channel of the matrix. Bands of a lambda stack are matched
    by their order, and their wavelengths checked; other channels by name, or by the words
    their names end in ("day2 GFP" for "day1 GFP")."""
    names, emission = list(names), emission or {}
    wanted = matrix["channels"]
    if matrix.get("lambda"):
        if len(names) != len(wanted):
            raise ValueError(f"the mixing matrix is for a lambda stack of {len(wanted)} bands, and the image has "
                             f"{len(names)} channel(s). Tick only the lambda stack, taken with the same bands")
        for name, nm in zip(names, matrix.get("nm") or []):
            here = emission.get(name)
            if nm and here and abs(here - nm) > NM_TOLERANCE:
                raise ValueError(f"the mixing matrix was measured with other bands: {nm:g} nm, where this image "
                                 f"has {here:g} nm")
        return names
    out = []
    for want in wanted:
        if want in names:
            out.append(want)
            continue
        shared = {n: _shared_words(want, n) for n in names if n not in wanted}
        best = max(shared.values(), default=0)
        found = [n for n, k in shared.items() if k == best and k > 0]
        if len(found) != 1:
            raise ValueError(f"no channel matches {want} of the mixing matrix (the image has {', '.join(names)}). "
                             "Tick every channel the matrix was measured in")
        out.append(found[0])
    if len(set(out)) != len(out):
        raise ValueError("two channels of the mixing matrix match the same channel of the image")
    return out


def outputs(params, names, emission=None):
    """{channel: its emission in nm or None} after the step, in order: the dyes, then the
    channels the matrix does not use."""
    emission = emission or {}
    matrix = params["matrix"]
    if not matrix:
        return {n: emission.get(n) for n in names}
    values = check_matrix(matrix)
    # A protocol asks before the lambda stack is split into bands: it is then one channel.
    used = list(names) if matrix.get("lambda") else match_channels(matrix, names, emission)
    out = {}
    for d, column in zip(matrix["dyes"], values.T):
        k = int(np.argmax(column))
        nm = emission.get(used[k]) if len(used) == len(column) else None
        out[clean_name(d)] = nm or (matrix.get("nm") or [None] * len(column))[k]
    if params["unexplained"]:
        out[UNEXPLAINED] = None
    for n in names:
        if n not in used:
            if n in out:
                raise ValueError(f"{n} is both a dye and a channel that is not unmixed: rename the dye")
            out[n] = emission.get(n)
    return out


def made_by(steps):
    """The channels that unmixing steps make ({"key", "params"} each): dyes, and what is
    unexplained."""
    out = []
    for s in steps or []:
        if isinstance(s, dict) and s.get("key") == KEY and s.get("enabled", True):
            params = s.get("params") or {}
            out += [clean_name(d) for d in (params.get("matrix") or {}).get("dyes") or []]
            out += [UNEXPLAINED] if params.get("unexplained") else []
    return out


# ---- a dye's spectrum from a control -----------------------------------------------------------

def _ceiling(a):
    """The value at which the pixels of an integer image are saturated, or None."""
    a = np.asarray(a)
    if a.dtype.kind not in "iu" or not a.size:
        return None
    top = int(a.max())
    # Cameras write 12 or 14 bits into 16-bit images.
    return top if top in (255, 1023, 4095, 16383, 65535) else None


def _stained(signal, ok):
    """(brightness, mask) of the stained parts of a control, whatever share of the field they
    cover: cells that fill it, or a few beads. Those are the pixels at least half as bright as
    the brightest ones that stand out from the noise."""
    size = [1] * (signal.ndim - 2) + [3] * min(signal.ndim, 2)
    smooth = ndi.uniform_filter(signal, size, mode="nearest")
    there = ok & (smooth > 6 * _noise(signal) / np.sqrt(np.prod(size)))
    n = int(there.sum())
    if n < MIN_STAINED:
        raise ValueError("the control is no brighter than its background")
    bright = np.sort(smooth[there])[-max(MIN_STAINED, n // 1000):]
    high = float(np.median(bright))
    return high, there & (smooth >= 0.5 * high)


def reference(channels, mask=None, background=None):
    """(spectrum, info): how bright a dye is in each of `channels` (arrays of one shape),
    1 in its brightest, from an image where it is the only dye, or from the pixels in `mask`.

    The brightest pixels are used, without saturated ones, and the background is taken off:
    `background` (the camera's offset), or, when None, each channel's level in the darkest
    tenth of the image."""
    arrays = [np.asarray(c) for c in channels]
    shape = arrays[0].shape
    if any(a.shape != shape for a in arrays):
        raise ValueError("the control's channels differ in size")
    if mask is not None and np.shape(mask) != shape:
        raise ValueError(f"the marked region {np.shape(mask)} is not the size of the image {shape}")
    ok = np.ones(shape, bool)
    for a in arrays:
        top = _ceiling(a)
        if top is not None:
            ok &= a < top
        elif a.dtype.kind == "f":
            ok &= np.isfinite(a)
    total = np.zeros(shape, np.float64)
    for a in arrays:
        total += np.where(ok, a, 0)
    if background is None:
        # Chosen on a smoothed image: picking single dark pixels would pick their noise.
        smooth = np.sum([np.nan_to_num(a.astype(np.float64)) for a in arrays], 0)
        smooth = ndi.uniform_filter(smooth, [1] * (smooth.ndim - 2) + [9] * min(smooth.ndim, 2), mode="nearest")
        dark = ok & (smooth <= np.percentile(smooth[ok], 10)) if ok.any() else ok
        level = np.array([a[dark].mean(dtype=np.float64) if dark.any() else 0.0 for a in arrays])
    else:
        level = np.full(len(arrays), float(background))
    inside = ok if mask is None else ok & np.asarray(mask, bool)
    n_inside = int(np.asarray(mask, bool).sum()) if mask is not None else int(np.prod(shape))
    if not inside.any():
        raise ValueError("every pixel of the control is saturated: take it again with less light")
    signal = total[inside] - level.sum()
    if mask is None:
        high, use = _stained(total - level.sum(), inside)
    else:
        high, use = float(signal.mean()), inside
    if high <= 0 or not use.any():
        raise ValueError("the control is no brighter than its background")
    spectrum = np.array([a[use].mean(dtype=np.float64) for a in arrays]) - level
    spectrum = np.clip(spectrum, 0, None)
    if spectrum.max() <= 0:
        raise ValueError("the control is no brighter than its background")
    info = {"pixels": int(use.sum()), "saturated": 1 - float(inside.sum()) / n_inside,
            "brightness": float(spectrum.max()), "peak": int(np.argmax(spectrum)),
            "background": [round(float(v), 3) for v in level]}
    return spectrum / spectrum.max(), info


def estimate(channels, n, offset=0.0, iterations=100, seed=0):
    """The spectra of `n` dyes (channels × dyes, 1 in each one's brightest channel) from the
    mixed image alone, in order of their brightest channel.

    Start: successive projections (Araújo et al. 2001) find the pixels whose spectra are the
    most different from each other, the places where one dye dominates. Then non-negative
    matrix factorisation for photon noise (Lee & Seung 1999) refines them on all the sampled
    pixels. It works when every dye has places of its own; a dye that is only ever seen
    together with another cannot be told from it."""
    n = int(n)
    if n < 1 or n > len(channels):
        raise ValueError(f"{n} dyes cannot be estimated from {len(channels)} channel(s): at least as many channels "
                         "as dyes are needed")
    pixels = _sample(channels, offset, seed)
    start = _purest(pixels, n)
    rng = np.random.default_rng(seed)
    if pixels.shape[1] > 15000:
        pixels = pixels[:, rng.choice(pixels.shape[1], 15000, replace=False)]
    y = pixels + 1e-6
    m = start + 1e-6
    x = np.maximum(np.linalg.pinv(m) @ y, 0.01 * y.mean(0))
    for _ in range(int(iterations)):
        x *= (m.T @ (y / (m @ x))) / m.sum(0)[:, None]
        m *= ((y / (m @ x)) @ x.T) / np.maximum(x.sum(1), 1e-12)
        size = m.sum(0)
        m /= size
        x *= size[:, None]
    m = m / m.max(0)
    centre = (m * np.arange(len(m))[:, None]).sum(0) / m.sum(0)
    return m[:, np.lexsort((centre, m.argmax(0)))]


def _sample(channels, offset, seed):
    """Pixels to estimate from (channels × pixels): binned 2 × 2 against noise, from up to 8
    planes, without saturated ones and without the darkest 30 %."""
    arrays = [np.asarray(c) for c in channels]
    h, w = arrays[0].shape[-2:]
    if any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("the channels differ in size")
    flat = [a.reshape(-1, h, w) for a in arrays]
    planes = np.unique(np.linspace(0, len(flat[0]) - 1, min(8, len(flat[0]))).astype(int))
    b = 2 if min(h, w) >= 64 else 1
    h, w = h // b * b, w // b * b
    out, keep = [], None
    for a in flat:
        part, top = a[planes][:, :h, :w], _ceiling(a)
        blocks = part.astype(np.float32).reshape(len(planes), h // b, b, w // b, b)
        out.append(blocks.mean((2, 4)).ravel())
        fine = np.isfinite(out[-1]) if top is None else blocks.max((2, 4)).ravel() < top
        keep = fine if keep is None else keep & fine
    y = np.clip(np.stack(out)[:, keep] - np.float32(offset), 0, None).astype(np.float64)
    total = y.sum(0)
    y = y[:, total > max(np.percentile(total, 30), 0)] if y.size else y
    if y.shape[1] < 100:
        raise ValueError("too few pixels with signal to estimate the spectra from")
    if y.shape[1] > 60000:
        y = y[:, np.random.default_rng(seed).choice(y.shape[1], 60000, replace=False)]
    return y


def _purest(y, n, near=60):
    """`n` spectra (columns) at the corners of the cloud of the pixels' spectra."""
    total = y.sum(0)
    y = y[:, total > np.percentile(total, 40)]
    near = min(near, max(1, y.shape[1] // (4 * n)))
    # Less noise: keep only the n strongest components, with photon noise evened out.
    weight = np.sqrt(y.mean(1, keepdims=True) + 1e-9)
    u = np.linalg.svd(y / weight, full_matrices=False)[0][:, :n]
    d = np.clip(u @ (u.T @ (y / weight)) * weight, 1e-12, None)
    d /= d.sum(0)
    rest, found = d.copy(), []
    for _ in range(n):
        far = np.argsort((rest ** 2).sum(0))[-near:]  # the most extreme, and of them the most typical
        gaps = ((d[:, far, None] - d[:, None, far]) ** 2).sum(0)
        corner = d[:, [far[np.argmin(gaps.mean(1))]]]
        close = np.argsort(((d - corner) ** 2).sum(0))[:near]
        spectrum = y[:, close].sum(1)
        found.append(spectrum / spectrum.sum())
        q, _ = np.linalg.qr(np.array(found).T)
        rest = d - q @ (q.T @ d)
    return np.array(found).T


def dye_names(values, channels, nm=None, taken=()):
    """Names for estimated dyes, after the channel each is brightest in: "590 nm", or the
    channel's own name."""
    out = []
    for column in np.asarray(values).T:
        k = int(np.argmax(column))
        base = f"{nm[k]:g} nm" if nm and nm[k] else clean_name(channels[k])
        name, i = base, 2
        while name.casefold() in {t.casefold() for t in (*out, *taken)}:
            name, i = f"{base} ({i})", i + 1
        out.append(name)
    return out


# ---- solving ----------------------------------------------------------------------------------

def least_squares(y, m):
    """Amounts (dyes × pixels) of `y` (channels × pixels)."""
    return (np.linalg.pinv(np.asarray(m, np.float64)).astype(np.float32) @ np.asarray(y, np.float32))


def poisson(y, m, iterations=200, be=None, check=None):
    """Non-negative amounts of `y` (channels × pixels) that are the most likely for photon
    noise; returns (amounts, iterations used). Stops early when they no longer change."""
    from .. import _restoration as R

    be = be or R.backend(gpu=False)
    m64 = np.asarray(m, np.float64)
    y = np.clip(np.asarray(y, np.float32), 0, None)
    # Start from least squares, kept above 0 (a 0 could never grow again).
    start = least_squares(y, m64)
    floor = 1e-2 * y.mean(0, keepdims=True) + 1e-6
    x = be.asarray(np.maximum(start, floor))
    y_, m_ = be.asarray(y), be.asarray(m64.astype(np.float32))
    mt = be.asarray((m64 / m64.sum(0)).T.astype(np.float32))
    used = 0
    for used in range(1, int(iterations) + 1):
        new = x * (mt @ (y_ / be.clamp_min(m_ @ x, 1e-6)))
        if used % 10 == 0:
            if check:
                check(used / iterations)
            change = float(abs(new - x).sum()) / max(float(x.sum()), 1e-12)
            if change < TOLERANCE:
                x = new
                break
        x = new
    return be.numpy(x), used


# ---- the step -----------------------------------------------------------------------------------

def _noise(plane):
    """Noise of a plane (robust, from neighbouring pixels)."""
    d = np.diff(np.asarray(plane, np.float32), axis=-1)
    return float(np.median(np.abs(d - np.median(d))) / 0.6745 / np.sqrt(2)) if d.size else 0.0


def unmix_stack(stack, params, progress):
    """The Processing step: returns (stack, records, summary)."""
    from .. import _restoration as R

    progress = progress or (lambda f, m="": None)
    matrix = params["matrix"]
    if not matrix:
        raise ValueError(NO_MATRIX)
    m = check_matrix(matrix)
    result_names = outputs(params, stack.channels, stack.emission)
    used = match_channels(matrix, stack.channels, stack.emission)
    dyes = [clean_name(d) for d in matrix["dyes"]]
    arrays = [np.asarray(stack.channels[n]) for n in used]
    offset = np.float32(params["offset"])
    shape, size = stack.shape, int(np.prod(stack.shape))
    poissonian = params["method"] == POISSON
    be = R.backend(gpu=params["gpu"]) if poissonian else R.backend(gpu=False)

    out = {d: np.empty(shape, np.float32) for d in dyes}
    unexplained = np.empty(shape, np.float32) if params["unexplained"] else None
    flat = [a.reshape(-1) for a in arrays]
    saturated = np.zeros(size, bool)
    for a in flat:
        top = _ceiling(a)
        if top is not None:
            saturated |= a >= top
    negative = np.zeros(len(dyes))
    left, signal = np.zeros(len(used)), np.zeros(len(used))
    iterations = 0
    chunk = max(1, CHUNK // max(1, len(used) // 8))
    for begin in range(0, size, chunk):
        part = slice(begin, min(size, begin + chunk))

        def tell(f, part=part):
            progress((part.start + f * (part.stop - part.start)) / size, "unmixing")

        tell(0.0)
        y = np.stack([a[part].astype(np.float32) for a in flat]) - offset
        if poissonian:
            x, n = poisson(y, m, params["iterations"], be, tell)
            iterations = max(iterations, n)
        else:
            x = least_squares(y, m)
            negative += (x < 0).sum(1)
        for d, row in zip(dyes, x):
            out[d].reshape(-1)[part] = row
        rest = y - m.astype(np.float32) @ x
        if unexplained is not None:
            unexplained.reshape(-1)[part] = np.sqrt((rest ** 2).mean(0))
        # What the matrix leaves unexplained, on average (which noise is not), where there is signal.
        total = y.sum(0)
        bright = total >= 0.5 * np.percentile(total, 99)
        left += rest[:, bright].sum(1, dtype=np.float64)
        signal += np.clip(y[:, bright], 0, None).sum(1, dtype=np.float64)

    records, notes = [], []
    cond = condition(m)
    if cond > HARD:
        notes.append(f"the dyes overlap strongly (condition number {cond:.0f}), so noise is amplified")
    notes += [f"{a} and {b} have nearly the same spectrum" for a, b, _ in alike(matrix)]
    clipped = float(saturated.mean())
    if clipped > SATURATED_SHARE:
        notes.append(f"{clipped:.1%} of the pixels are saturated; their amounts are wrong")
    # The noise that unmixing leaves in each dye, from the noise of the channels.
    middle = tuple(s // 2 for s in shape[:-2])
    noise = np.array([_noise(a[middle]) for a in arrays])
    spread = np.sqrt((np.linalg.pinv(m) ** 2) @ noise ** 2)
    dim = []
    for i, d in enumerate(dyes):
        peak = int(np.argmax(m[:, i]))
        level = float(np.percentile(out[d][middle], 99.5))
        snr = level / spread[i] if spread[i] > 0 else None
        if snr is not None and snr < DIM_SNR:
            dim.append(d)
        row = {"dye": d, "brightest in": used[peak], "noise": round(float(spread[i]), 3),
               "signal / noise": None if snr is None else round(snr, 2)}
        if not poissonian:
            row["negative"] = round(float(negative[i] / size), 4)
        records.append(row)
    if dim:
        notes.append(f"{', '.join(dim)}: hardly above the noise after unmixing; the original channels may be "
                     "more use")
    share = np.where(signal > 0, left / np.maximum(signal, 1e-12), 0.0)
    # Only channels that hold a real part of the signal: elsewhere a share means nothing.
    share = np.where(signal > 0.02 * signal.sum(), share, 0.0)
    worst = int(np.argmax(np.abs(share)))
    if abs(share[worst]) > MISSING_SHARE:
        notes.append(f"{abs(share[worst]):.0%} of the signal in {used[worst]} is not explained by the matrix: a dye "
                     "or autofluorescence may be missing from it")
    records[0].update({"condition number": round(cond, 2), "saturated": round(clipped, 5),
                       "largest unexplained share": round(float(share[worst]), 4)})
    if poissonian:
        records[0].update({"iterations": iterations, "run on": be.label})
    if unexplained is not None:
        out[UNEXPLAINED] = unexplained
    channels = {n: out.get(n, stack.channels.get(n)) for n in result_names}
    progress(1.0, "done")
    how = f"Poisson, {iterations} iterations on the {be.label}" if poissonian else "least squares"
    summary = f"{len(used)} channels into {', '.join(dyes)} ({how})"
    if notes:
        summary += ". " + "; ".join(n[0].upper() + n[1:] for n in notes)
    return stack.with_channels(channels, {n: nm for n, nm in result_names.items() if nm}), records, summary


STEP = register(StepSpec(
    key=KEY,
    title=TITLE,
    category="Intensity",
    run=unmix_stack,
    outputs=outputs,
    description=(
        "Separates dyes that are seen in each other's channels (bleed-through), or the dyes in a "
        "lambda stack, using the spectrum of each dye: estimated from the image itself, or measured "
        "in marked regions or single-stained controls. Makes one channel per dye. Put it after "
        "illumination correction and registration, and before deconvolution or deep-learning restoration."),
    params=(
        Param("method", "Method", "choice", POISSON, "Poisson: amounts are never negative and photon noise is "
              "weighed correctly. Least squares: instant, but noise gives negative amounts",
              options=(POISSON, LEAST_SQUARES)),
        Param("iterations", "Iterations", "int", 200, "Most iterations of the Poisson method; it stops earlier "
              "when the amounts no longer change", minimum=10, maximum=5000, step=50),
        Param("offset", "Camera offset", "float", 0.0, "The camera's reading with no light, in the image's "
              "intensity units; it is taken off before unmixing (often about 100 on sCMOS cameras, 0 on "
              "confocals)", minimum=0.0, maximum=1e6, step=1.0, decimals=1),
        Param("unexplained", "Show what is unexplained", "bool", False, "Also make an image of the signal the matrix "
              "does not explain. It should look like noise; structures in it mean a dye or "
              "autofluorescence is missing"),
        Param("gpu", "Use the GPU", "bool", True, "Runs the Poisson method on the graphics card when there is one"),
        Param("matrix", "Mixing matrix", "mapping", {}, "How bright each dye is in each channel (see Mixing matrix "
              "below)", unset="Not given yet: see Mixing matrix below"),
    ),
))
