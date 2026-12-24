"""Illumination correction as a Processing step.

Most microscopes light the field unevenly, brighter in the middle than at the edges. BaSiC
(Peng et al. 2017; `_basic.py`) estimates that pattern from the images themselves: every
plane, time point and position was taken through the same optics, so what they share is the
shading and what differs is the sample. Each channel gets its own flat-field, and the images
are divided by it:

    corrected = (image - camera offset - dark-field) / flat-field + camera offset

The flat-field has mean 1, so the overall brightness stays as it was. The correction is an
estimate of a smooth pattern, not a network's picture: intensities can be measured on the
result. It needs several images of the field; with one there is nothing to compare, and the
step says so. A field found on one image can be reused on others (the `field` setting).

*Z intensity decay* is separate from BaSiC: light is lost with depth, so deeper planes are
dimmer. One exponential is fitted to the contrast of the planes and undone. It cannot tell
light lost with depth from less stain with depth, so it is off by default.
"""
from __future__ import annotations

import numpy as np

from . import _basic, register
from .base import Param, StepSpec

KEY = "illumination"
TITLE = "Illumination correction (BaSiC)"
WORKING = 128  # BaSiC's working size, px
GRID = 32  # fields are smooth: they are kept, and applied, from this many values a side
MIN_IMAGES, FEW_IMAGES, MAX_IMAGES = 3, 10, 200
MAX_GAIN = 10.0  # of the Z decay correction
FLOOR = 0.05  # of the flat-field: darker corners hold no signal to restore
EVERY, EACH = "every position", "each position on its own"
OUTER_LAST = "TZYX"


def _bins(a, axis, n):
    size = a.shape[axis]
    edges = np.round(np.linspace(0, size, n + 1)).astype(int)
    total = np.add.reduceat(a, edges[:-1], axis=axis)
    shape = [1] * a.ndim
    shape[axis] = n
    return total / np.diff(edges).reshape(shape)


def _small(plane, n=WORKING):
    """A plane averaged down (or, when small, resized) to n x n."""
    plane = np.asarray(plane, np.float64)
    if min(plane.shape) >= 4 * n:
        return _bins(_bins(plane, 0, n), 1, n)
    from skimage.transform import resize

    return resize(plane, (n, n), order=1, preserve_range=True, anti_aliasing=True, mode="edge")


def _to_grid(field):
    k = WORKING // GRID
    return np.round(field.reshape(GRID, k, GRID, k).mean((1, 3)).astype(np.float64), 5)


def _weights(size, n):
    """The matrix that takes n values at the centres of equal cells to `size` pixel centres,
    linearly, going on in a straight line past the outer centres."""
    at = (np.arange(size) + 0.5) / size * n - 0.5
    low = np.clip(np.floor(at).astype(int), 0, n - 2)
    w = np.zeros((size, n), np.float32)
    w[np.arange(size), low] = 1 - (at - low)
    w[np.arange(size), low + 1] = at - low
    return w


def expand(grid, shape):
    """A field kept as a grid, at the image's size (Y, X)."""
    grid = np.asarray(grid, np.float32)
    return _weights(shape[0], grid.shape[0]) @ grid @ _weights(shape[1], grid.shape[1]).T


def check_field(entry, channel):
    """The grids (flat, dark) of a saved field, or ValueError."""
    try:
        flat = np.asarray(entry["flat"], np.float64)
        dark = np.zeros_like(flat) if entry.get("dark") is None else np.asarray(entry["dark"], np.float64)
    except (TypeError, KeyError, ValueError, AttributeError):
        raise ValueError(f"the saved illumination field of {channel} cannot be read") from None
    if flat.ndim != 2 or min(flat.shape) < 2 or max(flat.shape) > 1024 or dark.shape != flat.shape \
            or not np.isfinite(flat).all() or not np.isfinite(dark).all() or flat.min() <= 0:
        raise ValueError(f"the saved illumination field of {channel} is not valid")
    return flat, dark


def match_field(fields, channel):
    """The name in `fields` that belongs to `channel`: the same name, or, for another image
    of the same kind ("day2 GFP" for "day1 GFP"), the only one that ends in the same word."""
    if channel in fields:
        return channel
    words = channel.split()
    last = words[-1].lower() if words else ""
    found = [n for n in fields if n.split() and n.split()[-1].lower() == last]
    if len(found) == 1:
        return found[0]
    raise ValueError(f"the saved illumination field has no channel that matches {channel} "
                     f"(it has {', '.join(fields)})")


def estimate(planes, offset=0.0, smoothness=1.0, darkfield=False, progress=None):
    """(flat grid, dark grid, number of images used) from a list of functions that each give
    one plane (so that only the planes used are read)."""
    pick = np.unique(np.linspace(0, len(planes) - 1, min(len(planes), MAX_IMAGES)).astype(int))
    small = []
    for i, k in enumerate(pick):
        if progress:
            progress(i / len(pick))
        s = np.clip(_small(planes[k]()) - offset, 0, None)
        if np.isfinite(s).all() and s.mean() > 0:
            small.append(s)
    if len(small) < MIN_IMAGES:
        raise ValueError(
            f"illumination correction needs at least {MIN_IMAGES} images of the field (planes, time points "
            f"or positions) to tell shading from the sample, and {FEW_IMAGES} or more is better; there "
            f"{'is' if len(small) == 1 else 'are'} {len(small)} here. Estimate the field on an image with "
            f"more, and reuse it on this one")
    flat, dark = _basic.fit(np.stack(small), smoothness, darkfield)
    return np.maximum(_to_grid(flat), FLOOR), _to_grid(dark), len(small)


def _contrast(plane):
    """How bright the plane's objects are above its background, and its noise."""
    from scipy.ndimage import uniform_filter

    step = max(1, int(np.sqrt(plane.size / 250_000)))
    p = plane[::step, ::step]  # noise widens the spread, more so in dim planes: average it out
    low, high = np.percentile(uniform_filter(plane, 5)[::step, ::step], (5, 99))
    noise = np.median(np.abs(np.diff(p, axis=1))) / 0.6745 / np.sqrt(2)
    return high - low, noise


def z_gains(contrast, noise, dz):
    """(gain of each plane, decay per µm) undoing one exponential fitted (Theil-Sen, so odd
    planes do not matter) to the planes whose objects stand out of the noise. The brightest
    end keeps its brightness."""
    contrast, noise = np.asarray(contrast, float), np.asarray(noise, float)
    z = np.arange(len(contrast)) * dz
    seen = (contrast > 2 * noise) & (contrast > 0)  # averaged noise alone spans about 0.8 of it
    if seen.sum() < 3:
        return np.ones(len(z)), None
    zs, logs = z[seen], np.log(contrast[seen])
    i, j = np.triu_indices(len(zs), 1)
    slope = float(np.median((logs[j] - logs[i]) / (zs[j] - zs[i])))
    gain = np.exp(-slope * z)
    return np.minimum(gain / gain.min(), MAX_GAIN), -slope


def correct_stack(stack, params, progress):
    """The Processing step: returns (stack, records, summary)."""
    progress = progress or (lambda f, m="": None)
    axes = stack.axes
    if "Y" not in axes or "X" not in axes:
        raise ValueError("illumination correction needs images with Y and X axes")
    shading = params["flatfield"] or params["darkfield"]
    if not shading and not params["z_decay"]:
        raise ValueError("illumination correction: tick at least one correction")
    if params["z_decay"] and "Z" not in axes:
        raise ValueError("the Z intensity decay correction needs a Z stack")
    outer = [i for i, a in enumerate(axes) if a not in OUTER_LAST]
    inner = [axes.index(a) for a in OUTER_LAST if a in axes]
    order = outer + inner
    offset, fields = params["offset"], params["field"] or {}
    dz = float(stack.spacing.get("Z") or 1.0)
    out, records, notes = {}, [], []
    for c, (name, data) in enumerate(stack.channels.items()):
        def tell(f, m, c=c, name=name):
            progress((c + f) / len(stack.channels), f"{name}: {m}")

        moved = np.transpose(np.asarray(data), order)
        lead, (h, w) = moved.shape[:-2], moved.shape[-2:]
        positions = list(np.ndindex(*lead[:len(outer)]))
        rest = list(np.ndindex(*lead[len(outer):]))  # T and Z, whichever there are
        groups = [positions] if params["estimate_from"] == EVERY else [[p] for p in positions]
        if fields and shading:
            groups = [positions]
        result = np.empty(moved.shape, np.float32)
        for g, group in enumerate(groups):
            def part(f, m, g=g):
                tell((g + f) / len(groups), m)

            row = {"channel": name}
            if len(groups) > 1:
                row.update({axes[i]: int(p) for i, p in zip(outer, group[0])})
            flat_grid, dark_grid = np.ones((2, 2)), np.zeros((2, 2))
            if shading and fields:
                source = match_field(fields, name)
                flat_grid, dark_grid = check_field(fields[source], source)
                row["field from"] = source
            elif shading:
                planes = [lambda p=p, r=r: moved[p + r] for p in group for r in rest]
                flat_grid, dark_grid, used = estimate(
                    planes, offset, params["smoothness"], params["darkfield"],
                    lambda f: part(0.4 * f, "estimating the shading"))
                row["images used"] = used
                if used < FEW_IMAGES:
                    notes.append(f"{name}: estimated from only {used} images; check the field")
            if not params["flatfield"]:
                flat_grid = np.ones_like(flat_grid)
            if not params["darkfield"]:
                dark_grid = np.zeros_like(dark_grid)
            flat = np.maximum(expand(flat_grid, (h, w)), np.float32(FLOOR))
            dark = expand(dark_grid, (h, w)) + np.float32(offset)
            if shading:
                row.update({"field darkest": round(float(flat.min()), 3),
                            "field brightest": round(float(flat.max()), 3),
                            "field": {"flat": np.asarray(flat_grid).tolist(),
                                      "dark": np.asarray(dark_grid).tolist() if params["darkfield"] else None}})
            decays = []
            for n, p in enumerate(group):
                measured = {}
                for k, r in enumerate(rest):
                    part(0.4 + 0.6 * (n + k / len(rest)) / len(group), "correcting")
                    plane = (moved[p + r].astype(np.float32) - dark) / flat
                    result[p + r] = plane
                    if params["z_decay"]:
                        measured.setdefault(r[-1], []).append(_contrast(plane))
                if params["z_decay"]:
                    by_z = np.array([np.mean(measured[z], axis=0) for z in sorted(measured)])
                    gain, decay = z_gains(by_z[:, 0], by_z[:, 1], dz)
                    decays.append(decay)
                    # axes of result[p]: (T,) Z, Y, X
                    result[p] *= gain.astype(np.float32)[:, None, None]
            if params["z_decay"]:
                known = [d for d in decays if d is not None]
                row["Z decay (1/µm)" if "Z" in stack.spacing else "Z decay (1/plane)"] = \
                    [None if d is None else round(d, 5) for d in decays]
                if len(known) < len(decays):
                    notes.append(f"{name}: too little signal to measure the Z decay "
                                 f"{'in some positions' if known else ''}".rstrip())
            records.append(row)
        if offset:
            result += np.float32(offset)
        out[name] = np.transpose(result, np.argsort(order))
    progress(1.0, "done")
    said = []
    for r in records:
        if "field darkest" in r:
            where = "".join(f" {a}{r[a] + 1}" for a in axes if a in r)
            said.append(f"{r['channel']}{where} field {r['field darkest']:.2f} to {r['field brightest']:.2f}")
    summary = "; ".join(said[:4]) + ("…" if len(said) > 4 else "")
    if params["z_decay"]:
        summary += ("; " if summary else "") + "Z decay corrected"
    if notes:
        summary += ". " + "; ".join(dict.fromkeys(notes))
    return stack.with_channels(out), records, summary


def fields_of(metadata):
    """{channel: {"flat", "dark"}}: the fields the illumination step used to make a layer
    (all channels of its run; the first position's when each had its own)."""
    out = {}
    for step in (metadata or {}).get("ibif_processing") or []:
        if isinstance(step, dict) and step.get("key") == KEY:
            for r in step.get("records") or []:
                if r.get("field"):
                    out.setdefault(r["channel"], r["field"])
    return out


STEP = register(StepSpec(
    key=KEY,
    title=TITLE,
    category="Intensity",
    run=correct_stack,
    local=True,
    description=(
        "Corrects uneven illumination across the field, as BaSiC estimates it from the images "
        "themselves (Peng et al. 2017), and, if ticked, the loss of intensity with depth in Z "
        "stacks. Needs several images of the same field: planes, time points or positions (10 or "
        "more is best). Put it first in the pipeline, before anything that moves the image."),
    params=(
        Param("flatfield", "Flat-field", "bool", True, "Correct the uneven brightness across the field"),
        Param("darkfield", "Dark-field", "bool", False, "Also correct a pattern the camera adds to every "
              "image. Needs images of differing brightness; leave it off unless you see such a pattern"),
        Param("offset", "Camera offset", "float", 0.0, "The camera's reading with no light, in the image's "
              "intensity units (often about 100 on sCMOS cameras, 0 on confocals). It is not shaded, so it "
              "is taken off before the correction and put back after", minimum=0.0, maximum=1e6, step=1.0,
              decimals=1),
        Param("smoothness", "Smoothness", "float", 1.0, "How smooth the estimated fields are. If the field "
              "shows cells or tissue, use more images first, then try 2; much higher values leave the "
              "shading in", minimum=0.1, maximum=10.0, step=0.1),
        Param("z_decay", "Z intensity decay", "bool", False, "Correct the dimming with depth in a Z stack "
              "(one exponential per stack). It also flattens real differences in stain with depth"),
        Param("estimate_from", "Estimate from", "choice", EVERY, "Images the field is estimated from: "
              "all positions together (the same optics), or each position separately",
              options=(EVERY, EACH)),
        Param("field", "Field", "mapping", {}, "The field to use: estimated from these images, or one "
              "found before (see Illumination results below)", unset="Estimated from these images"),
    ),
))
