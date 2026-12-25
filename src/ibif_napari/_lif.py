"""Leica LIF reader (via bioio-lif). A project with several images asks which to open."""
from __future__ import annotations

import numpy as np

from ._bioio import NO_LAYERS, Scene, import_reader, read_scene, scene_layers, stem_of

# Leica LUT names that are also napari colormaps.
_LUTS = {"red", "green", "blue", "cyan", "magenta", "yellow", "gray", "grey"}


def read_lif(path, reader=None, choose=None):
    """Read a LIF file. `reader` (a bioio-lif Reader) and `choose` (the image chooser,
    see `_chooser.choose_images`) can be passed for testing."""
    if reader is None:
        reader = import_reader("bioio_lif", "bioio-lif", "Leica LIF")(str(path))
    if choose is None:
        from ._chooser import choose_images as choose
    stem = stem_of(path)
    lambdas = _lambda_images(path, reader)
    scenes = [_lambda_scene(path, reader, i, lambdas[i]) if i in lambdas else read_scene(reader, i)
              for i in range(len(reader.scenes))]
    stack = False
    if len(scenes) > 1:
        picked = choose(stem, scenes)
        if picked is None:  # cancelled
            return NO_LAYERS
        indices, stack = picked
        scenes = [scenes[i] for i in indices]
    luts = _lut_names(path, [s.index for s in scenes])
    intervals = _intervals(path, [s.index for s in scenes if s.time_interval_s is None])
    for s in scenes:
        if s.time_interval_s is None:
            s.time_interval_s = intervals.get(s.index)
    for s in scenes:
        s.colormaps = [
            ("gray" if lut.lower() == "grey" else lut.lower()) if lut and lut.lower() in _LUTS else None
            for lut in luts.get(s.index, [])
        ]
    return scene_layers(scenes, stem, str(path), stack=stack)


# ---- lambda stacks -------------------------------------------------------------------------
#
# bioio-lif has no wavelength axis, so an image with one (emission "λ", or excitation "Λ") is
# read through liffile, plane by plane when shown.

def _file_index(reader, scene):
    return list(getattr(reader, "_image_indices", None) or range(scene + 1))[scene]


def _lambda_images(path, reader):
    """{scene index: its wavelength axis in the file} of the images that are lambda stacks."""
    try:
        from liffile import LifFile
    except ImportError:
        return {}
    out = {}
    try:
        with LifFile(str(path)) as lif:
            for i in range(len(reader.scenes)):
                sizes = lif.images[_file_index(reader, i)].sizes
                axis = next((a for a in ("λ", "Λ") if sizes.get(a, 1) > 1), None)
                if axis:
                    out[i] = axis
    except Exception:  # not a file liffile can read (e.g. a test's stand-in reader)
        return {}
    return out


def _read_planes(path, index, selection, dims):
    from liffile import LifFile

    with LifFile(str(path)) as lif:
        frames = lif.images[index].frames(**selection)
        data, have = frames.asarray(), list(frames.dims)
    return np.transpose(data, [have.index(d) for d in dims])


def _lambda_scene(path, reader, i, axis):
    """A `Scene` of a lambda stack, with its bands along "L"."""
    import dask.array as da
    from dask import delayed
    from liffile import LifFile

    index = _file_index(reader, i)
    with LifFile(str(path)) as lif:
        image = lif.images[index]
        sizes, coords, dtype = dict(image.sizes), image.coords, image.dtype
    other = [d for d in sizes if d not in ("T", "C", axis, "Z", "Y", "X")]
    if other:
        raise ValueError(f"{reader.scenes[i]}: a lambda stack with the axes {', '.join(sizes)} cannot be opened")
    lead = [d for d in ("T", "C", axis, "Z") if d in sizes]
    plane = [d for d in ("Y", "X") if d in sizes]
    if len(plane) != 2:
        raise ValueError(f"{reader.scenes[i]}: a lambda scan of a line cannot be opened")
    shape = tuple(sizes[d] for d in lead)
    blocks = np.empty(shape + (1, 1), object)
    for at in np.ndindex(*shape):
        blocks[at + (0, 0)] = da.from_delayed(
            delayed(_read_planes)(str(path), index, dict(zip(lead, map(int, at))), plane),
            shape=(sizes["Y"], sizes["X"]), dtype=dtype).reshape((1,) * len(lead) + (sizes["Y"], sizes["X"]))
    names = [str(n) for n in coords["C"]] if "C" in coords and "C" in sizes else []

    def step_um(d):
        c = np.asarray(coords[d], float) if d in coords else np.empty(0)
        return float(abs(c[1] - c[0]) * 1e6) or None if len(c) > 1 else None

    return Scene(
        index=i, name=str(reader.scenes[i]), data=da.block(blocks.tolist()),
        axes="".join("L" if d == axis else d for d in lead + plane),
        channel_names=[f"lambda {n}" for n in names], zyx_um=(step_um("Z"), step_um("Y"), step_um("X")),
        time_interval_s=None, bands_nm=_nanometres(coords.get(axis), sizes[axis]))


def _nanometres(values, n):
    """Wavelengths in nm (Leica files store metres), or None if they are not wavelengths."""
    if values is None or len(values) != n:
        return None
    nm = np.asarray(values, float)
    if nm.max() < 1e-3:
        nm = nm * 1e9
    return [round(float(v), 2) for v in nm] if 200 <= nm.min() and nm.max() <= 2500 else None


def _lut_names(path, indices):
    """Each image's channel colours (Leica LUT names), ordered like the channels."""
    try:
        from liffile import LifFile
    except ImportError:
        return {}
    out = {}
    try:
        with LifFile(str(path)) as lif:
            for i in indices:
                elements = lif.images[i].xml_element.findall(
                    "./Data/Image/ImageDescription/Channels/ChannelDescription"
                )
                elements.sort(key=lambda el: int(el.attrib.get("BytesInc", 0)))
                out[i] = [el.attrib.get("LUTName", "") for el in elements]
    except Exception:
        return {}
    return out


def _intervals(path, indices):
    """Seconds between time points of each image, from its T dimension (bioio-lif only
    reports it for plate scans), or {} if unknown."""
    if not indices:
        return {}
    try:
        from liffile import LifFile
    except ImportError:
        return {}
    out = {}
    try:
        with LifFile(str(path)) as lif:
            for i in indices:
                times = lif.images[i].coords.get("T")
                if times is not None and len(times) > 1:
                    step = float(np.mean(np.diff(np.asarray(times, float))))
                    if np.isfinite(step) and step > 0:
                        out[i] = step
    except Exception:
        return {}
    return out
