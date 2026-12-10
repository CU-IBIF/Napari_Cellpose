"""Datasets for batch runs, opened without napari: a microscope file's image (or each of
its images, for files holding several) as a list of channels, read lazily by the same
readers the viewer uses, and matched to a protocol's inputs (RQ-PROT-05)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from .record import file_info

SUFFIXES = (".nd2", ".czi", ".lif", ".tif", ".tiff", ".btf")


@dataclass
class Channel:
    name: str  # the channel's name in the file (e.g. "DAPI")
    layer_name: str  # what the viewer calls it ("<file> DAPI")
    data: object  # lazy array, axes as in `axes`
    axes: str  # e.g. "TZYX"
    scale: tuple  # per axis, µm for spatial axes
    emission_nm: float | None = None
    position: int = 0
    metadata: dict = field(default_factory=dict)


@dataclass
class Dataset:
    name: str
    path: str
    channels: list
    image: int = 0  # which image of the file
    notes: list = field(default_factory=list)

    @property
    def axes(self):
        return self.channels[0].axes if self.channels else ""

    @property
    def spatial(self):
        return "".join(a for a in self.axes if a in "ZYX")

    def spacing(self):
        """µm per spatial axis (Z, Y, X order as present)."""
        ch = self.channels[0]
        return tuple(float(s) for a, s in zip(ch.axes, ch.scale) if a in "ZYX")

    def fingerprint(self):
        info = file_info(self.path) or {}
        what = {"path": str(Path(self.path).resolve()), "size": info.get("size"),
                "modified": info.get("modified"), "image": self.image}
        return hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()[:16]

    def describe(self):
        return ", ".join(f"{c.name}" + (f" ({c.emission_nm:g} nm)" if c.emission_nm else "") for c in self.channels)


def find_datasets(paths, pattern="*"):
    """Files to run on: the files given, and in folders the microscope files matching
    `pattern` (sorted)."""
    out = []
    for p in paths:
        p = Path(p)
        if p.is_dir() and p.suffix.lower() != ".ibif":
            out += sorted(f for f in p.glob(pattern) if f.suffix.lower() in SUFFIXES and f.is_file())
        else:
            out.append(p)
    return [str(f) for f in dict.fromkeys(out)]


def open_datasets(path):
    """The dataset(s) in a file: one per image it holds."""
    from .._reader import headless

    with headless():
        return _open_datasets(path)


def _open_datasets(path):
    from .._reader import napari_get_reader

    path = str(path)
    suffix = Path(path).suffix.lower()
    if suffix in (".tif", ".tiff", ".btf"):
        from .._tiff import read_tiff

        every = lambda title, scenes: (list(range(len(scenes))), False)  # noqa: E731
        layer_data = read_tiff(path, ask=lambda info: info.layout, choose=every)
    elif suffix == ".lif":
        from .._lif import read_lif

        layer_data = read_lif(path, choose=lambda title, scenes: (list(range(len(scenes))), False))
    else:
        reader = napari_get_reader(path)
        if reader is None:
            raise ValueError(f"{Path(path).name}: not a file IBIF napari can read")
        layer_data = reader(path)
    images = [ld for ld in layer_data if ld[2] == "image"]
    if not images:
        raise ValueError(f"{Path(path).name}: no images")
    stem = Path(path).stem
    if stem.lower().endswith(".ome"):
        stem = stem[:-4]
    out = []
    for n, (data, kwargs, _) in enumerate(images):
        name = stem if len(images) == 1 else f"{stem} #{n + 1}"
        out.append(Dataset(name, path, _channels(data, kwargs), image=n))
    return out


def _channels(data, kwargs):
    if kwargs.get("rgb"):
        raise ValueError("RGB images cannot be run in a batch yet")
    axis = kwargs.get("channel_axis")
    names = kwargs.get("name")
    metas = kwargs.get("metadata")
    scale = tuple(float(s) for s in kwargs.get("scale") or ())
    if axis is None:
        datas, names, metas = [data], [names], [metas or {}]
    else:
        n = data.shape[axis]
        datas = [data[(slice(None),) * axis + (i,)] for i in range(n)]
    out = []
    for i, (d, layer_name, meta) in enumerate(zip(datas, names, metas)):
        meta = dict(meta or {})
        axes = meta.get("ibif_axes") or "YX"[-d.ndim:]
        sc = scale if len(scale) == d.ndim else (1.0,) * d.ndim
        out.append(Channel(name=str(meta.get("ibif_channel") or layer_name), layer_name=str(layer_name), data=d,
                           axes=axes, scale=sc, emission_nm=meta.get("ibif_emission_nm"), position=i,
                           metadata=meta))
    return out


# ---- matching a protocol's inputs (RQ-PROT-05, D5) ----------------------------------------------

def match_inputs(protocol, dataset):
    """{input: (channel or None, how)} for each of the protocol's dataset inputs: matched
    by name, then emission wavelength within its tolerance, then position in the file if
    the protocol allows it. `how` says how it was matched, or why it was not."""
    out, taken = {}, set()
    channels = dataset.channels
    for key, spec in protocol.inputs.items():
        want = str(spec.get("name") or key)
        found, how = None, None
        same = [c for c in channels if c.name.casefold() == want.casefold() and c.position not in taken]
        if len(same) == 1:
            found, how = same[0], f"by name ({same[0].name})"
        elif len(same) > 1:
            how = f"{len(same)} channels are called {want}"
        if found is None and spec.get("emission_nm"):
            tol = float(spec.get("tolerance_nm") or 15.0)
            near = [c for c in channels if c.emission_nm and abs(float(c.emission_nm) - float(spec["emission_nm"])) <= tol
                    and c.position not in taken]
            if len(near) == 1:
                found = near[0]
                how = f"by emission ({near[0].name}, {near[0].emission_nm:g} nm for {float(spec['emission_nm']):g} nm)"
            elif len(near) > 1:
                how = (f"{len(near)} channels emit within {tol:g} nm of {float(spec['emission_nm']):g} nm: "
                       + ", ".join(c.name for c in near))
        if found is None and protocol.allow_position and spec.get("position") is not None:
            pos = int(spec["position"])
            if pos < len(channels) and pos not in taken:
                found, how = channels[pos], f"by position (channel {pos + 1}, {channels[pos].name})"
        if found is None:
            how = how or (f"no channel called {want}"
                          + (f" or emitting near {float(spec['emission_nm']):g} nm" if spec.get("emission_nm") else "")
                          + f" (the file has {dataset.describe() or 'no channels'})")
        else:
            taken.add(found.position)
        out[key] = (found, how)
    return out


def check_dataset(protocol, dataset):
    """Can the protocol run on this dataset? (ok, lines): the input matches and problems
    (RQ-PROT-04)."""
    lines, ok = [], True
    matches = match_inputs(protocol, dataset)
    used_inputs = _used_inputs(protocol)
    for key, (channel, how) in matches.items():
        if channel is None and key in used_inputs:
            ok = False
            lines.append(f"input {key}: not matched: {how}")
        elif channel is None:
            lines.append(f"input {key}: not matched ({how}); no step uses it")
        else:
            lines.append(f"input {key}: {how}")
    shapes = {(tuple(c.data.shape), c.axes) for k, (c, _) in matches.items() if c is not None}
    if len(shapes) > 1:
        ok = False
        lines.append("the matched channels differ in size or axes")
    axes = dataset.axes
    for s in protocol.enabled():
        if s["key"] == "extract" and s["params"]["what"] == "maximum projection" and "Z" not in axes:
            ok = False
            lines.append(f"{s['id']}: a maximum projection needs a Z axis; the dataset has {axes}")
    for axis, span in (protocol.scope or {}).items():
        if axis in axes:
            n = dataset.channels[0].data.shape[axes.index(axis)]
            if span[0] >= n:
                ok = False
                lines.append(f"scope {axis} {span[0]}–{span[1]}: the dataset has {n}")
    return ok, lines


def _used_inputs(protocol):
    used = set()
    for s in protocol.enabled():
        for ref in (s.get("inputs") or {}).values():
            for r in ref if isinstance(ref, list) else [ref]:
                if r in protocol.inputs:
                    used.add(r)
    return used
