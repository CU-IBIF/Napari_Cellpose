"""The Processing section's state for one viewer (its pipeline), how image layers become
a `Stack` and results become layers again, and saving the pipeline with the workspace."""
from __future__ import annotations

import uuid

import numpy as np

from . import bands
from .base import Stack
from .pipeline import Pipeline

SPATIAL = "ZYX"
SUFFIX = " [processed]"
MADE_SUFFIX = " [unmixed]"  # channels that are not one of the layers processed (e.g. a dye)
# Metadata that ties a layer to its microscope file: a processed copy must not keep it,
# or a reopened workspace would read the unprocessed data from the file again.
BAND_KEYS = ("ibif_lambda_nm", "ibif_band_names")
SOURCE_KEYS = ("ibif_source", "ibif_scenes", "ibif_stacked", "ibif_tiff_layout")
SCOPE_ALL = "Every time point and position"
SCOPE_POSITION = "Current position (every time point)"

_pipelines = {}  # viewer -> Pipeline
_listeners = {}  # viewer -> [callback()] told when a workspace brings a pipeline back


def pipeline_of(viewer):
    if viewer not in _pipelines:
        _pipelines[viewer] = Pipeline()
    return _pipelines[viewer]


def set_pipeline(viewer, pipeline, notify=True):
    _pipelines[viewer] = pipeline
    if notify:
        for callback in list(_listeners.get(viewer, [])):
            callback()


def listen(viewer, callback):
    _listeners.setdefault(viewer, []).append(callback)


def _axes(layer):
    from .._util import layer_axes

    return layer_axes(layer)


def stack_from_layers(viewer, layers, reference=None, scope=SCOPE_ALL):
    """A `Stack` of image layers on the same grid (the channels of one image). With
    SCOPE_POSITION, only the viewer's current position (P and other non-T, non-spatial
    axes) is taken; time points are kept. A lambda stack (a layer with a wavelength axis)
    gives one channel per band. Returns (stack, index) where index is the data index taken
    from each layer, along the axes other than wavelength."""
    if not layers:
        raise ValueError("choose at least one channel")
    first = layers[0]
    axes, shape, scale = _grid(first)
    for layer in layers[1:]:
        if _grid(layer)[:2] != (axes, shape):
            raise ValueError(f"{layer.name} is not on the same grid as {first.name}; process them separately")
        if not np.allclose(_grid(layer)[2], scale):
            raise ValueError(f"{layer.name} and {first.name} have different voxel sizes")
    index = [slice(None)] * len(axes)
    if scope == SCOPE_POSITION:
        from .._util import current_data_index

        current = [i for i, a in zip(current_data_index(viewer, first), _axes(first)) if a != bands.AXIS]
        for i, a in enumerate(axes):
            if a not in SPATIAL and a != "T":
                index[i] = current[i]
    kept = "".join(a for a, ix in zip(axes, index) if isinstance(ix, slice))
    spacing = {a: float(s) for a, s, ix in zip(axes, scale, index) if isinstance(ix, slice) and a in SPATIAL}
    channels, emission = {}, {}
    for layer in layers:
        data = layer.data[0] if isinstance(layer.data, list) else layer.data  # multiscale: full size
        own = _axes(layer)
        if bands.AXIS in own:
            at = own.index(bands.AXIS)
            taken = np.asarray(data[tuple(index[:at] + [slice(None)] + index[at:])])
            kept_own = "".join(a for a, ix in zip(axes[:at], index) if isinstance(ix, slice)) + bands.AXIS
            kept_own += kept[len(kept_own) - 1:]
            each, _, nms = bands.split(layer.name, taken, kept_own, (layer.metadata or {}).get("ibif_lambda_nm"))
            channels.update(each)
            emission.update(nms)
            continue
        channels[layer.name] = np.asarray(data[tuple(index)])
        nm = (layer.metadata or {}).get("ibif_emission_nm")
        if isinstance(nm, (int, float)) and not isinstance(nm, bool) and nm > 0:
            emission[layer.name] = float(nm)
    if reference not in channels:  # a lambda stack as the reference: its brightest band
        own = [n for n in channels if reference and n.startswith(reference + " ")] or list(channels)
        reference = own[0] if len(own) == 1 or first.name in channels else max(
            own, key=lambda n: float(channels[n].mean(dtype=np.float64)))
    return Stack(channels, kept, spacing, reference, emission), tuple(index)


def _grid(layer):
    """(axes, shape, scale) of a layer without its wavelength axis."""
    data = layer.data[0] if isinstance(layer.data, list) else layer.data
    axes = _axes(layer)
    keep = [i for i, a in enumerate(axes) if a != bands.AXIS]
    return ("".join(axes[i] for i in keep), tuple(int(data.shape[i]) for i in keep),
            tuple(float(layer.scale[i]) for i in keep))


def add_result_layers(viewer, layers, result, index):
    """Add the processed channels next to their originals, named '<name> [processed]',
    with the steps that made them in their metadata. Channels the pipeline made in place of
    those it was given (one per dye) are named '<dye> [unmixed]'. Returns the new layers."""
    stack = result.stack
    steps = [{k: (_records_jsonable(v) if k == "records" else v) for k, v in s.items()} for s in result.steps]
    added = []
    run = uuid.uuid4().hex[:12]  # the layers of one run are one entry of the experiment record
    made = _made(result)
    scope = "all" if all(isinstance(ix, slice) for ix in index) else "position"
    kept = [i for i, ix in enumerate(index) if isinstance(ix, slice)]
    for layer in layers:
        is_lambda = bands.AXIS in _axes(layer)
        if is_lambda:
            nms = (layer.metadata or {}).get("ibif_lambda_nm")
            data = bands.join(stack.channels, layer.name, nms, layer.data.shape[_axes(layer).index(bands.AXIS)])
        else:
            data = None if layer.name in made else stack.channels.get(layer.name)
        if data is None:  # its signal is in the channels made
            continue
        lead = [1.0] if is_lambda else []
        shift = [0.0] if is_lambda else []
        _, _, scale = _grid(layer)
        translate = [t for t, a in zip(layer.translate, _axes(layer)) if a != bands.AXIS]
        meta = {k: v for k, v in dict(layer.metadata or {}).items() if k not in SOURCE_KEYS}
        meta.update(ibif_axes=("L" if is_lambda else "") + stack.axes, ibif_processed_from=layer.name,
                    ibif_processing=steps,
                    ibif_processing_run=run, ibif_processing_reference=stack.reference,
                    ibif_processing_scope=scope)
        kwargs = dict(
            name=layer.name + SUFFIX, metadata=meta,
            scale=lead + [scale[i] for i in kept], translate=shift + [translate[i] for i in kept],
            colormap=layer.colormap.name, blending=layer.blending, gamma=layer.gamma,
        )
        if data.size and np.isfinite(data).any():
            lo, hi = layer.contrast_limits
            kwargs["contrast_limits"] = (lo, hi) if hi > lo else None
        added.append(viewer.add_image(data, **{k: v for k, v in kwargs.items() if v is not None}))
    if made:
        from .._reader import _colormap

        first = layers[0]
        _, _, scale = _grid(first)
        translate = [t for t, a in zip(first.translate, _axes(first)) if a != bands.AXIS]
        base = {k: v for k, v in dict(first.metadata or {}).items()
                if k not in SOURCE_KEYS + BAND_KEYS + ("ibif_emission_nm", "ibif_channel", "ibif_output")}
        for i, name in enumerate(made):
            nm = stack.emission.get(name)
            data = stack.channels[name]
            meta = {**base, "ibif_axes": stack.axes, "ibif_channel": name, "ibif_processing": steps,
                    "ibif_processing_run": run, "ibif_processing_inputs": [layer.name for layer in layers],
                    "ibif_processing_port": name, "ibif_processing_reference": stack.reference,
                    "ibif_processing_scope": scope}
            if nm:
                meta["ibif_emission_nm"] = float(nm)
            finite = data[np.isfinite(data)] if data.size else data
            lo, hi = (max(0.0, float(np.percentile(finite, 1))), float(np.percentile(finite, 99.9))) \
                if finite.size else (0.0, 1.0)
            added.append(viewer.add_image(
                data, name=name + MADE_SUFFIX, metadata=meta, scale=[scale[j] for j in kept],
                translate=[translate[j] for j in kept], blending="additive", visible=name != "unexplained",
                colormap=_colormap(nm, i, len(made) + 1), contrast_limits=(lo, hi) if hi > lo else (lo, lo + 1)))
    return added


def _made(result):
    """The channels the pipeline made in place of those it was given, in order."""
    from .unmixing import made_by

    made = made_by(result.steps)
    return [n for n in result.stack.channels if n in made]


def _records_jsonable(records):
    """Step records (a DataFrame, list of dicts or None) as a list of plain dicts."""
    if records is None:
        return None
    if hasattr(records, "to_dict"):
        records = records.to_dict(orient="records")
    out = []
    for row in records:
        out.append({str(k): (v.item() if hasattr(v, "item") else v) for k, v in dict(row).items()})
    return out


# ---- workspace -------------------------------------------------------------------------


def _save(viewer, folder):
    pipe = _pipelines.get(viewer)
    return pipe.to_dict() if pipe is not None and len(pipe) else None


def _load(viewer, folder, data):
    try:
        pipe = Pipeline.from_dict(data)
    except ValueError as e:
        return [f"processing: the pipeline could not be restored ({e})"]
    set_pipeline(viewer, pipe)
    return []


def _register():
    from .. import _workspace

    _workspace.register_extension("processing", _save, _load)


_register()
