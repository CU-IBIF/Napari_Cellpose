"""Per-object measurements: size, position and intensity statistics per channel.

`measure_block` measures one labels volume; `measure_layer` measures a napari labels
layer over all its time points / positions, against image layers on the same grid;
`combine` joins the tables of objects that share label numbers (nucleus 17, cell 17 and
cytoplasm 17) into one row per object.
"""
from __future__ import annotations

import weakref

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

STATS = ("mean", "median", "min", "max", "std", "sum")
_FUNCS = {
    "mean": ndi.mean, "median": ndi.median, "min": ndi.minimum, "max": ndi.maximum,
    "std": ndi.standard_deviation, "sum": ndi.sum,
}

# Latest tables per viewer, so a saved workspace includes them; panels that show them
# listen for tables restored from a workspace.
_tables = weakref.WeakKeyDictionary()
_listeners = weakref.WeakKeyDictionary()  # told about tables restored from a workspace
_watchers = weakref.WeakKeyDictionary()  # told about every change (measured or restored)


def remember(viewer, tables, notify=False):
    """Keep the viewer's latest tables. `notify` tells the listeners (tables restored from a
    workspace, to be shown again); watchers are told about every change."""
    _tables[viewer] = dict(tables)
    if notify:
        for callback in list(_listeners.get(viewer, [])):
            callback(dict(tables))
    for callback in list(_watchers.get(viewer, [])):
        callback(dict(_tables[viewer]))


def listen(viewer, callback):
    """Call `callback(tables)` when tables are restored from a workspace."""
    _listeners.setdefault(viewer, []).append(callback)


def watch(viewer, callback):
    """Call `callback(tables)` whenever the viewer's tables change (e.g. after Measure)."""
    _watchers.setdefault(viewer, []).append(callback)


def tables_of(viewer):
    return dict(_tables.get(viewer, {}))


INCLUSIONS = "inclusions"
PARENT = "parent"
LEGACY_NAMES = {"pieces": INCLUSIONS}  # measurement names before 0.33


def count_per_object(objects, inclusion_labels):
    """{object label: number of distinct inclusions (non-zero `inclusion_labels`) in it}."""
    objects = np.asarray(objects)
    inclusion_labels = np.asarray(inclusion_labels)
    if objects.shape != inclusion_labels.shape:
        raise ValueError(f"the objects ({objects.shape}) and the inclusions ({inclusion_labels.shape}) differ in size")
    both = (objects > 0) & (inclusion_labels > 0)
    if not both.any():
        return {}
    pairs = np.unique(np.stack([objects[both].astype(np.int64), inclusion_labels[both].astype(np.int64)]), axis=1)
    ids, counts = np.unique(pairs[0], return_counts=True)
    return {int(i): int(c) for i, c in zip(ids, counts)}


def upgrade_name(name):
    """A measurement name saved by an older version, in today's words: 'pieces' and
    '<layer>: pieces' become 'inclusions' and '<layer>: inclusions'. Other names are
    returned unchanged."""
    if not isinstance(name, str):
        return name
    head, sep, last = name.rpartition(": ")
    new = LEGACY_NAMES.get(last)
    return head + sep + new if new else name


def upgrade_table(table):
    """`table` with its old measurement names renamed (see `upgrade_name`)."""
    renames = {c: upgrade_name(c) for c in table.columns if upgrade_name(c) != c}
    return table.rename(columns=renames) if renames else table


def upgrade_names(data):
    """A copy of saved state (dicts, lists, strings) with every old measurement name in
    it renamed (see `upgrade_name`), keys included."""
    if isinstance(data, dict):
        return {upgrade_name(k): upgrade_names(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return type(data)(upgrade_names(v) for v in data)
    return upgrade_name(data)


NETWORK_STEPS = ("dl_deconvolution", "cp3_restoration", "n2v_denoising")  # Processing steps whose output is a network's estimate


def restored_by_network(layer):
    """The titles of the deep-learning restoration steps that made this image layer (empty
    when none did). Measuring such an image is allowed, with a warning (RQ-DL-05)."""
    steps = (getattr(layer, "metadata", None) or {}).get("ibif_processing") or []
    return [s.get("title", s.get("key")) for s in steps
            if isinstance(s, dict) and s.get("key") in NETWORK_STEPS]


def has_inclusions(layer):
    """Whether a labels layer holds structures inside objects (Secondary objects ->
    Structures inside each object), each object's numbered like it, whose measurements
    count the inclusions."""
    meta = layer.metadata or {}
    return bool(meta.get("ibif_inclusions") or meta.get("ibif_pieces"))


def is_individual_inclusions(layer):
    """Whether a labels layer numbers inclusions one by one (1...N) rather than by the
    object they are in. Its measurements get a 'parent' column instead, and it is left out
    of the joined "All objects" table, whose rows are matched by label number."""
    return bool((layer.metadata or {}).get("ibif_inclusion_ids"))


def _same_grid_layer(viewer, labels, name):
    """The layer `name` if it is a labels layer of the same shape as `labels`."""
    if not name or viewer is None or name not in viewer.layers:
        return None
    other = viewer.layers[name]
    return other if np.shape(other.data) == np.shape(labels.data) else None


def measure_block(labels, channels=None, spacing=None, origin=None, units="µm", inclusions=False,
                  pieces=None, inclusion_labels=None, parents=None):
    """One row per object of a 2D or 3D labels array.

    channels: {name: array of the same shape}; spacing: voxel size per axis;
    origin: world coordinate of voxel 0 (for centroids); inclusions: add an 'inclusions'
    column, the number of separate inclusions in each object (e.g. the vesicles of a
    cell, which share its number). `pieces` is the old name of `inclusions`.
    inclusion_labels: the same inclusions numbered one by one (Secondary objects split
    touching ones); the count is then the number of those in each object, rather than
    the number of connected pieces.
    parents: the objects the inclusions lie in (for a layer of inclusions numbered one by
    one); adds a 'parent' column, the number of the object holding most of each one's
    pixels (0 when it lies outside every object).
    Returns a DataFrame with 'label', size, centroid and '<channel> <stat>' columns.
    """
    if pieces is not None:
        inclusions = pieces
    labels = np.asarray(labels)
    nd = labels.ndim
    spacing = np.asarray(spacing if spacing is not None else (1.0,) * nd, float)
    origin = np.asarray(origin if origin is not None else (0.0,) * nd, float)
    ids = np.unique(labels)
    ids = ids[ids != 0]
    size_name = f"volume ({units}³)" if nd == 3 else f"area ({units}²)"
    if ids.size == 0:
        return pd.DataFrame(columns=["label", size_name])
    voxels = ndi.sum(np.ones(labels.shape, np.uint8), labels, ids).astype(np.int64)
    size = voxels * float(np.prod(spacing))
    data = {"label": ids.astype(np.int64)}
    if parents is not None:
        parents = np.asarray(parents)
        if parents.shape != labels.shape:
            raise ValueError(f"the objects ({parents.shape}) and the inclusions ({labels.shape}) differ in size")
        data[PARENT] = _majority(parents, labels, ids)
    data.update({"voxels": voxels, size_name: size})
    if inclusions:
        if inclusion_labels is not None:
            counts = count_per_object(labels, inclusion_labels)
        else:
            from ._secondary import count_inclusions

            counts = count_inclusions(labels)
        data[INCLUSIONS] = np.array([counts.get(int(i), 0) for i in ids], np.int64)
    # Diameter of the sphere (3D) or disc (2D) with the same volume / area.
    data[f"equivalent diameter ({units})"] = (
        np.cbrt(6 * size / np.pi) if nd == 3 else np.sqrt(4 * size / np.pi)
    )
    centroids = np.asarray(ndi.center_of_mass(np.ones(labels.shape, np.uint8), labels, ids), float)
    centroids = centroids.reshape(len(ids), nd) * spacing + origin
    for k, axis in enumerate("ZYX"[-nd:] if nd <= 3 else range(nd)):
        data[f"centroid {axis} ({units})"] = centroids[:, k]
    for name, image in (channels or {}).items():
        image = np.asarray(image)
        if image.shape != labels.shape:
            raise ValueError(f"{name} ({image.shape}) and the objects ({labels.shape}) differ in size")
        image = image.astype(np.float64, copy=False)
        for stat in STATS:
            data[f"{name} {stat}"] = np.asarray(_FUNCS[stat](image, labels, ids), float)
    return pd.DataFrame(data)


def _majority(objects, labels, ids):
    """For each label in `ids`: the object of `objects` holding most of its pixels (ties:
    the lower number), or 0 when most of it is outside every object."""
    inside = labels > 0
    pairs, counts = np.unique(np.stack([labels[inside].astype(np.int64), objects[inside].astype(np.int64)]),
                              axis=1, return_counts=True)
    best = {}
    for (label, obj), n in zip(pairs.T, counts):
        if label not in best or n > best[label][1] or (n == best[label][1] and obj < best[label][0]):
            best[label] = (obj, n)
    return np.array([best.get(int(i), (0, 0))[0] for i in ids], np.int64)


SIZE_PREFIXES = ("volume (", "area (")


def summarise_inclusions(objects, inclusions, name):
    """`objects` (one row per object) with summary columns of the inclusions inside each
    one, from `inclusions` (one row per inclusion, with the 'parent' object each one is
    in, and the same time / position columns). Columns, named after the inclusions
    (`name`), e.g. for 'vesicles':

    * 'vesicles count';
    * 'vesicles mean / median / sd / total area (µm²)' (volume in 3D) and 'vesicles area
      fraction', the share of the object they cover;
    * per channel, 'vesicles <channel> mean' (the average of their mean intensities) and
      'vesicles <channel> total' (their integrated intensity, the sum of their sums).

    An object without inclusions gets a count, total and fraction of 0, and no mean."""
    objects = objects.copy()
    keys = [k for k in keys_of(objects) if k != "label"]
    if PARENT not in inclusions.columns:
        raise ValueError("the inclusions table has no 'parent' column")
    size = next((c for c in inclusions.columns if str(c).startswith(SIZE_PREFIXES)), None)
    channel_means = [c for c in inclusions.columns if str(c).endswith(" mean") and not str(c).startswith(SIZE_PREFIXES)]
    channel_sums = [c for c in inclusions.columns if str(c).endswith(" sum")]
    inside = inclusions[inclusions[PARENT] > 0] if len(inclusions) else inclusions
    group = keys + [PARENT]
    agg = pd.DataFrame()
    if len(inside):
        grouped = inside.groupby(group)
        agg = grouped.size().rename(f"{name} count").to_frame()
        if size is not None:
            unit = size[size.index(" ") + 1:]  # "(µm²)"
            kind = size.split(" ")[0]  # area / volume
            agg[f"{name} mean {kind} {unit}"] = grouped[size].mean()
            agg[f"{name} median {kind} {unit}"] = grouped[size].median()
            agg[f"{name} sd {kind} {unit}"] = grouped[size].std(ddof=1)
            agg[f"{name} total {kind} {unit}"] = grouped[size].sum()
        for col in channel_means:
            agg[f"{name} {col[:-len(' mean')]} mean"] = grouped[col].mean()
        for col in channel_sums:
            agg[f"{name} {col[:-len(' sum')]} total"] = grouped[col].sum()
        agg = agg.reset_index().rename(columns={PARENT: "label"})
    new_cols = [c for c in agg.columns if c not in keys + ["label"]]
    if not len(agg):
        agg = pd.DataFrame(columns=keys + ["label", f"{name} count"])
        new_cols = [f"{name} count"]
    fractions = [f"{name} {kind} fraction" for kind in ("area", "volume")]
    for c in new_cols + fractions:  # a rerun replaces them, not duplicates them
        if c in objects.columns:
            objects = objects.drop(columns=c)
    merged = objects.merge(agg, on=keys + ["label"], how="left")
    merged[f"{name} count"] = merged[f"{name} count"].fillna(0).astype(np.int64)
    for c in new_cols:
        if " total " in c or c.endswith(" total"):
            merged[c] = merged[c].fillna(0.0)
    obj_size = next((c for c in objects.columns if str(c).startswith(SIZE_PREFIXES)), None)
    if size is not None and obj_size is not None:
        kind, unit = size.split(" ")[0], size[size.index(" ") + 1:]
        total = merged.get(f"{name} total {kind} {unit}")
        if total is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                merged[f"{name} {kind} fraction"] = np.where(merged[obj_size] > 0, total / merged[obj_size], np.nan)
    return merged


def inclusion_layers(viewer, objects):
    """The layers of inclusions numbered one by one (Secondary objects) on the same pixel
    grid as the labels layer `objects`, whose inclusions can be summarised in it."""
    if is_individual_inclusions(objects) or has_inclusions(objects):
        return []
    out = []
    for layer in viewer.layers:
        if layer is objects or not is_individual_inclusions(layer):
            continue
        same = (np.shape(layer.data) == np.shape(objects.data) and np.allclose(layer.scale, objects.scale)
                and np.allclose(layer.translate, objects.translate))
        if same:
            out.append(layer)
    return out


def measure_layer(viewer, labels, images=(), progress=None, parents_layer=None):
    """Measure a napari labels layer over all its time points / positions.

    `images` are image layers on the same pixel grid (matched by world coordinates, so
    cropped Cellpose region results work). Adds 'T' and 'P' columns when the layer has
    those axes, an 'inclusions' column for layers of structures (vesicles, nucleoli...)
    numbered by their object (counted in the layer of the same inclusions numbered one by
    one, when it is there), and a 'parent' column for that layer. `progress(done, total)` is called per block.
    `parents_layer` (a labels layer on the same grid) sets which objects 'parent' refers to,
    for example the cells around inclusions found in the cytoplasm.
    """
    from ._util import aligned_image, spatial_ndim

    n_sp = spatial_ndim(labels)
    lead = labels.ndim - n_sp
    axes = (labels.metadata or {}).get("ibif_axes")
    lead_names = list(axes[:lead]) if axes and len(axes) == labels.ndim else [f"axis{i}" for i in range(lead)]
    spacing = [float(s) for s in labels.scale[-n_sp:]]
    units = "µm" if (labels.metadata or {}).get("ibif_voxel_um") else "px"
    data = np.asarray(labels.data)
    meta = labels.metadata or {}
    counted = has_inclusions(labels)
    one_by_one = _same_grid_layer(viewer, labels, meta.get("ibif_inclusion_layer")) if counted else None
    parents = _same_grid_layer(viewer, labels, meta.get("ibif_seeds")) if is_individual_inclusions(labels) else None
    if parents_layer is not None:
        if np.shape(parents_layer.data) != np.shape(labels.data):
            raise ValueError(f"{parents_layer.name} and {labels.name} differ in size")
        parents = parents_layer
    from . import steps

    step = steps.get("measure")
    settings = {"units": units, "inclusions": bool(counted)}
    ctx = steps.Context(spacing=tuple(spacing), origin=tuple(float(t) for t in labels.translate[-n_sp:]))
    rows = []
    positions = list(np.ndindex(*data.shape[:lead]))
    for n, pos in enumerate(positions):
        if progress:
            progress(n, len(positions))
        channels = {img.name: aligned_image(viewer, img, labels, pos) for img in images}
        table = step.call({"labels": data[pos], "channels": channels,
                           "inclusion_labels": None if one_by_one is None else np.asarray(one_by_one.data[pos]),
                           "parents": None if parents is None else np.asarray(parents.data[pos])}, settings, ctx)["table"]
        for name, i in zip(lead_names, pos):
            table.insert(0, name, i)
        rows.append(table)
    if progress:
        progress(len(positions), len(positions))
    out = pd.concat(rows, ignore_index=True) if rows else measure_block(np.zeros((1, 1), np.uint8))
    classes = meta.get("ibif_classes")  # objects found with their class (Detect + classify)
    if classes and not is_individual_inclusions(labels):
        from ._detect import add_class_columns

        out = add_class_columns(out, classes)
    inputs = {"labels": labels.name, "channels": [img.name for img in images]}
    if one_by_one is not None:
        inputs["inclusion_labels"] = one_by_one.name
    if parents is not None:
        inputs["parents"] = parents.name
    out.attrs[steps.RECORD_KEY] = step.record(settings, inputs)
    return out


# ---- how each table was made, saved with the workspace ------------------------------------

def records_of(tables):
    """{table name: how it was measured (the `measure` step's record)} of the tables that have one."""
    from .steps import RECORD_KEY

    return {name: t.attrs[RECORD_KEY] for name, t in tables.items() if t.attrs.get(RECORD_KEY)}


def _save_records(viewer, folder):
    return records_of(tables_of(viewer)) or None


def _load_records(viewer, folder, data):
    from .steps import RECORD_KEY

    tables = _tables.get(viewer, {})
    for name, record in (data or {}).items():
        if name in tables:
            tables[name].attrs[RECORD_KEY] = record
    return []


def _register_workspace():
    from . import _workspace

    _workspace.register_extension("measurements", _save_records, _load_records)


_register_workspace()


def keys_of(table):
    """The columns that identify an object: time / position axes and the label."""
    return [c for c in table.columns if c in ("T", "P") or c.startswith("axis")] + ["label"]


def combine(tables):
    """Join tables of layers whose objects share label numbers: one row per object, each
    layer's columns prefixed with its name (e.g. 'nuclei volume', 'cells GFP mean')."""
    combined = None
    for name, table in tables.items():
        keys = keys_of(table)
        renamed = table.rename(columns={c: f"{name}: {c}" for c in table.columns if c not in keys})
        combined = renamed if combined is None else combined.merge(renamed, on=keys, how="outer")
    if combined is None:
        return pd.DataFrame()
    return combined.sort_values(keys_of(combined)).reset_index(drop=True)


def save_table(table, path):
    """CSV, or an Excel workbook for .xlsx."""
    path = str(path)
    if path.lower().endswith(".xlsx"):
        table.to_excel(path, index=False)
    else:
        table.to_csv(path, index=False)
    return path
