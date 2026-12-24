"""Segmentation, InstanSeg tab: nuclei and whole cells in one run from one or more channels,
in 2D or per plane of a Z stack (stitched). See `_instanseg`."""
from __future__ import annotations

import os

import numpy as np
from napari.layers import Image, Labels
from napari.qt.threading import thread_worker
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from . import _instanseg, _record, steps
from ._cellpose import PRELOAD_ENV
from ._channels import shape_problem
from ._classic_widget import _crop_translate, _float_spin, _index_tag
from ._process import Cancelled
from ._region import painted_mask, region_crop
from ._run_panel import SCOPE_CURRENT, RunPanel
from ._util import current_volume, layer_axes, on_rename

FIND = {"Cells and nuclei": "both", "Whole cells": "cells", "Nuclei": "nuclei"}
FROM_ALL = "(found from all the channels)"
MODEL_TIPS = {
    "fluorescence_nuclei_and_cells": "Nuclei and whole cells, from one or more fluorescence channels in any order",
    "single_channel_nuclei": "Fluorescent nuclei, from one channel",
}


def _instanseg_step():
    return steps.get("segment.instanseg")


class ChannelList(QListWidget):
    """The image layers, to tick. `currentText()` is the first one ticked: it sets the axes,
    the Z range and the pixel size."""

    currentTextChanged = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMaximumHeight(110)
        self.itemChanged.connect(lambda _item: self.currentTextChanged.emit(self.currentText()))

    def set_names(self, names):
        """Offer these layers, keeping the ticks; the first one is ticked when none is."""
        ticked = set(self.selected()) & set(names) or set(names[:1])
        self.blockSignals(True)
        self.clear()
        for name in names:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if name in ticked else Qt.Unchecked)
            self.addItem(item)
        self.blockSignals(False)

    def set_selected(self, names):
        for i in range(self.count()):
            self.item(i).setCheckState(Qt.Checked if self.item(i).text() in names else Qt.Unchecked)

    def selected(self):
        return [self.item(i).text() for i in range(self.count()) if self.item(i).checkState() == Qt.Checked]

    def currentText(self):
        return (self.selected() or [""])[0]


class InstanSegWidget(RunPanel, QWidget):
    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        self.process = _instanseg.get_process()
        self.device = ""  # where PyTorch runs InstanSeg (after a model is loaded)
        layout = QVBoxLayout(self)
        intro = QLabel("InstanSeg finds nuclei and whole cells in one run, from any number of fluorescence "
                       "channels (Goldsborough et al. 2024). It works in 2D: a Z stack is segmented plane by "
                       "plane and stitched.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        layout.addLayout(form)

        self.image = ChannelList()
        self.image.setToolTip("Tick every channel that shows the cells: nuclei, cytoplasm, membranes, markers")
        form.addRow("Channels", self.image)
        model_row = QHBoxLayout()
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.addItems(_instanseg.builtin_models())
        for i in range(self.model.count()):
            self.model.setItemData(i, MODEL_TIPS.get(self.model.itemText(i), ""), Qt.ToolTipRole)
        self.model.setToolTip("A built-in model, or an InstanSeg model file (Browse…: instanseg.pt)")
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_model)
        model_row.addWidget(self.model, 1)
        model_row.addWidget(browse)
        form.addRow("Model", model_row)
        self.find = QComboBox()
        self.find.addItems(list(FIND))
        self.find.setToolTip("Cells and nuclei: two layers, in which nucleus 17 is the nucleus of cell 17")
        form.addRow("Find", self.find)
        self.nuclear = QComboBox()
        self.nuclear.setToolTip("Find the nuclei in this channel alone, with the single_channel_nuclei model. "
                                "Choose it for Z stacks: from all the channels together, planes that cut a cell "
                                "above or below its nucleus are given a nucleus too")
        form.addRow("Nuclear channel", self.nuclear)
        self.pixel_size = _float_spin(0, 100, 0, 0.05, "The image's pixel size in µm. The models were trained at "
                                      "one pixel size, and the image is resized to it", decimals=4)
        self.pixel_size.setSpecialValueText("image's")
        form.addRow("Pixel size (µm)", self.pixel_size)
        self.note = QLabel()
        self.note.setWordWrap(True)
        form.addRow("", self.note)
        self.seed = _float_spin(0, 1, 0, 0.05, "Detection threshold: higher finds fewer objects (0 = the model's own)")
        self.seed.setSpecialValueText("model's")
        form.addRow("Detection", self.seed)
        self.outline = _float_spin(0, 1, 0, 0.05, "Outline threshold: higher makes objects smaller "
                                   "(0 = the model's own)")
        self.outline.setSpecialValueText("model's")
        form.addRow("Outline", self.outline)
        self.stitch = _float_spin(0, 1, _instanseg.STITCH, 0.05, "Z stacks: overlap (IoU) needed to join objects "
                                  "on neighbouring planes")
        form.addRow("Stitch threshold", self.stitch)
        self.min_size = QSpinBox()
        self.min_size.setRange(0, 1_000_000)
        self.min_size.setValue(15)
        form.addRow("Min size (px)", self.min_size)
        self.gpu = QCheckBox("Use the GPU when there is one")
        self.gpu.setChecked(True)
        form.addRow("", self.gpu)
        self._build_run_rows(form, layout)

        for combo in (self.find, self.nuclear, self.region, self.model):
            combo.currentTextChanged.connect(self._update_enabled)
        self.pixel_size.valueChanged.connect(self._update_enabled)
        self.image.currentTextChanged.connect(self._on_image_changed)
        self.z_first.valueChanged.connect(self._sync_region_ranges)
        self.z_last.valueChanged.connect(self._sync_region_ranges)
        for ev in (self.viewer.layers.events.inserted, self.viewer.layers.events.removed,
                   self.viewer.layers.events.reordered):
            ev.connect(self._refresh_layers)
        on_rename(self.viewer, lambda: self._refresh_layers())  # names in the lists follow renamed layers
        self._refresh_layers()
        self.available, why = _instanseg.available()
        self._download_worker = None
        if not self.available:
            self.run_btn.setEnabled(False)
            self.status.setText(why)
        else:
            self.fetch_models()

    def fetch_models(self):
        """Download the built-in models (about 35 MB) in the background when they are not on
        this computer yet, so the first run need not wait. Off with --no-preload."""
        missing = [n for n in _instanseg.builtin_models() if not _instanseg.is_downloaded(n)]
        if os.environ.get(PRELOAD_ENV) == "0" or not missing:
            return None

        @thread_worker
        def fetch():
            yield "Downloading InstanSeg's models (about 35 MB)…"
            return _instanseg.download(missing, report=lambda _line: None)

        def done(failed):
            if self._worker is None:
                self.status.setText(
                    f"Could not download {', '.join(failed)}: run ibif-napari --download-models where the internet "
                    "can be reached, or see the user guide, section 7.8." if failed
                    else "InstanSeg's models are downloaded.")

        worker = fetch()
        worker.yielded.connect(lambda m: self._worker is None and self.status.setText(m))
        worker.returned.connect(done)
        self._download_worker = worker
        worker.start()
        return worker

    def _load(self, model, gpu):
        """Generator: load `model` in InstanSeg's process and ask where it runs."""
        for message in self.process.load(model, gpu):
            if message:
                yield message
        info = yield from self.process.call("info")
        self.device = (info or {}).get("device", "")
        return f"Model '{model}' ready" + (f" on {self.device}" if self.device else "")

    # ---- settings ----------------------------------------------------------------------------

    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "InstanSeg model file", "", "InstanSeg model (*.pt)")
        if path:
            self.model.setEditText(path)

    def params(self):
        return dict(model=self.model.currentText().strip(), gpu=self.gpu.isChecked(),
                    find=self._finds(), pixel_size=self.pixel_size.value() or None,
                    seed_threshold=self.seed.value() or None, mask_threshold=self.outline.value() or None,
                    stitch_threshold=self.stitch.value(), min_size=self.min_size.value())

    def _nuclei_only(self):
        return self.model.currentText().strip() in _instanseg.NUCLEI_ONLY

    def _finds(self):
        return "nuclei" if self._nuclei_only() else FIND[self.find.currentText()]

    def _nuclear_channel(self):
        """The nuclear channel's layer, when one is chosen and used."""
        return self._layer(self.nuclear.currentText()) if self._finds() == "both" else None

    def _update_enabled(self, *_):
        layer = self._layer(self.image.currentText())
        is_3d = layer is not None and "Z" in layer_axes(layer)
        for w in (self.stitch, self.z_first, self.z_last):
            w.setEnabled(is_3d)
        self.find.setEnabled(not self._nuclei_only())
        self.nuclear.setEnabled(self._finds() == "both")
        self.keep_inside.setEnabled(isinstance(self._layer(self.region.currentText()), Labels))
        notes = []
        if layer is not None and not self.pixel_size.value():
            size = float(layer.scale[-1])
            notes.append(f"The image's pixel size is {size:g} µm." if size != 1 else
                         "The image's pixel size is 1, which usually means the file gave none: set it here.")
        if is_3d and self._finds() != "nuclei":
            notes.append("In a Z stack, whole cells are found more reliably by finding the nuclei here, then "
                         "Secondary objects → Whole cells from these seeds, which works in 3D.")
        self.note.setText(" ".join(notes))
        self.note.setVisible(bool(notes))

    # ---- layers ------------------------------------------------------------------------------

    def _refresh_layers(self, event=None):
        images = [l.name for l in self.viewer.layers if isinstance(l, Image) and not l.rgb]
        self.image.set_names(images)
        current = self.nuclear.currentText()
        self.nuclear.blockSignals(True)
        self.nuclear.clear()
        self.nuclear.addItems([FROM_ALL] + images)
        if current in images:
            self.nuclear.setCurrentText(current)
        self.nuclear.blockSignals(False)
        self._refresh_regions()
        self._on_image_changed()

    def _on_image_changed(self, *_):
        layer = self._layer(self.image.currentText())
        if layer is not None:
            self._set_z_range(layer)
        self._update_enabled()

    # ---- running -----------------------------------------------------------------------------

    def _prepare(self):
        layers = [self._layer(n) for n in self.image.selected()]
        if not layers:
            self.status.setText("Tick at least one channel first.")
            return None
        params = self.params()
        try:
            _instanseg.check_model(params["model"])
        except ValueError as e:
            self.status.setText(str(e))
            return None
        if self._nuclei_only() and len(layers) > 1:
            self.status.setText(f"{params['model']} takes one channel, the nuclei: tick only that one.")
            return None
        nuclear = self._nuclear_channel()
        used = layers + ([nuclear] if nuclear is not None else [])
        problem = shape_problem([l.name for l in used], [_data(l).shape for l in used])
        if problem:
            self.status.setText(problem.replace("to sum ", ""))
            return None
        layer = layers[0]
        axes = layer_axes(layer)
        is_3d = "Z" in axes
        region = self._layer(self.region.currentText())
        crop = region_crop(layer, axes, region, (self.z_first.value(), self.z_last.value()) if is_3d else None)
        if crop is None:
            self.status.setText("Nothing to segment: the region is empty or outside the image, "
                                "or the Z range is empty.")
            return None
        mask = painted_mask(layer, region, crop) if isinstance(region, Labels) and \
            self.keep_inside.isChecked() else None
        keep = "ZYX" if is_3d else "YX"
        return dict(layers=layers, nuclear=nuclear, layer=layer, axes=axes, keep=keep, crop=crop, mask=mask,
                    params=params, spacing=tuple(float(s) for a, s in zip(axes, layer.scale) if a in keep),
                    inputs={"channels": [l.name for l in layers],
                            **({"nuclei": nuclear.name} if nuclear is not None else {})},
                    tag=" region" if region is not None else "")

    def run(self):
        if self._worker is not None:
            self._cancelling = True
            self._worker.quit()
            self.process.cancel()  # stops InstanSeg at once
            self.status.setText("Cancelling…")
            return None
        req = self._prepare()
        if req is None:
            return None
        worker = self._run_current(req) if self.scope.currentText() == SCOPE_CURRENT else self._run_all(req)
        worker.yielded.connect(self._on_progress)
        worker.errored.connect(lambda e: self.status.setText(f"InstanSeg failed: {e}"))
        req["started"] = _record.follow(self.viewer, worker, "segment.instanseg", req["params"], req["inputs"],
                                        lambda: self._cancelling)
        worker.finished.connect(self._on_finished)
        self._worker = worker
        self.run_btn.setText("Cancel")
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.status.setText("Starting InstanSeg…")
        worker.start()
        return worker

    def _segment(self, channels, nuclear, req):
        """Generator: {"labels", "nuclei" (when found)} of one block."""
        return (yield from _instanseg_step().execute(
            {"channels": channels, "nuclei": nuclear, "mask": req["mask"]}, req["params"],
            steps.Context(spacing=req["spacing"], backend=self.process)))

    def _run_current(self, req):
        layer = req["layer"]
        read = [current_volume(self.viewer, l, keep=req["keep"], crop=req["crop"])
                for l in req["layers"] + ([req["nuclear"]] if req["nuclear"] is not None else [])]
        _, kept, scale, index = read[0]
        volumes = [r[0] for r in read]
        nuclear = volumes.pop() if req["nuclear"] is not None else None
        tag = _index_tag(layer_axes(layer), index) + req["tag"]

        @thread_worker
        def work():
            try:
                yield (yield from self._load(req["params"]["model"], req["params"]["gpu"]))
                yield f"InstanSeg on {len(volumes)} channel{'s' if len(volumes) > 1 else ''} of {volumes[0].shape}…"
                return (yield from self._segment(volumes, nuclear, req))
            except Cancelled:
                return None

        worker = work()
        worker.returned.connect(self._add_labels_cb(scale, _crop_translate(layer, index), kept, tag, req))
        return worker

    def _run_all(self, req):
        layer, axes, crop = req["layer"], req["axes"], req["crop"]
        shape = _data(layer).shape
        outer = [i for i, a in enumerate(axes) if a not in req["keep"]]
        spatial = [slice(*crop[a]) if a in crop else slice(None) for a in axes]
        out_shape = [len(range(*s.indices(n))) for s, n in zip(spatial, shape)]

        @thread_worker
        def work():
            try:
                yield (yield from self._load(req["params"]["model"], req["params"]["gpu"]))
                result = {}
                positions = list(np.ndindex(*[shape[i] for i in outer]))
                for n, pos in enumerate(positions):
                    yield (n, len(positions))
                    index, out_index = list(spatial), [slice(None)] * len(shape)
                    for i, p in zip(outer, pos):
                        index[i] = out_index[i] = p
                    read = [np.asarray(_data(l)[tuple(index)]) for l in req["layers"]]
                    nuclear = None if req["nuclear"] is None else np.asarray(_data(req["nuclear"])[tuple(index)])
                    found = yield from self._segment(read, nuclear, req)
                    for port, labels in found.items():
                        result.setdefault(port, np.zeros(out_shape, np.uint32))[tuple(out_index)] = labels
                return result
            except Cancelled:
                return None

        worker = work()
        worker.returned.connect(self._add_labels_cb(list(layer.scale), _crop_translate(layer, spatial), axes,
                                                    "all" + req["tag"], req))
        return worker

    def _add_labels_cb(self, scale, translate, axes, tag, req):
        def add(found):
            if found is None or self._cancelling:
                return
            step = _instanseg_step()
            # One record for both layers: they are one run's cells and nuclei.
            record = step.record(req["params"], req["inputs"], region=bool(req["tag"]),
                                 ran_on=self.device or "this computer", started=req.get("started"))
            # A model file that finds only nuclei gives just "labels", whatever Find says.
            only = req["params"]["find"] == "nuclei" or (req["params"]["find"] == "both" and "nuclei" not in found)
            what = {"labels": "nuclei" if only else "cells", "nuclei": "nuclei"}
            made = []
            for port in [p.name for p in step.outputs if p.name in found]:
                name = f"{req['layer'].name} instanseg {what[port]} {tag}".strip()
                meta = {**(req["layer"].metadata or {}), "ibif_axes": axes, "ibif_cellpose": True,
                        "ibif_segmentation": "instanseg", "ibif_instanseg": dict(req["params"]),
                        steps.RECORD_KEY: record}
                self.viewer.add_labels(found[port], name=name, scale=scale, translate=translate, metadata=meta)
                made.append(f"{name}: {_count(found[port], axes)} objects")
            on = f" InstanSeg ran on {self.device}." if self.device else ""
            self.status.setText("; ".join(made) + "." + on)

        return add


def _data(layer):
    """Full-resolution data of a layer (a multiscale layer's first level)."""
    return layer.data[0] if isinstance(layer.data, (list, tuple)) or getattr(layer, "multiscale", False) else layer.data


def _count(labels, axes):
    """Objects in every time point and position together (each numbers its own from 1)."""
    lead = tuple(n for a, n in zip(axes, labels.shape) if a not in "ZYX")
    return sum(len(np.setdiff1d(np.unique(labels[i]), [0])) for i in np.ndindex(*lead))


__all__ = ["InstanSegWidget"]
