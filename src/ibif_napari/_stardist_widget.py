"""Segmentation, StarDist tab: star-convex objects (nuclei) with StarDist, in 2D, per plane
of a Z stack (stitched), or in true 3D with a 3D model. See `_stardist`."""
from __future__ import annotations

import numpy as np
from napari.layers import Image, Labels, Shapes
from napari.qt.threading import thread_worker
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from . import _record, _stardist, steps
from ._channel_picker import ImagePicker, resolve_image
from ._classic_widget import _crop_translate, _float_spin, _index_tag
from ._process import Cancelled
from ._region import add_region_layer, painted_mask, region_crop
from ._util import current_volume, layer_axes
from ._util import on_rename

MODE_PLANES = "2D model per plane, stitched"
MODE_3D = "True 3D (3D model)"
MODES = {MODE_PLANES: "planes", MODE_3D: "3d"}
SCOPE_CURRENT = "Current time point / position"
SCOPE_ALL = "Every time point / position"
WHOLE_IMAGE = "(whole image)"
MODEL_TIPS = {
    "2D_versatile_fluo": "Fluorescent nuclei (StarDist's versatile model)",
    "2D_versatile_he": "Nuclei in H&E-stained brightfield (RGB) images",
    "2D_paper_dsb2018": "Nuclei, from the StarDist paper (DSB 2018)",
    "3D_demo": "Trained on synthetic data only: a demonstration, not for real images",
}


def segmentation_params(model, mode, spacing, prob=0.0, nms=0.0, scale=1.0, stitch=_stardist.STITCH, min_size=0):
    """The settings `_stardist.segment` gets for an image with voxel size `spacing`."""
    spacing = tuple(float(s) for s in spacing)
    return dict(model=model, gpu=False, mode=mode, prob_thresh=float(prob), nms_thresh=float(nms),
                scale=float(scale), stitch_threshold=float(stitch), min_size=int(min_size),
                anisotropy=spacing[0] / spacing[-1] if len(spacing) == 3 else None)


_widgets = {}  # id(viewer) -> the viewer's StarDist panel (weak reference)


def stardist_model(viewer):
    """The model chosen in `viewer`'s Segmentation -> StarDist tab (a pretrained name or a
    model folder), or StarDist's default model without that tab. Other panels (Secondary
    objects) use it, so a model is chosen in one place."""
    ref = _widgets.get(id(viewer))
    w = ref() if ref is not None else None
    if w is not None and w.viewer is viewer:
        return w.model.currentText().strip() or _stardist.DEFAULT_MODEL
    return _stardist.DEFAULT_MODEL


def stardist_settings(viewer, spacing):
    """The Segmentation -> StarDist tab's settings for an image with voxel size `spacing`,
    as `segment.stardist` takes them (StarDist's defaults without that tab)."""
    ref = _widgets.get(id(viewer))
    w = ref() if ref is not None else None
    if w is not None and w.viewer is viewer:
        return w.params(spacing)
    return segmentation_params(_stardist.DEFAULT_MODEL, "planes", spacing, min_size=15)


def _stardist_step():
    return steps.get("segment.stardist")


class StarDistWidget(QWidget):
    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        import weakref

        _widgets[id(napari_viewer)] = weakref.ref(self)
        self._worker = None
        self._cancelling = False
        self._region_syncs = []
        self.process = _stardist.get_process()
        self.device = ""  # where TensorFlow runs StarDist (after a model is loaded)
        layout = QVBoxLayout(self)
        intro = QLabel("StarDist finds star-convex objects such as nuclei (Schmidt et al. 2018; "
                       "Weigert et al. 2020). Its pretrained models are 2D: a Z stack is segmented plane "
                       "by plane and stitched, or in true 3D with a 3D model you trained (a model folder).")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        layout.addLayout(form)

        self.image = ImagePicker()
        form.addRow("Image", self.image)
        model_row = QHBoxLayout()
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.addItems(_stardist.builtin_models())
        for i in range(self.model.count()):
            self.model.setItemData(i, MODEL_TIPS.get(self.model.itemText(i), ""), 3)  # Qt.ToolTipRole
        self.model.setToolTip("A pretrained model, or a StarDist model folder (Browse…), 2D or 3D")
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_model)
        model_row.addWidget(self.model, 1)
        model_row.addWidget(browse)
        form.addRow("Model", model_row)
        self.mode = QComboBox()
        self.mode.addItems(list(MODES))
        self.mode.setToolTip("Z stacks: a 2D model on each plane, with objects on neighbouring planes "
                             "joined (stitched); or a 3D model in 3D (the voxel size is used)")
        form.addRow("Z stacks", self.mode)
        self.prob = _float_spin(0, 1, 0, 0.05, "Object probability threshold: higher finds fewer "
                                "objects (0 = the model's own)", decimals=2)
        self.prob.setSpecialValueText("model's")
        form.addRow("Probability", self.prob)
        self.nms = _float_spin(0, 1, 0, 0.05, "Overlap threshold: objects overlapping more than this are "
                               "one object; higher keeps more touching objects (0 = the model's own)",
                               decimals=2)
        self.nms.setSpecialValueText("model's")
        form.addRow("Overlap", self.nms)
        self.scale = _float_spin(0.1, 10, 1.0, 0.1, "Resize the image first: above 1 for objects smaller "
                                 "than those the model was trained on, below 1 for larger ones")
        form.addRow("Scale", self.scale)
        self.stitch = _float_spin(0, 1, _stardist.STITCH, 0.05, "Per plane: overlap (IoU) needed to join "
                                  "objects on neighbouring planes")
        form.addRow("Stitch threshold", self.stitch)
        self.min_size = QSpinBox()
        self.min_size.setRange(0, 1_000_000)
        self.min_size.setValue(15)
        form.addRow("Min size (px)", self.min_size)

        self.scope = QComboBox()
        self.scope.addItems([SCOPE_CURRENT, SCOPE_ALL])
        form.addRow("Run on", self.scope)
        region_row = QHBoxLayout()
        self.region = QComboBox()
        self.region.setToolTip("Segment only this area: a Labels layer (painted) or a Shapes layer (rectangle)")
        draw = QPushButton("Draw…")
        draw.clicked.connect(self.add_region_layer)
        region_row.addWidget(self.region, 1)
        region_row.addWidget(draw)
        form.addRow("Region", region_row)
        z_row = QHBoxLayout()
        self.z_first, self.z_last = QSpinBox(), QSpinBox()
        z_row.addWidget(self.z_first)
        z_row.addWidget(QLabel("to"))
        z_row.addWidget(self.z_last)
        form.addRow("Z planes", z_row)
        self.keep_inside = QCheckBox("Drop objects mostly outside the painted area")
        self.keep_inside.setChecked(True)
        form.addRow("", self.keep_inside)

        self.run_btn = QPushButton("Run")
        self.run_btn.clicked.connect(self.run)
        layout.addWidget(self.run_btn)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        layout.addWidget(self.progress)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addStretch(1)

        self.mode.currentTextChanged.connect(self._update_enabled)
        self.region.currentTextChanged.connect(self._update_enabled)
        self.image.currentTextChanged.connect(self._on_image_changed)
        self.z_first.valueChanged.connect(self._sync_region_ranges)
        self.z_last.valueChanged.connect(self._sync_region_ranges)
        for ev in (self.viewer.layers.events.inserted, self.viewer.layers.events.removed,
                   self.viewer.layers.events.reordered):
            ev.connect(self._refresh_layers)
        on_rename(self.viewer, lambda: self._refresh_layers())  # names in the lists follow renamed layers
        self._refresh_layers()
        self.available, why = _stardist.available()
        self._download_worker = None
        if not self.available:
            self.run_btn.setEnabled(False)
            self.status.setText(why)
        else:
            self.fetch_default_model()

    def fetch_default_model(self):
        """Download StarDist's default model in the background (in StarDist's own process)
        when it is not on this computer yet, so the first run need not wait for it. Off
        with --no-preload (as Cellpose's preloading)."""
        import os

        from ._cellpose import PRELOAD_ENV

        if os.environ.get(PRELOAD_ENV) == "0" or _stardist.is_downloaded(_stardist.DEFAULT_MODEL):
            return None
        process = self.process

        @thread_worker
        def fetch():
            yield f"Downloading StarDist's default model ({_stardist.DEFAULT_MODEL}, about 10 MB)…"
            return (yield from self._load(_stardist.DEFAULT_MODEL, process))

        worker = fetch()
        worker.yielded.connect(lambda m: self._worker is None and m and self.status.setText(m))
        worker.returned.connect(lambda m: self._worker is None and self.status.setText(
            f"StarDist's default model is downloaded. {m}"))
        worker.errored.connect(lambda e: self.status.setText(
            f"Could not download StarDist's default model ({e}). Run ibif-napari --download-stardist-models "
            f"where the internet can be reached, or see the user guide, section 7.7."))
        self._download_worker = worker
        worker.start()
        return worker

    def _load(self, model, process=None):
        """Generator: load `model` in StarDist's process, then ask where TensorFlow runs it.
        Returns (and remembers in `device`) a line such as "Model '…' ready on GPU (…)"."""
        process = process or self.process
        for message in process.load(model, False):
            if message:
                yield message
        try:
            info = yield from process.call("info")
        except Exception:  # an older process: the device is not known
            info = {}
        self.device = (info or {}).get("device", "")
        line = f"Model '{model}' ready" + (f" on {self.device}" if self.device else "")
        if info and info.get("tensorflow"):
            line += f" (TensorFlow {info['tensorflow']})"
        if self.device == "CPU":
            line += ". No GPU found for TensorFlow: see the user guide, 7.7, to use one."
        return line

    # ---- settings ----------------------------------------------------------------------------

    def _browse_model(self):
        path = QFileDialog.getExistingDirectory(self, "StarDist model folder (with config.json)")
        if path:
            self.model.setEditText(path)

    def params(self, spacing):
        return segmentation_params(self.model.currentText().strip(), MODES[self.mode.currentText()], spacing,
                                   self.prob.value(), self.nms.value(), self.scale.value(), self.stitch.value(),
                                   self.min_size.value())

    def _update_enabled(self, *_):
        layer = self._layer(self.image.currentText())
        is_3d = layer is not None and "Z" in layer_axes(layer)
        for w in (self.mode, self.z_first, self.z_last):
            w.setEnabled(is_3d)
        self.stitch.setEnabled(is_3d and MODES[self.mode.currentText()] == "planes")
        self.keep_inside.setEnabled(isinstance(self._layer(self.region.currentText()), Labels))

    # ---- layers (as in the Threshold + watershed tab) ----------------------------------------

    def _layer(self, name):
        return self.viewer.layers[name] if name and name in self.viewer.layers else None

    def _refresh_layers(self, event=None):
        images = [l.name for l in self.viewer.layers if isinstance(l, Image) and not l.rgb]
        regions = [l.name for l in self.viewer.layers if isinstance(l, (Labels, Shapes))
                   and not {"ibif_cellpose", "ibif_filaments", "ibif_preview"} & set(l.metadata or {})]
        self.image.set_names(images)
        for combo, extra, names in ((self.region, [WHOLE_IMAGE], regions),):
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(extra + names)
            if current in extra + names:
                combo.setCurrentText(current)
            combo.blockSignals(False)
        self._on_image_changed()

    def _on_image_changed(self, *_):
        layer = self._layer(self.image.currentText())
        if layer is not None:
            axes = layer_axes(layer)
            nz = layer.data.shape[axes.index("Z")] if "Z" in axes else 1
            if self.z_last.maximum() != nz - 1 or self.z_last.value() > nz - 1:
                for spin in (self.z_first, self.z_last):
                    spin.setRange(0, nz - 1)
                self.z_first.setValue(0)
                self.z_last.setValue(nz - 1)
        self._update_enabled()

    def add_region_layer(self):
        layer = self._layer(self.image.currentText())
        if layer is None:
            self.status.setText("Choose an image layer first.")
            return
        region, sync = add_region_layer(self.viewer, layer, layer_axes(layer),
                                        (self.z_first.value(), self.z_last.value()), self._grow_z_range)
        if sync is not None:
            self._region_syncs.append(sync)
        self.viewer.layers.selection.active = region
        self.region.setCurrentText(region.name)

    def _sync_region_ranges(self, *_):
        self._region_syncs = [s for s in self._region_syncs if s.layer in self.viewer.layers]
        for sync in self._region_syncs:
            sync.set_range(self.z_first.value(), self.z_last.value())

    def _grow_z_range(self, first, last):
        self.z_first.setValue(min(first, self.z_first.value()))
        self.z_last.setValue(max(last, self.z_last.value()))

    # ---- running -----------------------------------------------------------------------------

    def _prepare(self):
        layer, why = resolve_image(self.viewer, self.image)  # with Sum channels: their sum
        if layer is None:
            self.status.setText(why)
            return None
        model = self.model.currentText().strip()
        try:
            dims = _stardist.model_dims(model)
        except ValueError as e:
            self.status.setText(str(e))
            return None
        axes = layer_axes(layer)
        is_3d = "Z" in axes
        mode = MODES[self.mode.currentText()] if is_3d else "planes"
        if is_3d and mode == "3d" and dims != 3:
            self.status.setText(f"{model} is a 2D model: choose a 3D model folder for true 3D, or "
                                f"{MODE_PLANES}.")
            return None
        if (not is_3d or mode == "planes") and dims != 2:
            self.status.setText(f"{model} is a 3D model: choose {MODE_3D} for a Z stack, or a 2D model.")
            return None
        keep = "ZYX" if is_3d else "YX"
        region = self._layer(self.region.currentText())
        crop = region_crop(layer, axes, region, (self.z_first.value(), self.z_last.value()) if is_3d else None)
        if crop is None:
            self.status.setText("Nothing to segment: the region is empty or outside the image, "
                                "or the Z range is empty.")
            return None
        mask = painted_mask(layer, region, crop) if isinstance(region, Labels) and \
            self.keep_inside.isChecked() else None
        spacing = [s for a, s in zip(axes, layer.scale) if a in keep]
        params = self.params(spacing)
        params["mode"] = mode
        return dict(layer=layer, axes=axes, keep=keep, crop=crop, mask=mask, params=params,
                    tag=" region" if region is not None else "")

    def run(self):
        if self._worker is not None:
            self._cancelling = True
            self._worker.quit()
            self.process.cancel()  # stops StarDist at once
            self.status.setText("Cancelling…")
            return None
        req = self._prepare()
        if req is None:
            return None
        worker = self._run_current(req) if self.scope.currentText() == SCOPE_CURRENT else self._run_all(req)
        worker.yielded.connect(self._on_progress)
        worker.errored.connect(lambda e: self.status.setText(f"StarDist failed: {e}"))
        req["started"] = _record.follow(self.viewer, worker, "segment.stardist", req["params"],
                                        {"image": req["layer"].name}, lambda: self._cancelling)
        worker.finished.connect(self._on_finished)
        self._worker = worker
        self.run_btn.setText("Cancel")
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.status.setText("Starting StarDist…")
        worker.start()
        return worker

    def _segment(self, vol, req):
        out = yield from _stardist_step().execute({"image": vol, "mask": req["mask"]}, req["params"],
                                                  steps.Context(backend=self.process))
        return out["labels"]

    def _run_current(self, req):
        layer = req["layer"]
        vol, kept, scale, index = current_volume(self.viewer, layer, keep=req["keep"], crop=req["crop"])
        translate = _crop_translate(layer, index)
        tag = _index_tag(layer_axes(layer), index) + req["tag"]

        @thread_worker
        def work():
            try:
                yield (yield from self._load(req["params"]["model"]))
                yield f"StarDist on {vol.shape} ({'per plane' if vol.ndim == 3 and req['params']['mode'] == 'planes' else f'{vol.ndim}D'})…"
                return (yield from self._segment(vol, req))
            except Cancelled:
                return None

        worker = work()
        worker.returned.connect(self._add_labels_cb(layer, scale, translate, kept, tag, req))
        return worker

    def _run_all(self, req):
        layer, axes, crop = req["layer"], req["axes"], req["crop"]
        outer = [i for i, a in enumerate(axes) if a not in req["keep"]]
        outer_shape = [layer.data.shape[i] for i in outer]
        spatial = [slice(*crop[a]) if a in crop else slice(None) for a in axes]
        out_shape = [len(range(*s.indices(n))) for s, n in zip(spatial, layer.data.shape)]

        @thread_worker
        def work():
            try:
                yield (yield from self._load(req["params"]["model"]))
                labels = np.zeros(out_shape, dtype=np.uint32)
                positions = list(np.ndindex(*outer_shape))
                for n, pos in enumerate(positions):
                    yield (n, len(positions))
                    index, out_index = list(spatial), [slice(None)] * layer.ndim
                    for i, p in zip(outer, pos):
                        index[i] = out_index[i] = p
                    masks = yield from self._segment(np.asarray(layer.data[tuple(index)]), req)
                    labels[tuple(out_index)] = masks
                return labels
            except Cancelled:
                return None

        worker = work()
        worker.returned.connect(self._add_labels_cb(layer, list(layer.scale), _crop_translate(layer, spatial),
                                                    axes, "all" + req["tag"], req))
        return worker

    def _add_labels_cb(self, layer, scale, translate, axes, tag, req):
        def add(labels):
            if labels is None or self._cancelling:
                return
            meta = {**(layer.metadata or {}), "ibif_axes": axes, "ibif_cellpose": True,
                    "ibif_segmentation": "stardist", "ibif_stardist": dict(req["params"]),
                    steps.RECORD_KEY: _stardist_step().record(req["params"], {"image": layer.name},
                                                              region=bool(req["tag"]), ran_on=self.device or "this computer",
                                                              started=req.get("started"))}
            name = f"{layer.name} stardist {tag}".strip()
            self.viewer.add_labels(labels, name=name, scale=scale, translate=translate, metadata=meta)
            on = f" StarDist ran on {self.device}." if self.device else ""
            self.status.setText(f"{name}: {int(labels.max())} objects (max label).{on}")

        return add

    def _on_progress(self, value):
        if value is None or self._cancelling:
            return
        if isinstance(value, str):
            self.status.setText(value)
            return
        done, total = value
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        self.status.setText(f"Segmenting {done + 1} of {total}…")

    def _on_finished(self):
        self._worker = None
        self.run_btn.setText("Run")
        self.progress.setVisible(False)
        if self._cancelling:
            self._cancelling = False
            self.status.setText("Cancelled.")


__all__ = ["StarDistWidget", "segmentation_params"]
