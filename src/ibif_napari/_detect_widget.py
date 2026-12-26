"""Segmentation, Detect + classify tab: objects and their class in one run. See `_detect`."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from napari.layers import Image, Labels
from napari.qt.threading import thread_worker
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QCheckBox, QComboBox, QFormLayout, QLabel, QVBoxLayout, QWidget

from . import _detect, _record, steps
from ._channels import shape_problem
from ._classic_widget import _crop_translate, _float_spin, _index_tag
from ._process import Cancelled
from ._region import painted_mask, region_crop
from ._run_panel import SCOPE_CURRENT, RunPanel
from ._util import current_volume, layer_axes, on_rename

NONE = "(none)"
MAKE = {"Ellipse in each box": "ellipse", "Outline inside each box": "outline", "Name existing objects": "existing"}
MAKE_TIPS = {
    "ellipse": "One object per box, in the shape of an ellipse. Right for counting and mapping; its size and "
               "intensities are those of the ellipse, not of the cell",
    "outline": "What is bright inside each box, by a threshold and a watershed. Closer to the cell, but it depends "
               "on the stain: check it on the image",
    "existing": "Give the classes to the objects of another segmentation (Cellpose, say), each from the detection it "
                "overlaps most. Right when you need real outlines",
}
SECONDS_PER_TILE = 0.75  # on a CPU


def _detect_step():
    return steps.get("segment.detect")


class DetectWidget(RunPanel, QWidget):
    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        self.process = _detect.get_process()
        self.device = ""
        self.image = SimpleNamespace(currentText=self._first_stain)  # the layer that sets axes and Z range
        layout = QVBoxLayout(self)
        intro = QLabel("Finds objects and names their class in one run. The model available now finds the inner and "
                       "outer hair cells of the cochlea.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        layout.addLayout(form)

        self.model = QComboBox()
        for name, m in _detect.MODELS.items():
            self.model.addItem(m.title, name)
        form.addRow("Model", self.model)
        self.card = QLabel()
        self.card.setWordWrap(True)
        self.card.setTextInteractionFlags(Qt.TextSelectableByMouse)
        form.addRow("", self.card)
        self.stains = {}
        for stain in _detect.MODELS[_detect.DEFAULT_MODEL].stains:
            box = self.stains[stain.key] = QComboBox()
            box.setToolTip(f"The channel with {stain.examples}")
            box.currentTextChanged.connect(self._on_image_changed)
            form.addRow(stain.label, box)
        self.pixel_size = _float_spin(0, 100, 0, 0.05, "The image's pixel size in µm. The image is resized to the "
                                      "one the model was trained at", decimals=4)
        self.pixel_size.setSpecialValueText("image's")
        form.addRow("Pixel size (µm)", self.pixel_size)
        self.note = QLabel()
        self.note.setWordWrap(True)
        form.addRow("", self.note)
        m = _detect.MODELS[_detect.DEFAULT_MODEL]
        self.confidence = _float_spin(0, 1, m.confidence, 0.05, "Lower finds more objects, and more that are not "
                                      "there")
        form.addRow("Min confidence", self.confidence)
        self.overlap = _float_spin(0, 1, m.overlap, 0.05, "Of two boxes that overlap more than this (IoU), the less "
                                   "sure one is dropped")
        form.addRow("Overlap allowed", self.overlap)
        self.make = QComboBox()
        self.make.addItems(list(MAKE))
        for i, value in enumerate(MAKE.values()):
            self.make.setItemData(i, MAKE_TIPS[value], Qt.ToolTipRole)
        form.addRow("Turn boxes into", self.make)
        self.objects = QComboBox()
        self.objects.setToolTip("The segmentation whose objects are named. They keep their numbers and outlines, in "
                                "a new layer")
        form.addRow("Objects to name", self.objects)
        self.boxes = QCheckBox("Also add the boxes, as a shapes layer")
        form.addRow("", self.boxes)
        self.gpu = QCheckBox("Use the GPU when there is one")
        self.gpu.setChecked(True)
        form.addRow("", self.gpu)
        self._build_run_rows(form, layout)

        self.model.currentTextChanged.connect(self._update_card)
        for combo in (self.make, self.region):
            combo.currentTextChanged.connect(self._update_enabled)
        self.pixel_size.valueChanged.connect(self._update_enabled)
        self.z_first.valueChanged.connect(self._sync_region_ranges)
        self.z_last.valueChanged.connect(self._sync_region_ranges)
        for ev in (self.viewer.layers.events.inserted, self.viewer.layers.events.removed,
                   self.viewer.layers.events.reordered):
            ev.connect(self._refresh_layers)
        on_rename(self.viewer, lambda: self._refresh_layers())
        self._update_card()
        self._refresh_layers()
        self.available, why = _detect.available()
        if not self.available:
            self.run_btn.setEnabled(False)
            self.status.setText(why)

    # ---- settings ----------------------------------------------------------------------------

    def _update_card(self, *_):
        name = self.model.currentData()
        m = _detect.MODELS[name]
        classes = ", ".join(f"{short} ({title})" for short, title in zip(m.classes, m.class_titles))
        text = (f"{m.about}. Classes: {classes}. 2D: a Z stack is run on its maximum projection. Trained at "
                f"{m.pixel_size:.3g} µm per pixel. {m.notes}")
        if not _detect.is_downloaded(name):
            text += f" The first run downloads the weights ({m.size / 1e6:.0f} MB)."
        self.card.setText(text)

    def _used(self):
        """{stain: layer name} of the stains chosen, in the model's order."""
        return {k: box.currentText() for k, box in self.stains.items() if self._layer(box.currentText()) is not None}

    def _first_stain(self):
        return next(iter(self._used().values()), "")

    def params(self):
        return dict(model=self.model.currentData(), stains=", ".join(self._used()), gpu=self.gpu.isChecked(),
                    pixel_size=self.pixel_size.value() or None, confidence=round(self.confidence.value(), 4),
                    overlap=round(self.overlap.value(), 4), make=MAKE[self.make.currentText()])

    def _update_enabled(self, *_):
        layer = self._layer(self._first_stain())
        is_3d = layer is not None and "Z" in layer_axes(layer)
        for w in (self.z_first, self.z_last):
            w.setEnabled(is_3d)
        make = MAKE[self.make.currentText()]
        self.make.setToolTip(MAKE_TIPS[make])
        self.objects.setEnabled(make == "existing")
        self.keep_inside.setEnabled(isinstance(self._layer(self.region.currentText()), Labels))
        notes = []
        if layer is not None and not self.pixel_size.value():
            size = float(layer.scale[-1])
            notes.append(f"The image's pixel size is {size:g} µm." if size != 1 else
                         "The image's pixel size is 1, which usually means the file gave none: set it here.")
        if len(self._used()) == 1:
            notes.append("With one of the two stains the model finds fewer cells.")
        if is_3d and make != "existing":
            notes.append("In a Z stack every object is a column through the planes: measure areas and intensities on "
                         "a maximum projection.")
        self.note.setText(" ".join(notes))
        self.note.setVisible(bool(notes))

    # ---- layers ------------------------------------------------------------------------------

    def _refresh_layers(self, event=None):
        images = [l.name for l in self.viewer.layers if isinstance(l, Image) and not l.rgb]
        labels = [l.name for l in self.viewer.layers if isinstance(l, Labels)
                  and not {"ibif_region", "ibif_cytometry"} & set(l.metadata or {})]
        stains = {s.key: s for s in _detect.MODELS[self.model.currentData()].stains}
        for box, names, guess in [(b, images, stains[k].words) for k, b in self.stains.items()] + \
                [(self.objects, labels, None)]:
            current = box.currentText()
            known = [box.itemText(i) for i in range(box.count())]
            box.blockSignals(True)
            box.clear()
            box.addItems([NONE] + names)
            if current in names:
                box.setCurrentText(current)
            elif guess and set(names) - set(known):  # new layers: take one named after this stain
                box.setCurrentText(next((n for w in guess for n in names if w in n.lower()), NONE))
            box.blockSignals(False)
        self._refresh_regions()
        self._on_image_changed()

    def _on_image_changed(self, *_):
        layer = self._layer(self._first_stain())
        if layer is not None:
            self._set_z_range(layer)
        self._update_enabled()

    # ---- running -----------------------------------------------------------------------------

    def _prepare(self):
        used = self._used()
        if not used:
            self.status.setText("Choose the channel of at least one stain first.")
            return None
        layers = [self._layer(n) for n in used.values()]
        params = self.params()
        objects = None
        if params["make"] == "existing":
            objects = self._layer(self.objects.currentText())
            if objects is None:
                self.status.setText("Choose the objects to name, or turn the boxes into something else.")
                return None
        every = layers + ([objects] if objects is not None else [])
        problem = shape_problem([l.name for l in every], [_data(l).shape for l in every])
        if problem:
            self.status.setText(problem.replace("to sum ", ""))
            return None
        layer = layers[0]
        if not params["pixel_size"] and float(layer.scale[-1]) == 1:
            self.status.setText("Set the Pixel size first: the image has none, and the model needs it.")
            return None
        axes = layer_axes(layer)
        is_3d = "Z" in axes
        region = self._layer(self.region.currentText())
        crop = region_crop(layer, axes, region, (self.z_first.value(), self.z_last.value()) if is_3d else None)
        if crop is None:
            self.status.setText("Nothing to look at: the region is empty or outside the image, or the Z range is "
                                "empty.")
            return None
        mask = painted_mask(layer, region, crop) if isinstance(region, Labels) and \
            self.keep_inside.isChecked() else None
        keep = "ZYX" if is_3d else "YX"
        return dict(layers=layers, objects=objects, layer=layer, axes=axes, keep=keep, crop=crop, mask=mask,
                    params=params, spacing=tuple(float(s) for a, s in zip(axes, layer.scale) if a in keep),
                    boxes=self.boxes.isChecked(),
                    inputs={"channels": [l.name for l in layers],
                            **({"objects": objects.name} if objects is not None else {})},
                    tag=" region" if region is not None else "")

    def run(self):
        if self._worker is not None:
            self._cancelling = True
            self._worker.quit()
            self.process.cancel()
            self.status.setText("Cancelling…")
            return None
        req = self._prepare()
        if req is None:
            return None
        worker = self._work(req)
        worker.yielded.connect(self._on_progress)
        worker.errored.connect(lambda e: self.status.setText(f"Detect + classify failed: {e}"))
        req["started"] = _record.follow(self.viewer, worker, "segment.detect", req["params"], req["inputs"],
                                        lambda: self._cancelling)
        worker.finished.connect(self._on_finished)
        worker.finished.connect(self._update_card)  # the weights are here now
        self._worker = worker
        self.run_btn.setText("Cancel")
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.status.setText("Starting…")
        worker.start()
        return worker

    def _work(self, req):
        """The run, over the current time point / position or all of them. A result is
        {"labels", "classes" (a table), "found"}."""
        layer, axes, crop, params = req["layer"], req["axes"], req["crop"], req["params"]
        step, objects = _detect_step(), req["objects"]
        ctx = steps.Context(spacing=req["spacing"], backend=self.process)

        def load():
            yield from step.start(params, ctx)
            self.device = ((yield from self.process.call("info")) or {}).get("device", "")
            size = [n for a, n in zip(axes, _data(layer).shape) if a in "YX"]
            size = [crop[a][1] - crop[a][0] if a in crop else n for a, n in zip("YX", size)]
            tiles = _detect.tile_count(size, params["pixel_size"] or req["spacing"][-1], params["model"])
            slow = f", about {tiles * SECONDS_PER_TILE / 60:.0f} min per image on a CPU" \
                if self.device == "CPU" and tiles > 160 else ""
            yield f"Looking for objects in {tiles} tile{'s' if tiles != 1 else ''}{slow}…"

        def one(channels, named):
            gen = step.execute({"channels": channels, "objects": named, "mask": req["mask"]}, params, ctx)
            while True:  # its own messages say less than ours
                try:
                    next(gen)
                except StopIteration as done:
                    return done.value
                yield None

        if self.scope.currentText() == SCOPE_CURRENT:
            read = [current_volume(self.viewer, l, keep=req["keep"], crop=crop)
                    for l in req["layers"] + ([objects] if objects is not None else [])]
            _, kept, scale, index = read[0]
            volumes = [r[0] for r in read]
            named = volumes.pop() if objects is not None else None
            translate, tag = _crop_translate(layer, index), _index_tag(layer_axes(layer), index)

            @thread_worker
            def work():
                try:
                    yield from load()
                    return (yield from one(volumes, named))
                except Cancelled:
                    return None
        else:
            shape = _data(layer).shape
            outer = [i for i, a in enumerate(axes) if a not in req["keep"]]
            spatial = [slice(*crop[a]) if a in crop else slice(None) for a in axes]
            out_shape = [len(range(*s.indices(n))) for s, n in zip(spatial, shape)]
            kept, scale, translate, tag = axes, list(layer.scale), _crop_translate(layer, spatial), "all"

            @thread_worker
            def work():
                import pandas as pd

                try:
                    yield from load()
                    labels, tables, found, top = np.zeros(out_shape, np.uint32), [], 0, 0
                    positions = list(np.ndindex(*[shape[i] for i in outer]))
                    for n, pos in enumerate(positions):
                        yield (n, len(positions))
                        index, out_index = list(spatial), [slice(None)] * len(shape)
                        for i, p in zip(outer, pos):
                            index[i] = out_index[i] = p
                        read = [np.asarray(_data(l)[tuple(index)]) for l in req["layers"]]
                        named = None if objects is None else np.asarray(_data(objects)[tuple(index)])
                        out = yield from one(read, named)
                        block, table = out["labels"], out["classes"]
                        if named is None:  # a number for each object of the whole layer, so that a number has one class
                            block = np.where(block > 0, block + top, 0)
                            table["label"] += top
                            top = max(top, int(block.max()))
                        labels[tuple(out_index)] = block
                        for k, i in enumerate(outer):
                            table.insert(k, axes[i], pos[k])
                        tables.append(table)
                        found += out["found"]
                    return {"labels": labels, "classes": pd.concat(tables, ignore_index=True), "found": found}
                except Cancelled:
                    return None

        worker = work()
        worker.returned.connect(lambda out: self._add(out, scale, translate, kept, tag + req["tag"], req))
        return worker

    def _add(self, out, scale, translate, axes, tag, req):
        if out is None or self._cancelling:
            return
        params, table, model = req["params"], out["classes"], _detect.MODELS[req["params"]["model"]]
        step = _detect_step()
        record = step.record(params, req["inputs"], region=bool(req["tag"]), ran_on=self.device or "this computer",
                             started=req.get("started"))
        info = _detect.class_info(table, params["model"])
        source = req["objects"] if req["objects"] is not None else req["layer"]
        name = f"{source.name} {model.objects.lower()} {tag}".strip()
        meta = {**(req["layer"].metadata or {}), "ibif_axes": axes, "ibif_cellpose": True,
                "ibif_segmentation": "detect + classify", "ibif_detect": dict(params),
                "ibif_approximate_outlines": params["make"] == "ellipse", _detect.CLASSES_KEY: info,
                steps.RECORD_KEY: record}
        layer = self.viewer.add_labels(out["labels"], name=name, scale=scale, translate=translate, metadata=meta)
        colors = class_colormap(info)
        if colors is not None:
            layer.colormap = colors
        if req["boxes"] and len(table):
            self._add_boxes(layer, table, info, axes)
        counts = table["class name"].value_counts()
        text = f"{name}: " + (", ".join(f"{int(counts.get(c, 0))} {c}" for c in model.classes)) + "."
        if params["make"] == "existing":
            text += f" {out['found']} detections; {len(table)} objects named, the others have no class."
        if not out["found"]:
            text += " Nothing was found: check the pixel size and which channel is which stain, or lower Min confidence."
        else:
            text += " Measure this layer to use the classes in Cytometry."
        self.status.setText(text + (f" Ran on {self.device}." if self.device else ""))

    def _add_boxes(self, labels, table, info, axes):
        """A rectangle per object, coloured by its class. Without time points or positions the
        layer is 2D, which napari shows on every plane of a Z stack."""
        lead = [a for a in axes if a not in "ZYX"]
        used = axes if lead else "YX"
        middle = labels.data.shape[axes.index("Z")] // 2 if "Z" in axes else 0
        scale, move = np.asarray(labels.scale)[-len(used):], np.asarray(labels.translate)[-len(used):]
        rectangles = []
        for row in table.itertuples(index=False):
            row = dict(zip(table.columns, row))
            y0, x0, y1, x1 = (row[c] for c in _detect.COLUMNS[4:])
            at = [row[a] if a in lead else middle for a in used[:-2]]
            # A pixel's centre is at its number in napari, and its edge half a pixel before.
            rectangles.append([at + [y - 0.5, x - 0.5] for y, x in ((y0, x0), (y0, x1), (y1, x1), (y1, x0))])
        self.viewer.add_shapes(
            rectangles, shape_type="rectangle", name=f"{labels.name} boxes", scale=scale, translate=move,
            edge_color=[info["colors"][c] for c in table["class name"]], face_color="transparent", edge_width=1,
            features={"class": table["class name"].to_numpy(), "confidence": table["confidence"].to_numpy()},
            metadata={"ibif_cellpose": True})  # not offered as a region
        self.viewer.layers.selection.active = labels


def class_colormap(info):
    """The colours of a labels layer whose numbers each have one class (None when they do not:
    existing objects numbered from 1 again in every time point)."""
    from napari.utils.colormaps import DirectLabelColormap

    found = {}
    for label, name in zip(info["objects"]["label"], info["objects"]["class name"]):
        if found.setdefault(int(label), name) != name:
            return None
    if not found:
        return None
    grey = "#9e9e9e"
    return DirectLabelColormap(color_dict={None: grey, 0: (0, 0, 0, 0),
                                           **{i: info["colors"][c] for i, c in found.items()}})


def _data(layer):
    """Full-resolution data of a layer (a multiscale layer's first level)."""
    return layer.data[0] if isinstance(layer.data, (list, tuple)) or getattr(layer, "multiscale", False) else layer.data


__all__ = ["DetectWidget", "class_colormap"]
