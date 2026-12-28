"""Segmentation, Click to segment tab: outline objects one at a time by clicking on them. See `_clicks`."""
from __future__ import annotations

import numpy as np
from napari.layers import Image, Labels
from napari.qt.threading import thread_worker
from qtpy.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout,
                            QWidget)

from . import _clicks, _record
from ._process import Cancelled
from ._util import layer_axes, on_rename

NEW = "(new layer)"
KEEP, TAKE = "Keep the other object", "Give the pixels to the new object"
ON, OFF = "#00e676", "#ff1744"
DRAG_PX = 4  # a mouse that moved less than this was a click


class ClicksWidget(QWidget):
    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        self.process = _clicks.get_process()
        self.device = ""
        self.clicks = []  # {"at": the pixel (one number per axis of the image), "on": True on the object}
        self.points = self.preview = None  # the layers shown while clicking
        self._view = None  # what the preview holds: {"image", "lead", "window", "masks": {z: mask}, "followed"}
        self._worker = None
        self._again = False  # clicks came while the network was busy
        self._closing = False
        layout = QVBoxLayout(self)
        intro = QLabel("Click on an object and its outline appears. Correct it with more clicks, then add it to a "
                       "labels layer.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        layout.addLayout(form)
        self.image = QComboBox()
        form.addRow("Image", self.image)
        self.model = QComboBox()
        for name, m in _clicks.MODELS.items():
            self.model.addItem(m.title, name)
        form.addRow("Model", self.model)
        self.card = QLabel()
        self.card.setWordWrap(True)
        form.addRow("", self.card)
        self.target = QComboBox()
        self.target.setToolTip("Where finished objects go: a layer of their own, or an existing segmentation that "
                               "misses some")
        form.addRow("Add objects to", self.target)
        self.meets = QComboBox()
        self.meets.addItems([KEEP, TAKE])
        form.addRow("Where it meets another", self.meets)
        self.view = QSpinBox()
        self.view.setRange(0, 8192)
        self.view.setSingleStep(256)
        self.view.setSpecialValueText(f"automatic ({_clicks.VIEW})")
        self.view.setToolTip("The side of the square around the click that the network looks at. Enlarge it for objects "
                             "larger than about half of it; make it smaller for tiny ones")
        form.addRow("Look at (px)", self.view)
        self.gpu = QCheckBox("Use the GPU when there is one")
        self.gpu.setChecked(True)
        form.addRow("", self.gpu)

        self.start_btn = QPushButton("Start clicking")
        self.start_btn.setCheckable(True)
        self.start_btn.toggled.connect(self._toggle)
        layout.addWidget(self.start_btn)
        self.not_object = QCheckBox("Clicks mark what is not the object (or hold Shift)")
        layout.addWidget(self.not_object)
        row = QHBoxLayout()
        self.undo_btn = QPushButton("Undo click")
        self.undo_btn.setToolTip("Backspace, while the clicks layer is selected")
        self.undo_btn.clicked.connect(self.undo_click)
        self.clear_btn = QPushButton("Clear clicks")
        self.clear_btn.setToolTip("Escape, while the clicks layer is selected")
        self.clear_btn.clicked.connect(self.clear)
        row.addWidget(self.undo_btn)
        row.addWidget(self.clear_btn)
        layout.addLayout(row)
        self.follow_btn = QPushButton("Follow through Z")
        self.follow_btn.clicked.connect(self.follow)
        layout.addWidget(self.follow_btn)
        self.add_btn = QPushButton("Add object")
        self.add_btn.setToolTip("Enter, while the clicks layer is selected")
        self.add_btn.clicked.connect(self.add_object)
        layout.addWidget(self.add_btn)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addStretch(1)

        self.model.currentTextChanged.connect(self._on_model)
        self.image.currentTextChanged.connect(self._on_image)
        self.view.valueChanged.connect(lambda _v: self._ask())
        for ev in (self.viewer.layers.events.inserted, self.viewer.layers.events.removed,
                   self.viewer.layers.events.reordered):
            ev.connect(self._refresh_layers)
        on_rename(self.viewer, lambda: self._refresh_layers())
        self._refresh_layers()
        self._on_model()
        self.available, why = _clicks.available()
        if not self.available:
            self.start_btn.setEnabled(False)
            self.status.setText(why)
        self._update_enabled()

    # ---- settings and layers -------------------------------------------------------------------

    def _layer(self, name):
        return self.viewer.layers[name] if name and name in self.viewer.layers else None

    def _on_model(self, *_):
        name = self.model.currentData()
        m = _clicks.MODELS[name]
        text = m.about + "."
        if not _clicks.is_downloaded(name):
            text += f" The first click downloads it ({m.size / 1e6:.0f} MB)."
        self.card.setText(text)
        self._ask()

    def _refresh_layers(self, event=None):
        if self.points is not None and not self._closing and \
                not {self.points, self.preview} <= set(self.viewer.layers):  # one of them was deleted: stop
            self.start_btn.setChecked(False)
        images = [l.name for l in self.viewer.layers if isinstance(l, Image) and not l.rgb]
        labels = [l.name for l in self.viewer.layers if isinstance(l, Labels)
                  and not {"ibif_region", "ibif_cytometry", "ibif_preview"} & set(l.metadata or {})]
        for box, names in ((self.image, images), (self.target, [NEW] + labels)):
            current = box.currentText()
            box.blockSignals(True)
            box.clear()
            box.addItems(names)
            if current in names:
                box.setCurrentText(current)
            box.blockSignals(False)
        self._update_enabled()

    def _on_image(self, *_):
        if self.start_btn.isChecked():  # the clicks layer has the other image's axes
            self.start_btn.setChecked(False)
            self.start_btn.setChecked(True)
        self._update_enabled()

    def _axes(self):
        layer = self._layer(self.image.currentText())
        return layer_axes(layer) if layer is not None else ""

    def _update_enabled(self):
        started, busy = self.start_btn.isChecked(), self._worker is not None
        for w in (self.undo_btn, self.clear_btn):
            w.setEnabled(started and bool(self.clicks))
        following = busy and self._following
        self.follow_btn.setVisible("Z" in self._axes())
        self.follow_btn.setText("Cancel" if following else "Follow through Z")
        self.follow_btn.setEnabled(following or (started and not busy and any(c["on"] for c in self.clicks)))
        self.add_btn.setEnabled(started and not busy and self._view is not None)

    _following = False

    # ---- clicking --------------------------------------------------------------------------------

    def _toggle(self, on):
        self.start_btn.setText("Stop clicking" if on else "Start clicking")
        if on:
            image = self._layer(self.image.currentText())
            if image is None:
                self.start_btn.setChecked(False)
                self.status.setText("Choose an image layer first.")
                return
            place = dict(scale=image.scale, translate=image.translate)
            self.preview = self.viewer.add_labels(
                np.zeros((1,) * image.ndim, np.uint8), name="object being clicked", opacity=0.5,
                metadata={"ibif_preview": _record.CLICKING}, **place)
            self.points = self.viewer.add_points(
                np.empty((0, image.ndim)), ndim=image.ndim, name="clicks", size=8, border_color="white",
                metadata={"ibif_preview": _record.CLICKING}, **place)
            self.points.mouse_drag_callbacks.append(self._on_mouse)
            for key, do in (("Enter", self.add_object), ("Backspace", self.undo_click), ("Escape", self.clear)):
                self.points.bind_key(key, lambda _layer, do=do: do(), overwrite=True)
            self.viewer.layers.selection.active = self.points
            self.status.setText("Click on an object. Drag to move the image as usual.")
        else:
            self._closing = True
            if self._worker is not None:
                self.cancel()
            for layer in (self.points, self.preview):
                if layer is not None and layer in self.viewer.layers:
                    self.viewer.layers.remove(layer)
            self.points = self.preview = None
            self.clicks, self._view, self._closing = [], None, False
        self._update_enabled()

    def _on_mouse(self, layer, event):
        if getattr(event, "button", 1) != 1:
            return
        start, moved = np.asarray(event.pos, float), False
        yield
        while event.type == "mouse_move":
            moved = moved or np.abs(np.asarray(event.pos, float) - start).max() > DRAG_PX
            yield
        if moved:
            return
        if self.viewer.dims.ndisplay == 3:
            self.status.setText("Switch to the 2D view to click on objects.")
            return
        shift = "Shift" in [str(getattr(m, "name", m)) for m in event.modifiers]
        self.click(layer.world_to_data(event.position), on=not (shift or self.not_object.isChecked()))

    def click(self, at, on=True):
        """A click at a position in the image's pixels (one number per axis)."""
        image = self._layer(self.image.currentText())
        at = np.asarray(at, float)[-image.ndim:]
        whole = np.rint(at).astype(int)
        if (whole < 0).any() or (whole >= _data(image).shape).any():
            self.status.setText("That click is outside the image.")
            return
        axes = layer_axes(image)
        at = tuple(float(v) if a in "YX" else int(w) for a, v, w in zip(axes, at, whole))
        if self.clicks and _lead(axes, at) != _lead(axes, self.clicks[0]["at"]):
            self.status.setText("The object being clicked is at another time point or position. Add or clear it first.")
            return
        if not on and not self.clicks:
            self.status.setText("Click on the object first; then mark what is not part of it.")
            return
        self.clicks.append({"at": at, "on": bool(on)})
        self._show_clicks()
        self._ask()

    def undo_click(self):
        if self.clicks:
            self.clicks.pop()
            if any(c["on"] for c in self.clicks):
                self._show_clicks()
                self._ask()
            else:
                self.clear()

    def clear(self):
        self.clicks = []
        if self._worker is not None and self._following:
            self.cancel()
        self._show_clicks()
        self._show(None)
        self.status.setText("Click on an object.")

    def _show_clicks(self):
        if self.points is None:
            return
        self.points.data = np.array([c["at"] for c in self.clicks], float).reshape(-1, self.points.ndim)
        if self.clicks:
            self.points.face_color = [ON if c["on"] else OFF for c in self.clicks]
        self.points.selected_data = set()
        self._update_enabled()

    # ---- asking the network --------------------------------------------------------------------------

    def _ask(self):
        """Outline what is clicked on: on each plane with clicks, or through the stack once it was followed."""
        if self.points is None or not self.clicks:
            return
        if self._worker is not None:
            self._again = True
            return
        self._run(follow=self._view is not None and self._view["followed"])

    def follow(self):
        """Follow the object through the Z planes above and below the clicks (or cancel doing so)."""
        if self._worker is not None:
            self.cancel()
            return None
        return self._run(follow=True)

    def cancel(self):
        self._again = False
        self._cancelled = True
        self._worker.quit()
        self.process.cancel()

    def _run(self, follow):
        image = self._layer(self.image.currentText())
        axes = layer_axes(image)
        z_axis = axes.index("Z") if "Z" in axes else None
        by_plane = {}
        for c in self.clicks:
            z = c["at"][z_axis] if z_axis is not None else 0
            points, on = by_plane.setdefault(z, ([], []))
            points.append(c["at"][-2:])
            on.append(int(c["on"]))
        lead, shape = _lead(axes, self.clicks[0]["at"]), _data(image).shape[-2:]
        window = _clicks.view_window(shape, [c["at"][-2:] for c in self.clicks], self.view.value())
        corner = np.array([w[0] for w in window])
        inside = {z: (np.asarray(p) - corner, on) for z, (p, on) in by_plane.items()}
        name, gpu = self.model.currentData(), self.gpu.isChecked()
        index = dict(zip([a for a in axes if a not in "ZYX"], lead))
        key = (id(image), id(image.data), lead, window)
        spatial = tuple(slice(*w) for w in window)

        def read(z=None):
            at = tuple(index[a] if a in index else z if z is not None else slice(None) for a in axes[:-2])
            return np.asarray(_data(image)[at + spatial])

        @thread_worker
        def work():
            try:
                if not _clicks.is_downloaded(name) and (name, gpu) not in self.process.loaded:
                    yield from _clicks.ensure_weights(name)
                yield from self.process.load(name, gpu)
                self.device = ((yield from self.process.call("info")) or {}).get("device", "")
                masks, sure = {}, None
                if follow:
                    yield "Following the object through Z…"
                    for found in _clicks.ask_stack(self.process, key, read, inside, name, gpu):
                        if isinstance(found, tuple):
                            masks[found[0]] = found[1]
                            found = f"Following the object: plane {found[0]}"
                        yield found
                else:
                    for z, (points, on) in inside.items():
                        if 1 not in on:  # only "not here": it says something once the object is followed
                            continue
                        masks[z], sure = yield from _clicks.ask_plane(
                            self.process, (*key, z), lambda z=z: read(z if z_axis is not None else None), points, on,
                            name, gpu)
                return {"image": image, "lead": lead, "window": window, "masks": masks, "followed": follow,
                        "model": name, "sure": sure}
            except Cancelled:
                return None

        worker = work()
        asked = self.clicks
        worker.yielded.connect(lambda m: isinstance(m, str) and self.status.setText(m))
        worker.returned.connect(lambda out: self._done(out, asked))
        worker.errored.connect(lambda e: self.status.setText(f"Click to segment failed: {e}"))
        worker.finished.connect(self._finished)
        self._worker, self._following, self._cancelled = worker, follow, False
        self._update_enabled()
        worker.start()
        return worker

    _cancelled = False

    def _done(self, out, asked):
        if out is None or self._cancelled or self.points is None or asked is not self.clicks:
            return  # cancelled, or these clicks were cleared meanwhile
        self._show(out)
        size = sum(int(m.sum()) for m in out["masks"].values())
        planes = sum(bool(m.any()) for m in out["masks"].values())
        shape = _data(out["image"]).shape[-2:]
        if not size:
            text = "Nothing was found there. Click nearer the middle of the object."
        else:
            text = f"{size} pixels" + (f" on {planes} plane{'s' if planes != 1 else ''}" if self.follow_btn.isVisibleTo(self)
                                       else "") + ". Click to correct it, or Add object (Enter)."
            if any(_clicks.touches_edge(m, out["window"], shape) for m in out["masks"].values()):
                text += " It runs out of the area looked at: enlarge Look at."
        self.status.setText(text)

    def _finished(self):
        self._worker = None
        if self._cancelled:
            self.status.setText("Cancelled.")
        self._cancelled = self._following = False
        self._update_enabled()
        if self._again:
            self._again = False
            self._ask()

    def _show(self, view):
        """Draw the object found so far (None: nothing)."""
        self._view = view
        if self.preview is None:
            return
        image = self._layer(self.image.currentText())
        axes = layer_axes(image)
        if view is None or not view["masks"]:
            self._view = None
            data, start = np.zeros((1,) * len(axes), np.uint8), [0] * len(axes)
        else:
            masks, window = view["masks"], view["window"]
            first, last = min(masks), max(masks)
            block = np.zeros((last - first + 1, *(b - a for a, b in window)), np.uint8)
            for z, m in masks.items():
                block[z - first] = m
            if "Z" not in axes:
                block = block[0]
            lead = iter(view["lead"])
            start = [next(lead) if a not in "ZYX" else {"Z": first, "Y": window[0][0], "X": window[1][0]}[a] for a in axes]
            data = block.reshape([1] * (len(axes) - block.ndim) + list(block.shape))
        self.preview.data = data
        self.preview.translate = np.asarray(image.translate) + np.asarray(start) * np.asarray(image.scale)
        self._update_enabled()

    # ---- finished objects ----------------------------------------------------------------------------

    def add_object(self):
        """Add the outlined object to the labels layer chosen; returns its number (None if it was not added)."""
        if self._view is None or self._worker is not None:
            return None
        view, image = self._view, self._view["image"]
        target = self._layer(self.target.currentText())
        voxels = _voxels(view, layer_axes(image))
        if not len(voxels[0]):
            self.status.setText("There is nothing to add.")
            return None
        settings = {"model": view["model"], "objects": 1}
        if target is None:
            target, record = self._new_layer(image, settings), None
        else:
            voxels, problem = _on_layer(voxels, image, target)
            if problem:
                self.status.setText(f"Not added: {problem}")
                return None
            record = settings
        data = target.data
        free = data[voxels] == 0
        shared = int((~free).sum())
        if shared and self.meets.currentText() == KEEP:
            voxels = tuple(v[free] for v in voxels)
        if not len(voxels[0]):
            self.status.setText("Not added: other objects already cover all of it. Choose who gets the pixels under "
                                "Where it meets another.")
            return None
        label = int(data.max()) + 1
        if label > np.iinfo(data.dtype).max:
            self.status.setText(f"Not added: {target.name} is full (its type, {data.dtype}, has no higher number).")
            return None
        with _record.clicking(self.viewer, target, record or settings, {"image": image.name}):
            target.data_setitem(voxels, label)
        self.clear()
        self.viewer.layers.selection.active = self.points
        text = f"Added object {label} to {target.name}."
        if shared:
            text += f" It shared {shared} pixels with others, " + \
                ("which kept them." if self.meets.currentText() == KEEP else "which lost them.")
        self.status.setText(text + " Click on the next one.")
        return label

    def _new_layer(self, image, settings):
        axes = layer_axes(image)
        meta = {**{k: v for k, v in (image.metadata or {}).items() if k not in ("ibif_step", "ibif_output")}, "ibif_axes": axes,
                "ibif_cellpose": True, "ibif_segmentation": "click to segment",
                _record.CLICKS_KEY: {"model": settings["model"], "image": image.name}}
        layer = self.viewer.add_labels(np.zeros(_data(image).shape, np.uint32), name=f"{image.name} clicked",
                                       scale=image.scale, translate=image.translate, metadata=meta)
        self.target.setCurrentText(layer.name)
        for top in (self.preview, self.points):  # keep the clicks above the new layer
            self.viewer.layers.move(self.viewer.layers.index(top), len(self.viewer.layers))
        return layer


def _data(layer):
    """Full-resolution data of a layer (a multiscale layer's first level)."""
    return layer.data[0] if isinstance(layer.data, (list, tuple)) or getattr(layer, "multiscale", False) else layer.data


def _lead(axes, at):
    """The time point and position (the axes before Z, Y, X) of a pixel."""
    return tuple(int(v) for a, v in zip(axes, at) if a not in "ZYX")


def _voxels(view, axes):
    """The object's pixels in the image: one array of indices per axis."""
    zs, ys, xs = [], [], []
    for z, mask in view["masks"].items():
        y, x = np.nonzero(mask)
        zs.append(np.full(len(y), z))
        ys.append(y + view["window"][0][0])
        xs.append(x + view["window"][1][0])
    found = {"Z": np.concatenate(zs), "Y": np.concatenate(ys), "X": np.concatenate(xs)} if zs else \
        dict.fromkeys("ZYX", np.empty(0, int))
    lead = iter(view["lead"])
    return tuple(found[a] if a in found else np.full(len(found["Y"]), next(lead)) for a in axes)


def _on_layer(voxels, image, labels):
    """The same pixels in a labels layer, which may be a part of the image (a time point, a region):
    (indices, "") or (None, what is wrong)."""
    if not isinstance(labels.data, np.ndarray):
        return None, f"{labels.name} is not held in memory, so it cannot be changed."
    image_axes, axes = layer_axes(image), layer_axes(labels)
    if "Z" in image_axes and "Z" not in axes:
        return None, f"{labels.name} has no Z planes and {image.name} has."
    out, ok = [], np.ones(len(voxels[0]), bool)
    for i, a in enumerate(axes):
        if a not in image_axes:
            return None, f"{labels.name} and {image.name} have different dimensions."
        k = image_axes.index(a)
        scale, wanted = float(labels.scale[i]), float(image.scale[k])
        if a in "ZYX" and abs(scale - wanted) > 1e-6 * abs(wanted):
            return None, f"{labels.name} and {image.name} have different pixel sizes."
        world = voxels[k] * wanted + float(image.translate[k])
        at = np.rint((world - float(labels.translate[i])) / scale).astype(int)
        ok &= (at >= 0) & (at < labels.data.shape[i])
        out.append(at)
    if not ok.any():
        return None, f"the object is outside {labels.name}."
    return tuple(v[ok] for v in out), ""


__all__ = ["ClicksWidget"]
