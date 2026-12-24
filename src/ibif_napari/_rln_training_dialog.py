"""The *Train a model* window of the Processing section: a recipe for a Richardson-Lucy
Network (`_processing/rln_training.py`), where to train it, and how it scored."""
from __future__ import annotations

import json
import threading
from pathlib import Path

from napari.layers import Image
from napari.qt.threading import thread_worker
from qtpy.QtCore import QObject, Signal
from qtpy.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ._processing import rln_training as T
from ._processing.base import Cancelled

THIS_COMPUTER = "This computer"
NONE = "(synthetic images only)"


class _Progress(QObject):
    changed = Signal(float, str)


class TrainingDialog(QDialog):
    trained = Signal(str)  # the new model's name

    def __init__(self, viewer, parent=None, targets=None, psf=None):
        super().__init__(parent)
        self.viewer = viewer
        self._targets = targets or {}
        self._worker = self._stop = self._remote = None
        self.setWindowTitle("Train a deconvolution model")
        self.resize(520, 700)
        layout = QVBoxLayout(self)
        intro = QLabel("Trains a network for your microscope and voxel size, on synthetic images blurred with its "
                       "PSF. No images of yours are needed.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.recipe = {p.name: p.default for p in T.PARAMS}
        self.recipe["measured_psf"] = dict(psf or {})
        self.images = QComboBox()
        self.images.setToolTip("Take the voxel size and wavelength from an image, and optionally learn from it too")
        names = [layer.name for layer in viewer.layers if isinstance(layer, Image) and not layer.rgb]
        self.images.addItems([NONE, *names])
        form = QFormLayout()
        form.addRow("Also learn from", self.images)
        layout.addLayout(form)
        self.images.currentTextChanged.connect(self._take_from_image)
        area = QScrollArea()
        area.setWidgetResizable(True)
        self._inner = QWidget()
        self._form = QFormLayout(self._inner)
        area.setWidget(self._inner)
        layout.addWidget(area, 1)
        self._editors = {}
        self._show_recipe()
        self.run_on = QComboBox()
        self.run_on.addItems([THIS_COMPUTER, *self._targets])
        form = QFormLayout()
        form.addRow("Run on", self.run_on)
        layout.addLayout(form)
        row = QHBoxLayout()
        self.open_btn, self.save_btn = QPushButton("Open recipe…"), QPushButton("Save recipe…")
        self.open_btn.clicked.connect(self._open_dialog)
        self.save_btn.clicked.connect(self._save_dialog)
        self.train_btn = QPushButton("Train")
        self.train_btn.clicked.connect(self.train)
        for b in (self.open_btn, self.save_btn, self.train_btn):
            b.setAutoDefault(False)
            row.addWidget(b)
        layout.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setVisible(False)
        layout.addWidget(self.progress)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

    # ---- the recipe ------------------------------------------------------------------------

    def _show_recipe(self):
        from ._processing_widget import _connect, _editor

        while self._form.rowCount():
            self._form.removeRow(0)
        self._editors = {}
        for p in T.PARAMS:
            w = _editor(p, self.recipe[p.name])
            _connect(w, p, lambda value, name=p.name: self.recipe.__setitem__(name, value))
            self._form.addRow(p.label, w)
            self._editors[p.name] = w

    def editor(self, name):
        return self._editors[name]

    def _take_from_image(self, name):
        if name not in self.viewer.layers:
            return
        from ._util import layer_axes

        layer = self.viewer.layers[name]
        scale = dict(zip(layer_axes(layer), layer.scale))
        if "Z" in scale:
            self.recipe["voxel_z"] = round(float(scale["Z"]), 4)
        self.recipe["voxel_xy"] = round(float(scale.get("X", self.recipe["voxel_xy"])), 5)
        nm = (layer.metadata or {}).get("ibif_emission_nm")
        if isinstance(nm, (int, float)) and nm > 0:
            self.recipe["wavelength"] = float(nm)
        self._show_recipe()

    def save_recipe(self, path):
        Path(path).write_text(json.dumps(self.recipe, indent=2, ensure_ascii=False), encoding="utf-8")
        self.status.setText(f"Recipe saved to {Path(path).name}. Train it elsewhere with: "
                            f"ibif-napari-train-restoration {Path(path).name}")

    def open_recipe(self, path):
        try:
            self.recipe = T.check_recipe(json.loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, ValueError) as e:
            self.status.setText(f"Could not open {Path(path).name}: {e}")
            return
        self._show_recipe()

    def _save_dialog(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save recipe", "recipe.json", "Recipe (*.json)")
        if path:
            self.save_recipe(path)

    def _open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open recipe", "", "Recipe (*.json)")
        if path:
            self.open_recipe(path)

    # ---- training --------------------------------------------------------------------------

    def train(self):
        if self._worker is not None:
            return self.cancel()
        from . import _restoration as R
        from ._processing.dl_deconvolution import has_torch
        from ._util import layer_axes

        where = self.run_on.currentText()
        make, why = self._targets.get(where, (None, None))
        try:
            recipe = T.check_recipe(self.recipe)
            if T.model_file(recipe["name"]).exists() or recipe["name"].strip() in R.models.available():
                raise ValueError(f"there is already a model called {recipe['name']}; choose another name")
            if where == THIS_COMPUTER and not has_torch():
                raise ValueError("training needs PyTorch (Cellpose installs it): choose a server under Run on")
            if where != THIS_COMPUTER and make is None:
                raise ValueError(why)
            volumes = None
            if self.images.currentText() in self.viewer.layers:
                layer = self.viewer.layers[self.images.currentText()]
                volumes = T.volumes_of(layer.data[0] if isinstance(layer.data, list) else layer.data,
                                       layer_axes(layer), seed=recipe["seed"])
        except ValueError as e:
            self.status.setText(str(e))
            return None
        stop, signals = threading.Event(), _Progress()
        signals.changed.connect(self._on_progress)
        remote = make() if make is not None else None

        def progress(fraction, message=""):
            if stop.is_set():
                raise Cancelled()
            signals.changed.emit(float(fraction), message)

        @thread_worker
        def work():
            try:
                if remote is None:
                    result = T.train_model(recipe, volumes, progress=progress)
                else:
                    result = yield from remote.train(recipe, volumes)
                return None if stop.is_set() else result
            except Cancelled:
                return None

        worker = work()
        if hasattr(worker, "yielded"):
            worker.yielded.connect(lambda m: m and not stop.is_set() and self.status.setText(m))
        worker.returned.connect(self._done)
        worker.errored.connect(lambda e: self.status.setText(f"The training failed: {e}"))
        worker.finished.connect(self._finished)
        self._worker, self._stop, self._remote, self._signals = worker, stop, remote, signals
        self.train_btn.setText("Cancel")
        self.progress.setRange(0, 1000 if remote is None else 0)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.status.setText("Training…")
        worker.start()
        return worker

    def cancel(self):
        if self._stop is not None:
            self._stop.set()
            if self._remote is not None:
                self._remote.cancel()
            self.status.setText("Cancelling…")

    def _on_progress(self, fraction, message):
        if self._stop is None or self._stop.is_set():
            return
        self.progress.setValue(int(1000 * fraction))
        self.status.setText(message)

    def _done(self, result):
        if result is None:
            self.status.setText("Cancelled; no model was saved.")
            return
        try:
            T.save_model(*result)
        except (ValueError, OSError) as e:
            self.status.setText(f"The model could not be saved: {e}")
            return
        name = result[1]["name"]
        self.status.setText(f"Saved {name}: {T.verdict(result[1])}")
        self.trained.emit(name)

    def _finished(self):
        self._worker = self._stop = self._remote = None
        self.train_btn.setText("Train")
        self.progress.setVisible(False)

    def reject(self):  # closing the window stops the training
        self.cancel()
        super().reject()


__all__ = ["TrainingDialog"]
