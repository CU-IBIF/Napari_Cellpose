"""Secondary objects panel: expand, ring, rim, whole cells grown from nuclei, structures
(vesicles, nucleoli, filaments...) inside each object, or two labels layers combined with a
logic operator (AND, OR, NOT, XOR)."""
from __future__ import annotations

import numpy as np
from napari.layers import Image, Labels
from napari.qt.threading import thread_worker
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from . import _logic, _secondary
from ._process import Cancelled
from ._util import aligned_image, spatial_ndim  # noqa: F401  (aligned_image is re-exported)
from ._util import on_rename

EXPAND = "Expand (dilate)"
RING = "Ring around each object"
RIM = "Rim inside each object"
CELLS = "Whole cells from these seeds"
STRUCTURES = "Structures inside each object"
LOGIC = "Combine with another layer (AND, OR, NOT, XOR)"
OPERATIONS = {
    "AND: where both are": "and",
    "OR: where either is": "or",
    "NOT: first without the second": "not",
    "XOR: where only one is": "xor",
}
OPERATION_NAMES = {"and": "AND", "or": "OR", "not": "NOT", "xor": "XOR"}
LEVELS = {
    "Pixels": "pixels",
    "Whole objects (keep or drop each)": "objects",
}
NUMBERINGS = {
    "Automatic": "auto",
    "Same numbers in both (related layers)": "shared",
    "First layer's; new ones for the second's": "first",
    "New: each piece 1…N (new primary objects)": "new",
}
KINDS = {
    "Membranes (bright cell borders)": "membrane",
    "Cytoplasm (bright cell interior)": "cytoplasm",
    "Distance only (ignore intensity)": "distance",
}
STRUCTURE_KINDS = {
    "Spots (vesicles, puncta, nucleoli)": "spots",
    "Filaments (thin lines)": "filaments",
    "Regions (organelles, any brighter area)": "regions",
}
SIZE_TIPS = {
    "spots": "Diameter of the largest spot; the background is measured over this distance",
    "filaments": "Width of the filaments",
    "regions": "",
}
INTENSITY_WATERSHED = "Intensity + watershed"
CELLPOSE = "Cellpose"
STARDIST = "StarDist"
SPOT_METHODS = (INTENSITY_WATERSHED, CELLPOSE, STARDIST)


class StarDistBackend:
    """StarDist for inclusions (spots, or round regions such as nucleoli), in its own
    process on this computer, with the CellposeBackend's API."""

    remote = False
    gpu = False

    def __init__(self, model, mode, prob=0.0, nms=0.0, scale=1.0):
        from . import _stardist

        self.process = _stardist.get_process()
        self.model, self.mode, self.prob, self.nms, self.scale = model, mode, prob, nms, scale

    def load(self):
        yield from self.process.load(self.model, False)

    def describe(self):
        return f"StarDist model '{self.model}' on this computer"

    def params(self, spacing):
        from ._stardist_widget import segmentation_params

        return segmentation_params(self.model, self.mode, spacing, self.prob, self.nms, self.scale, min_size=3)
CP_MODES = {"2D per plane, stitched (faster)": "planes", "True 3D": "3d"}
CP_SCALING = {"Enlarge to the spot diameter": True, "No rescaling (faster)": False}
SPLITS = {
    "Watershed (distance)": "distance",
    "Watershed (intensity)": "intensity",
    "None (each connected piece)": "none",
}
THRESHOLDS = {"Otsu": "otsu", "Li": "li", "Triangle": "triangle", "Manual": "manual",
              "None (whole image)": "none"}


class SecondaryWidget(QWidget):
    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        self._worker = None
        self._backend = None  # Cellpose, while a Cellpose run is going on
        self._cancelling = False
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Make objects from a first segmentation (e.g. Cellpose nuclei). Each new object keeps "
            "the number of the object it came from."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        layout.addLayout(form)

        self.primary = QComboBox()
        form.addRow("Objects", self.primary)
        self.method = QComboBox()
        self.method.addItems([EXPAND, RING, RIM, CELLS, STRUCTURES, LOGIC])
        form.addRow("Make", self.method)

        self.operation = QComboBox()
        self.operation.addItems(list(OPERATIONS))
        self.operation.setToolTip(
            "AND: the pixels (or objects) in both layers. OR: in either. NOT: in the first layer "
            "(Objects) but not in the second (e.g. cells NOT nuclei = cytoplasm). XOR: in exactly one")
        form.addRow("Operation", self.operation)
        self.second = QComboBox()
        self.second.setToolTip("The second labels layer, on the same grid as Objects")
        form.addRow("Second layer", self.second)
        self.level = QComboBox()
        self.level.addItems(list(LEVELS))
        self.level.setToolTip(
            "Pixels: combine pixel by pixel, so objects can be cut. Whole objects: keep or drop each "
            "object as it is, by whether it overlaps the other layer (e.g. nuclei AND marker: the "
            "whole nuclei that touch the marker)")
        form.addRow("Apply to", self.level)
        self.min_overlap = _spin(0, 100, 0.0, "How much of an object must lie in the other layer for "
                                 "it to count as overlapping (0 = any pixel)", unit="%", step=5)
        self.min_overlap.setSpecialValueText("any pixel")
        form.addRow("Overlap needed", self.min_overlap)
        self.numbering = QComboBox()
        self.numbering.addItems(list(NUMBERINGS))
        self.numbering.setToolTip(
            "Objects from the first layer keep its numbers (a secondary object of it). For objects "
            "only in the second layer (OR, XOR): keep its numbers when both layers number the same "
            "objects (e.g. nuclei and their cells), or give them new numbers after the first's. "
            "Automatic picks one from the layers. New: number every piece 1…N, new primary objects "
            "linked to neither layer")
        form.addRow("Numbering", self.numbering)

        self.distance = _spin(0, 1000, 2.0, "How far to grow each object")
        form.addRow("Distance", self.distance)
        self.gap = _spin(0, 1000, 0.0, "Space left between the object and its ring")
        form.addRow("Gap", self.gap)
        self.width = _spin(0, 1000, 2.0, "Thickness of the ring or rim")
        form.addRow("Width", self.width)

        self.channels = QListWidget()
        self.channels.setToolTip("Channel(s) that show the whole cells; several are averaged")
        self.channels.setMaximumHeight(110)
        form.addRow("Cell channels", self.channels)
        self.kind = QComboBox()
        self.kind.addItems(list(KINDS))
        form.addRow("Channel shows", self.kind)
        self.structure = QComboBox()
        self.structure.addItems(list(STRUCTURE_KINDS))
        self.structure.setToolTip("What to look for inside each object")
        form.addRow("Find", self.structure)
        self.finder = QComboBox()
        self.finder.addItems(list(SPOT_METHODS))
        self.finder.setToolTip(
            "Intensity + watershed: background subtraction, a threshold and a watershed, here on the "
            "CPU. Cellpose: deep learning, where Segmentation → Cellpose runs (this computer, a "
            "server or a cluster), with its model")
        form.addRow("Method", self.finder)
        self.cellpose_info = QLabel()
        self.cellpose_info.setWordWrap(True)
        form.addRow("Cellpose", self.cellpose_info)
        self.cellprob = _spin(-6, 6, 0.0, "Cellpose cell probability threshold: lower finds more "
                              "(dimmer) spots, higher fewer", unit="", step=0.5)
        form.addRow("Probability threshold", self.cellprob)
        self.max_outside = _spin(0, 100, 50.0, "A spot with more than this share of its area outside "
                                 "its object is dropped; the rest is cut to the object", unit="%", step=5)
        form.addRow("Outside the object", self.max_outside)
        self.cp_mode = QComboBox()
        self.cp_mode.addItems(list(CP_MODES))
        self.cp_mode.setToolTip(
            "In a Z stack: segment each plane and join the planes (much faster for small spots), or "
            "Cellpose's true 3D flows, which stretch Z by the anisotropy and run along all three axes")
        form.addRow("Cellpose in 3D", self.cp_mode)
        self.cp_scaling = QComboBox()
        self.cp_scaling.addItems(list(CP_SCALING))
        self.cp_scaling.setToolTip(
            "Enlarge: Cellpose enlarges the image until spots of the Spot diameter are about 30 pixels "
            "across (30 / diameter in pixels), which suits its models but is slow for small spots. "
            "No rescaling: Cellpose runs at the image's own size, as the Segmentation tab does with an "
            "automatic diameter; much faster, but small spots may be missed. Check on your images")
        form.addRow("Cellpose scaling", self.cp_scaling)
        from . import _stardist

        self.sd_model = QComboBox()
        self.sd_model.setEditable(True)
        self.sd_model.addItems(_stardist.builtin_models())
        self.sd_model.setToolTip("StarDist model: a pretrained one (2D_versatile_fluo: fluorescent nuclei), "
                                 "or a model folder trained on your structures, 2D or 3D")
        form.addRow("StarDist model", self.sd_model)
        self.sd_prob = _spin(0, 1, 0.0, "StarDist object probability threshold: higher finds fewer "
                             "(0 = the model's own)", unit="", step=0.05)
        self.sd_prob.setSpecialValueText("model's")
        form.addRow("StarDist probability", self.sd_prob)
        self.sd_scale = _spin(0.1, 10, 1.0, "Resize the image for StarDist: above 1 for structures "
                              "smaller than those the model was trained on", unit="", step=0.1)
        form.addRow("StarDist scale", self.sd_scale)
        self.size = _spin(0.05, 1000, 1.0, SIZE_TIPS["spots"], step=0.1)
        form.addRow("Size", self.size)
        self.dark = QCheckBox("Darker than their surroundings (e.g. nucleoli in DAPI)")
        form.addRow("", self.dark)
        self.threshold = QComboBox()
        self.threshold.addItems(list(THRESHOLDS))
        self.threshold.setToolTip("What counts as cell (foreground) in the channel(s)")
        form.addRow("Foreground", self.threshold)
        self.factor = _spin(0.1, 10, 1.0, "Multiply the automatic threshold (lower = larger cells)", unit="", step=0.05)
        form.addRow("Threshold × ", self.factor)
        self.manual = _spin(0, 1, 0.2, "Manual threshold, on the channels scaled to 0-1", unit="", step=0.01)
        form.addRow("Manual threshold", self.manual)
        self.max_distance = _spin(0, 10000, 0.0, "Furthest a cell may reach from its seed (0 = no limit)")
        self.max_distance.setSpecialValueText("no limit")
        form.addRow("Max distance", self.max_distance)
        self.smooth = _spin(0, 100, 0.5, "Gaussian smoothing of the channels before thresholding")
        form.addRow("Smoothing", self.smooth)
        self.add_cytoplasm = QCheckBox("Also add cytoplasm (cell minus seed)")
        self.add_cytoplasm.setChecked(True)
        form.addRow("", self.add_cytoplasm)
        self.per_object = QCheckBox("Threshold each object on its own")
        self.per_object.setToolTip(
            "Better when objects differ in brightness; but an object with no structures still gets some")
        form.addRow("", self.per_object)
        self.min_size = _spin(0, 1e6, 0.0, "Drop inclusions smaller than this", step=0.1)
        form.addRow("Smallest inclusion", self.min_size)
        self.split = QComboBox()
        self.split.addItems(list(SPLITS))
        self.split.setToolTip(
            "How touching inclusions are told apart. Distance: cut along the neck between round "
            "inclusions. Intensity: one inclusion per bright centre. None: touching inclusions "
            "count as one")
        form.addRow("Split touching", self.split)
        self.diameter = _spin(0, 1000, 0.0, "Typical inclusion diameter: seeds closer than half "
                              "of it are one inclusion (auto = the median size of the pieces)", step=0.1)
        self.diameter.setSpecialValueText("auto")
        form.addRow("Inclusion diameter", self.diameter)

        self.run_btn = QPushButton("Make objects")
        self.run_btn.clicked.connect(self.run)
        layout.addWidget(self.run_btn)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        layout.addWidget(self.progress)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addStretch(1)

        self._rows = {w: form.labelForField(w) for w in (
            self.distance, self.gap, self.width, self.channels, self.kind, self.threshold,
            self.factor, self.manual, self.max_distance, self.smooth, self.add_cytoplasm,
            self.structure, self.size, self.dark, self.per_object, self.min_size, self.split,
            self.diameter, self.finder, self.cellpose_info, self.cellprob, self.max_outside, self.cp_mode,
            self.cp_scaling, self.sd_model, self.sd_prob, self.sd_scale, self.operation, self.second,
            self.level, self.min_overlap, self.numbering)}
        self.method.currentTextChanged.connect(self._update)
        self.kind.currentTextChanged.connect(self._update)
        self.structure.currentTextChanged.connect(self._update)
        self.threshold.currentTextChanged.connect(self._update)
        self.split.currentTextChanged.connect(self._update)
        self.finder.currentTextChanged.connect(self._update)
        self.primary.currentTextChanged.connect(self._update)
        self.level.currentTextChanged.connect(self._update)
        for ev in (self.viewer.layers.events.inserted, self.viewer.layers.events.removed,
                   self.viewer.layers.events.reordered):
            ev.connect(self._refresh)
        on_rename(self.viewer, lambda: self._refresh())  # names in the lists follow renamed layers
        self._refresh()

    # ---- choices --------------------------------------------------------------------------

    def _refresh(self, event=None):
        current = self.primary.currentText()
        names = [l.name for l in self.viewer.layers if isinstance(l, Labels)]
        self.primary.blockSignals(True)
        self.primary.clear()
        self.primary.addItems(names)
        if current in names:
            self.primary.setCurrentText(current)
        self.primary.blockSignals(False)
        second = self.second.currentText()
        self.second.clear()
        self.second.addItems(names)
        if second in names:
            self.second.setCurrentText(second)
        elif len(names) > 1:  # a layer other than Objects
            self.second.setCurrentText(next(n for n in names if n != self.primary.currentText()))
        checked = {self.channels.item(i).text() for i in range(self.channels.count())
                   if self.channels.item(i).checkState() == Qt.Checked}
        self.channels.clear()
        for layer in self.viewer.layers:
            if isinstance(layer, Image) and not layer.rgb:
                item = QListWidgetItem(layer.name)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if layer.name in checked else Qt.Unchecked)
                self.channels.addItem(item)
        self._update()

    def _units(self):
        layer = self._layer(self.primary.currentText())
        known = layer is not None and bool((layer.metadata or {}).get("ibif_voxel_um"))
        return "µm" if known else "px"

    def _update(self, *_):
        method = self.method.currentText()
        cells = method == CELLS
        inner = method == STRUCTURES
        uses_channel = cells or inner
        threshold = THRESHOLDS[self.threshold.currentText()]
        structure = STRUCTURE_KINDS[self.structure.currentText()]
        deep = self._deep_method()  # None, CELLPOSE or STARDIST
        cellpose = deep == CELLPOSE
        stardist = deep == STARDIST
        classic = uses_channel and deep is None  # thresholded (not deep learning)
        self._update_cellpose_choice()
        self._update_stardist_choice()
        shown = {
            self.distance: method == EXPAND,
            self.gap: method == RING,
            self.width: method in (RING, RIM),
            self.channels: uses_channel, self.kind: cells, self.threshold: classic,
            self.smooth: classic,
            self.factor: classic and threshold in ("otsu", "li", "triangle"),
            self.manual: classic and threshold == "manual",
            self.max_distance: cells, self.add_cytoplasm: cells,
            self.structure: inner, self.size: inner and (structure != "regions" or deep is not None),
            self.dark: inner and deep is None,
            self.per_object: classic and inner and threshold != "manual", self.min_size: inner,
            self.split: classic and inner and structure != "filaments",
            self.diameter: classic and inner and structure != "filaments"
            and SPLITS[self.split.currentText()] != "none",
            self.finder: inner and structure in ("spots", "regions"),
            self.cellpose_info: cellpose, self.cellprob: cellpose, self.max_outside: deep is not None,
            self.cp_mode: deep is not None and self._is_3d(), self.cp_scaling: cellpose,
            self.sd_model: stardist, self.sd_prob: stardist, self.sd_scale: stardist,
            self.operation: method == LOGIC, self.second: method == LOGIC, self.level: method == LOGIC,
            self.min_overlap: method == LOGIC and LEVELS[self.level.currentText()] == "objects",
            self.numbering: method == LOGIC,
        }
        self._rows[self.size].setText("Spot diameter" if cellpose else "Object diameter" if stardist else "Size")
        self._rows[self.cp_mode].setText("StarDist in 3D" if stardist else "Cellpose in 3D")
        self._rows[self.channels].setText("Channels" if inner else "Cell channels")
        self.channels.setToolTip("Channel(s) that show the structures; several are averaged" if inner
                                 else "Channel(s) that show the whole cells; several are averaged")
        self.size.setToolTip("Typical spot diameter, given to Cellpose" if cellpose else
                             "Typical diameter: the margin shown to StarDist around each object" if stardist
                             else SIZE_TIPS[structure])
        units = self._units()
        for w, visible in shown.items():
            w.setVisible(visible)
            label = self._rows.get(w)
            if label is not None:
                label.setVisible(visible)
        for w in (self.distance, self.gap, self.width, self.max_distance, self.smooth, self.size, self.diameter):
            w.setSuffix(f" {units}")
        layer = self._layer(self.primary.currentText())
        nd = spatial_ndim(layer) if layer is not None else 2
        self.min_size.setSuffix(f" {units}³" if nd == 3 else f" {units}²")

    def _is_3d(self):
        layer = self._layer(self.primary.currentText())
        return layer is not None and spatial_ndim(layer) == 3

    def _uses_cellpose(self):
        return self._deep_method() == CELLPOSE

    def _deep_method(self):
        """CELLPOSE or STARDIST when inclusions are found by deep learning, else None.
        Cellpose finds spots; StarDist spots or (round) regions."""
        if self.method.currentText() != STRUCTURES:
            return None
        structure = STRUCTURE_KINDS[self.structure.currentText()]
        finder = self.finder.currentText()
        if finder == CELLPOSE and structure == "spots":
            return CELLPOSE
        if finder == STARDIST and structure in ("spots", "regions"):
            return STARDIST
        return None

    def _update_stardist_choice(self):
        """Grey out StarDist when it is not installed; Cellpose is for spots only."""
        from . import _stardist

        ok, why = _stardist.available()
        item = self.finder.model().item(SPOT_METHODS.index(STARDIST))
        item.setEnabled(ok)
        item.setToolTip(why or "StarDist on this computer: star-convex structures, with a pretrained "
                               "or your own model")
        if STRUCTURE_KINDS[self.structure.currentText()] == "regions":
            cp = self.finder.model().item(SPOT_METHODS.index(CELLPOSE))
            cp.setEnabled(False)
            cp.setToolTip("Cellpose is offered for spots; for regions use StarDist or Intensity + watershed")
            if self.finder.currentText() == CELLPOSE:
                self.finder.setCurrentText(INTENSITY_WATERSHED)
        return ok, why

    def _update_cellpose_choice(self):
        """Grey out Cellpose when it cannot run, saying why; say where it runs otherwise."""
        from ._cellpose_widget import cellpose_backend

        backend, why = cellpose_backend(self.viewer)
        item = self.finder.model().item(SPOT_METHODS.index(CELLPOSE))
        item.setEnabled(backend is not None)
        item.setToolTip(why or f"Runs with {backend.describe()}, as set in Segmentation → Cellpose")
        self.cellpose_info.setText(
            why or f"{backend.describe()}, as set in Segmentation → Cellpose.")
        return backend, why

    def showEvent(self, event):  # Segmentation → Cellpose may have changed meanwhile
        super().showEvent(event)
        self._update()

    def _layer(self, name):
        return self.viewer.layers[name] if name and name in self.viewer.layers else None

    def checked_channels(self):
        return [self.viewer.layers[self.channels.item(i).text()] for i in range(self.channels.count())
                if self.channels.item(i).checkState() == Qt.Checked
                and self.channels.item(i).text() in self.viewer.layers]

    # ---- running ----------------------------------------------------------------------------

    def run(self):
        if self._worker is not None:
            if self._backend is not None:  # Cellpose: stop it at once
                self._cancelling = True
                self._worker.quit()
                self._backend.process.cancel()
                self.status.setText("Cancelling…")
            return
        labels = self._layer(self.primary.currentText())
        if labels is None:
            self.status.setText("Choose a labels layer (e.g. Cellpose nuclei) first.")
            return
        method = self.method.currentText()
        n_sp = spatial_ndim(labels)
        spacing = tuple(float(s) for s in labels.scale[-n_sp:])
        lead_shape = labels.data.shape[: labels.ndim - n_sp]
        channels = self.checked_channels() if method in (CELLS, STRUCTURES) else []
        if method == CELLS and not channels:
            self.status.setText("Tick the channel(s) that show the whole cells.")
            return
        if method == STRUCTURES and not channels:
            self.status.setText("Tick the channel(s) that show the structures.")
            return
        if method == LOGIC:
            self._run_logic(labels)
            return
        if method == STRUCTURES and THRESHOLDS[self.threshold.currentText()] == "none":
            self.status.setText("Choose a threshold (e.g. Otsu) to find the structures.")
            return
        settings = dict(
            distance=self.distance.value(), gap=self.gap.value(), width=self.width.value(),
            kind=KINDS[self.kind.currentText()], threshold=THRESHOLDS[self.threshold.currentText()],
            value=self.manual.value(), factor=self.factor.value(),
            max_distance=self.max_distance.value() or None, smooth=self.smooth.value(),
            structure=STRUCTURE_KINDS[self.structure.currentText()], size=self.size.value(),
            dark=self.dark.isChecked(), per_object=self.per_object.isChecked(),
            min_size=self.min_size.value(), split=SPLITS[self.split.currentText()],
            diameter=self.diameter.value(), cellprob=self.cellprob.value(),
            max_outside=self.max_outside.value() / 100.0,
        )
        backend = None
        deep = self._deep_method()
        if deep == STARDIST:
            from . import _stardist

            ok, why = _stardist.available()
            model = self.sd_model.currentText().strip()
            try:
                dims = _stardist.model_dims(model)
            except ValueError as e:
                ok, why = False, str(e)
            mode = CP_MODES[self.cp_mode.currentText()] if len(spacing) == 3 else "planes"
            if ok and (dims == 3) != (len(spacing) == 3 and mode == "3d"):
                ok, why = False, (f"{model} is a {dims}D model: choose a "
                                  f"{'3D model for True 3D' if dims == 2 else '2D model, or True 3D for a Z stack'}.")
            if not ok:
                self.status.setText(why)
                return
            backend = StarDistBackend(model, mode, self.sd_prob.value(), 0.0, self.sd_scale.value())
            settings["found_by"] = backend.describe()  # "StarDist model '…' on this computer"
            cp_params = backend.params(spacing)
            margin = [max(1, int(np.ceil(settings["size"] / s))) for s in spacing]
        elif method == STRUCTURES and self._uses_cellpose():
            backend, why = self._update_cellpose_choice()
            if backend is None:
                self.status.setText(why)
                return
            settings["found_by"] = f"Cellpose, {backend.describe()}"
            cp_params = _secondary.cellpose_spot_params(spacing, settings["size"], backend.model,
                                                        backend.gpu, settings["cellprob"],
                                                        CP_MODES[self.cp_mode.currentText()],
                                                        CP_SCALING[self.cp_scaling.currentText()])
            # Only the objects (and a spot's width around them) are shown to Cellpose.
            margin = [max(1, int(np.ceil(settings["size"] / s))) for s in spacing]
        try:  # check alignment now, so a mismatch is reported before any work
            for c in channels:
                aligned_image(self.viewer, c, labels, (0,) * len(lead_shape))
        except ValueError as e:
            self.status.setText(str(e))
            return
        viewer, add_cyto = self.viewer, self.add_cytoplasm.isChecked() and method == CELLS

        @thread_worker
        def work():
            if backend is not None:
                try:
                    yield from backend.load()
                except Cancelled:
                    return None
            seeds_all = np.asarray(labels.data)
            out = np.zeros_like(seeds_all)
            cyto = np.zeros_like(seeds_all) if add_cyto else None
            inclusions = np.zeros(seeds_all.shape, np.uint32) if method == STRUCTURES else None
            positions = list(np.ndindex(*lead_shape))
            thresholds = []
            for n, pos in enumerate(positions):
                yield (n, len(positions))
                seeds = seeds_all[pos]
                if method == EXPAND:
                    out[pos] = _secondary.expand(seeds, settings["distance"], spacing)
                elif method == RING:
                    out[pos] = _secondary.ring(seeds, settings["width"], settings["gap"], spacing)
                elif method == RIM:
                    out[pos] = _secondary.ring(seeds, settings["width"], spacing=spacing, inside=True)
                elif method == STRUCTURES and backend is not None:
                    image = _secondary.combine_channels(
                        [aligned_image(viewer, c, labels, pos) for c in channels]
                    )
                    plan = _secondary.CellposePlan(seeds, image, margin)
                    masks = np.zeros(seeds.shape, np.uint32)
                    if plan.pieces and deep == STARDIST:
                        yield (f"StarDist on {len(plan.pieces)} objects: {plan.size / seeds.size:.0%} of the "
                               f"image{' (packed)' if plan.packed else ''}" + (
                                   f" (position {n + 1} of {len(positions)})" if len(positions) > 1 else "") + "…")
                    if plan.pieces and deep == CELLPOSE:
                        work, rescale = _secondary.cellpose_work(plan.image.shape, cp_params)
                        scale = (f"enlarged {rescale:.1f}× for spots of {cp_params['diameter']:.1f} px"
                                 if rescale != 1 else "not rescaled")
                        yield (f"Cellpose on {len(plan.pieces)} objects: {plan.size / seeds.size:.0%} of the "
                               f"image{' (packed)' if plan.packed else ''}, {scale}, so it works on "
                               f"{work / 1e6:,.0f} million voxels" + (f" (position {n + 1} of {len(positions)})"
                                                                     if len(positions) > 1 else "") + "…")
                    if plan.pieces:
                        try:
                            found_cp = yield from backend.process.call(
                                "segment", np.ascontiguousarray(plan.image), None, **cp_params)
                        except Cancelled:
                            return None
                        masks = plan.unpack(found_cp, settings["max_outside"])
                    found, one_by_one = _secondary.assign_to_parents(
                        seeds, masks, spacing, settings["max_outside"], settings["min_size"])
                    out[pos] = found
                    inclusions[pos] = one_by_one
                elif method == STRUCTURES:
                    image = _secondary.combine_channels(
                        [aligned_image(viewer, c, labels, pos) for c in channels]
                    )
                    found, used, one_by_one = _secondary.structures(
                        seeds, image, spacing, settings["structure"], settings["size"],
                        settings["threshold"], settings["value"], settings["factor"],
                        settings["per_object"], settings["dark"], settings["smooth"], settings["min_size"],
                        split=settings["split"], diameter=settings["diameter"], return_inclusions=True,
                    )
                    out[pos] = found
                    inclusions[pos] = one_by_one
                    thresholds.extend(used)
                else:
                    image = _secondary.combine_channels(
                        [aligned_image(viewer, c, labels, pos) for c in channels]
                    )
                    cells, used = _secondary.seeded_cells(
                        seeds, image, spacing, settings["kind"], settings["threshold"], settings["value"],
                        settings["factor"], settings["max_distance"], settings["smooth"],
                    )
                    out[pos] = cells
                    if used is not None:
                        thresholds.append(used)
                    if cyto is not None:
                        cyto[pos] = _secondary.cytoplasm(cells, seeds)
            return out, cyto, thresholds, inclusions

        worker = work()
        worker.yielded.connect(self._on_progress)
        worker.returned.connect(lambda r: None if r is None or self._cancelling
                                else self._add(labels, method, settings, *r))
        worker.errored.connect(lambda e: self.status.setText(f"Failed: {e}"))
        worker.finished.connect(self._finished)
        self._worker = worker
        self._backend = backend
        self._cancelling = False
        if backend is None:
            self.run_btn.setEnabled(False)
        else:
            self.run_btn.setText("Cancel")
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.status.setText("Working…")
        worker.start()

    def _run_logic(self, first):
        second = self._layer(self.second.currentText())
        if second is None:
            self.status.setText("Choose the second labels layer.")
            return
        if second is first:
            self.status.setText("Choose a second layer other than Objects.")
            return
        if np.shape(second.data) != np.shape(first.data) or not (
                np.allclose(second.scale, first.scale) and np.allclose(second.translate, first.translate)):
            self.status.setText(f"{first.name} and {second.name} are not on the same grid (size, pixel "
                                "size or position differ), so they cannot be combined.")
            return
        settings = dict(
            operator=OPERATIONS[self.operation.currentText()], level=LEVELS[self.level.currentText()],
            numbering=NUMBERINGS[self.numbering.currentText()], min_overlap=self.min_overlap.value() / 100.0,
            second=second.name,
        )
        n_sp = spatial_ndim(first)
        lead_shape = first.data.shape[: first.ndim - n_sp]

        @thread_worker
        def work():
            a_all, b_all = np.asarray(first.data), np.asarray(second.data)
            # Decided once for the whole stack, so every time point is numbered the same way.
            numbering = _logic.resolve_numbering(settings["numbering"], a_all, b_all)
            positions = list(np.ndindex(*lead_shape))
            blocks = []
            for n, pos in enumerate(positions):
                yield (n, len(positions))
                blocks.append(_logic.combine(a_all[pos], b_all[pos], settings["operator"], settings["level"],
                                             numbering, settings["min_overlap"]))
            dtype = np.result_type(*[b.dtype for b in blocks])
            out = np.stack([b.astype(dtype, copy=False) for b in blocks]).reshape(a_all.shape)
            return out, numbering

        def done(result):
            out, numbering = result
            self._add(first, LOGIC, {**settings, "numbering": numbering}, out, None, [])

        worker = work()
        worker.yielded.connect(self._on_progress)
        worker.returned.connect(done)
        worker.errored.connect(lambda e: self.status.setText(f"Failed: {e}"))
        worker.finished.connect(self._finished)
        self._worker = worker
        self._backend = None
        self._cancelling = False
        self.run_btn.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.status.setText("Working…")
        worker.start()

    def _on_progress(self, value):
        if value is None or self._cancelling:
            return
        if isinstance(value, str):  # Cellpose: loading the model, waiting for the server...
            self.status.setText(value)
            return
        done, total = value
        if total > 1:
            self.progress.setRange(0, total)
            self.progress.setValue(done)

    def _finished(self):
        if self._cancelling:
            self.status.setText("Cancelled.")
        self._worker = None
        self._backend = None
        self._cancelling = False
        self.run_btn.setText("Make objects")
        self.run_btn.setEnabled(True)
        self.progress.setVisible(False)

    def _add(self, labels, method, settings, out, cyto, thresholds, inclusions=None):
        if method == LOGIC:
            self._add_logic(labels, settings, out)
            return
        units = self._units()
        name = {
            EXPAND: f"{labels.name} expanded {settings['distance']:g} {units}",
            RING: f"{labels.name} ring {settings['gap']:g}+{settings['width']:g} {units}",
            RIM: f"{labels.name} rim {settings['width']:g} {units}",
            CELLS: f"{labels.name} cells",
            STRUCTURES: f"{labels.name} {settings['structure']}",
        }[method]
        meta = {**(labels.metadata or {}), "ibif_cellpose": True, "ibif_secondary": method,
                "ibif_seeds": labels.name}
        for key in ("ibif_pieces", "ibif_inclusions", "ibif_inclusion_layer", "ibif_inclusion_ids"):
            meta.pop(key, None)
        common = dict(scale=labels.scale, translate=labels.translate)
        if method == STRUCTURES and inclusions is not None:
            # The same inclusions numbered one by one, each knowing its object (ibif_seeds).
            single = self.viewer.add_labels(inclusions, name=f"{name} inclusions", **common,
                                            metadata={**meta, "ibif_inclusion_ids": True})
            meta["ibif_inclusion_layer"] = single.name
        if method == STRUCTURES:
            meta["ibif_inclusions"] = True  # the measurements count the inclusions of each object
            if settings.get("found_by"):
                meta["ibif_found_by"] = settings["found_by"]
        common["metadata"] = meta
        self.viewer.add_labels(out, name=name, **common)
        if cyto is not None:
            self.viewer.add_labels(cyto, name=f"{labels.name} cytoplasm", **common)
        count = len(np.unique(out)) - (1 if (out == 0).any() else 0)
        text = f"{name}: {count} objects."
        if method == STRUCTURES:
            parents = len(np.unique(labels.data)) - (1 if (labels.data == 0).any() else 0)
            n_incl = int(sum(len(np.unique(p)) - 1 for p in _per_position(inclusions, labels))) \
                if inclusions is not None else 0
            text = (f"{name}: {n_incl} inclusions in {count} of {parents} objects. In {name!r} each "
                    f"object's inclusions share its number; in {name + ' inclusions'!r} each has its own.")
        if settings.get("found_by") and method == STRUCTURES:
            text += f" Found by {settings['found_by']}."
        if thresholds:
            label = "Threshold" if method == STRUCTURES else "Foreground threshold"
            text += f" {label} {np.mean(thresholds):.3f} (channels scaled to 0-1)."
        if method == CELLS:
            missing = len(np.unique(labels.data)) - len(np.unique(out))
            if missing > 0:
                text += f" {missing} seeds got no cell."
        self.status.setText(text)


    def _add_logic(self, first, settings, out):
        op = OPERATION_NAMES[settings["operator"]]
        whole = settings["level"] == "objects"
        name = f"{first.name} {op} {settings['second']}" + (" (whole objects)" if whole else "")
        meta = {key: value for key, value in (first.metadata or {}).items()
                if key not in ("ibif_seeds", "ibif_secondary", "ibif_pieces", "ibif_inclusions",
                               "ibif_inclusion_layer", "ibif_inclusion_ids", "ibif_found_by")}
        meta.update(ibif_cellpose=True, ibif_logic={
            "first": first.name, "operator": settings["operator"], "second": settings["second"],
            "level": settings["level"], "numbering": settings["numbering"],
            "min_overlap": settings["min_overlap"]})
        new = settings["numbering"] == "new"
        if not new:  # numbered like the first layer: a secondary object of it
            meta.update(ibif_secondary=LOGIC, ibif_seeds=first.name)
        self.viewer.add_labels(out, name=name, scale=first.scale, translate=first.translate, metadata=meta)
        count = _logic.count_objects(out)  # distinct numbers, as for the other methods
        text = f"{name}: {count} objects"
        if new:
            text += ", numbered 1…N as new primary objects."
        elif settings["operator"] in ("or", "xor"):
            text += (", with the numbers of both layers (they number the same objects)."
                     if settings["numbering"] == "shared" else
                     f", with {first.name}'s numbers and new ones (after its largest) for objects only in "
                     f"{settings['second']}.")
        else:
            text += f", with {first.name}'s numbers."
        if not count:
            text += " The result is empty."
        self.status.setText(text)


def _per_position(data, labels):
    """The 2D / 3D blocks of `data` (laid out like `labels`), one per time point / position."""
    lead = labels.ndim - spatial_ndim(labels)
    return [data[pos] for pos in np.ndindex(*data.shape[:lead])]


def _spin(lo, hi, value, tip, unit="µm", step=0.5):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(2)
    s.setSingleStep(step)
    s.setValue(value)
    s.setToolTip(tip)
    if unit:
        s.setSuffix(f" {unit}")
    return s
