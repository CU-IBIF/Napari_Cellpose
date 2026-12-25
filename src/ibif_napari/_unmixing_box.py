"""The Mixing matrix box of the Processing section: where Spectral unmixing gets the spectrum
of each dye. Three ways: estimated from the image itself (no controls), measured in regions
painted on a labels layer (one label per dye), or measured in single-stained controls. The
result is a table of how bright each dye is in each channel, which can be edited by hand.
"""
from __future__ import annotations

import os

import numpy as np
from napari.layers import Image, Labels
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QApplication,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ._processing import bands, session, unmixing

FROM_IMAGE = "This image (no controls)"
FROM_REGIONS = "Marked regions (labels layer)"
FROM_CONTROL = "A single-stained control"
SOURCES = (FROM_IMAGE, FROM_REGIONS, FROM_CONTROL)
DARKEST, OFFSET_ONLY = "Darkest tenth of the image", "Camera offset only"
MAX_PLANES, MAX_VALUES = 16, 2 ** 28  # read from an image at most, to measure a spectrum


# ---- reading what is needed of the layers ------------------------------------------------------

def _data(layer):
    return layer.data[0] if isinstance(layer.data, list) else layer.data


def _most_planes(layers):
    """How many planes to read, so that the bands of a large lambda stack fit in memory."""
    h, w = session._grid(layers[0])[1][-2:]
    n = sum(_data(x).shape[session._axes(x).index(bands.AXIS)] if is_lambda(x) else 1 for x in layers)
    return max(1, min(MAX_PLANES, MAX_VALUES // max(1, h * w * n)))


def is_lambda(layer):
    return bands.AXIS in session._axes(layer)


def describe(layers):
    """(channel names, wavelengths, is a lambda stack) of the ticked layers, as the pipeline
    names them."""
    if not layers:
        raise ValueError("tick the channels to unmix, or the lambda stack, under Channels first")
    if any(is_lambda(x) for x in layers):
        if len(layers) > 1:
            raise ValueError("tick only the lambda stack: it is unmixed on its own")
        layer = layers[0]
        n = _data(layer).shape[session._axes(layer).index(bands.AXIS)]
        nms = list((layer.metadata or {}).get("ibif_lambda_nm") or [None] * n)
        return bands.names_of(layer.name, nms, n), nms, True
    if len(layers) < 2:
        raise ValueError("tick at least two channels: unmixing compares them")
    return ([x.name for x in layers], [(x.metadata or {}).get("ibif_emission_nm") for x in layers], False)


def planes(layers, picks=None):
    """The channels' pixels, one array (planes, Y, X) per channel, at the outer indices
    `picks` (default: up to MAX_PLANES spread over time, position and Z)."""
    axes, shape, _ = session._grid(layers[0])
    if not axes.endswith("YX"):
        raise ValueError("the image needs Y and X as its last axes")
    if any(session._grid(x)[:2] != (axes, shape) for x in layers[1:]):
        raise ValueError("the channels differ in size")
    if picks is None:
        every = list(np.ndindex(*shape[:-2]))
        picks = [every[i]
                 for i in np.unique(np.linspace(0, len(every) - 1, min(len(every), _most_planes(layers))).astype(int))]
    out = []
    for layer in layers:
        data = _data(layer)
        if is_lambda(layer):
            at = session._axes(layer).index(bands.AXIS)
            got = [np.asarray(data[tuple(p[:at]) + (slice(None),) + tuple(p[at:])]) for p in picks]
            out += list(np.stack(got, 1))
        else:
            out.append(np.stack([np.asarray(data[tuple(p)]) for p in picks]))
    return out


def region_planes(labels, layers):
    """(outer indices, labels there) of the planes of `layers` that a labels layer marks. The
    labels may have fewer axes: a region painted on one plane then holds for all of them."""
    _, shape, _ = session._grid(layers[0])
    marks = np.asarray(_data(labels))
    if marks.ndim == _data(layers[0]).ndim and is_lambda(layers[0]):  # painted over the lambda stack
        marks = marks.max(axis=session._axes(layers[0]).index(bands.AXIS))
    if marks.ndim > len(shape) or marks.shape != shape[len(shape) - marks.ndim:]:
        raise ValueError(f"{labels.name} {marks.shape} is not the size of the image {shape}")
    marks = np.broadcast_to(marks, shape)
    marked = [p for p in np.ndindex(*shape[:-2]) if marks[p].any()]
    if not marked:
        raise ValueError(f"{labels.name} is empty: paint one label per dye, where only that dye is")
    most = _most_planes(layers)
    if len(marked) > most:  # spread, but with every label in it
        keep = set(np.linspace(0, len(marked) - 1, most).astype(int).tolist())
        seen = set()
        for i, p in enumerate(marked):
            new = set(np.unique(marks[p]).tolist()) - seen - {0}
            if new:
                keep.add(i)
                seen |= new
        marked = [marked[i] for i in sorted(keep)]
    return marked, np.stack([marks[p] for p in marked])


def control_images(viewer, sample):
    """{name: layers} of the open images that could be controls: every lambda stack, and the
    channels of each file, other than the sample's."""
    groups = {}
    for layer in viewer.layers:
        if not isinstance(layer, Image) or layer.rgb:
            continue
        meta = layer.metadata or {}
        if is_lambda(layer):
            groups.setdefault(("lambda", layer.name), []).append(layer)
            continue
        source = meta.get("ibif_source")
        key = (str(source), str(meta.get("ibif_scenes"))) if source else ("", layer.name.rpartition(" ")[0])
        groups.setdefault(key, []).append(layer)
    out = {}
    for (source, rest), layers in groups.items():
        if any(x in sample for x in layers):
            continue
        name = rest if source == "lambda" else os.path.basename(source) if source else (rest or layers[0].name)
        n, base = 2, name
        while name in out:
            name, n = f"{base} ({n})", n + 1
        out[name] = layers
    return out


def match_control(sample, control):
    """The control's layers in the order of the sample's channels: by the channels' names in
    their files, or by the words the layer names end in."""
    if len(sample) == 1 and is_lambda(sample[0]):
        if len(control) != 1 or not is_lambda(control[0]):
            raise ValueError("the control of a lambda stack must be a lambda stack, taken with the same bands")
        return control
    own = {(x.metadata or {}).get("ibif_channel"): x for x in control}
    wanted = [(x.metadata or {}).get("ibif_channel") for x in sample]
    if all(w and w in own for w in wanted) and len(set(wanted)) == len(wanted):
        return [own[w] for w in wanted]
    names = {x.name: x for x in control}
    matrix = {"channels": [x.name for x in sample]}
    try:
        return [names[n] for n in unmixing.match_channels(matrix, names)]
    except ValueError:
        raise ValueError(f"the control's channels ({', '.join(names)}) do not match the ticked channels "
                         f"({', '.join(matrix['channels'])})") from None


# ---- the box --------------------------------------------------------------------------------------

class UnmixingBox(QGroupBox):
    """Fills the mixing matrix of the pipeline's Spectral unmixing step. `panel` is the
    ProcessingWidget."""

    def __init__(self, panel):
        super().__init__("Mixing matrix (Spectral unmixing)")
        self.panel, self.viewer = panel, panel.viewer
        self._filling = False
        layout = QVBoxLayout(self)
        self.form = form = QFormLayout()
        layout.addLayout(form)
        self.source = QComboBox()
        self.source.addItems(SOURCES)
        self.source.setToolTip(
            "Where the dyes' spectra come from. Controls are the most reliable; marked regions need places "
            "where only one dye is; without either, they are estimated from the image, which works when every "
            "dye has places of its own")
        self.source.currentTextChanged.connect(self._show_source)
        form.addRow("Get spectra from", self.source)
        self.count = QSpinBox()
        self.count.setRange(2, 64)
        self.count.setValue(3)
        self.count.setToolTip("How many dyes to look for. Count autofluorescence as one if the sample has it")
        form.addRow("Number of dyes", self.count)
        self.labels = QComboBox()
        self.labels.setToolTip("A labels layer with one label per dye, painted where only that dye is")
        form.addRow("Regions", self.labels)
        self.control = QComboBox()
        self.control.setToolTip("An open image of a sample, or beads, with only one dye, taken with the same "
                                "settings as yours; for autofluorescence, an unstained sample")
        form.addRow("Control image", self.control)
        self.dye = QLineEdit()
        self.dye.setPlaceholderText("e.g. Alexa 488")
        form.addRow("Dye", self.dye)
        self.background = QComboBox()
        self.background.addItems([DARKEST, OFFSET_ONLY])
        self.background.setToolTip("What is taken off before measuring a spectrum. Use the camera offset (set in the "
                                   "step's settings) for an unstained control, or when nothing in the image is empty")
        form.addRow("Background", self.background)
        self.get_btn = QPushButton()
        self.get_btn.clicked.connect(lambda: self.get_spectra())
        form.addRow("", self.get_btn)
        self.table = QTableWidget(0, 0)
        self.table.setMinimumHeight(130)
        self.table.setToolTip("How bright each dye (row) is in each channel, 1 in its brightest. Double-click to "
                              "rename a dye or change a value")
        self.table.itemChanged.connect(self._edited)
        layout.addWidget(self.table)
        row = QHBoxLayout()
        self.blank_btn = QPushButton("Add by hand")
        self.blank_btn.setToolTip("Add a dye to type the values of; with no dyes yet, one for every ticked channel, "
                                  "each seen only in its own")
        self.blank_btn.clicked.connect(lambda: self.add_blank())
        self.remove_btn = QPushButton("Remove dye")
        self.remove_btn.clicked.connect(lambda: self.remove_dye())
        row.addWidget(self.blank_btn)
        row.addWidget(self.remove_btn)
        layout.addLayout(row)
        self.quality = QLabel()
        self.quality.setWordWrap(True)
        layout.addWidget(self.quality)
        self._show_source()
        self.refresh()

    # ---- the step it fills ----------------------------------------------------------------------

    def _index(self):
        """The pipeline's unmixing step: the one selected, or the first."""
        steps = list(self.panel.pipeline)
        i = self.panel.selected_index()
        if i is not None and i < len(steps) and steps[i].key == unmixing.KEY:
            return i
        return next((k for k, s in enumerate(steps) if s.key == unmixing.KEY), None)

    @property
    def matrix(self):
        i = self._index()
        return dict(self.panel.pipeline.steps[i].params["matrix"] or {}) if i is not None else {}

    def _params(self):
        return self.panel.pipeline.steps[self._index()].params

    def set_matrix(self, matrix):
        i = self._index()
        self.panel.pipeline.set_params(i, matrix=matrix)
        if self.panel.selected_index() == i:
            self.panel._show_step(self.panel.pipeline.steps[i].spec, i)
        self.refresh()

    # ---- getting spectra --------------------------------------------------------------------------

    def get_spectra(self):
        """Do what the box is set to; returns the new matrix, or None (with the reason shown)."""
        how = {FROM_IMAGE: self.estimate, FROM_REGIONS: self.from_regions, FROM_CONTROL: self.from_control}
        QApplication.setOverrideCursor(Qt.WaitCursor)  # a few seconds for a large lambda stack
        try:
            return how[self.source.currentText()]()
        except ValueError as e:
            self.panel.status.setText(str(e)[:1].upper() + str(e)[1:])
            return None
        finally:
            QApplication.restoreOverrideCursor()

    def estimate(self):
        layers = self.panel.checked_channels()
        names, nms, lam = describe(layers)
        n = self.count.value()
        values = unmixing.estimate(planes(layers), n, self._params()["offset"])
        dyes = unmixing.dye_names(values, [unmixing.short_name(c) for c in names], nms if lam else None)
        matrix = unmixing.make_matrix(names, dyes, values, nms, lam)
        self.set_matrix(matrix)
        self.panel.status.setText(
            f"Estimated {n} spectra from the image. Check them before you rely on the result: rename the dyes in the "
            "table, and compare each unmixed image with what you expect of that dye.")
        return matrix

    def _background(self):
        return None if self.background.currentText() == DARKEST else self._params()["offset"]

    def from_regions(self):
        layers = self.panel.checked_channels()
        names, nms, lam = describe(layers)
        if self.labels.currentText() not in self.viewer.layers:
            raise ValueError("add a labels layer and paint one label per dye, where only that dye is")
        labels = self.viewer.layers[self.labels.currentText()]
        picks, marks = region_planes(labels, layers)
        arrays = planes(layers, picks)
        found, notes = [], []
        for value in np.unique(marks[marks > 0]):
            spectrum, info = unmixing.reference(arrays, marks == value, self._background())
            found.append((f"label {value}", spectrum))
            notes += self._saturation(f"label {value}", info)
        return self._add(names, nms, lam, found, f"Measured {len(found)} spectra in {labels.name}", notes)

    def from_control(self):
        layers = self.panel.checked_channels()
        names, nms, lam = describe(layers)
        controls = control_images(self.viewer, layers)
        control = controls.get(self.control.currentText())
        if control is None:
            raise ValueError("open an image of a sample stained with only one dye, and choose it as the control")
        matched = match_control(layers, control)
        if lam:
            here = list((matched[0].metadata or {}).get("ibif_lambda_nm") or [])
            _, there, _ = describe(matched)
            if len(there) != len(names):
                raise ValueError(f"the control has {len(there)} bands and the image {len(names)}: take it with the "
                                 "same settings")
            unmixing.match_channels({"channels": names, "nm": nms, "lambda": True}, list(range(len(there))),
                                    {i: v for i, v in enumerate(here) if v})
        spectrum, info = unmixing.reference(planes(matched), None, self._background())
        dye = unmixing.clean_name(self.dye.text()) or self.control.currentText()
        matrix = self._add(names, nms, lam, [(unmixing.clean_name(dye), spectrum)],
                           f"Measured {dye} in {self.control.currentText()} ({info['pixels']} pixels)",
                           self._saturation(dye, info))
        self.dye.clear()
        return matrix

    @staticmethod
    def _saturation(name, info):
        share = info["saturated"]
        return [f"{share:.1%} of {name} is saturated and was left out"] if share > unmixing.SATURATED_SHARE else []

    def _add(self, names, nms, lam, found, said, notes=()):
        """Add dyes to the matrix (one of the same name is replaced)."""
        old = self.matrix
        dyes, columns = [], []
        if old and old["channels"] == names and bool(old.get("lambda")) == lam:
            dyes, columns = list(old["dyes"]), [list(c) for c in zip(*old["values"])]
        elif old:
            notes = [*notes, "the earlier dyes were measured in other channels and were removed"]
        for dye, spectrum in found:
            if dye in dyes:
                columns[dyes.index(dye)] = list(spectrum)
            else:
                dyes.append(dye)
                columns.append(list(spectrum))
        matrix = unmixing.make_matrix(names, dyes, np.array(columns).T, nms, lam)
        self.set_matrix(matrix)
        self.panel.status.setText("; ".join([said, *notes]) + ".")
        return matrix

    def add_blank(self):
        try:
            names, nms, lam = describe(self.panel.checked_channels())
        except ValueError as e:
            self.panel.status.setText(str(e)[:1].upper() + str(e)[1:])
            return None
        if self.matrix or lam:
            taken = self.matrix.get("dyes") or []
            i = len(taken) + 1
            while f"dye {i}" in taken:
                i += 1
            first = np.zeros(len(names))
            first[min(len(taken), len(names) - 1)] = 1
            return self._add(names, nms, lam, [(f"dye {i}", first)], f"Added dye {i}: type its values in the table")
        dyes = unmixing.dye_names(np.eye(len(names)), [unmixing.short_name(c) for c in names])
        return self._add(names, nms, lam, list(zip(dyes, np.eye(len(names)))),
                         "Added one dye per channel: type how much of each is seen in the others")

    def remove_dye(self, row=None):
        row = self.table.currentRow() if row is None else row
        old = self.matrix
        if not old or not 0 <= row < len(old["dyes"]):
            self.panel.status.setText("Click a dye in the table first.")
            return
        dyes = [d for i, d in enumerate(old["dyes"]) if i != row]
        values = np.delete(np.asarray(old["values"], float), row, axis=1)
        self.set_matrix(unmixing.make_matrix(old["channels"], dyes, values, old["nm"], old["lambda"]) if dyes else {})

    # ---- showing it ---------------------------------------------------------------------------------

    def _show_source(self, *_):
        now = self.source.currentText()
        for w, when in ((self.count, (FROM_IMAGE,)), (self.labels, (FROM_REGIONS,)), (self.control, (FROM_CONTROL,)),
                        (self.dye, (FROM_CONTROL,)), (self.background, (FROM_REGIONS, FROM_CONTROL))):
            w.setVisible(now in when)
            self.form.labelForField(w).setVisible(now in when)
        self.get_btn.setText({FROM_IMAGE: "Estimate the spectra", FROM_REGIONS: "Measure the regions",
                              FROM_CONTROL: "Add this dye"}[now])

    def refresh_layers(self):
        """The layer lists, after layers were added, removed or renamed."""
        labels = [x.name for x in self.viewer.layers if isinstance(x, Labels)]
        controls = list(control_images(self.viewer, self.panel.checked_channels()))
        for combo, names in ((self.labels, labels), (self.control, controls)):
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(names)
            if current in names:
                combo.setCurrentText(current)
            combo.blockSignals(False)

    def refresh(self):
        """Show the step's matrix; the box is hidden when the pipeline has no unmixing."""
        self.setVisible(self._index() is not None)
        matrix = self.matrix
        dyes, channels = matrix.get("dyes") or [], matrix.get("channels") or []
        self._filling = True
        try:
            self.table.clear()
            self.table.setRowCount(len(dyes))
            self.table.setColumnCount(len(channels) + 1 if dyes else 0)
            if dyes:
                shown = [f"{v:g} nm" if matrix["lambda"] and v else unmixing.short_name(c)
                         for c, v in zip(channels, matrix["nm"])]
                self.table.setHorizontalHeaderLabels(["Dye", *shown])
                for i, d in enumerate(dyes):
                    self.table.setItem(i, 0, QTableWidgetItem(d))
                    for j, line in enumerate(matrix["values"]):
                        item = QTableWidgetItem(f"{line[i]:.3f}")
                        item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                        self.table.setItem(i, j + 1, item)
                self.table.resizeColumnsToContents()
        finally:
            self._filling = False
        self.table.setVisible(bool(dyes))
        self.remove_btn.setEnabled(bool(dyes))
        self.quality.setText(self._judge(matrix) if dyes else "No dyes yet.")

    @staticmethod
    def _judge(matrix):
        try:
            values = unmixing.check_matrix(matrix)
        except ValueError as e:
            return f"<b>Cannot be used yet:</b> {e}."
        pairs = unmixing.alike(matrix)
        if pairs:
            return "; ".join(f"{a} and {b} have nearly the same spectrum" for a, b, _ in pairs) + \
                ": they will be hard to tell apart."
        cond = unmixing.condition(values)
        return (f"Overlap: condition number {cond:.1f} "
                + ("(strong: noise will be amplified)." if cond > unmixing.HARD else "(1 is no overlap; fine).")
                + (" Only one dye so far: add the others in the sample." if len(matrix["dyes"]) == 1 else ""))

    def _edited(self, item):
        if self._filling:
            return
        old = self.matrix
        i, j = item.row(), item.column()
        dyes, values = list(old["dyes"]), [list(v) for v in old["values"]]
        said = ""
        if j == 0:
            name = unmixing.clean_name(item.text())
            if not name or name.casefold() in {d.casefold() for k, d in enumerate(dyes) if k != i}:
                said = "Every dye needs its own name."
            else:
                dyes[i] = name
        else:
            try:
                value = float(item.text().replace(",", "."))
                if not (np.isfinite(value) and value >= 0):
                    raise ValueError
                values[j - 1][i] = value
            except ValueError:
                said = "Type a number of 0 or more."
        self.set_matrix(unmixing.make_matrix(old["channels"], dyes, values, old["nm"], old["lambda"]))
        if said:
            self.panel.status.setText(said)


__all__ = ["UnmixingBox"]
