"""The Image picker of the Segmentation tabs: one channel (a drop-down, as before), or,
with "Sum channels" ticked, several channels ticked in a list, whose sum is segmented."""
from __future__ import annotations

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from . import _channels

SUM_TIP = ("Segment the sum of several channels (e.g. nuclei + cytoplasm, for the whole cell): "
           "tick them in the list. The sum is added as a hidden layer '<channels> (sum)' and is "
           "made in a wider type, so bright pixels cannot overflow.")


class ImagePicker(QWidget):
    """A drop-down of image layers, or a list of them to tick and sum.

    Like a QComboBox for the code that used one: `currentText()` is the chosen layer (with
    Sum channels: the first ticked one, which sets the axes, Z range and anisotropy), and
    `currentTextChanged` fires when the choice changes. `selected()` is every chosen layer."""

    currentTextChanged = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        row = QHBoxLayout()
        self.combo = QComboBox()
        self.sum = QCheckBox("Sum channels")
        self.sum.setToolTip(SUM_TIP)
        row.addWidget(self.combo, 1)
        row.addWidget(self.sum)
        layout.addLayout(row)
        self.list = QListWidget()
        self.list.setToolTip("Tick the channels to add up; their sum is segmented")
        self.list.setMaximumHeight(110)
        self.list.setVisible(False)
        layout.addWidget(self.list)
        self._last = ""
        self.combo.currentTextChanged.connect(self._changed)
        self.list.itemChanged.connect(self._changed)
        self.sum.toggled.connect(self._toggle_sum)

    # ---- choices -------------------------------------------------------------------------

    def set_names(self, names):
        """Offer these layer names, keeping what was chosen where it is still offered."""
        current, ticked = self.combo.currentText(), set(self._ticked())
        self.blockSignals(True)
        self.combo.blockSignals(True)
        self.list.blockSignals(True)
        self.combo.clear()
        self.combo.addItems(list(names))
        if current in names:
            self.combo.setCurrentText(current)
        self.list.clear()
        for name in names:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if name in ticked else Qt.Unchecked)
            self.list.addItem(item)
        self.list.blockSignals(False)
        self.combo.blockSignals(False)
        self.blockSignals(False)
        self._last = self.currentText()

    def names(self):
        return [self.combo.itemText(i) for i in range(self.combo.count())]

    def is_sum(self):
        return self.sum.isChecked()

    def currentText(self):
        if self.is_sum():
            ticked = self._ticked()
            return ticked[0] if ticked else ""
        return self.combo.currentText()

    def setCurrentText(self, name):
        """Choose one channel (and leave Sum channels)."""
        self.sum.setChecked(False)
        self.combo.setCurrentText(name)

    def selected(self):
        """The chosen layer names: one, or with Sum channels every ticked one."""
        if self.is_sum():
            return self._ticked()
        name = self.combo.currentText()
        return [name] if name else []

    def set_selected(self, names):
        """Choose these layers: one sets the drop-down; several tick them and Sum channels."""
        names = [n for n in names if n in self.names()]
        if len(names) <= 1:
            if names:
                self.setCurrentText(names[0])
            return
        self.list.blockSignals(True)
        for i in range(self.list.count()):
            item = self.list.item(i)
            item.setCheckState(Qt.Checked if item.text() in names else Qt.Unchecked)
        self.list.blockSignals(False)
        if self.is_sum():
            self._changed()
        else:
            self.sum.setChecked(True)

    def description(self):
        """What will be segmented, for the status line."""
        chosen = self.selected()
        return " + ".join(chosen) if len(chosen) > 1 else (chosen[0] if chosen else "")

    # ---- internals -----------------------------------------------------------------------

    def _ticked(self):
        return [self.list.item(i).text() for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.Checked]

    def _toggle_sum(self, on):
        self.list.setVisible(on)
        self.combo.setEnabled(not on)
        if on and not self._ticked() and self.combo.currentText():
            # Start from the channel chosen so far; tick more to add them.
            self.list.blockSignals(True)
            for i in range(self.list.count()):
                if self.list.item(i).text() == self.combo.currentText():
                    self.list.item(i).setCheckState(Qt.Checked)
            self.list.blockSignals(False)
        elif not on and self._ticked():
            self.combo.blockSignals(True)
            self.combo.setCurrentText(self._ticked()[0])
            self.combo.blockSignals(False)
        self._changed()

    def _changed(self, *_):
        text = self.currentText()
        self._last = text
        self.currentTextChanged.emit(text)


def resolve_image(viewer, picker):
    """(layer to segment, None) or (None, why not): the chosen layer, or with several
    channels ticked, the layer of their sum (made the first time it is needed)."""
    return _channels.resolve(viewer, picker.selected(), picker.is_sum())


__all__ = ["ImagePicker", "resolve_image"]
