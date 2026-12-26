"""What the StarDist, InstanSeg and Detect + classify tabs share: the rows that choose what to run on (time points,
region, Z planes), the Run / Cancel button, and the progress and status under it."""
from __future__ import annotations

from napari.layers import Labels, Shapes
from qtpy.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QProgressBar, QPushButton, QSpinBox

from ._region import add_region_layer
from ._util import layer_axes

SCOPE_CURRENT = "Current time point / position"
SCOPE_ALL = "Every time point / position"
WHOLE_IMAGE = "(whole image)"


class RunPanel:
    """Mixed into a tab's QWidget, which has `viewer`, `image` (whose `currentText()` is the
    layer that sets the axes and Z range), `run()` and `_update_enabled()`."""

    _worker = None
    _cancelling = False

    def _build_run_rows(self, form, layout):
        self._region_syncs = []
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

    def _layer(self, name):
        return self.viewer.layers[name] if name and name in self.viewer.layers else None

    def _refresh_regions(self):
        """Offer the layers a region can be, keeping the one chosen."""
        names = [WHOLE_IMAGE] + [l.name for l in self.viewer.layers if isinstance(l, (Labels, Shapes)) and not
                                 {"ibif_cellpose", "ibif_filaments", "ibif_preview"} & set(l.metadata or {})]
        current = self.region.currentText()
        self.region.blockSignals(True)
        self.region.clear()
        self.region.addItems(names)
        if current in names:
            self.region.setCurrentText(current)
        self.region.blockSignals(False)

    def _set_z_range(self, layer):
        """Every plane of `layer`, when the range does not fit it."""
        axes = layer_axes(layer)
        nz = layer.data.shape[axes.index("Z")] if "Z" in axes else 1
        if self.z_last.maximum() != nz - 1 or self.z_last.value() > nz - 1:
            for spin in (self.z_first, self.z_last):
                spin.setRange(0, nz - 1)
            self.z_first.setValue(0)
            self.z_last.setValue(nz - 1)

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


__all__ = ["RunPanel", "SCOPE_ALL", "SCOPE_CURRENT", "WHOLE_IMAGE"]
