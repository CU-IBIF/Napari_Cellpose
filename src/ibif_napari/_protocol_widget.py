"""Protocol section. *Record*: the experiment record of this session (every step, with its
complete settings, what it read and what it made), exported as JSON or as a methods text,
and made into a protocol. *Protocol*: the protocol editor, its tests and the batch dialog
(`_protocol_editor`, `_protocol_batch`)."""
from __future__ import annotations

import json

from qtpy.QtCore import QObject, Qt, QTimer, Signal
from qtpy.QtGui import QPalette
from qtpy.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import _record
from .protocol.methods import SKIP, methods_text, used

SHOW_ALL = "Everything"
SHOW_RESULTS = "Steps that made results"
SHOW_PROBLEMS = "Failed and cancelled"
COLUMNS = ("#", "Time", "Step", "From", "Made", "Status")


class _Relay(QObject):
    """Brings the record's news (which may come from a worker thread) to the GUI thread."""
    changed = Signal()


class ProtocolWidget(QWidget):
    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        self.tracker = _record.track(napari_viewer)
        self._shown = []  # the entries in the table, in its row order
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        outer.addWidget(self.tabs)
        record_page = QWidget()
        layout = QVBoxLayout(record_page)
        intro = QLabel(
            "Everything done in this session is recorded here as it happens: each step with its "
            "complete settings, the layers it read and made, and the software versions. The record "
            "is saved with the workspace. Export it as JSON, or as a methods text for a paper."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        row = QHBoxLayout()
        self.filter = QComboBox()
        self.filter.addItems([SHOW_ALL, SHOW_RESULTS, SHOW_PROBLEMS])
        self.filter.setToolTip("Steps that made results: the steps a methods text is written from "
                               "(trial runs whose results were all removed are left out)")
        self.filter.currentIndexChanged.connect(lambda _=0: self.refresh())
        row.addWidget(self.filter)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search steps, layers, settings…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(lambda _="": self.refresh())
        row.addWidget(self.search, 1)
        layout.addLayout(row)

        split = QSplitter(Qt.Vertical)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._selected)
        split.addWidget(self.table)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setPlaceholderText("Choose a step to see everything recorded about it.")
        split.addWidget(self.details)
        split.setSizes([300, 160])
        layout.addWidget(split, 1)

        buttons = QHBoxLayout()
        self.export_btn = QPushButton("Export record…")
        self.export_btn.setToolTip("The whole record as JSON (format ibif-napari-record)")
        self.export_btn.clicked.connect(lambda: self.export_record())
        buttons.addWidget(self.export_btn)
        self.methods_btn = QPushButton("Export methods…")
        self.methods_btn.setToolTip("A methods paragraph with the settings and references, as Markdown or text")
        self.methods_btn.clicked.connect(lambda: self.export_methods())
        buttons.addWidget(self.methods_btn)
        self.copy_btn = QPushButton("Copy methods text")
        self.copy_btn.clicked.connect(lambda: self.copy_methods())
        buttons.addWidget(self.copy_btn)
        layout.addLayout(buttons)
        make = QHBoxLayout()
        self.make_btn = QPushButton("Make protocol from selected layers…")
        self.make_btn.setToolTip(
            "Select the results to repeat in the layer list (e.g. the cells, the measured objects), then "
            "save the shortest protocol that makes them again from the files, for ibif-napari-run")
        self.make_btn.clicked.connect(lambda: self.make_protocol_file())
        make.addWidget(self.make_btn, 1)
        self.with_tables = QCheckBox("with their measurements")
        self.with_tables.setChecked(True)
        self.with_tables.setToolTip("Also repeat the Measurements tables of the selected layers")
        make.addWidget(self.with_tables)
        self.with_cytometry = QCheckBox("and their Cytometry")
        self.with_cytometry.setChecked(True)
        self.with_cytometry.setToolTip("Also repeat the gates, phenotypes and classifiers of the Cytometry "
                                       "workbench on those measurements")
        make.addWidget(self.with_cytometry)
        layout.addLayout(make)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.tabs.addTab(record_page, "Record")
        from ._protocol_editor import ProtocolEditor

        self.editor = ProtocolEditor(napari_viewer, record_widget=self)
        self.tabs.addTab(self.editor, "Protocol")
        self.edit_btn = QPushButton("Edit as a protocol")
        self.edit_btn.setToolTip("Make a protocol from the selected layers and open it in the Protocol tab")
        self.edit_btn.clicked.connect(lambda: self.edit_protocol())
        make.addWidget(self.edit_btn)

        self._relay = _Relay()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self.refresh)
        self._relay.changed.connect(self._timer.start)
        self._listen()
        self.refresh()

    @property
    def record(self):
        return self.tracker.record

    def _listen(self):
        """Listen to the record (again, if a workspace replaced it)."""
        record = self.tracker.record
        if self._news not in record._listeners:  # a replaced record keeps its listeners
            record.listen(self._news)

    def _news(self, entry=None):
        self._relay.changed.emit()

    # ---- the table ---------------------------------------------------------------------------

    def entries(self):
        """The entries the filter and search keep, in order."""
        entries = self.record.entries
        mode = self.filter.currentText()
        if mode == SHOW_RESULTS:
            keep = {e["id"] for e in used(entries)}
            entries = [e for e in entries if e["id"] in keep]
        elif mode == SHOW_PROBLEMS:
            entries = [e for e in entries if e.get("status") != "finished"]
        text = self.search.text().strip().lower()
        if text:
            entries = [e for e in entries if text in json.dumps(e, ensure_ascii=False).lower()]
        return entries

    def refresh(self):
        self._listen()
        selected = self._current_id()
        self._shown = self.entries()
        self.table.setRowCount(len(self._shown))
        for r, e in enumerate(self._shown):
            cells = (e["id"][1:], (e.get("time") or "").replace("T", " "), e.get("title") or e["step"],
                     _layers(e.get("inputs")), ", ".join(o.get("name", "") for o in e.get("outputs") or []),
                     e.get("status", ""))
            for c, text in enumerate(cells):
                item = QTableWidgetItem(str(text))
                item.setToolTip(str(text))
                if e["step"] in SKIP:  # bookkeeping: greyed
                    item.setForeground(self.palette().color(QPalette.Disabled, QPalette.Text))
                self.table.setItem(r, c, item)
            if e.get("status") != "finished":
                self.table.item(r, 5).setToolTip(e.get("message") or e.get("status"))
        self.table.resizeColumnsToContents()
        n = len(self.record)
        self.status.setText(f"{n} entr{'y' if n == 1 else 'ies'} in the record"
                            + (f", {len(self._shown)} shown." if len(self._shown) != n else "."))
        if selected is not None:
            self.select(selected)
        elif not self.table.selectedItems():
            self.details.clear()

    def _current_id(self):
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if rows and rows[0].row() < len(self._shown):
            return self._shown[rows[0].row()]["id"]
        return None

    def select(self, entry_id):
        for r, e in enumerate(self._shown):
            if e["id"] == entry_id:
                self.table.selectRow(r)
                return True
        return False

    def _selected(self):
        entry_id = self._current_id()
        entry = next((e for e in self._shown if e["id"] == entry_id), None)
        self.details.setPlainText("" if entry is None else json.dumps(entry, indent=1, ensure_ascii=False))

    # ---- exports -----------------------------------------------------------------------------

    def export_record(self, path=None):
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Export the experiment record", "record.json",
                                                  "Experiment record (*.json)")
            if not path:
                return None
        self.tracker.close_edits()
        self.record.save(path)
        self.status.setText(f"Saved the record ({len(self.record)} entries) to {path}.")
        return path

    def methods(self):
        self.tracker.close_edits()
        return methods_text(self.record.entries)

    def export_methods(self, path=None):
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Export a methods text", "methods.md",
                                                  "Markdown (*.md);;Text (*.txt)")
            if not path:
                return None
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.methods())
        self.status.setText(f"Saved the methods text to {path}.")
        return path

    def targets(self, layers=None):
        """Output ids of the selected layers (and their measurement tables)."""
        layers = list(self.viewer.layers.selection) if layers is None else list(layers)
        ids = [_record.layer_id(layer) for layer in layers if _record.layer_id(layer)]
        if self.with_tables.isChecked():
            from . import _measure

            tables = _measure.tables_of(self.viewer)
            ids += [f"table:{layer.name}" for layer in layers if layer.name in tables]
            if self.with_cytometry.isChecked():
                ids += self._cytometry_targets(layers, tables)
        return ids

    def _cytometry_targets(self, layers, tables):
        """"cytometry:<table>" when Cytometry analyses the measurements of a selected layer
        and has gated or classified them."""
        from . import _cytometry
        from .protocol.cytometry import TARGET

        state = _cytometry._states.get(self.viewer)
        root = state.root if state is not None else None
        if root is None or root.table is None or root.source not in tables:
            return []
        names = {layer.name for layer in layers}
        if root.source not in names and root.layer_name not in names:
            return []
        if not (len(root.gates) or root.image_gates or len(root.tree)
                or any(a.get("kind") == "classification" and not a.get("measured") for a in root.analyses.values())):
            return []
        ids = [f"{TARGET}{root.source}"]
        if f"table:{root.source}" not in ids:
            ids.insert(0, f"table:{root.source}")
        return ids

    def make_protocol(self, layers=None, name=""):
        from .protocol.make import make_protocol

        self.tracker.close_edits()
        return make_protocol(self.record.entries, self.targets(layers), name=name)

    def make_protocol_file(self, path=None, layers=None):
        """Make a protocol from the selected layers and save it; returns the Protocol."""
        try:
            protocol = self.make_protocol(layers)
        except ValueError as e:
            self.status.setText(f"No protocol: {e}")
            return None
        from .protocol.format import SUFFIX

        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Save the protocol", f"protocol{SUFFIX}",
                                                  f"IBIF napari protocol (*{SUFFIX})")
            if not path:
                return None
        if not str(path).endswith(SUFFIX):
            path = str(path).removesuffix(".json") + SUFFIX
        from pathlib import Path

        protocol.name = protocol.name or Path(path).name[: -len(SUFFIX)]
        protocol.save(path)
        steps = ", ".join(protocol.title(s) for s in protocol.steps)
        notes = "".join(f"<br>• {n}" for n in protocol.notes)
        self.status.setText(f"Saved a protocol of {len(protocol.steps)} steps ({steps}) to {path}. Run it with "
                            f"<code>ibif-napari-run</code> on other datasets.{notes}")
        return protocol

    def edit_protocol(self, layers=None):
        """Make a protocol from the selected layers and open it in the editor."""
        try:
            protocol = self.make_protocol(layers)
        except ValueError as e:
            self.status.setText(f"No protocol: {e}")
            return None
        self.editor.set_protocol(protocol)
        self.tabs.setCurrentWidget(self.editor)
        self.editor.status.setText(f"Made from the record: {len(protocol.steps)} steps."
                                   + "".join(f"<br>• {n}" for n in protocol.notes))
        return protocol

    def copy_methods(self):
        QApplication.clipboard().setText(self.methods())
        self.status.setText("The methods text is on the clipboard.")


def _layers(inputs):
    names = []
    for value in (inputs or {}).values():
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, dict) and item.get("name"):
                names.append(item["name"])
            elif isinstance(item, str):
                names.append(item)
    return ", ".join(names)
