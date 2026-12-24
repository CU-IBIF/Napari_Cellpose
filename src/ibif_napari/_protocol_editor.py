"""The protocol editor (Protocol section, *Protocol* tab): review, edit, assemble and test a
protocol before running it on many datasets (RQ-PROT-03, 06, 07).

The protocol's steps can be added from the step library, removed, reordered, turned off and
their settings edited in a form made from each step's schema (as in Processing); steps can be
copied in from the experiment record beside it. *Test on this dataset* / *Test on another
file* run it into the viewer as `[test]` layers, overwriting nothing, and compare them with
the session's own layers. *Run batch…* opens the batch dialog (this computer).
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .protocol.format import EXTRACT_WHAT, MANUAL_RULES, RUNNER_STEPS, SUFFIX, Protocol
from .protocol.regions import WHOLE_IMAGE

TEST_TAG = "[test]"
INPUT_COLUMNS = ("Input", "Channel name", "Emission (nm)", "Tolerance (nm)", "Position")
NONE = "(none)"
GPU_STEPS = ("segment.cellpose", "processing")  # what a server or cluster GPU can run (RQ-BAT-05)
RULE_TEXT = {
    "labels.edited": {"skip": "Skip: use the automatic result (with a warning)",
                      "stop": "Stop for review: mark the dataset “needs review”"},
    "region": {"per dataset": "The region chosen for each dataset in the batch (whole image if none)",
               "whole image": "Always the whole image",
               "stop": "Stop for review when a dataset has no region"},
    "gate": {"apply": "Apply the drawn gate (with a warning)", "stop": "Stop for review"},
}


class ProtocolEditor(QWidget):
    def __init__(self, viewer, record_widget=None):
        super().__init__()
        self.viewer = viewer
        self.record_widget = record_widget  # the Record tab: its selected entry can be copied in
        self.protocol = Protocol(made_with=None)
        self.path = None
        self._sid = None  # the step shown in the form
        self._editors = {}
        self._filling = False
        self._worker = None
        self.last_test = None
        layout = QVBoxLayout(self)

        files = QHBoxLayout()
        for text, slot, tip in (("New", self.new, "Start an empty protocol"),
                                ("Open…", lambda: self.open(), "Open a protocol (*.ibif-protocol.json)"),
                                ("Save…", lambda: self.save(), "Save the protocol"),
                                ("Check", lambda: self.check(), "Check the protocol against the step library")):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, s=slot: s())
            files.addWidget(b)
        layout.addLayout(files)
        name_row = QFormLayout()
        self.name = QLineEdit()
        self.name.setPlaceholderText("What the protocol does")
        self.name.textEdited.connect(lambda t: setattr(self.protocol, "name", t))
        name_row.addRow("Name", self.name)
        layout.addLayout(name_row)

        split = QSplitter(Qt.Vertical)
        top = QWidget()
        top_layout = QVBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        inputs_box = QGroupBox("Dataset inputs (matched by name, then emission, then position)")
        ib = QVBoxLayout(inputs_box)
        self.inputs = QTableWidget(0, len(INPUT_COLUMNS))
        self.inputs.setHorizontalHeaderLabels(INPUT_COLUMNS)
        self.inputs.verticalHeader().setVisible(False)
        self.inputs.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.inputs.setMaximumHeight(130)
        self.inputs.itemChanged.connect(self._input_edited)
        ib.addWidget(self.inputs)
        irow = QHBoxLayout()
        add_in = QPushButton("Add input")
        add_in.clicked.connect(lambda: self.add_input())
        rm_in = QPushButton("Remove input")
        rm_in.clicked.connect(lambda: self.remove_input())
        self.by_position = QCheckBox("else by position in the file")
        self.by_position.toggled.connect(lambda on: setattr(self.protocol, "allow_position", bool(on)))
        irow.addWidget(add_in)
        irow.addWidget(rm_in)
        irow.addWidget(self.by_position, 1)
        ib.addLayout(irow)
        srow = QHBoxLayout()
        self.scoped = QCheckBox("Only time points")
        self.scope_first, self.scope_last = QSpinBox(), QSpinBox()
        for w in (self.scope_first, self.scope_last):
            w.setRange(0, 100000)
            w.valueChanged.connect(lambda _=0: self._scope_edited())
        self.scoped.toggled.connect(lambda _=False: self._scope_edited())
        srow.addWidget(self.scoped)
        srow.addWidget(self.scope_first)
        srow.addWidget(QLabel("to"))
        srow.addWidget(self.scope_last)
        srow.addStretch(1)
        ib.addLayout(srow)
        top_layout.addWidget(inputs_box)

        steps_box = QGroupBox("Steps (tick to run; ✓ kept: written out)")
        sb = QVBoxLayout(steps_box)
        self.steps = QListWidget()
        self.steps.setSelectionMode(QAbstractItemView.SingleSelection)
        self.steps.currentRowChanged.connect(lambda _=0: self._show_step())
        self.steps.itemChanged.connect(self._step_toggled)
        sb.addWidget(self.steps)
        row = QHBoxLayout()
        self.library = QComboBox()
        self.library.setToolTip("A step from the library")
        row.addWidget(self.library, 1)
        self.add_btn = QPushButton("Add")
        self.add_btn.clicked.connect(lambda: self.add_step())
        row.addWidget(self.add_btn)
        sb.addLayout(row)
        row = QHBoxLayout()
        for text, slot in (("Remove", lambda: self.remove_step()), ("Up", lambda: self.move_step(-1)),
                           ("Down", lambda: self.move_step(1))):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, s=slot: s())
            row.addWidget(b)
        self.copy_btn = QPushButton("Copy from the record")
        self.copy_btn.setToolTip("Copy in the step chosen in the Record tab, with the steps it needs")
        self.copy_btn.clicked.connect(lambda: self.copy_from_record())
        row.addWidget(self.copy_btn)
        sb.addLayout(row)
        top_layout.addWidget(steps_box, 1)
        split.addWidget(top)

        self.form_host = QWidget()
        self.form = QFormLayout(self.form_host)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.form_host)
        split.addWidget(scroll)
        split.setSizes([320, 260])
        layout.addWidget(split, 1)

        test_box = QGroupBox("Test")
        tb = QVBoxLayout(test_box)
        trow = QHBoxLayout()
        trow.addWidget(QLabel("Region"))
        self.test_region = QComboBox()
        self.test_region.setToolTip("Restrict the segmentation steps to a region layer while testing")
        trow.addWidget(self.test_region, 1)
        tb.addLayout(trow)
        trow = QHBoxLayout()
        self.test_btn = QPushButton("Test on this dataset")
        self.test_btn.setToolTip("Run the protocol on the file this session's image came from; the results "
                                 f"come in as {TEST_TAG} layers and are compared with the session's")
        self.test_btn.clicked.connect(lambda: self.test_here())
        self.test_other_btn = QPushButton("Test on another file…")
        self.test_other_btn.clicked.connect(lambda: self.test_file())
        trow.addWidget(self.test_btn)
        trow.addWidget(self.test_other_btn)
        tb.addLayout(trow)
        self.batch_btn = QPushButton("Run batch…")
        self.batch_btn.setToolTip("Run the protocol on many datasets on this computer, with a region per dataset")
        self.batch_btn.clicked.connect(lambda: self.open_batch())
        tb.addWidget(self.batch_btn)
        layout.addWidget(test_box)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status)

        self._fill_library()
        self.viewer.layers.events.inserted.connect(self._fill_regions)
        self.viewer.layers.events.removed.connect(self._fill_regions)
        self._fill_regions()
        self.set_protocol(self.protocol)

    # ---- the protocol ------------------------------------------------------------------------

    def _fill_library(self):
        from . import steps as _steps

        self.library.clear()
        for s in _steps.library():
            self.library.addItem(f"{s.section}: {s.title}", s.key)
        self.library.addItem(f"Images: {RUNNER_STEPS['extract']}", "extract")

    def _fill_regions(self, event=None):
        from napari.layers import Labels, Shapes

        current = self.test_region.currentText()
        self.test_region.clear()
        self.test_region.addItem(WHOLE_IMAGE)
        for layer in self.viewer.layers:
            if isinstance(layer, (Labels, Shapes)) and (isinstance(layer, Shapes) or (layer.metadata or {}).get(
                    "ibif_region")) and TEST_TAG not in layer.name:
                self.test_region.addItem(layer.name)
        if self.test_region.findText(current) >= 0:
            self.test_region.setCurrentText(current)

    def set_protocol(self, protocol, path=None):
        self.protocol = protocol
        self.path = path
        self._filling = True
        try:
            self.name.setText(protocol.name)
            self.by_position.setChecked(protocol.allow_position)
            span = (protocol.scope or {}).get("T")
            self.scoped.setChecked(span is not None)
            if span:
                self.scope_first.setValue(span[0])
                self.scope_last.setValue(span[1])
            self._fill_inputs()
        finally:
            self._filling = False
        self.refresh()

    def new(self):
        self.set_protocol(Protocol(made_with=None))
        self.status.setText("A new, empty protocol: add steps from the library or copy them from the record.")

    def open(self, path=None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open a protocol", "", f"IBIF napari protocol (*{SUFFIX} *.json)")
            if not path:
                return None
        try:
            protocol = Protocol.load(path)
        except (OSError, ValueError) as e:
            self.status.setText(f"Not opened: {e}")
            return None
        self.set_protocol(protocol, path)
        self.status.setText(f"Opened {Path(path).name}: {len(protocol.steps)} steps.")
        return protocol

    def save(self, path=None):
        problem = self._problem()
        if problem:
            self.status.setText(f"Not saved: {problem}")
            return None
        if not path:
            start = self.path or f"{self.protocol.name or 'protocol'}{SUFFIX}"
            path, _ = QFileDialog.getSaveFileName(self, "Save the protocol", start, f"IBIF napari protocol (*{SUFFIX})")
            if not path:
                return None
        path = str(path)
        if not path.endswith(SUFFIX):
            path = path.removesuffix(".json") + SUFFIX
        self.protocol.name = self.protocol.name or Path(path).name[: -len(SUFFIX)]
        self.protocol.save(path)
        self.path = path
        self.name.setText(self.protocol.name)
        self.status.setText(f"Saved {Path(path).name}.")
        return path

    def _problem(self):
        if not self.protocol.steps:
            return "the protocol has no steps"
        try:
            self.protocol.check()
        except ValueError as e:
            return str(e)
        return None

    def check(self):
        problem = self._problem()
        if problem:
            self.status.setText(f"<b>Not ready:</b> {problem}")
            return False
        manual = "".join(f"<br>• {sid}: {RULE_TEXT[m['kind']][m['rule']]}" for sid, m in self.protocol.manual.items())
        self.status.setText(f"The protocol is ready: {len(self.protocol.enabled())} of {len(self.protocol.steps)} "
                            f"steps run, {len(self.protocol.keep)} kept.{manual}")
        return True

    # ---- inputs ------------------------------------------------------------------------------

    def _fill_inputs(self):
        was, self._filling = self._filling, True
        self.inputs.setRowCount(len(self.protocol.inputs))
        for r, (key, spec) in enumerate(self.protocol.inputs.items()):
            values = (key, spec.get("name") or key, spec.get("emission_nm"), spec.get("tolerance_nm"),
                      spec.get("position"))
            for c, v in enumerate(values):
                item = QTableWidgetItem("" if v is None else f"{v:g}" if isinstance(v, float) else str(v))
                if c == 0:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    item.setToolTip("Steps refer to the input by this name")
                self.inputs.setItem(r, c, item)
        self._filling = was

    def _input_edited(self, item):
        if self._filling or item.column() == 0:
            return
        key = self.inputs.item(item.row(), 0).text()
        spec = self.protocol.inputs[key]
        field = ("name", "emission_nm", "tolerance_nm", "position")[item.column() - 1]
        text = item.text().strip()
        try:
            if not text:
                if field == "name":
                    raise ValueError("an input needs a channel name")
                spec.pop(field, None)
            elif field == "name":
                spec["name"] = text
            elif field == "position":
                spec["position"] = int(text)
            else:
                spec[field] = float(text)
        except ValueError as e:
            self.status.setText(f"{key}: {e}")
            self._fill_inputs()

    def add_input(self, name=None, emission_nm=None):
        n = len(self.protocol.inputs) + 1
        key = name or f"Channel {n}"
        while key in self.protocol.inputs:
            n += 1
            key = f"Channel {n}"
        spec = {"name": key, "position": len(self.protocol.inputs)}
        if emission_nm:
            spec.update(emission_nm=float(emission_nm), tolerance_nm=15.0)
        self.protocol.inputs[key] = spec
        self._fill_inputs()
        self._show_step()
        return key

    def remove_input(self, key=None):
        if key is None:
            row = self.inputs.currentRow()
            if row < 0:
                return
            key = self.inputs.item(row, 0).text()
        users = [s["id"] for s in self.protocol.steps
                 if any(key in (v if isinstance(v, list) else [v]) for v in (s.get("inputs") or {}).values())]
        if users:
            self.status.setText(f"{key} is used by {', '.join(users)}: change those steps' inputs first.")
            return
        self.protocol.inputs.pop(key)
        self._fill_inputs()

    def _scope_edited(self):
        if self._filling:
            return
        if self.scoped.isChecked():
            first, last = self.scope_first.value(), max(self.scope_first.value(), self.scope_last.value())
            self.protocol.scope["T"] = [first, last]
        else:
            self.protocol.scope.pop("T", None)

    # ---- steps -------------------------------------------------------------------------------

    def refresh(self, select=None):
        select = select or self._sid
        was, self._filling = self._filling, True
        self.steps.clear()
        for s in self.protocol.steps:
            kept = " ✓" if s["id"] in self.protocol.keep else ""
            manual = self.protocol.manual.get(s["id"])
            flag = f"  [manual: {manual['rule']}]" if manual else ""
            item = QListWidgetItem(f"{s['id']}  {self.protocol.title(s)} → {s.get('name') or s['id']}{kept}{flag}")
            item.setData(Qt.UserRole, s["id"])
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if s.get("enabled", True) else Qt.Unchecked)
            self.steps.addItem(item)
        self._filling = was
        ids = [s["id"] for s in self.protocol.steps]
        if select in ids:
            self.steps.setCurrentRow(ids.index(select))
        elif ids:
            self.steps.setCurrentRow(len(ids) - 1)
        else:
            self._sid = None
            self._show_step()

    def select_step(self, sid):
        ids = [s["id"] for s in self.protocol.steps]
        self.steps.setCurrentRow(ids.index(sid))

    def _step_toggled(self, item):
        if self._filling:
            return
        step = self.protocol.step(item.data(Qt.UserRole))
        if item.checkState() == Qt.Checked:
            step.pop("enabled", None)
        else:
            step["enabled"] = False

    def add_step(self, key=None):
        key = key or self.library.currentData()
        try:
            step = self.protocol.add_step(key, after=self._sid)
        except ValueError as e:
            self.status.setText(str(e))
            return None
        self.refresh(select=step["id"])
        missing = [p for p, _l, _k, optional in self.protocol.input_ports(step)
                   if not optional and p not in step["inputs"]]
        self.status.setText(f"Added {step['id']} {self.protocol.title(step)}."
                            + (f" Choose its {', '.join(missing)} below." if missing else ""))
        return step

    def remove_step(self, sid=None):
        sid = sid or self._sid
        if sid is None:
            return
        try:
            self.protocol.remove_step(sid)
        except ValueError as e:
            self.status.setText(str(e))
            return
        self._sid = None
        self.refresh()
        self.status.setText(f"Removed {sid}.")

    def move_step(self, delta, sid=None):
        sid = sid or self._sid
        if sid is None:
            return False
        try:
            moved = self.protocol.move_step(sid, delta)
        except ValueError as e:
            self.status.setText(str(e))
            return False
        self.refresh(select=sid)
        return moved

    def copy_from_record(self, entry_id=None):
        """Copy in the record's step `entry_id` (default: the one chosen in the Record tab),
        with the steps it needs, as Make protocol does."""
        from .protocol.make import make_protocol

        rw = self.record_widget
        if rw is None:
            return None
        entry_id = entry_id or rw._current_id()
        entry = next((e for e in rw.record.entries if e["id"] == entry_id), None)
        if entry is None:
            self.status.setText("Choose a step in the Record tab first.")
            return None
        targets = [o["id"] for o in entry.get("outputs") or [] if o.get("id")]
        if not targets:
            self.status.setText(f"{entry.get('title') or entry['step']} made nothing that a protocol can repeat.")
            return None
        rw.tracker.close_edits()
        try:
            part = make_protocol(rw.record.entries, targets)
        except ValueError as e:
            self.status.setText(f"Not copied: {e}")
            return None
        made = self.protocol.merge(part)
        self._fill_inputs()
        self.refresh(select=made[-1])
        self.status.setText(f"Copied in {', '.join(made)} from the record.")
        return made

    # ---- the form ----------------------------------------------------------------------------

    def _show_step(self):
        item = self.steps.currentItem()
        self._sid = item.data(Qt.UserRole) if item is not None else None
        while self.form.rowCount():
            self.form.removeRow(0)
        self._editors = {}
        if self._sid is None:
            self.form.addRow(QLabel("Choose a step to edit it."))
            return
        p = self.protocol
        step = p.step(self._sid)
        title = QLabel(f"<b>{step['id']} {p.title(step)}</b>")
        self.form.addRow(title)
        name = QLineEdit(step.get("name") or "")
        name.setToolTip("What its result is called (the layer or table name)")
        name.textEdited.connect(lambda t, s=step: self._set_name(s, t))
        self.form.addRow("Result name", name)
        self._editors["@name"] = name
        avail = p.available(step["id"])
        for port, label, kind, optional in p.input_ports(step):
            current = (step.get("inputs") or {}).get(port)
            if kind == "images":
                w = QListWidget()
                w.setMaximumHeight(90)
                for ref, text, k in avail:
                    if k != "image":
                        continue
                    it = QListWidgetItem(text)
                    it.setData(Qt.UserRole, ref)
                    it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                    it.setCheckState(Qt.Checked if ref in (current or []) else Qt.Unchecked)
                    w.addItem(it)
                w.itemChanged.connect(lambda _it, s=step, pt=port, lw=w: self._set_list_input(s, pt, lw))
            else:
                w = QComboBox()
                if optional or current is None:
                    w.addItem(NONE, None)
                want_labels = kind in ("labels", "mask")
                for ref, text, k in avail:
                    if kind == "table" or k == "table":
                        if kind == k:
                            w.addItem(text, ref)
                    elif (k in ("labels", "mask")) == want_labels:
                        w.addItem(text, ref)
                i = w.findData(current)
                w.setCurrentIndex(max(0, i))
                w.currentIndexChanged.connect(lambda _i, s=step, pt=port, cb=w: self._set_input(s, pt, cb.currentData()))
            self.form.addRow(f"{label}", w)
            self._editors[f"@in:{port}"] = w
        if step["key"] == "processing":
            text = QPlainTextEdit(json.dumps(step.get("params") or {}, indent=1))
            text.setReadOnly(True)
            text.setMaximumHeight(120)
            self.form.addRow("Pipeline", text)
        elif step["key"] == "extract":
            w = QComboBox()
            w.addItems(EXTRACT_WHAT)
            w.setCurrentText(step["params"]["what"])
            w.currentTextChanged.connect(lambda t, s=step: self._set_param(s, "what", t))
            self.form.addRow("What", w)
            self._editors["what"] = w
        else:
            from . import steps as _steps

            spec = _steps.get(step["key"])
            values = p.params(step)
            for prm in spec.params:
                w = _param_editor(prm, values[prm.name], lambda v, s=step, n=prm.name: self._set_param(s, n, v))
                self.form.addRow(prm.label + (f" ({prm.unit})" if prm.unit and prm.kind == "int" else ""), w)
                self._editors[prm.name] = w
        keep = QCheckBox("Write its result out")
        keep.setChecked(step["id"] in p.keep)
        keep.toggled.connect(lambda on, s=step: self._set_keep(s, on))
        self.form.addRow("Keep", keep)
        self._editors["@keep"] = keep
        if step["key"] in GPU_STEPS:
            gpu = QCheckBox("Send to the GPU (a server, or the cluster's GPU)")
            gpu.setToolTip("When the batch runs with GPU steps on a server, this step runs there; in a cluster "
                           "batch job the job asks for a GPU. Elsewhere it runs on this computer.")
            gpu.setChecked(step.get("run_on") == "gpu")
            gpu.toggled.connect(lambda on, s=step: self._set_gpu(s, on))
            self.form.addRow("Where", gpu)
            self._editors["@gpu"] = gpu
        manual = p.manual.get(step["id"])
        if p.takes_region(step) or (manual and manual["kind"] == "region"):
            rule = QComboBox()
            for r in MANUAL_RULES["region"]:
                rule.addItem(RULE_TEXT["region"][r], r)
            rule.setCurrentIndex(rule.findData(p.region_rule(step)))
            rule.currentIndexChanged.connect(lambda _i, s=step, cb=rule: self._set_rule(s, "region", cb.currentData()))
            self.form.addRow("Region", rule)
            drop = QCheckBox("Drop objects mostly outside a painted region")
            drop.setChecked(p.drop_outside(step))
            drop.toggled.connect(lambda on, s=step: self._set_drop(s, on))
            self.form.addRow("", drop)
            self._editors["@region"], self._editors["@drop"] = rule, drop
        elif manual:
            rule = QComboBox()
            for r in MANUAL_RULES[manual["kind"]]:
                rule.addItem(RULE_TEXT[manual["kind"]][r], r)
            rule.setCurrentIndex(rule.findData(manual["rule"]))
            rule.currentIndexChanged.connect(
                lambda _i, s=step, k=manual["kind"], cb=rule: self._set_rule(s, k, cb.currentData()))
            self.form.addRow("Done by hand", rule)
            self._editors["@manual"] = rule
        if manual and manual.get("note"):
            note = QLabel(manual["note"])
            note.setWordWrap(True)
            self.form.addRow("", note)

    def editor(self, name):
        """A form editor of the step shown: a setting's name, or @name, @in:<port>, @keep,
        @gpu, @region, @drop, @manual (for tests and scripts)."""
        return self._editors[name]

    def _set_name(self, step, text):
        step["name"] = text
        self._relabel(step)

    def _relabel(self, step):
        for i in range(self.steps.count()):
            item = self.steps.item(i)
            if item.data(Qt.UserRole) == step["id"]:
                was, self._filling = self._filling, True
                kept = " ✓" if step["id"] in self.protocol.keep else ""
                manual = self.protocol.manual.get(step["id"])
                flag = f"  [manual: {manual['rule']}]" if manual else ""
                flag += "  [GPU]" if step.get("run_on") == "gpu" else ""
                item.setText(f"{step['id']}  {self.protocol.title(step)} → {step.get('name') or step['id']}{kept}{flag}")
                self._filling = was

    def _set_input(self, step, port, ref):
        if ref is None:
            step.setdefault("inputs", {}).pop(port, None)
        else:
            step.setdefault("inputs", {})[port] = ref

    def _set_list_input(self, step, port, w):
        refs = [w.item(i).data(Qt.UserRole) for i in range(w.count()) if w.item(i).checkState() == Qt.Checked]
        if refs:
            step.setdefault("inputs", {})[port] = refs
        else:
            step.setdefault("inputs", {}).pop(port, None)

    def _set_param(self, step, name, value):
        params = dict(step.get("params") or {})
        params[name] = value
        if step["key"] not in RUNNER_STEPS:
            from . import steps as _steps

            try:
                _steps.get(step["key"]).check_params(params)
            except ValueError as e:
                self.status.setText(str(e))
                return
        step["params"] = params

    def _set_keep(self, step, on):
        keep = [k for k in self.protocol.keep if k != step["id"]] + ([step["id"]] if on else [])
        self.protocol.keep = sorted(keep, key=self.protocol.index)
        self._relabel(step)

    def _set_gpu(self, step, on):
        if on:
            step["run_on"] = "gpu"
        else:
            step.pop("run_on", None)
        self._relabel(step)

    def _set_rule(self, step, kind, rule):
        m = self.protocol.manual.setdefault(step["id"], {"kind": kind, "rule": rule})
        m["kind"], m["rule"] = kind, rule
        self._relabel(step)

    def _set_drop(self, step, on):
        m = self.protocol.manual.setdefault(step["id"], {"kind": "region", "rule": self.protocol.region_rule(step)})
        m["drop_outside"] = bool(on)

    # ---- testing (RQ-PROT-06) ----------------------------------------------------------------

    def this_dataset(self):
        """The dataset this session's images came from (opened again from its file)."""
        from napari.layers import Image

        from .protocol.datasets import open_datasets

        sources = []
        for layer in self.viewer.layers:
            if isinstance(layer, Image) and TEST_TAG not in layer.name:
                src = (layer.metadata or {}).get("ibif_source") or getattr(layer.source, "path", None)
                if src and Path(str(src)).exists() and str(src) not in sources:
                    sources.append(str(src))
        if not sources:
            raise ValueError("no image in the viewer was opened from a file")
        names = {layer.name for layer in self.viewer.layers}
        for src in sources:
            datasets = open_datasets(src)
            best = max(datasets, key=lambda d: sum(c.layer_name in names for c in d.channels))
            if any(c.layer_name in names for c in best.channels) or len(datasets) == 1:
                return best
        return open_datasets(sources[0])[0]

    def _test_region(self, dataset):
        name = self.test_region.currentText()
        if not name or name == WHOLE_IMAGE or name not in self.viewer.layers:
            return None
        from .protocol.regions import from_layer

        return from_layer(self.viewer.layers[name], dataset)

    def test_here(self, background=True):
        try:
            dataset = self.this_dataset()
        except (OSError, ValueError) as e:
            self.status.setText(f"No test: {e}")
            return None
        return self.test_on(dataset, compare=True, background=background)

    def test_file(self, path=None, background=True):
        from .protocol.datasets import open_datasets

        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Test the protocol on a file", "",
                                                  "Microscope files (*.nd2 *.czi *.lif *.tif *.tiff)")
            if not path:
                return None
        try:
            dataset = open_datasets(path)[0]
        except (OSError, ValueError) as e:
            self.status.setText(f"No test: {e}")
            return None
        return self.test_on(dataset, compare=False, background=background, show_image=True)

    def test_on(self, dataset, compare=True, background=True, show_image=False):
        """Run the protocol on `dataset` into the viewer as [test] layers; with `compare`,
        compare them with the session's layers of the same names. Returns the worker, or
        (background=False) the comparison."""
        problem = self._problem()
        if problem:
            self.status.setText(f"No test: {problem}")
            return None
        try:
            region = self._test_region(dataset)
        except ValueError as e:
            self.status.setText(f"No test: {e}")
            return None
        protocol = Protocol.from_dict(self.protocol.to_dict())
        folder = Path(tempfile.mkdtemp(prefix="ibif-test-"))

        def work(progress=None):
            from .protocol.runner import run_protocol

            return run_protocol(protocol, dataset, folder, workspace=False, resume=False, region=region,
                                progress=progress)

        def done(report):
            self._worker = None
            self.test_btn.setEnabled(True)
            self.test_other_btn.setEnabled(True)
            return self._show_test(protocol, dataset, folder, report, compare, show_image)

        if not background:
            return done(work())
        from napari.qt.threading import create_worker

        worker = create_worker(work)
        worker.returned.connect(done)
        worker.errored.connect(lambda e: (self.status.setText(f"The test failed: {e}"), setattr(self, "_worker", None),
                                          self.test_btn.setEnabled(True), self.test_other_btn.setEnabled(True)))
        self.test_btn.setEnabled(False)
        self.test_other_btn.setEnabled(False)
        self.status.setText(f"Testing on {dataset.name}…")
        self._worker = worker
        worker.start()
        return worker

    def _show_test(self, protocol, dataset, folder, report, compare, show_image):
        import tifffile

        from .protocol.compare import compare_tables, summary_line

        scale_of = {a: float(s) for a, s in zip(dataset.channels[0].axes, dataset.channels[0].scale)}
        if show_image:
            for ch in dataset.channels:
                self.viewer.add_image(np.asarray(ch.data), name=f"{ch.layer_name} {TEST_TAG}", scale=ch.scale,
                                      blending="additive", metadata={"ibif_axes": ch.axes, "ibif_test": True})
        results, lines = [], []
        session_tables = {}
        renames = {}
        if compare:
            from . import _measure
            from .protocol.datasets import match_inputs

            session_tables = _measure.tables_of(self.viewer)
            # The session's columns name the layers ("embryo DAPI mean"), the run's the inputs ("DAPI mean").
            renames = {c.layer_name: key for key, (c, _) in match_inputs(protocol, dataset).items() if c is not None}
        for o in report.get("outputs", []):
            path = folder / o["file"]
            name = f"{o['name']} {TEST_TAG}"
            if o["kind"] == "table":
                import pandas as pd

                table = pd.read_csv(path)
                results.append({"name": o["name"], "kind": "table", "rows": len(table)})
                other = session_tables.get(o["name"])
                if compare and other is not None and hasattr(other, "columns"):
                    other = other.rename(columns=lambda c: _input_column(c, renames))
                    c = compare_tables(table, other)
                    results[-1]["comparison"] = c
                    lines.append(summary_line(o["name"], c))
                continue
            data = tifffile.imread(path)
            axes = self._axes_for(protocol, o, dataset, data.ndim)
            scale = [scale_of.get(a, 1.0) for a in axes]
            meta = {"ibif_axes": axes, "ibif_test": True}
            if o["kind"] == "labels":
                layer = self.viewer.add_labels(data, name=name, scale=scale, metadata=meta, opacity=0.6)
            else:
                layer = self.viewer.add_image(data, name=name, scale=scale, metadata=meta, blending="additive")
            results.append({"name": o["name"], "kind": o["kind"], "layer": layer.name, **{k: o[k] for k in (
                "objects",) if k in o}})
            if compare and o["kind"] == "labels" and o["name"] in self.viewer.layers:
                c = self._compare_with(self.viewer.layers[o["name"]], data)
                if c is not None:
                    results[-1]["comparison"] = c
                    lines.append(summary_line(o["name"], c))
        self.last_test = {"dataset": dataset.name, "status": report["status"], "results": results,
                          "message": report.get("message", ""), "region": report.get("region")}
        head = f"Test on {dataset.name}: {report['status']}" + (f" ({report['message']})" if report.get("message") else "")
        made = ", ".join(f"{r['name']}" + (f" ({r['objects']} objects)" if "objects" in r else "")
                         + (f" ({r['rows']} rows)" if "rows" in r else "") for r in results)
        text = f"<b>{head}</b>" + (f"<br>Made {made} as {TEST_TAG} layers." if made else "")
        if lines:
            text += "<br>Compared with this session's: " + "".join(f"<br>• {line}" for line in lines)
        elif compare and results:
            text += "<br>No layer or table of the same name in this session to compare with."
        self.status.setText(text)
        return self.last_test

    def _axes_for(self, protocol, output, dataset, ndim):
        """The axes of a test result: the dataset's, less Z after a maximum projection."""
        axes = dataset.axes
        if any(s["key"] == "extract" and s["params"]["what"] == "maximum projection"
               and protocol.index(s["id"]) <= protocol.index(output["step"]) for s in protocol.steps):
            axes = axes.replace("Z", "")
        return axes[-ndim:] if len(axes) >= ndim else "YX"[-ndim:]

    def _compare_with(self, layer, test):
        """Compare a session labels layer with a test result (placed by its translate, and at
        the viewer's current time point / position if it has fewer axes)."""
        from .protocol.compare import compare_labels, place

        session = np.asarray(layer.data)
        if session.ndim < test.ndim:
            lead = test.ndim - session.ndim
            step = tuple(self.viewer.dims.current_step[-test.ndim:][:lead])
            test = test[tuple(min(i, n - 1) for i, n in zip(step, test.shape))]
        if session.ndim != test.ndim:
            return None
        offset = [int(round(t / s)) if s else 0 for t, s in zip(layer.translate, layer.scale)]
        try:
            return compare_labels(test, place(session, test.shape, offset))
        except ValueError:
            return None

    # ---- batch -------------------------------------------------------------------------------

    def open_batch(self):
        problem = self._problem()
        if problem:
            self.status.setText(f"No batch: {problem}")
            return None
        from ._protocol_batch import BatchDialog

        dialog = BatchDialog(self.viewer, Protocol.from_dict(self.protocol.to_dict()), parent=self)
        dialog.show()
        self._batch = dialog
        return dialog


def _input_column(column, renames):
    for layer_name, key in sorted(renames.items(), key=lambda kv: -len(kv[0])):
        if column == layer_name or column.startswith(layer_name + " "):
            return key + column[len(layer_name):]
    return column


# ---- settings editors made from a step's schema -------------------------------------------------

def _param_editor(p, value, setter):
    """An editor for one setting (`Param`), calling setter(value) on change. Optional
    settings get an *automatic* tick box; text a line; mapping a read-only JSON view."""
    if p.kind == "bool":
        w = QCheckBox()
        w.setChecked(bool(value))
        w.toggled.connect(lambda on: setter(bool(on)))
    elif p.kind == "choice":
        w = QComboBox()
        w.addItems([str(o) for o in p.options])
        w.setCurrentText(str(value))
        w.currentIndexChanged.connect(lambda i: setter(p.options[i]))
    elif p.kind == "text":
        w = QLineEdit(str(value or ""))
        w.textEdited.connect(setter)
    elif p.kind == "mapping":
        text = json.dumps(value)  # may hold images (a measured PSF, a shading field)
        w = QLineEdit(text if len(text) <= 500 else text[:500] + "…")
        w.setReadOnly(True)
    else:
        if p.kind == "int":
            spin = QSpinBox()
            spin.setRange(int(p.minimum if p.minimum is not None else -10**9),
                          int(p.maximum if p.maximum is not None else 10**9))
            spin.setSingleStep(int(p.step or 1))
        else:
            spin = QDoubleSpinBox()
            spin.setDecimals(p.decimals)
            spin.setRange(p.minimum if p.minimum is not None else -1e9, p.maximum if p.maximum is not None else 1e9)
            spin.setSingleStep(p.step or 0.1)
            if p.unit:
                spin.setSuffix(f" {p.unit}")
        convert = int if p.kind == "int" else float
        if value is not None:
            spin.setValue(convert(value))
        if p.optional:
            w = QWidget()
            row = QHBoxLayout(w)
            row.setContentsMargins(0, 0, 0, 0)
            auto = QCheckBox("automatic")
            auto.setChecked(value is None)
            spin.setEnabled(value is not None)
            row.addWidget(auto)
            row.addWidget(spin, 1)
            auto.toggled.connect(lambda on: (spin.setEnabled(not on), setter(None if on else convert(spin.value()))))
            spin.valueChanged.connect(lambda v: None if auto.isChecked() else setter(convert(v)))
            w.spin, w.auto = spin, auto
        else:
            w = spin
            spin.valueChanged.connect(lambda v: setter(convert(v)))
    w.setToolTip(p.tip)
    return w


__all__ = ["ProtocolEditor", "TEST_TAG"]
