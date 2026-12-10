"""*Run batch…*: a protocol on many datasets, each with its own region (RQ-BAT-09, 10), on
this computer, on this computer with the GPU steps sent to a server (RQ-BAT-05), or as a
batch job on a Slurm cluster or a workstation over SSH (RQ-BAT-06, 08).

The datasets are checked against the protocol as they are added. Each row has a Region,
*Whole image* by default; select rows and choose *Draw…* (the dataset opens in the viewer
with a region layer to paint; then *Use this region*), *From a layer* (a Labels or Shapes
layer in the viewer) or *From a file…* (a region TIFF or shapes CSV, or a folder of them
matched by dataset name). One region can serve several datasets of the same size and voxel
size. The batch runs in the background with the headless runner and can be cancelled; the
regions are stored with the results as `regions/<dataset>.tif`.

On a cluster or workstation the files are uploaded, or named by their paths there and checked
there (*Check on the cluster*); the regions are uploaded with the batch. The job runs without
napari; *Batch jobs…* follows it and fetches the results.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from qtpy.QtCore import QObject, QSize, Qt, Signal
from qtpy.QtGui import QIcon, QImage, QPixmap
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .protocol import regions as _regions
from .protocol.regions import WHOLE_IMAGE

COLUMNS = ("Dataset", "Check", "Region")
DRAWING = "region to draw"


class _Relay(QObject):
    message = Signal(str)
    checked = Signal(object)  # rows from a check on the cluster, or an error string
    submitted = Signal(object)  # the batch record, or an error string


LOCAL, SERVER, CLUSTER = "local", "server", "cluster"
UPLOAD, ON_CLUSTER = "upload", "on cluster"


def _where_choices(servers, clusters):
    """[(text, (kind, server dict or cluster profile or None))] for the Run on box."""
    choices = [("This computer", (LOCAL, None))]
    for s in servers:
        choices.append((f"This computer, GPU steps on the server {s.get('name') or s.get('url')}", (SERVER, s)))
    for p in clusters:
        kind = "workstation over SSH" if p.scheduler == "none" else "Slurm cluster"
        choices.append((f"{p.name} ({kind}): a batch job", (CLUSTER, p)))
    return choices


class BatchDialog(QDialog):
    def __init__(self, viewer, protocol, parent=None, servers=None, clusters=None, prompts=None,
                 records_path=None):
        super().__init__(parent)
        if servers is None:
            from ._remote import load_servers

            servers = load_servers()
        if clusters is None:
            from ._cluster import load_profiles

            clusters = load_profiles()
        self.prompts = prompts
        self.records_path = records_path
        self.record = None  # the last batch submitted to a cluster
        self.setWindowTitle(f"Run batch: {protocol.name or 'protocol'}")
        self.setWindowModality(Qt.NonModal)
        self.resize(720, 560)
        self.viewer = viewer
        self.protocol = protocol
        self.rows = []  # {"ds", "name", "ok", "lines", "region"}
        self._drawing = None  # (layer, [row names]) while a region is being drawn
        self._worker = None
        self._cancel = False
        self.summary = None
        layout = QVBoxLayout(self)
        intro = QLabel("Add the datasets to run on. Each is checked against the protocol. Its Region restricts the "
                       f"segmentation steps ({', '.join(protocol.region_steps()) or 'none in this protocol'}); "
                       "select rows to give them a region.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        where_row = QHBoxLayout()
        where_row.addWidget(QLabel("Run on"))
        self.where = QComboBox()
        for text, data in _where_choices(servers, clusters):
            self.where.addItem(text, data)
        self.where.setToolTip("Steps marked 'Send to the GPU' in the editor run on the server, or on the cluster's "
                              "GPU; everything runs there in a cluster batch job")
        where_row.addWidget(self.where, 1)
        self.data_mode = QComboBox()
        self.data_mode.addItem("Upload the files from this computer", UPLOAD)
        self.data_mode.addItem("Files already on the cluster", ON_CLUSTER)
        where_row.addWidget(self.data_mode)
        jobs = QPushButton("Batch jobs…")
        jobs.setToolTip("Follow, fetch, cancel, resubmit or remove batch jobs on clusters and workstations")
        jobs.clicked.connect(lambda: self.show_batch_jobs())
        where_row.addWidget(jobs)
        layout.addLayout(where_row)
        self.remote_row = QWidget()
        rrow = QHBoxLayout(self.remote_row)
        rrow.setContentsMargins(0, 0, 0, 0)
        rrow.addWidget(QLabel("Paths there"))
        self.remote_paths = QLineEdit()
        self.remote_paths.setPlaceholderText("files or folders on the cluster, separated by ;")
        rrow.addWidget(self.remote_paths, 1)
        rrow.addWidget(QLabel("pattern"))
        self.remote_pattern = QLineEdit("*")
        self.remote_pattern.setMaximumWidth(90)
        rrow.addWidget(self.remote_pattern)
        self.check_btn = QPushButton("Check on the cluster")
        self.check_btn.clicked.connect(lambda: self.check_remote())
        rrow.addWidget(self.check_btn)
        layout.addWidget(self.remote_row)

        row = QHBoxLayout()
        self.add_buttons = []
        for text, slot in (("Add files…", lambda: self.add_files()), ("Add folder…", lambda: self.add_folder()),
                           ("Remove", lambda: self.remove_selected())):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, s=slot: s())
            row.addWidget(b)
            self.add_buttons.append(b)
        row.addStretch(1)
        layout.addLayout(row)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setIconSize(QSize(48, 48))
        layout.addWidget(self.table, 1)

        region_row = QHBoxLayout()
        region_row.addWidget(QLabel("Region of the selected:"))
        whole = QPushButton(WHOLE_IMAGE)
        whole.clicked.connect(lambda: self.set_whole_image())
        region_row.addWidget(whole)
        self.draw_btn = QPushButton("Draw…")
        self.draw_btn.setToolTip("Open the dataset in the viewer with a region layer to paint on")
        self.draw_btn.clicked.connect(lambda: self.draw())
        region_row.addWidget(self.draw_btn)
        self.layer_choice = QComboBox()
        self.layer_choice.setToolTip("A Labels (painted) or Shapes layer of the viewer")
        region_row.addWidget(self.layer_choice, 1)
        from_layer = QPushButton("From a layer")
        from_layer.clicked.connect(lambda: self.from_layer())
        region_row.addWidget(from_layer)
        from_file = QPushButton("From a file…")
        from_file.setToolTip("A region TIFF or shapes CSV; or a folder, where files are matched by dataset name")
        from_file.clicked.connect(lambda: self.from_file())
        region_row.addWidget(from_file)
        layout.addLayout(region_row)
        self.use_btn = QPushButton("Use this region")
        self.use_btn.setVisible(False)
        self.use_btn.clicked.connect(lambda: self.use_drawn())
        layout.addWidget(self.use_btn)

        out_row = QHBoxLayout()
        self.out_label = QLabel("Results in")
        out_row.addWidget(self.out_label)
        self.out = QLineEdit()
        self.out.setPlaceholderText("a folder for the results")
        out_row.addWidget(self.out, 1)
        browse = QPushButton("Browse…")
        browse.clicked.connect(lambda: self._choose_out())
        out_row.addWidget(browse)
        layout.addLayout(out_row)
        opts = QHBoxLayout()
        self.stop_on_fail = QCheckBox("Run nothing if a dataset fails the check")
        self.resume = QCheckBox("Resume (skip what is already done)")
        self.resume.setChecked(True)
        self.workspace = QCheckBox("A workspace per dataset")
        self.workspace.setChecked(True)
        for w in (self.stop_on_fail, self.resume, self.workspace):
            opts.addWidget(w)
        layout.addLayout(opts)
        self.run_btn = QPushButton("Run")
        self.run_btn.clicked.connect(lambda: self.run())
        layout.addWidget(self.run_btn)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(130)
        layout.addWidget(self.log)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self._relay = _Relay()
        self._relay.message.connect(self.log.appendPlainText)
        self._relay.checked.connect(self._checked_remote)
        self._relay.submitted.connect(self._submitted)
        self._busy = False
        self._clients = {}
        self.where.currentIndexChanged.connect(lambda _=0: self._where_changed())
        self.data_mode.currentIndexChanged.connect(lambda _=0: self._where_changed())
        self._where_changed()
        viewer.layers.events.inserted.connect(self._fill_layers)
        viewer.layers.events.removed.connect(self._fill_layers)
        self._fill_layers()

    # ---- where (RQ-BAT-05, 06, 08) -----------------------------------------------------------

    def where_kind(self):
        return self.where.currentData()[0]

    def set_where(self, text_or_kind, data_mode=None):
        """Choose Run on by its text (or its start), or the first of a kind."""
        for i in range(self.where.count()):
            if self.where.itemText(i).startswith(text_or_kind) or self.where.itemData(i)[0] == text_or_kind:
                self.where.setCurrentIndex(i)
                break
        else:
            raise ValueError(f"no Run on choice {text_or_kind!r}")
        if data_mode is not None:
            self.data_mode.setCurrentIndex(self.data_mode.findData(data_mode))

    def remote_data(self):
        return self.where_kind() == CLUSTER and self.data_mode.currentData() == ON_CLUSTER

    def _where_changed(self):
        kind = self.where_kind()
        remote = self.remote_data()
        self.data_mode.setVisible(kind == CLUSTER)
        self.remote_row.setVisible(remote)
        for b in self.add_buttons[:2]:
            b.setEnabled(not remote)
        self.draw_btn.setEnabled(not remote)
        self.resume.setEnabled(kind != CLUSTER)
        self.stop_on_fail.setEnabled(True)
        self.out_label.setText("Fetch results to" if kind == CLUSTER else "Results in")
        self.out.setPlaceholderText("optional: where Fetch results puts them" if kind == CLUSTER
                                    else "a folder for the results")
        if self._worker is None and not self._busy:
            self.run_btn.setText("Submit batch job" if kind == CLUSTER else "Run")
        # the rows are files here, or files there: never both
        from .protocol.cluster import RemoteDataset

        mixed = [r for r in self.rows if r["ds"] is not None and isinstance(r["ds"], RemoteDataset) != remote]
        if mixed:
            self.rows = [r for r in self.rows if r not in mixed]
            self.refresh()
            self.status.setText(f"Removed {len(mixed)} datasets that are {'on this computer' if remote else 'on the cluster'}.")
        if kind == SERVER:
            gpu = [s.get("op") for s in self.protocol.enabled() if s.get("run_on") == "gpu"]
            if not gpu:
                self.status.setText("No step of this protocol is marked 'Send to the GPU' (in the editor): "
                                    "everything will run on this computer.")

    def _cluster_client(self):
        from .protocol.cluster import ProtocolBatchClient

        profile = self.where.currentData()[1]
        if profile.name not in self._clients:
            self._clients[profile.name] = ProtocolBatchClient(profile, self._prompts())
        return self._clients[profile.name]

    def _prompts(self):
        if self.prompts is None:
            from ._cluster_ui import QtPrompts

            self.prompts = QtPrompts(self)
        return self.prompts

    def _in_background(self, what, fn, signal, background=True):
        """Run `fn` off the GUI thread (logins may ask for codes); `signal` gets its result,
        or the error as a string."""
        if self._busy:
            return False
        self._busy = True
        self.run_btn.setEnabled(False)
        self.check_btn.setEnabled(False)
        self.status.setText(what)

        def work():
            try:
                result = fn()
            except Exception as e:  # noqa: BLE001  (shown in the dialog)
                result = f"{type(e).__name__}: {e}" if not str(e) else str(e)
            signal.emit(result)

        if background:
            threading.Thread(target=work, daemon=True).start()
        else:
            work()
        return True

    def _idle(self):
        self._busy = False
        self.run_btn.setEnabled(True)
        self.check_btn.setEnabled(True)

    def check_remote(self, paths=None, pattern=None, background=True):
        """Check datasets on the cluster (paths there) against the protocol, there."""
        if self.where_kind() != CLUSTER:
            return False
        paths = paths if paths is not None else [p.strip() for p in self.remote_paths.text().split(";") if p.strip()]
        pattern = pattern or self.remote_pattern.text().strip() or "*"
        if not paths:
            self.status.setText("Enter the paths of the files or folders on the cluster.")
            return False
        client = self._cluster_client()
        return self._in_background(f"Checking {len(paths)} paths on {client.profile.name}…",
                                   lambda: client.check(self.protocol, paths, pattern), self._relay.checked,
                                   background)

    def _checked_remote(self, result):
        self._idle()
        if isinstance(result, str):
            self.status.setText(f"The check failed: {result}")
            return
        known = {r["name"] for r in self.rows}
        for ds, name, ok, lines in result:
            if name not in known:
                self.rows.append({"ds": ds, "name": name, "ok": ok, "lines": lines, "region": None})
        self.refresh()

    def show_batch_jobs(self):
        from ._batch_ui import BatchJobsDialog

        dialog = BatchJobsDialog(self, prompts=self._prompts(), protocol_records_path=self.records_path)
        dialog.show()
        return dialog

    # ---- datasets ----------------------------------------------------------------------------

    def _fill_layers(self, event=None):
        from napari.layers import Labels, Shapes

        current = self.layer_choice.currentText()
        self.layer_choice.clear()
        for layer in self.viewer.layers:
            if isinstance(layer, Shapes) or (isinstance(layer, Labels) and (layer.metadata or {}).get("ibif_region")):
                self.layer_choice.addItem(layer.name)
        if self.layer_choice.findText(current) >= 0:
            self.layer_choice.setCurrentText(current)

    def add_paths(self, paths, pattern="*"):
        """Check and add datasets (files, or folders of them)."""
        from .protocol.runner import preflight

        known = {r["name"] for r in self.rows}
        for ds, name, ok, lines in preflight(self.protocol, paths, pattern):
            if name in known:
                continue
            self.rows.append({"ds": ds, "name": name, "ok": ok, "lines": lines, "region": None})
        self.refresh()
        return self.rows

    def add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Datasets", "", "Microscope files (*.nd2 *.czi *.lif *.tif *.tiff)")
        if paths:
            self.add_paths(paths)

    def add_folder(self):
        path = QFileDialog.getExistingDirectory(self, "A folder of datasets")
        if path:
            self.add_paths([path])

    def remove_selected(self):
        names = set(self.selected())
        self.rows = [r for r in self.rows if r["name"] not in names]
        self.refresh()

    def selected(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self.rows[r]["name"] for r in rows if r < len(self.rows)]

    def select(self, names):
        self.table.clearSelection()
        mode = self.table.selectionMode()
        self.table.setSelectionMode(QAbstractItemView.MultiSelection)
        for r, row in enumerate(self.rows):
            if row["name"] in names:
                self.table.selectRow(r)
        self.table.setSelectionMode(mode)

    def row(self, name):
        return next(r for r in self.rows if r["name"] == name)

    def refresh(self):
        selected = self.selected()
        self.table.setRowCount(len(self.rows))
        for r, row in enumerate(self.rows):
            ds = row["ds"]
            item = QTableWidgetItem(row["name"])
            item.setToolTip(ds.path if ds is not None else row["name"])
            self.table.setItem(r, 0, item)
            problems = [line for line in row["lines"] if "not matched:" in line or "could not" in line
                        or "differ" in line or "needs" in line or "scope" in line]
            check = QTableWidgetItem("ok" if row["ok"] else "; ".join(problems) or "fails")
            check.setToolTip("\n".join(row["lines"]))
            self.table.setItem(r, 1, check)
            region = row["region"]
            text = WHOLE_IMAGE if region is None else region.describe()
            if self._drawing and row["name"] in self._drawing[1]:
                text = f"{DRAWING}…"
            ritem = QTableWidgetItem(text)
            if region is not None:
                ritem.setIcon(_icon(region, ds))
                ritem.setToolTip(f"{region.source}\nfingerprint {region.fingerprint()}")
            self.table.setItem(r, 2, ritem)
        self.table.resizeRowsToContents()
        self.select(selected)
        ok = sum(r["ok"] for r in self.rows)
        with_region = sum(r["region"] is not None for r in self.rows)
        self.status.setText(f"{len(self.rows)} datasets, {ok} pass the check; {with_region} with a region, "
                            f"{len(self.rows) - with_region} whole image.")

    # ---- regions (RQ-BAT-09) -----------------------------------------------------------------

    def _targets(self, names=None):
        names = names if names is not None else self.selected()
        rows = [self.row(n) for n in names]
        rows = [r for r in rows if r["ds"] is not None]
        if not rows:
            self.status.setText("Select the datasets to give the region to.")
        return rows

    def set_region(self, region, names=None):
        """Give `region` to the datasets `names` (default: the selected rows) whose size and
        voxel size it fits; the others are named in the status."""
        rows = self._targets(names)
        refused = []
        for r in rows:
            problem = None if region is None else _regions.fits(region, r["ds"])
            if problem:
                refused.append(f"{r['name']} ({problem})")
            else:
                r["region"] = region
        self.refresh()
        if refused:
            self.status.setText("Not given to: " + "; ".join(refused) + ". A region serves datasets of the same "
                                "size and voxel size.")
        return not refused

    def set_whole_image(self, names=None):
        return self.set_region(None, names)

    def from_layer(self, layer=None, names=None):
        """The region a viewer layer marks, mapped onto each selected dataset's grid."""
        name = layer if isinstance(layer, str) else (layer.name if layer is not None else self.layer_choice.currentText())
        if not name or name not in self.viewer.layers:
            self.status.setText("Choose a Labels (painted region) or Shapes layer.")
            return False
        rows, refused = self._targets(names), []
        for r in rows:
            try:
                r["region"] = _regions.from_layer(self.viewer.layers[name], r["ds"], source=f"layer {name}")
            except ValueError as e:
                refused.append(f"{r['name']}: {e}")
        self.refresh()
        if refused:
            self.status.setText("; ".join(refused))
        return not refused

    def from_file(self, path=None, names=None):
        """A region file for the selected datasets, or a folder of them matched by name."""
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "A region file (or cancel to choose a folder)", "",
                                                  "Region (*.tif *.tiff *.csv)")
            if not path:
                path = QFileDialog.getExistingDirectory(self, "A folder of region files named like the datasets")
            if not path:
                return False
        rows = self._targets(names) if names is not None or self.selected() else [r for r in self.rows if r["ds"]]
        missing, refused = [], []
        for r in rows:
            f = _regions.find_file(path, r["name"]) if Path(path).is_dir() else Path(path)
            if f is None:
                missing.append(r["name"])
                continue
            try:
                r["region"] = _regions.from_file(f, r["ds"])
            except (OSError, ValueError) as e:
                refused.append(f"{r['name']}: {e}")
        self.refresh()
        notes = []
        if missing:
            notes.append(f"no region file for {', '.join(missing)} (whole image)")
        if refused:
            notes.append("; ".join(refused))
        if notes:
            self.status.setText(". ".join(notes) + ".")
        return not refused

    def draw(self, names=None):
        """Open the first selected dataset in the viewer with a region layer to paint on;
        *Use this region* then gives it to the selected datasets."""
        from ._region import add_region_layer

        rows = self._targets(names)
        if not rows:
            return None
        ds = rows[0]["ds"]
        if not hasattr(ds, "open") and type(ds).__name__ == "RemoteDataset":
            self.status.setText("A dataset on the cluster cannot be drawn on here: draw on a copy on this computer "
                                "and use From a layer, or use From a file….")
            return None
        image = None
        for ch in ds.channels:
            image = self.viewer.add_image(ch.data, name=ch.layer_name, scale=ch.scale, blending="additive",
                                          metadata={**ch.metadata, "ibif_axes": ch.axes})
        z_range = (0, ds.channels[0].data.shape[ds.axes.index("Z")] - 1) if "Z" in ds.axes else None
        layer, sync = add_region_layer(self.viewer, image, ds.axes, z_range)
        layer.name = f"{ds.name} region"
        self._drawing = (layer, [r["name"] for r in rows], sync)
        self.viewer.layers.selection.active = layer
        self.use_btn.setVisible(True)
        self.use_btn.setText(f"Use this region ({layer.name}) for {', '.join(r['name'] for r in rows)}")
        self.refresh()
        self.status.setText(f"Paint the region on {layer.name} in the viewer, then press Use this region.")
        return layer

    def use_drawn(self):
        if self._drawing is None:
            return False
        layer, names, _sync = self._drawing
        self._drawing = None
        self.use_btn.setVisible(False)
        first = self.row(names[0])["ds"]
        try:
            region = _regions.from_layer(layer, first, source=f"drawn on {first.name}")
        except ValueError as e:
            self.refresh()
            self.status.setText(f"Not used: {e}")
            return False
        return self.set_region(region, names)

    def regions(self):
        return {r["name"]: r["region"] for r in self.rows if r["region"] is not None}

    # ---- running -----------------------------------------------------------------------------

    def _choose_out(self):
        path = QFileDialog.getExistingDirectory(self, "Results folder")
        if path:
            self.out.setText(path)

    def run(self, background=True):
        if self.where_kind() == CLUSTER:
            return self.submit(background)
        if self._worker is not None:
            self._cancel = True
            self.status.setText("Cancelling after the current step…")
            return None
        if not self.rows:
            self.status.setText("Add datasets first.")
            return None
        if not self.out.text().strip():
            self.status.setText("Choose a folder for the results.")
            return None
        if self._drawing is not None:
            self.status.setText("Finish the region being drawn (Use this region) first.")
            return None
        from .protocol.runner import run_batch

        checked = [(r["ds"], r["name"], r["ok"], r["lines"]) for r in self.rows]
        out = Path(self.out.text().strip())
        self._cancel = False
        self.log.clear()
        backends = {}
        if self.where_kind() == SERVER:
            from ._remote import RemoteProcess

            s = self.where.currentData()[1]
            backends["server"] = RemoteProcess(s["url"], s.get("token", ""), name=s.get("name"),
                                               cafile=s.get("cafile") or None)

        def work():
            return run_batch(self.protocol, [], out, stop_on_fail=self.stop_on_fail.isChecked(),
                             resume=self.resume.isChecked(), workspace=self.workspace.isChecked(),
                             progress=self._relay.message.emit, cancelled=lambda: self._cancel,
                             regions=self.regions(), checked=checked, backends=backends)

        if not background:
            return self._done(work())
        from napari.qt.threading import create_worker

        worker = create_worker(work)
        worker.returned.connect(self._done)
        worker.errored.connect(lambda e: self._failed(e))
        self._worker = worker
        self.run_btn.setText("Cancel")
        self.status.setText("Running…")
        worker.start()
        return worker

    def submit(self, background=True):
        """Submit the datasets that pass the check as a batch job on the chosen cluster or
        workstation (the regions go with it)."""
        if self._busy:
            return None
        if not self.rows:
            self.status.setText("Add datasets first.")
            return None
        if self._drawing is not None:
            self.status.setText("Finish the region being drawn (Use this region) first.")
            return None
        failing = [r["name"] for r in self.rows if not r["ok"]]
        if failing and self.stop_on_fail.isChecked():
            self.status.setText(f"Not submitted: {', '.join(failing)} fail the check.")
            return None
        rows = [r for r in self.rows if r["ok"] and r["ds"] is not None]
        if not rows:
            self.status.setText("No dataset passes the check.")
            return None
        client = self._cluster_client()
        upload = not self.remote_data()
        datasets = [r["ds"] for r in rows]
        regions = {r["name"]: r["region"] for r in rows if r["region"] is not None}
        self.log.clear()
        if failing:
            self.log.appendPlainText(f"Left out (fail the check): {', '.join(failing)}")

        def work():
            gen = client.submit(self.protocol, datasets, regions=regions, upload=upload,
                                workspace=self.workspace.isChecked(), local_out=self.out.text().strip(),
                                records_path=self.records_path)
            try:
                while True:
                    item = next(gen)
                    if isinstance(item, str):
                        self._relay.message.emit(item)
            except StopIteration as stop:
                return stop.value

        self._in_background(f"Submitting {len(rows)} datasets to {client.profile.name}…", work,
                            self._relay.submitted, background)
        return True

    def _submitted(self, result):
        self._idle()
        if isinstance(result, str):
            self.status.setText(f"Not submitted: {result}")
            return
        self.record = result
        self.status.setText(f"<b>Submitted</b> batch {result.id} on {result.cluster} (job {result.job_id}): "
                            f"{result.count} datasets. napari need not stay open; follow it and fetch the "
                            "results under Batch jobs….")

    def done(self, result):
        for client in self._clients.values():
            client.close()
        self._clients = {}
        super().done(result)

    def _failed(self, e):
        self._worker = None
        self.run_btn.setText("Run")
        self.status.setText(f"The batch failed: {e}")

    def _done(self, summary):
        self._worker = None
        self.run_btn.setText("Run")
        self.summary = summary
        states = [d["status"] for d in summary["datasets"]]
        review = [d["dataset"] for d in summary["datasets"] if d["status"] == "needs review"]
        self.status.setText(
            f"<b>{summary['status']}</b>: {states.count('finished')} of {len(states)} datasets finished"
            + (f"; needs review: {', '.join(review)}" if review else "")
            + f". Results in {self.out.text().strip()} (batch.json, a folder and report per dataset"
            + (", pooled tables" if summary.get("pooled") else "") + ").")
        return summary


def _icon(region, ds):
    """A thumbnail: the dataset's first channel (a maximum projection), the region in colour."""
    small = region.thumbnail(48)
    h, w = small.shape
    rgb = np.zeros((h, w, 3), np.uint8)
    try:
        ch = ds.channels[0]
        data = np.asarray(ch.data[tuple(0 if a in "TP" else slice(None) for a in ch.axes)])
        yx = data.max(axis=0) if data.ndim == 3 else data
        step = max(1, int(np.ceil(max(yx.shape) / 48)))
        yx = yx[::step, ::step][:h, :w].astype(float)
        lo, hi = np.percentile(yx, (1, 99.5))
        grey = np.clip((yx - lo) / max(hi - lo, 1e-9) * 200, 0, 200).astype(np.uint8)
        rgb[: grey.shape[0], : grey.shape[1]] = grey[..., None]
    except Exception:  # a thumbnail is a convenience
        pass
    rgb[small] = (rgb[small] * 0.5 + np.array([0, 110, 220]) * 0.5).astype(np.uint8)
    rgb = np.ascontiguousarray(rgb)
    image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
    return QIcon(QPixmap.fromImage(image))


__all__ = ["BatchDialog"]
