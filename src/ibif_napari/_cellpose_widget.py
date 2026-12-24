"""Cellpose panel: 3D (or 2D) segmentation of the current or every time point/position."""
from __future__ import annotations

import atexit
import os
import threading
import time

import numpy as np
from napari.layers import Image, Labels, Shapes
from napari.qt.threading import thread_worker
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import logging

from . import _cellpose, _record, steps
from ._channel_picker import ImagePicker, resolve_image
from ._process import Cancelled, get_process
from ._remote import RemoteProcess, load_servers
from ._region import add_region_layer, painted_mask, region_crop
from ._util import current_volume, layer_axes
from ._util import on_rename

MODE_3D = "3D (true 3D flows)"
MODE_STITCH = "2D per plane, stitched"
SCOPE_CURRENT = "Current time point / position"
SCOPE_ALL = "Every time point / position"
NO_NUCLEI = "(none)"
WHOLE_IMAGE = "(whole image)"
THIS_COMPUTER = "This computer"
_widgets = {}  # id(viewer) -> the viewer's Cellpose panel (weak reference)


class CellposeBackend:
    """Where and how to run Cellpose for another panel (Secondary objects -> spots), as
    the Segmentation section's Cellpose tab is set: its process (this computer, a server
    or a cluster session), model and GPU choice."""

    def __init__(self, process, where, model, gpu, remote):
        self.process, self.where, self.model, self.gpu, self.remote = process, where, model, gpu, remote

    def load(self):
        """Generator: download (here) and load the model; yields progress messages."""
        if not self.remote:
            yield from _cellpose.ensure_weights(self.model)
        yield from self.process.load(self.model, self.gpu)

    def describe(self):
        return f"model '{self.model}' on {self.where}" + (" (GPU)" if self.gpu else "")


def remote_targets(viewer):
    """{name: (make the process, or None; why not)} of where other panels (Processing) can
    run besides this computer: the saved servers, and the cluster profiles, usable once
    Segmentation → Cellpose has connected to them."""
    from ._cluster import load_profiles

    out = {}
    for s in load_servers():
        out[s["name"]] = (lambda s=s: RemoteProcess(s["url"], s["token"], name=s["name"],
                                                    cafile=s.get("cafile")), None)
    ref = _widgets.get(id(viewer))
    w = ref() if ref is not None else None
    sessions = w._sessions if (w is not None and w.viewer is viewer) else {}
    for p in load_profiles():
        name = f"{p.name} (cluster)"
        session = sessions.get(name)
        out[name] = ((lambda session=session: session.process), None) if session is not None else (
            None, f"Connect to {name} in Segmentation → Cellpose first; the processing runs in that job.")
    from ._environments import load_environments

    for e in load_environments():
        session = sessions.get(e.label)
        out[e.label] = ((lambda session=session: session.process), None) if session is not None else (
            None, f"Choose {e.label} under Run on in Segmentation → Cellpose first; that starts it.")
    return out


def cellpose_backend(viewer):
    """(CellposeBackend, None), or (None, why Cellpose cannot run), for `viewer`: as its
    Segmentation -> Cellpose tab is set, or this computer's Cellpose without that tab."""
    ref = _widgets.get(id(viewer))
    w = ref() if ref is not None else None
    if w is not None and w.viewer is viewer:
        where = w.run_on.currentText() or THIS_COMPUTER
        if w.process is None:
            return None, f"Connect to {where} in Segmentation → Cellpose first."
        if not w.remote and not w._local_available:
            return None, ("Cellpose is not installed on this computer: choose a server under "
                          "Segmentation → Cellpose → Run on.")
        model = w.model.currentText() or (None if w.remote else _cellpose.default_model())
        if not model:
            return None, "Choose a Cellpose model in Segmentation → Cellpose."
        return CellposeBackend(w.process, where, model, bool(w.gpu.isChecked()) and not w.remote, w.remote), None
    if _cellpose.cellpose_major() is None:
        return None, "Cellpose is not installed on this computer."
    return CellposeBackend(get_process(), THIS_COMPUTER, _cellpose.default_model(),
                           _cellpose.gpu_available(), False), None


def cellpose_settings(viewer):
    """The Segmentation -> Cellpose tab's settings (model, diameter, thresholds, Z stack
    mode...), as `segment.cellpose` takes them, for panels that run its model on another
    image (Secondary objects -> Whole cells). Cellpose's defaults when `viewer` has no tab."""
    ref = _widgets.get(id(viewer))
    w = ref() if ref is not None else None
    if w is not None and w.viewer is viewer:
        params = w._params()
        params["model"] = params["model"] or (None if w.remote else _cellpose.default_model())
        return params
    return dict(model=_cellpose.default_model(), gpu=False, do_3D=True, anisotropy=None, diameter=None,
                flow_threshold=0.4, cellprob_threshold=0.0, stitch_threshold=0.3, min_size=15)


class CellposeWidget(QWidget):
    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer
        import weakref

        _widgets[id(napari_viewer)] = weakref.ref(self)
        self._worker = None
        self._preload_worker = None
        self._cancelling = False
        self._region_syncs = []  # drawn 3D regions that follow the Z planes setting
        from ._draw3d import brush_for

        brush_for(self.viewer)  # labels (e.g. a region) can be painted in the 3D view
        self._sessions = {}  # cluster label -> connected ClusterSession
        self._connect_worker = None
        self._connecting = None
        self._prompts = None
        self._batch_worker = None
        self._batch_stop = None
        self._jobs_dialog = None
        atexit.register(self._stop_sessions)  # end cluster jobs when napari quits
        # Cellpose runs in a separate process (or on a server), so Cancel stops it at once.
        self.local_process = self.process = get_process()

        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)

        self.image = ImagePicker()
        self.nuclei = QComboBox()
        form.addRow("Image", self.image)
        form.addRow("Nuclear channel", self.nuclei)

        run_on_row = QHBoxLayout()
        self.run_on = QComboBox()
        self.run_on.setToolTip("Where Cellpose runs: here, on a facility GPU server or cluster, or in "
                               "another Python environment on this computer (another Cellpose version: "
                               "Environments…)")
        self.connect_btn = QPushButton("Connect")
        self.connect_btn.setToolTip("Start (or end) a GPU job on the cluster")
        self.connect_btn.clicked.connect(self.toggle_cluster)
        self.connect_btn.setVisible(False)
        servers_btn = QPushButton("Servers…")
        servers_btn.clicked.connect(self.edit_servers)
        clusters_btn = QPushButton("Clusters…")
        clusters_btn.clicked.connect(self.edit_clusters)
        envs_btn = QPushButton("Environments…")
        envs_btn.setToolTip("Use Cellpose from another Python environment on this computer, e.g. "
                            "another Cellpose version. With Cellpose 4, Cellpose 3's models (cyto3, "
                            "nuclei…) run here too, built into IBIF napari")
        envs_btn.clicked.connect(self.edit_environments)
        run_on_row.addWidget(self.run_on, 1)
        run_on_row.addWidget(self.connect_btn)
        run_on_row.addWidget(servers_btn)
        run_on_row.addWidget(clusters_btn)
        run_on_row.addWidget(envs_btn)
        form.addRow("Run on", run_on_row)

        model_row = QHBoxLayout()
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.addItems(_cellpose.builtin_models())
        self.model.setToolTip("The Cellpose model. With Cellpose 4, Cellpose 4's models (cpsam_v2…) come "
                              "first, then Cellpose 3's (cyto3, nuclei, cyto2, cyto), which run on IBIF "
                              "napari's built-in Cellpose 3. A Cellpose 3 or 4 model file works too (…)")
        browse = QPushButton("…")
        browse.setToolTip("Use a custom (trained) Cellpose model file")
        browse.clicked.connect(self._browse_model)
        model_row.addWidget(self.model, 1)
        model_row.addWidget(browse)
        form.addRow("Model", model_row)

        self.mode = QComboBox()
        self.mode.addItems([MODE_3D, MODE_STITCH])
        form.addRow("Mode", self.mode)

        self.diameter = _float_spin(0, 1000, 0, 1, "Cell diameter in pixels (0 = model default / auto)")
        self.diameter.setSpecialValueText("auto")
        form.addRow("Diameter (px)", self.diameter)

        self.anisotropy = _float_spin(0.1, 100, 1, 0.1, "Z step / XY pixel size; set from the image")
        form.addRow("Anisotropy", self.anisotropy)

        self.stitch = _float_spin(0, 1, 0.3, 0.05, "Overlap (IoU) needed to link masks between planes")
        form.addRow("Stitch threshold", self.stitch)

        self.flow = _float_spin(0, 3, 0.4, 0.1, "Higher = more (and less accurate) masks")
        form.addRow("Flow threshold", self.flow)

        self.cellprob = _float_spin(-6, 6, 0, 0.5, "Lower = larger / more masks")
        form.addRow("Cell probability", self.cellprob)

        self.min_size = QSpinBox()
        self.min_size.setRange(0, 1_000_000)
        self.min_size.setValue(15)
        form.addRow("Min size (px)", self.min_size)

        self.scope = QComboBox()
        self.scope.addItems([SCOPE_CURRENT, SCOPE_ALL])
        form.addRow("Run on", self.scope)

        region_row = QHBoxLayout()
        self.region = QComboBox()
        self.region.setToolTip(
            "Segment only this area: a Labels layer (painted) or a Shapes layer (rectangle)"
        )
        draw = QPushButton("Draw…")
        draw.setToolTip(
            "Add a layer to paint the area to segment. In 2D what you paint is used on all "
            "the Z planes below; in the 3D view the brush paints a ball on the image and the "
            "region keeps that 3D shape"
        )
        draw.clicked.connect(self.add_region_layer)
        region_row.addWidget(self.region, 1)
        region_row.addWidget(draw)
        form.addRow("Region", region_row)

        z_row = QHBoxLayout()
        self.z_first = QSpinBox()
        self.z_last = QSpinBox()
        z_row.addWidget(self.z_first)
        z_row.addWidget(QLabel("to"))
        z_row.addWidget(self.z_last)
        form.addRow("Z planes", z_row)

        self.keep_inside = QCheckBox("Drop cells mostly outside the painted area")
        self.keep_inside.setChecked(True)
        form.addRow("", self.keep_inside)

        self.gpu = QCheckBox("Use GPU")
        form.addRow("", self.gpu)

        self.run_btn = QPushButton("Run Cellpose")
        self.run_btn.clicked.connect(self.run)
        layout.addWidget(self.run_btn)
        batch_row = QHBoxLayout()
        self.batch_btn = QPushButton("Submit batch job")
        self.batch_btn.setToolTip(
            "Segment every time point / position as one cluster job (no Connect needed). "
            "napari can be closed meanwhile; fetch the labels later under Batch jobs."
        )
        self.batch_btn.clicked.connect(self.submit_batch)
        self.jobs_btn = QPushButton("Batch jobs…")
        self.jobs_btn.clicked.connect(self.show_batch_jobs)
        batch_row.addWidget(self.batch_btn)
        batch_row.addWidget(self.jobs_btn)
        layout.addLayout(batch_row)
        self.batch_btn.setVisible(False)
        self.jobs_btn.setVisible(False)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        layout.addWidget(self.progress)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addStretch(1)

        self.mode.currentTextChanged.connect(self._update_enabled)
        self.z_first.valueChanged.connect(self._sync_region_ranges)
        self.z_last.valueChanged.connect(self._sync_region_ranges)
        self.region.currentTextChanged.connect(self._update_enabled)
        self.image.currentTextChanged.connect(self._on_image_changed)
        self.viewer.layers.events.inserted.connect(self._refresh_layers)
        on_rename(self.viewer, lambda: self._refresh_layers())  # names in the lists follow renamed layers
        self.viewer.layers.events.removed.connect(self._refresh_layers)
        self.viewer.layers.events.reordered.connect(self._refresh_layers)
        self._refresh_layers()
        self._update_enabled()

        self._local_available = _cellpose.cellpose_major() is not None
        if self._local_available:
            self.gpu.setChecked(_cellpose.gpu_available())
        self._refresh_servers()
        self.run_on.currentTextChanged.connect(self._set_run_on)
        if not self._local_available:
            self.status.setText(
                "Cellpose is not installed on this computer: choose a server under Run on "
                "(Servers… to add one), or pip install cellpose"
            )
            self.run_btn.setEnabled(False)
            return
        preload = os.environ.get(_cellpose.PRELOAD_ENV, "")
        if preload != "0":
            if preload:
                self.model.setEditText(preload)
            self.preload_model()
            self.fetch_cellpose3_models()

    def fetch_cellpose3_models(self):
        """With Cellpose 3 installed: download its models that are not on this computer yet
        (cyto3, nuclei, cyto2, cyto), in the background, so each is ready the first time it is
        chosen (also offline). Off with --no-preload."""
        if (_cellpose.cellpose_major() or 0) != 3 or not _cellpose.cellpose3_missing():
            return None

        @thread_worker
        def fetch():
            return (yield from _cellpose.download_cellpose3())

        worker = fetch()
        worker.errored.connect(lambda e: logging.getLogger(__name__).warning(
            "Cellpose 3's models could not be downloaded now (%s); each downloads when first used.", e))
        self._cp3_worker = worker
        worker.start()
        return worker

    # ---- where Cellpose runs ----------------------------------------------------------

    @property
    def remote(self):
        return not getattr(self.process, "local", True)

    def _refresh_servers(self):
        from ._cluster import load_profiles

        current = self.run_on.currentText() or THIS_COMPUTER
        self._servers = {s["name"]: s for s in load_servers()}
        from ._environments import load_environments

        self._clusters = {f"{p.name} (cluster)": p for p in load_profiles()}
        self._envs = {e.label: e for e in load_environments()}
        names = [THIS_COMPUTER, *self._envs, *self._servers, *self._clusters]
        self.run_on.blockSignals(True)
        self.run_on.clear()
        self.run_on.addItems(names)
        self.run_on.setCurrentText(current if current in names else THIS_COMPUTER)
        self.run_on.blockSignals(False)
        return current in names

    def edit_servers(self):
        from ._servers_dialog import ServersDialog

        before = self.run_on.currentText()
        ServersDialog(self).exec()
        if not self._refresh_servers() or before != THIS_COMPUTER:
            self._set_run_on(self.run_on.currentText())  # server details may have changed

    def edit_clusters(self):
        from ._cluster_ui import ClustersDialog

        ClustersDialog(self, prompts=self._qt_prompts()).exec()
        self._refresh_servers()
        self._set_run_on(self.run_on.currentText())

    def _qt_prompts(self):
        if self._prompts is None:
            from ._cluster_ui import QtPrompts

            self._prompts = QtPrompts(self)
        return self._prompts

    def edit_environments(self):
        from ._environments_dialog import EnvironmentsDialog

        EnvironmentsDialog(self).exec()
        self._refresh_servers()
        self._set_run_on(self.run_on.currentText())

    def _set_run_on(self, name, start=True):
        if name in getattr(self, "_envs", {}):
            return self._set_run_on_environment(name, start)
        self.connect_btn.setToolTip("Start (or end) a GPU job on the cluster")
        self.connect_btn.setVisible(name in self._clusters)
        self.batch_btn.setVisible(name in self._clusters)
        self.jobs_btn.setVisible(bool(self._clusters))
        if name in self._clusters:
            self.gpu.setEnabled(False)
            self.gpu.setToolTip("The cluster job's GPU")
            session = self._sessions.get(name)
            if session is not None:
                self.process = session.process
                self.run_btn.setEnabled(True)
                self.connect_btn.setText("Disconnect")
                self.preload_model()
            else:
                self.process = None
                self.run_btn.setEnabled(False)
                self.connect_btn.setText("Cancel" if self._connecting == name else "Connect")
                if self._connecting != name:
                    self.status.setText(
                        f"Click Connect to start a GPU job on {self._clusters[name].name}. It may wait in "
                        "the cluster queue; it ends on Disconnect or when unused."
                    )
            return
        if name == THIS_COMPUTER or name not in self._servers:
            self.process = self.local_process
            self.gpu.setEnabled(True)
            self.gpu.setToolTip("")
            self.run_btn.setEnabled(self._local_available)
            if self._local_available:
                self._set_models(_cellpose.builtin_models())
                self.status.setText("Running Cellpose on this computer.")
            return
        s = self._servers[name]
        self.process = RemoteProcess(s["url"], s["token"], name=name, cafile=s.get("cafile"))
        self.gpu.setEnabled(False)
        self.gpu.setToolTip("The server uses its own GPU")
        self.run_btn.setEnabled(True)
        self.preload_model()

    def _set_run_on_environment(self, name, start=True):
        """Another environment on this computer: its Cellpose starts when it is chosen (no
        queue, no cost) and stops on Disconnect or when napari quits. ``start=False`` (after
        Disconnect) leaves it stopped until Connect or it is chosen again."""
        self.connect_btn.setVisible(True)
        self.connect_btn.setToolTip("Stop (or start again) Cellpose in this environment")
        self.batch_btn.setVisible(False)
        self.jobs_btn.setVisible(bool(self._clusters))
        self.gpu.setEnabled(False)
        self.gpu.setToolTip("The environment's Cellpose uses its GPU when it has one")
        session = self._sessions.get(name)
        if session is not None:
            self.process = session.process
            self.run_btn.setEnabled(True)
            self.connect_btn.setText("Disconnect")
            self.preload_model()
            return
        self.process = None
        self.run_btn.setEnabled(False)
        if self._connecting == name:
            self.connect_btn.setText("Cancel")
        elif self._connecting is None and start:
            self.connect_cluster(name)  # start it now
        else:
            self.connect_btn.setText("Connect")

    def toggle_cluster(self):
        name = self.run_on.currentText()
        if self._connecting is not None:  # Cancel while connecting
            session = self._connecting_session
            threading.Thread(target=session.stop, daemon=True).start()
            if self._connect_worker is not None:
                self._connect_worker.quit()
            self.status.setText("Cancelling: ending the cluster job…")
            return
        if name in self._sessions:
            self.disconnect_cluster(name)
        elif name in self._clusters or name in self._envs:
            self.connect_cluster(name)

    def connect_cluster(self, name):
        """Start a cluster job, or Cellpose in another environment, and connect to it."""
        from ._cluster import ClusterSession
        from ._environments import EnvironmentSession

        environment = name in self._envs
        profile = self._envs[name] if environment else self._clusters[name]
        session = EnvironmentSession(profile) if environment else ClusterSession(profile, prompts=self._qt_prompts())
        cancelled = (f"Cancelled: Cellpose in {profile.name} was stopped." if environment
                     else "Connection cancelled; the cluster job was removed.")
        self._connecting, self._connecting_session = name, session

        # Errors are shown in the status line (not also as a napari error popup).
        @thread_worker(ignore_errors=True)
        def work():
            try:
                return (yield from session.start())
            except Cancelled:
                return None

        outcome = {"settled": False}

        def connected(process):
            outcome["settled"] = True
            if process is None:
                self.status.setText(cancelled)
                return
            self._sessions[name] = session
            if self.run_on.currentText() == name:
                self._set_run_on(name)

        def failed(e):
            outcome["settled"] = True
            if session._stopped:
                self.status.setText(cancelled)
            else:
                self._show_error(f"Could not connect to {profile.name}", e)

        def finished():
            if not outcome["settled"]:  # quit() while connecting: no result, no error
                self.status.setText(cancelled)
            self._connecting = self._connect_worker = None
            self.run_on.setEnabled(True)
            if self.run_on.currentText() == name:
                self.connect_btn.setText("Disconnect" if name in self._sessions else "Connect")

        worker = work()
        worker.yielded.connect(lambda m: m and self.status.setText(m))
        worker.returned.connect(connected)
        worker.errored.connect(failed)
        worker.finished.connect(finished)
        self._connect_worker = worker
        self.run_on.setEnabled(False)
        self.connect_btn.setText("Cancel")
        worker.start()

    def disconnect_cluster(self, name):
        session = self._sessions.pop(name, None)
        if session is None:
            return
        threading.Thread(target=session.stop, daemon=True).start()  # scancel over SSH
        if self.run_on.currentText() == name:
            self._set_run_on(name, start=False)  # stays stopped
            from ._environments import EnvironmentSession

            self.status.setText(f"Stopped Cellpose in {session.profile.name}; click Connect to start it "
                                f"again." if isinstance(session, EnvironmentSession) else
                                f"Disconnected: the job on {session.profile.name} was ended.")

    # ---- batch jobs (whole series on a cluster) ---------------------------------------

    def submit_batch(self):
        if self._batch_worker is not None:  # "Cancel upload"
            self._batch_stop.set()
            self.status.setText("Cancelling the upload…")
            return
        name = self.run_on.currentText()
        if name not in self._clusters:
            return
        req = self._prepare()
        if req is None:
            return
        layer = req["layer"]
        outer, out_shape, translate, volumes = self._series(
            layer, req["nuc"], req["axes"], req["keep"], req["crop"]
        )
        count = int(np.prod([out_shape[i] for i in outer])) if outer else 1
        info = dict(
            name=f"{layer.name} cellpose batch{req['tag']}",
            source=str((layer.metadata or {}).get("ibif_source") or ""),
            axes=req["axes"],
            scale=[float(x) for x in layer.scale],
            translate=[float(t) for t in translate],
            out_shape=[int(n) for n in out_shape],
            outer=outer,
            count=count,
        )
        from ._batch import BatchClient

        profile = self._clusters[name]
        client = BatchClient(profile, self._qt_prompts())
        stop = self._batch_stop = threading.Event()

        @thread_worker(ignore_errors=True)
        def work():
            try:
                return (yield from client.submit(volumes(stop), req["params"], req["mask"], info))
            except Cancelled:
                return None
            finally:
                client.close()

        def progress(value):
            if isinstance(value, str):
                self.status.setText(value)
            else:
                done, total = value
                self.progress.setVisible(True)
                self.progress.setRange(0, total)
                self.progress.setValue(done)
                self.status.setText(f"Uploading position {min(done + 1, total)} of {total} to {profile.name}…")

        def submitted(record):
            if record is None:
                self.status.setText("Batch upload cancelled; nothing was left on the cluster.")
                return
            self.status.setText(
                f"Batch job {record.job_id} submitted on {profile.name}: {record.count} positions. "
                "napari can be closed; follow it and fetch the labels under Batch jobs…"
            )

        def finished():
            self._batch_worker = self._batch_stop = None
            self.batch_btn.setText("Submit batch job")
            self.progress.setVisible(False)
            self.run_on.setEnabled(True)

        worker = work()
        worker.yielded.connect(progress)
        worker.returned.connect(submitted)
        worker.errored.connect(lambda e: self._show_error(f"Could not submit the batch to {profile.name}", e))
        worker.finished.connect(finished)
        self._batch_worker = worker
        self.batch_btn.setText("Cancel upload")
        self.run_on.setEnabled(False)
        self.status.setText(f"Preparing a batch of {count} positions…")
        worker.start()

    def show_batch_jobs(self):
        from ._batch_ui import BatchJobsDialog

        if self._jobs_dialog is not None and self._jobs_dialog.isVisible():
            self._jobs_dialog.raise_()
            return
        self._jobs_dialog = BatchJobsDialog(
            self, prompts=self._qt_prompts(), on_labels=self._add_batch_labels,
            clusters=list(self._clusters.values()),
        )
        self._jobs_dialog.show()

    def _add_batch_labels(self, record, labels, path):
        meta = {"ibif_axes": record.axes, "ibif_cellpose": True, "ibif_batch": record.id}
        if record.params:
            meta[steps.RECORD_KEY] = _cellpose_step().record(
                record.params, {"image": record.source} if record.source else None,
                ran_on=f"cluster {record.cluster}, batch job {record.job_id}")
        self.viewer.add_labels(labels, name=record.name, scale=record.scale, translate=record.translate, metadata=meta)

    def _stop_sessions(self):
        for session in self._sessions.values():
            session.stop()
        self._sessions.clear()

    def _set_models(self, names):
        current = self.model.currentText()
        self.model.blockSignals(True)
        self.model.clear()
        self.model.addItems(names)
        if current in names or (current and not names):
            self.model.setEditText(current)
        self.model.blockSignals(False)

    # ---- model ------------------------------------------------------------------------

    def preload_model(self, name=None):
        """Load (and if needed download) the model in the background so the first run is quick."""
        name = name or self.model.currentText()
        if self.process is None or (not name and not self.remote):
            return
        gpu = self.gpu.isChecked()
        process = self.process
        self.status.setText(f"Loading Cellpose model '{name}'…" if name else f"Connecting to {process.name}…")

        @thread_worker
        def load():
            nonlocal name
            if not getattr(process, "local", True):
                # Another computer or environment, maybe another Cellpose version: show its
                # models first, and load one it has (a name from here may not exist there,
                # e.g. cpsam_v2 in Cellpose 3).
                info = process.status()
                models = info.get("models") or []
                if models and name not in models:
                    default = info.get("default")
                    name = default if default in models else models[0]
                yield ("models", models, name)
            if not name:
                return
            if getattr(process, "local", True):
                yield from _cellpose.ensure_weights(name)
            try:
                yield from process.load(name, gpu)
            except Cancelled:
                return

        def ready(_):
            if process is not self.process:
                return  # switched elsewhere meanwhile
            info = getattr(process, "info", None)
            if info:
                self._set_models(info.get("models") or [])
                session = self._sessions.get(self.run_on.currentText())
                if session is not None and session.profile.idle_minutes is None:  # another environment
                    cpu = info.get("device") == "CPU" and self._local_gpu()
                    self.status.setText(
                        f"Cellpose {info.get('cellpose')} in {session.profile.name}: {info.get('device')}. "
                        f"Model '{name}' ready. It stops on Disconnect or when napari quits."
                        + (" It runs on the CPU: that environment's PyTorch cannot use this computer's "
                           "GPU; install the CUDA build of PyTorch there (user guide, 7.1)." if cpu else ""))
                    return
                if session is not None:
                    self.status.setText(
                        f"Connected to {process.name}, job {session.job_id}: {info.get('device')}, "
                        f"Cellpose {info.get('cellpose')}. Model '{name}' ready. The job ends on "
                        f"Disconnect, or after {session.profile.idle_minutes} min unused."
                    )
                    return
                self.status.setText(
                    f"Connected to {process.name} as {info.get('user')}: {info.get('device')}, "
                    f"Cellpose {info.get('cellpose')}. Model '{name}' ready."
                )
            else:
                self.status.setText(f"Cellpose model '{name}' ready ({'GPU' if gpu else 'CPU'}).")

        worker = load()
        worker.yielded.connect(self._show_preload_status)
        worker.returned.connect(ready)
        worker.errored.connect(lambda e: self._show_error(f"Could not load model '{name}'", e))
        self._preload_worker = worker
        worker.start()

    def _local_gpu(self):
        """Whether this computer's own Cellpose can use a GPU."""
        if not hasattr(self, "_gpu_here"):
            self._gpu_here = self._local_available and _cellpose.gpu_available()
        return self._gpu_here

    def _show_preload_status(self, message):
        if isinstance(message, tuple):  # ("models", the server's models, the one being loaded)
            _, models, name = message
            self._set_models(models)
            if name:
                self.model.blockSignals(True)
                self.model.setCurrentText(name)
                self.model.blockSignals(False)
            return
        if message and self._worker is None:  # a run reports its own progress
            self.status.setText(message)

    def _show_error(self, what, error):
        # Errors from the Cellpose process carry its traceback after a blank line.
        summary = str(error).split("\n\n")[0]
        name = self.run_on.currentText()
        if name in self._sessions and "cannot reach" in summary:
            # The job ended (unused, time limit or preempted): forget it so Connect starts a new one.
            threading.Thread(target=self._sessions.pop(name).stop, daemon=True).start()
            self._set_run_on(name)
            summary += (". The connection to the cluster job was lost (the job ends by itself when "
                        "unused); click Connect to start a new one")
        logging.getLogger("ibif_napari").error("%s: %s", what, error)
        self.status.setText(f"{what}: {summary}")

    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Cellpose model")
        if path:
            self.model.setEditText(path)

    # ---- layer choices ----------------------------------------------------------------

    def _image_layers(self):
        return [l for l in self.viewer.layers if isinstance(l, Image) and not l.rgb]

    def _region_layers(self):
        return [
            l
            for l in self.viewer.layers
            if isinstance(l, (Labels, Shapes))
            and not (l.metadata or {}).get("ibif_cellpose")
            and not (l.metadata or {}).get("ibif_filaments")
        ]

    def _refresh_layers(self, event=None):
        names = [l.name for l in self._image_layers()]
        regions = [l.name for l in self._region_layers()]
        self.image.set_names(names)
        for combo, extra, names in (
            (self.nuclei, [NO_NUCLEI], names),
            (self.region, [WHOLE_IMAGE], regions),
        ):
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(extra + names)
            if current in extra + names:
                combo.setCurrentText(current)
            combo.blockSignals(False)
        self._on_image_changed()

    def _on_image_changed(self, *_):
        layer = self._layer(self.image.currentText())
        if layer is None:
            return
        axes = layer_axes(layer)
        if "Z" in axes and "Y" in axes:
            z = layer.scale[axes.index("Z")]
            y = layer.scale[axes.index("Y")]
            if y > 0:
                self.anisotropy.setValue(z / y)
        nz = layer.data.shape[axes.index("Z")] if "Z" in axes else 1
        if self.z_last.maximum() != nz - 1 or self.z_last.value() > nz - 1:
            for spin in (self.z_first, self.z_last):
                spin.setRange(0, nz - 1)
            self.z_first.setValue(0)
            self.z_last.setValue(nz - 1)
        self._update_enabled()

    def _layer(self, name):
        return self.viewer.layers[name] if name and name in self.viewer.layers else None

    def _update_enabled(self, *_):
        layer = self._layer(self.image.currentText())
        is_3d = layer is not None and "Z" in layer_axes(layer)
        self.mode.setEnabled(is_3d)
        self.anisotropy.setEnabled(is_3d and self.mode.currentText() == MODE_3D)
        self.stitch.setEnabled(is_3d and self.mode.currentText() == MODE_STITCH)
        self.z_first.setEnabled(is_3d)
        self.z_last.setEnabled(is_3d)
        self.keep_inside.setEnabled(isinstance(self._layer(self.region.currentText()), Labels))

    def add_region_layer(self):
        """Add a labels layer over the image to paint the area to segment.

        For a Z stack the layer is 3D: what you paint on one plane is shown (and used)
        on exactly the planes of the Z planes setting.
        """
        layer = self._layer(self.image.currentText())
        if layer is None:
            self.status.setText("Choose an image layer first.")
            return
        axes = layer_axes(layer)
        region, sync = add_region_layer(
            self.viewer, layer, axes, (self.z_first.value(), self.z_last.value()), self._grow_z_range
        )
        if sync is not None:
            self._region_syncs.append(sync)
            where = ("in 2D it is copied to every plane of the Z planes range below; in the 3D "
                     "view the brush paints balls on the image and the region keeps that shape")
        else:
            where = "the area to segment"
        self.viewer.layers.selection.active = region
        self.region.setCurrentText(region.name)
        self.status.setText(
            f"Paint over the cells to segment ({where}), then Run. Only the bounding box "
            "of the painted area is segmented."
        )

    def _sync_region_ranges(self, *_):
        live = [s for s in self._region_syncs if s.layer in self.viewer.layers]
        self._region_syncs = live
        for sync in live:
            sync.set_range(self.z_first.value(), self.z_last.value())

    def _grow_z_range(self, first, last):
        """Painting on a plane outside the Z range widens the range to include it."""
        self.z_first.setValue(min(first, self.z_first.value()))
        self.z_last.setValue(max(last, self.z_last.value()))

    # ---- running ----------------------------------------------------------------------

    def _params(self):
        return dict(
            model=self.model.currentText(),
            gpu=self.gpu.isChecked(),
            do_3D=self.mode.currentText() == MODE_3D,
            anisotropy=self.anisotropy.value(),
            diameter=self.diameter.value() or None,
            flow_threshold=self.flow.value(),
            cellprob_threshold=self.cellprob.value(),
            stitch_threshold=self.stitch.value(),
            min_size=self.min_size.value(),
        )

    def run(self):
        if self._worker is not None:
            self._cancelling = True
            self._worker.quit()
            self.process.cancel()  # stops Cellpose at once; the model is reloaded after
            self.status.setText("Cancelling…")
            return
        req = self._prepare()
        if req is None:
            return
        layer, nuc, axes, keep, params, crop, mask, tag = (
            req[k] for k in ("layer", "nuc", "axes", "keep", "params", "crop", "mask", "tag")
        )
        if self.scope.currentText() == SCOPE_CURRENT:
            worker = self._run_current(layer, nuc, keep, params, crop, mask, tag)
        else:
            worker = self._run_all(layer, nuc, axes, keep, params, crop, mask, tag)
        worker.yielded.connect(self._on_progress)
        worker.errored.connect(lambda e: self._show_error("Cellpose failed", e))
        self._started = _record.follow(self.viewer, worker, "segment.cellpose", params,
                                       {"image": layer.name, **({"nuclei": nuc.name} if nuc is not None else {})},
                                       lambda: self._cancelling)
        worker.finished.connect(self._on_finished)
        self._worker = worker
        self.run_btn.setText("Cancel")
        self.run_on.setEnabled(False)
        self.connect_btn.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.status.setText("Running Cellpose…")
        worker.start()

    def _prepare(self):
        """What a run segments (layer, settings, region crop and painted mask), or None
        with the reason shown in the status line."""
        layer, why = resolve_image(self.viewer, self.image)  # with Sum channels: their sum
        if layer is None:
            self.status.setText(why)
            return None
        nuc = self._layer(self.nuclei.currentText())
        if nuc is not None and nuc.data.shape != layer.data.shape:
            self.status.setText("The nuclear channel must have the same shape as the image.")
            return None
        params = self._params()
        params["model"] = params["model"] or _cellpose.default_model()
        axes = layer_axes(layer)
        keep = "ZYX" if "Z" in axes else "YX"
        region = self._layer(self.region.currentText())
        z_range = (self.z_first.value(), self.z_last.value()) if "Z" in axes else None
        crop = region_crop(layer, axes, region, z_range)
        if crop is None:
            self.status.setText(
                "Nothing to segment: the region is empty or outside the image, "
                "or the Z range is empty."
            )
            return None
        mask = None
        if isinstance(region, Labels) and self.keep_inside.isChecked():
            mask = painted_mask(layer, region, crop)
        tag = " region" if region is not None else ""
        return dict(layer=layer, nuc=nuc, axes=axes, keep=keep, params=params, crop=crop, mask=mask, tag=tag)

    @staticmethod
    def _series(layer, nuc, axes, keep, crop):
        """Every time point / position of `layer`, cropped: (outer axes, out_shape, translate,
        generator of (image, nuclei)) in np.ndindex order."""
        outer = [i for i, a in enumerate(axes) if a not in keep]
        outer_shape = [layer.data.shape[i] for i in outer]
        spatial = [slice(*crop[a]) if a in crop else slice(None) for a in axes]
        out_shape = [len(range(*s.indices(n))) for s, n in zip(spatial, layer.data.shape)]

        def volumes(stop=None):
            for pos in np.ndindex(*outer_shape):
                if stop is not None and stop.is_set():
                    raise Cancelled()
                index = list(spatial)
                for i, p in zip(outer, pos):
                    index[i] = p
                index = tuple(index)
                yield (np.asarray(layer.data[index]),
                       np.asarray(nuc.data[index]) if nuc is not None else None)

        return outer, out_shape, _crop_translate(layer, spatial), volumes

    def _run_current(self, layer, nuc, keep, params, crop, mask, tag):
        vol, kept, scale, index = current_volume(self.viewer, layer, keep=keep, crop=crop)
        nuc_vol = np.asarray(nuc.data[index]) if nuc is not None else None
        translate = _crop_translate(layer, index)
        tag = _index_tag(layer_axes(layer), index) + tag

        @thread_worker
        def work():
            try:
                yield from self._load(params)
                if not self.remote:  # a server reports its own progress
                    yield _segmenting_message(vol.shape, params)
                out = yield from _cellpose_step().execute({"image": vol, "nuclei": nuc_vol, "mask": mask},
                                                          params, self._context())
            except Cancelled:
                return None
            return out["labels"]

        worker = work()
        worker.returned.connect(self._add_labels_cb(layer, scale, translate, kept, tag, params, nuc))
        return worker

    def _run_all(self, layer, nuc, axes, keep, params, crop, mask, tag):
        outer = [i for i, a in enumerate(axes) if a not in keep]
        outer_shape = [layer.data.shape[i] for i in outer]
        # Kept (spatial) axes are limited to the region; others are looped over.
        spatial = [slice(*crop[a]) if a in crop else slice(None) for a in axes]
        out_shape = [len(range(*s.indices(n))) for s, n in zip(spatial, layer.data.shape)]
        translate = _crop_translate(layer, spatial)

        @thread_worker
        def work():
            try:
                yield from self._load(params)
            except Cancelled:
                return None
            labels = np.zeros(out_shape, dtype=np.uint32)
            positions = list(np.ndindex(*outer_shape))
            for n, pos in enumerate(positions):
                yield (n, len(positions))
                index, out_index = list(spatial), [slice(None)] * layer.ndim
                for i, p in zip(outer, pos):
                    index[i] = out_index[i] = p
                index = tuple(index)
                vol = np.asarray(layer.data[index])
                nuc_vol = np.asarray(nuc.data[index]) if nuc is not None else None
                try:
                    out = yield from _cellpose_step().execute({"image": vol, "nuclei": nuc_vol, "mask": mask},
                                                              params, self._context())
                except Cancelled:
                    return None
                labels[tuple(out_index)] = out["labels"]
            return labels

        worker = work()
        worker.returned.connect(
            self._add_labels_cb(layer, list(layer.scale), translate, axes, "all" + tag, params, nuc)
        )
        return worker

    def _context(self):
        return steps.Context(backend=self.process, remote=self.remote)

    def _load(self, params):
        yield from _cellpose_step().start(params, self._context())

    def _add_labels_cb(self, layer, scale, translate, axes, tag, params=None, nuc=None):
        def add(labels):
            if labels is None or self._cancelling:
                return
            meta = {**(layer.metadata or {}), "ibif_axes": axes, "ibif_cellpose": True}
            if params is not None:
                meta[steps.RECORD_KEY] = _cellpose_step().record(
                    params, {"image": layer.name, **({"nuclei": nuc.name} if nuc is not None else {})},
                    region=bool(tag.endswith("region")), started=getattr(self, "_started", None),
                    ran_on=getattr(self.process, "name", "a server") if self.remote else "this computer")
            name = f"{layer.name} cellpose {tag}".strip()
            self.viewer.add_labels(labels, name=name, scale=scale, translate=translate, metadata=meta)
            self.status.setText(f"{name}: {int(labels.max())} objects (max label).")

        return add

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
        self.run_on.setEnabled(True)
        self.connect_btn.setEnabled(True)
        self.run_btn.setText("Run Cellpose")
        self.progress.setVisible(False)
        if self._cancelling:
            self._cancelling = False
            if self.remote:  # the server reloads its own model
                self.status.setText(f"Cancelled on {self.process.name}.")
            else:
                self.status.setText("Cancelled. Reloading the model in the background…")
                self.preload_model()


def _cellpose_step():
    return steps.get("segment.cellpose")


def _segmenting_message(shape, params):
    device = "GPU" if params["gpu"] else "CPU"
    mode = "3D" if params["do_3D"] and len(shape) == 3 else "2D"
    slow = " This can take several minutes on CPU." if device == "CPU" else ""
    started = time.strftime("%H:%M")
    return f"Segmenting {mode} volume {shape} on {device} (started {started}).{slow}"


def _crop_translate(layer, index):
    """Translate of the sliced axes, so a cropped result sits where it was cut from."""
    return [
        t + (i.start or 0) * s
        for t, i, s in zip(layer.translate, index, layer.scale)
        if isinstance(i, slice)
    ]


def _index_tag(axes, index):
    parts = [f"{a}{i}" for a, i in zip(axes, index) if not isinstance(i, slice) and a in "TP"]
    return " ".join(parts)


def _float_spin(lo, hi, value, step, tip):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(2)
    s.setSingleStep(step)
    s.setValue(value)
    s.setToolTip(tip)
    return s
