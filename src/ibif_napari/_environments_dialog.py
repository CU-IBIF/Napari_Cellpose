"""Environments… dialog of the Cellpose tab: other Python environments on this computer
whose Cellpose can be used under Run on (e.g. Cellpose 3 next to Cellpose 4)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QVBoxLayout,
)

from . import _environments as E


def conda_environments():
    """Folders of the conda environments on this computer (empty without conda)."""
    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if not conda:
        return []
    try:
        out = subprocess.run([conda, "env", "list", "--json"], capture_output=True, text=True, timeout=30,
                             **E._no_window())
        return [p for p in json.loads(out.stdout).get("envs", []) if Path(p).is_dir()]
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return []


class EnvironmentsDialog(QDialog):
    def __init__(self, parent=None, path=None):
        super().__init__(parent)
        self.setWindowTitle("Cellpose in other environments")
        self.path = path
        self.environments = E.load_environments(path)
        layout = QVBoxLayout(self)
        intro = QLabel(
            "A Python environment holds one Cellpose version. To use another one in the same session "
            "(e.g. Cellpose 3's cyto3 and nuclei next to Cellpose 4), add an environment where IBIF napari "
            "and that Cellpose are installed (user guide, 7.1). It is then listed under Run on; choosing it "
            "starts its Cellpose on this computer.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.list = QListWidget()
        layout.addWidget(self.list)
        row = QHBoxLayout()
        self.remove_btn = QPushButton("Remove")
        self.remove_btn.clicked.connect(self.remove_selected)
        row.addWidget(self.remove_btn)
        row.addStretch(1)
        layout.addLayout(row)

        form = QFormLayout()
        self.name = QLineEdit("Cellpose 3")
        form.addRow("Name", self.name)
        folder_row = QHBoxLayout()
        self.folder = QComboBox()
        self.folder.setEditable(True)
        self.folder.setToolTip("The environment's folder (e.g. …/miniconda3/envs/ibif-napari-cp3) or its python")
        self.folder.addItems(conda_environments())
        self.folder.setEditText("")
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        folder_row.addWidget(self.folder, 1)
        folder_row.addWidget(browse)
        form.addRow("Environment", folder_row)
        layout.addLayout(form)
        self.add_btn = QPushButton("Check and add")
        self.add_btn.clicked.connect(lambda: self.add(self.name.text().strip(), self.folder.currentText().strip()))
        layout.addWidget(self.add_btn)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        layout.addWidget(close)
        self._show()

    def _show(self):
        self.list.clear()
        for e in self.environments:
            self.list.addItem(f"{e.name} — {e.python}")
        self.remove_btn.setEnabled(bool(self.environments))

    def _browse(self):
        path = QFileDialog.getExistingDirectory(self, "Environment folder")
        if path:
            self.folder.setEditText(path)

    def add(self, name, folder):
        """Check the environment (IBIF napari and Cellpose installed) and add it; returns the
        versions found, or None (with the reason shown)."""
        if not name or not folder:
            self.status.setText("Give a name and the environment's folder.")
            return None
        if any(e.name == name for e in self.environments):
            self.status.setText(f"There is already an environment named {name!r}.")
            return None
        try:
            python = E.python_of(folder)
            self.status.setText(f"Checking {python}…")
            QApplication.setOverrideCursor(Qt.WaitCursor)
            QApplication.processEvents()
            try:
                info = E.probe(python)
            finally:
                QApplication.restoreOverrideCursor()
        except ValueError as e:
            self.status.setText(str(e))
            return None
        self.environments.append(E.Environment(name, str(python)))
        E.save_environments(self.environments, self.path)
        self._show()
        gpu = {True: "GPU", False: "CPU only"}.get(info.get("gpu"), "GPU unknown")
        message = (f"Added {name}: Cellpose {info['cellpose']}, IBIF napari {info['ibif_napari']}, {gpu}. "
                   f"Choose “{name}{E.SUFFIX}” under Run on.")
        if info.get("gpu") is False and _gpu_here():
            message += (" Its PyTorch cannot use this computer's GPU: in that environment run "
                        "pip uninstall -y torch, then install the CUDA build of PyTorch "
                        "(pytorch.org/get-started/locally; user guide, 7.1).")
        self.status.setText(message)
        return info

    def remove_selected(self):
        row = self.list.currentRow()
        if 0 <= row < len(self.environments):
            removed = self.environments.pop(row)
            E.save_environments(self.environments, self.path)
            self._show()
            self.status.setText(f"Removed {removed.name}.")


def _gpu_here():
    """Whether this environment's PyTorch can use a GPU (so another one without it lacks it)."""
    from . import _cellpose

    return _cellpose.cellpose_major() is not None and _cellpose.gpu_available()


__all__ = ["EnvironmentsDialog", "conda_environments"]
