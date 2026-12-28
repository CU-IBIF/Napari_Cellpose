"""Segmentation section: six tabs, Cellpose, StarDist and InstanSeg (deep learning), Threshold +
watershed (classical, CPU only), Detect + classify (objects and their class in one run), and Click
to segment (one object at a time, by clicking on it)."""
from __future__ import annotations

from qtpy.QtWidgets import QTabWidget, QVBoxLayout, QWidget

CELLPOSE_TAB, CLASSIC_TAB, STARDIST_TAB = "Cellpose", "Threshold + watershed", "StarDist"
INSTANSEG_TAB, DETECT_TAB, CLICKS_TAB = "InstanSeg", "Detect + classify", "Click to segment"


class SegmentationWidget(QWidget):
    def __init__(self, napari_viewer):
        super().__init__()
        from ._cellpose_widget import CellposeWidget
        from ._classic_widget import ClassicWidget
        from ._clicks_widget import ClicksWidget
        from ._detect_widget import DetectWidget
        from ._instanseg_widget import InstanSegWidget
        from ._stardist_widget import StarDistWidget

        self.viewer = napari_viewer
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.cellpose = CellposeWidget(napari_viewer)
        self.classic = ClassicWidget(napari_viewer)
        self.stardist = StarDistWidget(napari_viewer)
        self.instanseg = InstanSegWidget(napari_viewer)
        self.detect = DetectWidget(napari_viewer)
        self.clicks = ClicksWidget(napari_viewer)
        self.tabs.addTab(self.cellpose, CELLPOSE_TAB)
        self.tabs.addTab(self.classic, CLASSIC_TAB)
        self.tabs.addTab(self.stardist, STARDIST_TAB)
        self.tabs.addTab(self.instanseg, INSTANSEG_TAB)
        self.tabs.addTab(self.detect, DETECT_TAB)
        self.tabs.addTab(self.clicks, CLICKS_TAB)
        self.tabs.setTabToolTip(0, "Deep-learning segmentation, here or on a GPU server or cluster")
        self.tabs.setTabToolTip(1, "Classical threshold and watershed on this computer's CPU: no GPU, "
                                   "model or server needed")
        self.tabs.setTabToolTip(2, "StarDist: star-convex objects such as nuclei, 2D models per plane or "
                                   "a 3D model; needs the optional StarDist install")
        self.tabs.setTabToolTip(3, "InstanSeg: nuclei and whole cells in one run, from any number of channels; "
                                   "needs the optional InstanSeg install")
        self.tabs.setTabToolTip(4, "Objects and their class in one run: inner and outer hair cells of the cochlea")
        self.tabs.setTabToolTip(5, "Outline objects one at a time by clicking on them, also to add what another method "
                                   "missed; needs the optional clicks install")
        layout.addWidget(self.tabs)
        # Without Cellpose here and no server to run it on, start on the tab that works.
        if not self.cellpose._local_available and not self.cellpose.run_btn.isEnabled():
            self.tabs.setCurrentWidget(self.classic)

    def show_tab(self, name):
        """Switch to a tab by name (CELLPOSE_TAB, CLASSIC_TAB, STARDIST_TAB, INSTANSEG_TAB, DETECT_TAB or
        CLICKS_TAB);
        returns its widget."""
        widget = {CELLPOSE_TAB: self.cellpose, CLASSIC_TAB: self.classic, STARDIST_TAB: self.stardist,
                  INSTANSEG_TAB: self.instanseg, DETECT_TAB: self.detect, CLICKS_TAB: self.clicks}[name]
        self.tabs.setCurrentWidget(widget)
        return widget


__all__ = ["SegmentationWidget", "CELLPOSE_TAB", "CLASSIC_TAB", "STARDIST_TAB", "INSTANSEG_TAB",
           "DETECT_TAB", "CLICKS_TAB"]
