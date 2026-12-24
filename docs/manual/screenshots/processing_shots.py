"""The user guide's pictures of the Processing section (§6.1): illumination correction and
Noise2Void in the pipeline, after a run, with the illumination results below; and the window that
trains a deconvolution model.

Only the panels are pictured (no image canvas), so this runs without a display:

    QT_QPA_PLATFORM=offscreen python processing_shots.py ../../../src/ibif_napari/manual/images

The images are synthetic: round cells under a field that is brighter in the middle. Only the
illumination step is run; Noise2Void is added afterwards, as it would train for minutes.
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "shots").resolve()
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])

from napari.components import ViewerModel  # noqa: E402
from napari.qt import get_stylesheet  # noqa: E402

from ibif_napari._processing_widget import ProcessingWidget  # noqa: E402


def pump(seconds=0.2):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.02)


def cells(n, shape=(256, 320), seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    out = np.full((n, *shape), 150, np.float32)
    for im in out:
        for _ in range(25):
            y, x, r = rng.uniform(0, shape[0]), rng.uniform(0, shape[1]), rng.uniform(5, 8)
            im[(yy - y) ** 2 + (xx - x) ** 2 < r * r] = rng.uniform(300, 900)
    y, x = (yy + 0.5) / shape[0], (xx + 0.5) / shape[1]
    return rng.poisson(out * (1.2 - 0.9 * ((y - 0.45) ** 2 + (x - 0.55) ** 2))).astype(np.uint16)


viewer = ViewerModel()
for i, name in enumerate(("DAPI", "GFP")):
    viewer.add_image(cells(12, seed=i), name=name, metadata={"ibif_axes": "ZYX"}, scale=(1, 0.5, 0.5))
panel = ProcessingWidget(viewer)
panel.setStyleSheet(get_stylesheet("dark"))
panel.check_channels(["DAPI", "GFP"])
panel.add_step("illumination")
panel.run()
end = time.monotonic() + 120
while panel._worker is not None:
    if time.monotonic() > end:
        raise TimeoutError("the illumination run")
    pump(0.1)
panel.add_step("n2v_denoising")
panel.resize(560, panel.sizeHint().height())
panel.show()
pump(0.5)
img = panel.grab()
img.save(str(OUT / "24_processing.png"))
print("saved", img.width(), img.height())

panel.add_step("dl_deconvolution")
dialog = panel.open_training()
dialog.setStyleSheet(get_stylesheet("dark"))
dialog.resize(560, dialog.sizeHint().height())
pump(0.5)
img = dialog.grab()
img.save(str(OUT / "25_train_model.png"))
print("saved", img.width(), img.height())
