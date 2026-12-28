"""The Click to segment tab's picture (user guide, 7.10): the tab during a real run of its default model
on a published image (Buswinka et al. 2024, zenodo.org/records/10476880, CC BY 4.0), next to what was
clicked. Downloads the model (156 MB) and the V&V suite's images (100 MB) once. No display needed:

    QT_QPA_PLATFORM=offscreen python click_shots.py ../../../src/ibif_napari/manual/images
"""
import sys
import time
from pathlib import Path

import numpy as np

IMAGE = "Confocal/Shrestha/000_shrestha_mouse_confocal"
DONE = [(730, 440), (725, 520), (730, 690), (740, 850)]  # inner hair cells, clicked once and added (y, x)
NOW = ((300, 605), (388, 575))  # an outer one: on it, and on its neighbour below


def main(folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from napari.components import ViewerModel
    from napari.qt import get_stylesheet
    from qtpy.QtWidgets import QApplication
    from scipy.ndimage import binary_dilation
    from skimage.segmentation import find_boundaries

    from ibif_napari._clicks_widget import ClicksWidget
    from ibif_napari.vv import hair_cells

    app = QApplication.instance() or QApplication([])
    hair_cells.fetch()
    source = hair_cells.load(IMAGE, ".tif")
    image = source.channels[1]
    viewer = ViewerModel()
    viewer.add_image(image, name="MYO7A", scale=(source.pixel_size,) * 2, metadata={"ibif_axes": "YX"})
    tab = ClicksWidget(viewer)
    tab.setStyleSheet(get_stylesheet("dark"))
    tab.resize(430, 620)
    tab.show()

    def wait():
        while tab._worker is not None or tab._again:
            app.processEvents()
            time.sleep(0.02)
        print(tab.status.text(), flush=True)

    tab.start_btn.setChecked(True)
    for at in DONE:
        tab.click(at)
        wait()
        tab.add_object()
    for at, on in zip(NOW, (True, False)):
        tab.click(at, on=on)
        wait()
    for _ in range(20):
        app.processEvents()
        time.sleep(0.02)
    shot = tab.grab().toImage()
    shot = shot.convertToFormat(shot.Format.Format_RGB888)
    bits = shot.constBits()
    bits = bits.asarray(shot.sizeInBytes()) if hasattr(bits, "asarray") else bits
    panel = np.frombuffer(bits, np.uint8).reshape(shot.height(), shot.bytesPerLine())[:, :shot.width() * 3]
    panel = panel.reshape(shot.height(), shot.width(), 3)

    grey = image.astype(float)
    grey = np.clip((grey - np.percentile(grey, 1)) / np.ptp(np.percentile(grey, (1, 99.8))), 0, 1)
    shown = np.kron(np.repeat(grey[..., None], 3, axis=2), np.ones((2, 2, 1)))
    now = np.zeros(grey.shape, int)
    (y0, y1), (x0, x1) = tab._view["window"]
    now[y0:y1, x0:x1] = tab._view["masks"][0]
    for labels, colours in ((viewer.layers["MYO7A clicked"].data, plt.cm.Set2.colors), (now, [(1, 0.85, 0.1)])):
        big = np.kron(labels, np.ones((2, 2), int))
        for i in range(1, big.max() + 1):
            shown[big == i] = 0.65 * shown[big == i] + 0.35 * np.array(colours[(i - 1) % len(colours)])
            shown[binary_dilation(find_boundaries(big == i))] = colours[(i - 1) % len(colours)]
    height = panel.shape[0] / 100
    fig, (left, right) = plt.subplots(1, 2, figsize=(panel.shape[1] / 100 + height, height), dpi=100,
                                      width_ratios=(panel.shape[1] / 100, height))
    left.imshow(panel)
    right.imshow(shown)
    for (y, x), colour in zip(NOW, ("#00e676", "#ff1744")):
        right.plot(2 * x, 2 * y, "o", color=colour, markeredgecolor="white", markersize=8)
    for ax in (left, right):
        ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1, 0.02, 0)
    fig.savefig(Path(folder) / "26_clicks.png", dpi=100, facecolor="#262930")
    tab.process.close()


if __name__ == "__main__":  # the model runs in a process of its own, which imports this file
    main(sys.argv[1])
