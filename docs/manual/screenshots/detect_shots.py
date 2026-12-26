"""The Detect + classify tab's picture (user guide, 7.9): the tab after a real run of the hair cell model on a
published image (Buswinka et al. 2024, zenodo.org/records/10476880, CC BY 4.0), next to what it
found. Downloads the model (420 MB) and the V&V suite's images (100 MB) once. No display needed:

    QT_QPA_PLATFORM=offscreen python detect_shots.py ../../../src/ibif_napari/manual/images
"""
import sys
import time
from pathlib import Path

import numpy as np

IMAGE = "Confocal/Shrestha/000_shrestha_mouse_confocal"


def main(folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from napari.components import ViewerModel
    from napari.qt import get_stylesheet
    from qtpy.QtWidgets import QApplication
    from skimage.segmentation import find_boundaries

    from ibif_napari import _detect
    from ibif_napari._detect_widget import DetectWidget
    from ibif_napari.vv import hair_cells

    app = QApplication.instance() or QApplication([])
    hair_cells.fetch()
    image = hair_cells.load(IMAGE, ".tif")
    viewer = ViewerModel()
    for name, data in zip(("Phalloidin", "MYO7A"), image.channels):
        viewer.add_image(data, name=name, scale=(image.pixel_size,) * 2, metadata={"ibif_axes": "YX"})
    tab = DetectWidget(viewer)
    tab.setStyleSheet(get_stylesheet("dark"))
    tab.resize(470, 900)
    tab.show()
    tab.run()
    while tab._worker is not None:
        app.processEvents()
        time.sleep(0.05)
    print(tab.status.text())
    layer = next(l for l in viewer.layers if _detect.CLASSES_KEY in l.metadata)
    info = layer.metadata[_detect.CLASSES_KEY]
    for _ in range(20):
        app.processEvents()
        time.sleep(0.02)
    shot = tab.grab().toImage().convertToFormat(tab.grab().toImage().Format.Format_RGB888)
    bits = shot.constBits()
    bits = bits.asarray(shot.sizeInBytes()) if hasattr(bits, "asarray") else bits
    panel = np.frombuffer(bits, np.uint8).reshape(shot.height(), shot.bytesPerLine())[:, :shot.width() * 3]
    panel = panel.reshape(shot.height(), shot.width(), 3)

    view = np.zeros(image.channels.shape[1:] + (3,), np.float32)  # magenta bundles, green cell bodies
    bundle, body = (_detect._scaled(c) for c in image.channels)
    view[..., 0] = view[..., 2] = bundle * 0.8
    view[..., 1] = body * 0.7
    height = panel.shape[0] / 100
    fig, (left, right) = plt.subplots(1, 2, figsize=(panel.shape[1] / 100 + height, height), dpi=100,
                                      width_ratios=(panel.shape[1] / 100, height))
    left.imshow(panel)
    big = np.kron(layer.data, np.ones((2, 2), layer.data.dtype))
    shown = np.kron(view, np.ones((2, 2, 1), np.float32))
    colors = np.array([matplotlib.colors.to_rgb(info["colors"][c]) for c in info["objects"]["class name"]])
    edge = np.zeros(big.shape, bool)
    for step in range(3):  # a line three pixels wide, inside the object
        inner = np.where(edge, 0, big)
        edge |= find_boundaries(inner, mode="inner")
    index = np.zeros(int(big.max()) + 1, int)
    index[info["objects"]["label"]] = np.arange(len(colors))
    shown[edge] = colors[index[big[edge]]]
    right.imshow(shown, interpolation="antialiased")
    for ax in (left, right):
        ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1, 0.02, 0)
    fig.savefig(Path(folder) / "25_detect.png", dpi=100, facecolor="#262930")
    from PIL import Image

    Image.open(Path(folder) / "25_detect.png").convert("RGB").quantize(256).save(Path(folder) / "25_detect.png")
    tab.process.close()


if __name__ == "__main__":  # the model runs in a process of its own, which imports this file
    main(sys.argv[1])
