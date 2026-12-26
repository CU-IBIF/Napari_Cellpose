"""What the Detect + classify checks (VV-SEG-15, VV-SEG-16) run on: a drawn scene with a stand-in
network, and published images of hair cells with the boxes experts drew."""
from __future__ import annotations

import io
import re
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ---- a drawn scene and a network that sees exactly what is in it ---------------------------------


@dataclass
class Scene:
    bundle: np.ndarray
    body: np.ndarray
    truth: np.ndarray  # labels, 1..N
    classes: np.ndarray  # of label 1..N: 1 outer, 2 inner
    boxes: np.ndarray  # y0, x0, y1, x1
    pixel_size: float


def draw_scene(shape=(900, 1300), pixel_size=0.14444, seed=0):
    """Rows of round cells in the cell-body stain, at half the model's pixel size: one row of inner
    cells and three of outer ones, which also have a bundle in the other stain."""
    rng = np.random.default_rng(seed)
    bundle, body = np.zeros(shape, np.uint16), np.zeros(shape, np.uint16)
    truth, classes, boxes = np.zeros(shape, np.uint32), [], []
    yy, xx = np.indices(shape)
    for row, y in enumerate(range(130, shape[0] - 50, 200)):
        for x in range(45, shape[1] - 40, 61):
            cy, cx, r = y + rng.integers(-20, 21), x + rng.integers(-2, 3), int(rng.integers(16, 23))
            win = (slice(cy - r, cy + r + 1), slice(cx - r, cx + r + 1))
            disc = (yy[win] - cy) ** 2 + (xx[win] - cx) ** 2 <= r * r
            truth[win][disc] = len(classes) + 1
            body[win][disc] = 1000
            if row:
                bundle[win][disc] = 1000
            classes.append(1 if row else 2)
            boxes.append((cy - r, cx - r, cy + r + 1, cx + r + 1))
    return Scene(bundle, body, truth, np.array(classes), np.array(boxes, float), pixel_size)


def stand_in_network():
    """In place of the trained network: finds every whole bright area of a tile's third channel
    (the cell-body stain), of class 1 when it is bright in the first (the bundle stain) too,
    else 2. What is cut by the tile's edge it leaves to the next tile."""
    import torch
    from scipy import ndimage as ndi

    class StandIn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))
            self.tiles = 0

        def forward(self, images):
            out = []
            for image in images:
                self.tiles += 1
                image = image.cpu().numpy()
                found, _ = ndi.label(image[2] > 0.5)
                boxes, labels = [], []
                for n, (ys, xs) in enumerate(ndi.find_objects(found), start=1):
                    if ys.start == 0 or xs.start == 0 or ys.stop == found.shape[0] or xs.stop == found.shape[1]:
                        continue
                    boxes.append([xs.start, ys.start, xs.stop, ys.stop])
                    labels.append(1 if image[0][found == n].mean() > 0.5 else 2)
                out.append({"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                            "labels": torch.tensor(labels, dtype=torch.long), "scores": torch.full((len(boxes),), 0.95)})
            return out

    return StandIn().eval()


# ---- published images (CC BY 4.0) ----------------------------------------------------------------

RECORD = "https://zenodo.org/records/10476880"  # Buswinka et al. 2024, Sci Data, "hcat-data"
ARCHIVE = "https://zenodo.org/api/records/10476880/files/hcat_data_v0.3.2.zip/content"
# The first image under 30 MB of every group whose descriptions name both stains and give the
# pixel size: chosen by that rule, not by how well the model does.
IMAGES = tuple((f"Confocal/{name}_confocal", ".tif") for name in (
    "Ballesteros/003_ballesteros_mouse",
    "Bird/000_bird_mouse",
    "Edge/000_edge_mouse",
    "Indzhykulian/whole_cochlea/000_cochlea_mouse",
    "Landegger/000_landegger_pig",
    "Liberman/Human/000_liberman_human",
    "Ricci/000_ricci_mouse",
    "Rutherford/002_rutherford_mouse",
    "Shrestha/000_shrestha_mouse",
    "Tarchini/base/000_tarchini_mouse",
))
CROP = 1024  # pixels at the model's pixel size: the part of a large image with the most cells


class _Remote(io.RawIOBase):
    """A file on a server, read piece by piece, so that the 4.6 GB archive need not be downloaded."""

    def __init__(self, url):
        self.url, self.at = url, 0
        with self._open("bytes=0-0") as r:
            self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])

    def _open(self, piece):
        for wait in (2, 8, 20, None):
            try:
                return urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": piece}), timeout=60)
            except (urllib.error.URLError, TimeoutError):
                if wait is None:
                    raise
                time.sleep(wait)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, buffer):
        if self.at >= self.size:
            return 0
        with self._open(f"bytes={self.at}-{min(self.at + len(buffer), self.size) - 1}") as r:
            data = r.read()
        buffer[:len(data)] = data
        self.at += len(data)
        return len(data)


def data_dir():
    from .. import _detect

    return _detect.models_dir().parent / "vv-hair-cells"


def fetch(report=print):
    """The images, their boxes and their descriptions, in `data_dir()` (downloaded once)."""
    folder = data_dir()
    wanted = {f"{name}{ext}": folder / (name.replace("/", "__") + ext)
              for name, image in IMAGES for ext in (image, ".xml", ".txt")}
    missing = {n: p for n, p in wanted.items() if not p.is_file()}
    if missing:
        report(f"Downloading {len(missing)} files of {RECORD}…")
        folder.mkdir(parents=True, exist_ok=True)
        archive = zipfile.ZipFile(io.BufferedReader(_Remote(ARCHIVE), 1 << 20))
        inside = {n.split("hcat-data/")[-1]: n for n in archive.namelist()}
        for name, path in missing.items():
            tmp = path.with_name(path.name + ".part")
            tmp.write_bytes(archive.read(inside[name]))
            tmp.replace(path)
    return folder


@dataclass
class Annotated:
    name: str
    channels: np.ndarray  # bundle, body
    pixel_size: float
    boxes: np.ndarray
    classes: np.ndarray


def load(name, ext):
    """A published image with its experts' boxes, cropped to CROP where it has the most cells."""
    import xml.etree.ElementTree as ET

    from skimage.io import imread

    from .. import _detect

    m = _detect.MODELS["hair_cells"]
    base = data_dir() / name.replace("/", "__")
    image = np.asarray(imread(f"{base}{ext}"))
    if image.shape[-1] <= 5:
        image = np.moveaxis(image, -1, 0)
    text = Path(f"{base}.txt").read_text(encoding="utf-8", errors="replace")
    pixel_size = float(re.search(r"Pixel Size.*?:\s*([\d.]+)", text)[1]) / 1000
    stains = [c.lower() for c in re.findall(r"Channel \d: *(.*)", text)]
    at = [next(i for i, c in enumerate(stains) if any(w in c for w in s.words)) for s in m.stains]
    boxes, classes = [], []
    for obj in ET.parse(f"{base}.xml").findall("object"):
        kind, b = obj.findtext("name"), obj.find("bndbox")
        box = [float(b.findtext(k)) for k in ("ymin", "xmin", "ymax", "xmax")]
        if kind in m.classes and box[2] - box[0] > 1 and box[3] - box[1] > 1:
            boxes.append(box)
            classes.append(m.classes.index(kind) + 1)
    image, boxes, classes = image[at], np.array(boxes), np.array(classes)
    side = int(CROP * m.pixel_size / pixel_size)
    if max(image.shape[1:]) > side:
        centres = (boxes[:, :2] + boxes[:, 2:]) / 2
        limit = np.maximum(np.array(image.shape[1:]) - side, 0)
        corners = np.clip(centres - side / 2, 0, limit).astype(int)
        inside = [((centres > c) & (centres < c + side)).all(1) for c in corners]
        k = int(np.argmax([i.sum() for i in inside]))
        (y, x), keep = corners[k], inside[k]
        image, boxes, classes = image[:, y:y + side, x:x + side], boxes[keep] - [y, x, y, x], classes[keep]
    return Annotated(name, image, pixel_size, boxes, classes)


def match_boxes(found, truth, iou=0.3):
    """Pairs (found, truth) of boxes that overlap by at least `iou`, one to one, best in total."""
    from scipy.optimize import linear_sum_assignment

    if not len(found) or not len(truth):
        return []
    a, b = np.asarray(found)[:, None], np.asarray(truth)[None]
    side = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None)
    both = side.prod(-1)
    ious = both / ((a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - both)
    return [(int(i), int(j)) for i, j in zip(*linear_sum_assignment(-ious)) if ious[i, j] >= iou]
