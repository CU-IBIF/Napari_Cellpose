"""Measured PSFs: averaging beads, keeping a PSF as plain data, other voxel sizes, the
deconvolution step with it (per channel, planes, a server's checks), and the panel."""
import numpy as np
import pytest

from ibif_napari import _restoration as R
from ibif_napari._processing import Pipeline, Stack

SPACING = (0.2, 0.08, 0.08)
P = R.psf


def true_psf(spacing=SPACING, shape=(21, 33, 33), depth=0.0):
    return P.compute(spacing, P.Optics(na=1.4, immersion=1.515, sample=1.45, emission=520, modality="widefield",
                                       depth=depth), shape=shape)


def bead_image(n=12, seed=0, spacing=SPACING, shape=(41, 260, 260), pairs=0):
    """Beads at sub-voxel places on a background, with noise; `pairs` have a neighbour."""
    from scipy import ndimage as ndi

    rng = np.random.default_rng(seed)
    h = true_psf(spacing).astype(np.float64)
    h /= h.max()
    out = np.zeros(shape)
    cells = [(y, x) for y in range(40, shape[1] - 30, 60) for x in range(40, shape[2] - 30, 60)]
    for k, (y, x) in enumerate(cells[:n]):
        places = [(20, y, x)] + ([(20, y + 7, x + 4)] if k < pairs else [])
        for z, yy, xx in places:
            bead = ndi.shift(h, rng.uniform(-0.5, 0.5, 3), order=3) * rng.uniform(800, 1200)
            out[z - 10:z + 11, yy - 16:yy + 17, xx - 16:xx + 17] += bead
    return (rng.poisson(np.clip(out, 0, None) + 20) + 100).astype(np.uint16)


def test_beads_are_averaged_to_the_true_psf():
    psf, info = R.beads.average_beads(bead_image(pairs=3), SPACING)
    assert info["beads used"] == 9 and all(n % 2 for n in psf.shape) and psf.sum() == pytest.approx(1, abs=1e-4)
    assert np.unravel_index(np.argmax(psf), psf.shape) == tuple(n // 2 for n in psf.shape)
    truth = P.fwhm(true_psf(), SPACING)
    assert np.allclose(info["fwhm"], truth, rtol=0.08)


def test_one_bead_and_a_plane_work():
    h = true_psf() * 1e5 + 100
    psf, info = R.beads.average_beads(h, SPACING)
    assert info["beads used"] == 1 and psf.ndim == 3
    psf, info = R.beads.average_beads(bead_image()[20], SPACING[1:])
    assert psf.ndim == 2 and info["beads used"] >= 10


def test_images_without_beads_say_so():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="no beads|isolated|edge"):
        R.beads.average_beads(np.zeros((9, 40, 40)), SPACING)
    with pytest.raises(ValueError, match="at least 5"):
        R.beads.average_beads(rng.random((2, 40, 40)), SPACING)


def test_a_psf_is_kept_as_plain_data_and_checked():
    import json

    h = true_psf()
    entry = json.loads(json.dumps(R.beads.pack(h, SPACING, source="beads")))
    back, spacing = R.beads.unpack(entry)
    assert spacing == SPACING and np.abs(back - h).max() < 1e-4 * h.max()
    for bad in ({}, {**entry, "shape": [21, 33, 35]}, {**entry, "shape": [2 ** 20 + 1, 3, 3]},
                {**entry, "data": "not base64!"}, {**entry, "spacing": [0.2, 0.0, 0.08]}):
        with pytest.raises(ValueError, match="measured PSF"):
            R.beads.unpack(bad)


@pytest.mark.parametrize("target", [(0.2, 0.08, 0.08), (0.3, 0.11, 0.11), (0.15, 0.05, 0.05), (0.5, 0.2, 0.2)])
def test_other_voxel_sizes_keep_the_centre_and_width(target):
    h = true_psf(shape=(31, 61, 61))
    out = P.measured(h, SPACING, target_spacing=target)
    middle = tuple(n // 2 for n in out.shape)
    assert all(n % 2 for n in out.shape) and np.unravel_index(np.argmax(out), out.shape) == middle
    line = out[middle[0], middle[1]]
    assert np.allclose(line, line[::-1], atol=0.02 * line.max())  # not moved by a fraction of a pixel
    want = P.fwhm(P.compute(target, P.Optics(na=1.4, immersion=1.515, sample=1.45, emission=520,
                                             modality="widefield")), target)
    assert np.allclose(P.fwhm(out, target), want, rtol=0.1)


def pipeline(**params):
    return Pipeline.from_dict({"steps": [{"key": "deconvolution", "params": {
        "gpu": False, "iterations": 5, **params}}]})


def test_the_step_uses_it_per_channel():
    h = true_psf()
    entry = R.beads.pack(h, SPACING, source="beads", beads=9)
    image = np.zeros((21, 64, 64), np.float32)
    image[2:19, 16:49, 16:49] = h[2:19] * 1e4
    stack = Stack({"cells GFP": image, "cells DAPI": image}, "ZYX", dict(zip("ZYX", SPACING)),
                  emission={"cells DAPI": 460.0})
    result = pipeline(measured_psf={"beads GFP": entry}).run(stack)  # no wavelength is needed for GFP
    rows = result.steps[0]["records"]
    assert rows[0]["PSF"] == "measured from beads" and rows[0]["beads averaged"] == 9
    assert rows[1]["PSF"] == "computed" and rows[1]["NA"] == 1.4
    direct = R.deconvolve(image, P.measured(R.beads.unpack(entry)[0], SPACING), "richardson-lucy", 5,
                          spacing=SPACING, be=R.backend(gpu=False))
    assert np.allclose(result.stack.channels["cells GFP"], direct, rtol=1e-4, atol=1e-3)
    both = pipeline(measured_psf={"*": entry}).run(stack).steps[0]["records"]
    assert [r["PSF"] for r in both] == ["measured from beads"] * 2
    with pytest.raises(ValueError, match="none of the channels"):
        pipeline(measured_psf={"beads Cy5": entry}).run(stack)


def test_planes_and_missing_z():
    entry = R.beads.pack(true_psf(), SPACING)
    plane = Stack({"A": np.random.default_rng(0).random((64, 64)).astype(np.float32)}, "YX", {"Y": 0.08, "X": 0.08})
    assert pipeline(measured_psf={"*": entry}).run(plane).stack.channels["A"].shape == (64, 64)
    flat = R.beads.pack(true_psf()[10], SPACING[1:])
    volume = Stack({"A": np.ones((5, 32, 32), np.float32)}, "ZYX", dict(zip("ZYX", SPACING)))
    with pytest.raises(ValueError, match="Z stack of beads"):
        pipeline(measured_psf={"*": flat}).run(volume)
    small = pipeline(measured_psf={"*": entry}).run(volume)  # the PSF is cropped to the image
    assert small.steps[0]["records"][0]["PSF size (voxels)"] == "5x31x31"


def test_panel_takes_the_beads(qtbot):
    pytest.importorskip("napari")
    from napari.components import ViewerModel

    from ibif_napari._processing_widget import ProcessingWidget

    v = ViewerModel()
    v.add_image(bead_image(), name="beads GFP", scale=SPACING, metadata={"ibif_axes": "ZYX"})
    w = ProcessingWidget(v)
    qtbot.addWidget(w)
    assert not w.psf_box.isVisibleTo(w) and w.use_beads() is None
    w.add_step("deconvolution")
    assert w.psf_box.isVisibleTo(w) and w.editor("measured_psf").label.text().startswith("None: computed")
    step = w.use_beads("beads GFP")
    assert list(step.params["measured_psf"]) == ["*"] and "beads in beads GFP" in w.status.text()
    assert w.editor("measured_psf").label.text() == "Given for every channel"
    w.use_beads("beads GFP", "beads GFP")
    assert set(w.pipeline.steps[0].params["measured_psf"]) == {"*", "beads GFP"}
    w.editor("measured_psf").clear()
    assert w.pipeline.steps[0].params["measured_psf"] == {}
    w.add_step("registration")
    assert not w.psf_box.isVisibleTo(w)
