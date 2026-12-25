"""Spectral unmixing: the solvers, the three ways to a mixing matrix, lambda stacks, and a
step that changes the channels, in the panel and in a protocol (on a server: test_server)."""
import json

import numpy as np
import pytest
import tifffile

from ibif_napari import _processing as P
from ibif_napari._processing import Pipeline, Stack, bands
from ibif_napari._processing import unmixing as U
from ibif_napari._reader import band_wavelengths, layer_data

M3 = np.array([[1, .1, 0], [.5, 1, .1], [.1, .4, 1]])
FILTERS = ["DAPI", "GFP", "RFP"]
BANDS = [round(420 + 8.9 * i, 1) for i in range(32)]


def gaussian_spectra(peaks, nms=BANDS, width=28.0):
    m = np.exp(-0.5 * ((np.array(nms)[:, None] - np.array(peaks)[None]) / width) ** 2)
    return m / m.max(0)


def dyes_scene(size=96, level=400):
    """Three dyes: each with a place of its own, and two overlaps."""
    x = np.zeros((3, size, size))
    x[0, 5:45, 5:45] = level
    x[1, 50:90, 5:50] = level * 0.6
    x[2, 30:75, 58:92] = level * 1.2
    x[1, 25:40, 20:80] = level * 0.4
    return x


def mix(m, x, background=0.0, seed=0, dtype=np.uint16):
    rng = np.random.default_rng(seed)
    return rng.poisson(np.tensordot(m, x, 1) + background).astype(dtype)


def matrix(channels=FILTERS, dyes=("A", "B", "C"), values=M3, nm=None, lam=False):
    return U.make_matrix(channels, dyes, values, nm, lam)


def unmix(stack, **params):
    params.setdefault("gpu", False)
    pipe = Pipeline()
    pipe.add("unmixing", params)
    return pipe.run(stack)


def cosine(a, b):
    return (a * b).sum(0) / np.linalg.norm(a, axis=0) / np.linalg.norm(b, axis=0)


# ---- the solvers ---------------------------------------------------------------------------------

@pytest.mark.parametrize("method", [U.POISSON, U.LEAST_SQUARES])
def test_a_noise_free_mixture_is_undone(method):
    x = dyes_scene()
    y = np.tensordot(M3, x, 1).astype(np.float32) + 100
    r = unmix(Stack(dict(zip(FILTERS, y)), "YX"), matrix=matrix(), method=method, offset=100.0, iterations=2000)
    assert list(r.stack.channels) == ["A", "B", "C"]
    got = np.stack(list(r.stack.channels.values()))
    assert np.abs(got - x).max() < 0.02 * x.max()
    assert got.dtype == np.float32


def test_poisson_beats_least_squares_in_dim_light_and_is_never_negative():
    x = dyes_scene(level=40)
    s = Stack(dict(zip(FILTERS, mix(M3, x))), "YX")
    p, q = (np.stack(list(unmix(s, matrix=matrix(), method=m).stack.channels.values()))
            for m in (U.POISSON, U.LEAST_SQUARES))
    assert p.min() >= 0 and q.min() < 0
    assert np.sqrt(((p - x) ** 2).mean()) < 0.95 * np.sqrt(((q - x) ** 2).mean())
    assert abs(q.mean() - x.mean()) < 0.02 * x.mean()  # negatives kept: means stay right


def test_poisson_is_the_most_likely_answer():
    """Against an independent solver, on a few pixels."""
    from scipy.optimize import minimize

    y = mix(M3, np.random.default_rng(1).uniform(5, 200, (3, 6, 1)))[:, :, 0].astype(float)
    got, _ = U.poisson(y, M3, 5000)
    for k in range(y.shape[1]):
        def nll(v, k=k):
            e = M3 @ v + 1e-9
            return (e - y[:, k] * np.log(e)).sum()
        best = minimize(nll, np.full(3, y[:, k].mean()), bounds=[(0, None)] * 3, method="L-BFGS-B",
                        options={"ftol": 1e-14, "gtol": 1e-10}).fun
        assert nll(got[:, k]) <= best + 1e-3


def test_the_summary_warns():
    x = dyes_scene()
    y = mix(M3, x)
    y[:, :20, :20] = 4095
    r = unmix(Stack(dict(zip(FILTERS, y)), "YX"), matrix=matrix(dyes=("A", "B"), values=M3[:, :2]), unexplained=True)
    said = r.steps[0]["summary"]
    assert "saturated" in said and "not explained by the matrix" in said
    assert list(r.stack.channels) == ["A", "B", "unexplained"]
    records = r.steps[0]["records"]
    assert [q["dye"] for q in records] == ["A", "B"] and records[0]["run on"] == "CPU"
    json.dumps(records)
    near = unmix(Stack(dict(zip(FILTERS, mix(M3, x))), "YX"),
                 matrix=matrix(dyes=("A", "B"), values=[[1, 1], [.5, .55], [.1, .1]])).steps[0]["summary"]
    assert "nearly the same spectrum" in near and "overlap strongly" in near


# ---- the matrix ------------------------------------------------------------------------------------

@pytest.mark.parametrize("change, message", [
    ({"dyes": [], "values": [[], [], []]}, "no dyes"),
    ({"dyes": ["A", "a", "C"]}, "its own name"),
    ({"dyes": ["A", "unexplained", "C"]}, "cannot be called"),
    ({"values": [[1, -1, 0], [0, 1, 0], [0, 0, 1]]}, "0 or more"),
    ({"values": [[1, 0, 0], [0, 0, 0], [0, 0, 1]]}, "no brightness"),
    ({"values": [[1, 1, 0], [.5, .5, 0], [0, 0, 1]]}, "same spectrum"),
    ({"values": [[1, 0], [0, 1]]}, "one value per channel"),
    ({"channels": ["DAPI", "GFP"], "nm": [None, None], "values": [[1, .5, 0], [0, 1, .5]]}, "as many channels"),
])
def test_a_wrong_matrix_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        U.check_matrix({**matrix(), **change})


def test_channels_are_matched_by_name_and_by_the_words_they_end_in():
    m = matrix(["day1 DAPI", "day1 GFP", "day1 RFP"])
    assert U.match_channels(m, ["day2 RFP", "day2 GFP", "day2 DAPI", "day2 Cy5"]) == [
        "day2 DAPI", "day2 GFP", "day2 RFP"]
    with pytest.raises(ValueError, match="no channel matches day1 RFP"):
        U.match_channels(m, ["day2 DAPI", "day2 GFP"])
    lam = matrix([f"a {v} nm" for v in (500, 510, 520)], nm=[500, 510, 520], lam=True)
    names = [f"b {v} nm" for v in (501, 511, 521)]
    assert U.match_channels(lam, names, dict(zip(names, (501, 511, 521)))) == names
    with pytest.raises(ValueError, match="other bands"):
        U.match_channels(lam, names, dict(zip(names, (505, 515, 525))))
    with pytest.raises(ValueError, match="3 bands"):
        U.match_channels(lam, names[:2])


def test_other_channels_pass_through_and_the_pipeline_goes_on():
    x = dyes_scene()
    channels = dict(zip(FILTERS, mix(M3, x)))
    channels["Cy5"] = np.full((96, 96), 7, np.uint16)
    pipe = Pipeline()
    pipe.add("unmixing", {"matrix": matrix(), "gpu": False})
    names = pipe.outputs(list(channels), {"GFP": 510.0, "Cy5": 670.0})
    assert list(names) == ["A", "B", "C", "Cy5"] and names["B"] == 510.0 and names["Cy5"] == 670.0
    r = pipe.run(Stack(channels, "YX", emission={"GFP": 510.0, "Cy5": 670.0}))
    assert list(r.stack.channels) == list(names) and r.stack.channels["Cy5"] is channels["Cy5"]
    assert r.stack.emission["B"] == 510.0 and "GFP" not in r.stack.emission
    again = Pipeline.from_dict(json.loads(json.dumps(pipe.to_dict())))
    assert again.run(Stack(channels, "YX")).stack.channels["A"].shape == (96, 96)
    with pytest.raises(ValueError, match="needs a mixing matrix"):
        unmix(Stack(channels, "YX"))


# ---- spectra from controls, regions and the image itself ---------------------------------------------

def test_a_control_gives_the_dyes_spectrum():
    x = np.zeros((3, 128, 128))
    x[1, 40:70, 40:70] = 900
    y = mix(M3, x, background=100)
    y[:, 60:62, 60:62] = 4095
    spectrum, info = U.reference(list(y))
    assert np.allclose(spectrum, M3[:, 1], atol=0.01)
    assert info["peak"] == 1 and info["saturated"] > 0
    whole = mix(M3, np.stack([np.zeros((64, 64)), np.full((64, 64), 900.), np.zeros((64, 64))]), background=100)
    assert np.allclose(U.reference(list(whole), background=100)[0], M3[:, 1], atol=0.01)  # nothing empty in it
    with pytest.raises(ValueError, match="saturated"):
        U.reference([np.full((8, 8), 255, np.uint8)] * 2)
    with pytest.raises(ValueError, match="no brighter"):
        U.reference([np.full((8, 8), 5, np.uint8)] * 2)


@pytest.mark.parametrize("n, radius, level, planes", [(60, 15, 1500, 1), (3, 8, 1500, 1), (5, 3, 1500, 1),
                                                      (5, 6, 150, 1), (8, 8, 1500, 8), (20, 12, 9000, 1)])
def test_beads_give_the_dyes_spectrum(n, radius, level, planes):
    """Beads that cover most of the field or 0.05 % of it, dim, saturated, or in one plane of a stack."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(0)
    yy, xx = np.ogrid[:512, :512]
    x = np.zeros((512, 512))
    for cy, cx in rng.uniform(20, 492, (n, 2)):
        x[np.hypot(yy - cy, xx - cx) < radius] = level * rng.uniform(0.6, 1)
    y = rng.poisson(100, (3, planes, 512, 512)).astype(np.uint16)
    y[:, planes // 2] = np.minimum(rng.poisson(M3[:, 1][:, None, None] * gaussian_filter(x, 1) + 100), 4095)
    spectrum, _ = U.reference(list(y))
    assert np.allclose(spectrum, M3[:, 1], atol=0.03 if level == 150 else 0.01)


def test_an_empty_control_is_refused():
    noise = np.random.default_rng(0).poisson(100, (3, 512, 512)).astype(np.uint16)
    for background in (None, 100):
        with pytest.raises(ValueError, match="no brighter"):
            U.reference(list(noise), background=background)


def test_the_image_itself_gives_the_spectra():
    x = dyes_scene()
    got = U.estimate(list(mix(M3, x)), 3)
    assert (cosine(got, M3) > 0.99).all() and np.allclose(got.max(0), 1)
    peaks = [450, 520, 600]
    m = gaussian_spectra(peaks)
    got = U.estimate(list(mix(m, x, background=20)), 3, 20)
    assert (cosine(got, m) > 0.98).all()
    assert np.array_equal(got, U.estimate(list(mix(m, x, background=20)), 3, 20))  # the same every time
    with pytest.raises(ValueError, match="at least as many channels"):
        U.estimate(list(mix(M3, x)), 4)


def test_names_for_estimated_dyes():
    v = np.array([[1, 0, 0], [0, 1, 1], [0, 0, .5]], float)
    assert U.dye_names(v, FILTERS) == ["DAPI", "GFP", "GFP (2)"]
    assert U.dye_names(v, FILTERS, [450, 510, 600]) == ["450 nm", "510 nm", "510 nm (2)"]


# ---- lambda stacks -----------------------------------------------------------------------------------

def test_bands_are_recognised():
    names = [str(int(v)) for v in BANDS]
    assert band_wavelengths(names, BANDS) == BANDS
    assert band_wavelengths(["500", "502", "505", "507", "510", "512", "515", "517"], []) is not None
    assert band_wavelengths(["DAPI", "GFP", "RFP"], [455, 510, 600]) is None
    cycif = [455, 520, 580, 670, 455, 520, 580, 670]
    assert band_wavelengths([f"c{i}" for i in range(8)], cycif) is None
    assert band_wavelengths([f"m{i}" for i in range(8)], [None] * 8) is None


def test_a_lambda_stack_is_one_layer_with_its_bands_first():
    data = np.zeros((2, 32, 5, 8, 9), np.uint16) + np.arange(32, dtype=np.uint16)[None, :, None, None, None]
    (got, kw, _), = layer_data(data, dict(zip("TCZYX", data.shape)), [str(v) for v in BANDS], BANDS,
                               (2.0, 0.5, 0.5), 1.0, "s", "s.nd2")
    assert got.shape == (32, 2, 5, 8, 9) and "channel_axis" not in kw
    meta = kw["metadata"]
    assert meta["ibif_axes"] == "LTZYX" and meta["ibif_lambda_nm"] == BANDS and len(kw["scale"]) == 5
    assert int(got[7, 0, 0, 0, 0]) == 7


def test_bands_split_and_join():
    data = np.arange(3 * 2 * 4 * 5).reshape(3, 2, 4, 5)
    channels, axes, emission = bands.split("s", data, "LTYX", [500, 510, 520])
    assert axes == "TYX" and list(channels) == ["s 500 nm", "s 510 nm", "s 520 nm"] and emission["s 510 nm"] == 510
    assert np.array_equal(bands.join(channels, "s", [500, 510, 520], 3), data)
    channels.pop("s 510 nm")
    assert bands.join(channels, "s", [500, 510, 520], 3) is None
    assert list(bands.split("s", data, "LTYX")[0]) == ["s band 1", "s band 2", "s band 3"]


def test_a_zeiss_lambda_stack_opens_as_one_layer(tmp_path):
    czi = pytest.importorskip("pylibCZIrw.czi")
    pytest.importorskip("bioio_czi")
    from ibif_napari._czi import read_czi

    path = tmp_path / "lam.czi"
    with czi.create_czi(str(path)) as w:
        for c in range(10):
            w.write(np.full((16, 20, 1), c, np.uint16), plane={"T": 0, "Z": 0, "C": c}, location=(0, 0))
        w.write_metadata(channel_names={c: str(450 + 9 * c) for c in range(10)}, scale_x=2e-7, scale_y=2e-7)
    (data, kw, _), = read_czi(path)
    assert data.shape == (10, 16, 20) and kw["metadata"]["ibif_lambda_nm"] == [450.0 + 9 * c for c in range(10)]
    assert np.asarray(data)[4].max() == 4


def test_a_leica_lambda_stack_opens_as_one_layer(tmp_path):
    pytest.importorskip("bioio_lif")
    from _lif_writer import write_lif

    from ibif_napari._lif import read_lif

    nm = [500.0 + 10 * i for i in range(9)]
    data = np.random.default_rng(0).integers(0, 999, (9, 2, 1, 12, 14)).astype(np.uint16)  # bands, Z, C, Y, X
    plain = data[:1]
    path = tmp_path / "p.lif"
    write_lif(path, [("lam", data, ["Green"], 0.3, 2.0, 1, nm), ("plain", plain, ["Green"], 0.3, 2.0, 1)])
    layers = read_lif(path, choose=lambda title, scenes: ([0, 1], False))
    data_, kw, _ = layers[0]
    assert kw["metadata"]["ibif_axes"] == "LZYX" and data_.shape == (9, 2, 12, 14)
    assert np.array_equal(np.asarray(data_), data[:, :, 0])
    assert kw["metadata"]["ibif_lambda_nm"] == pytest.approx(nm, abs=0.1)
    assert kw["scale"] == pytest.approx([1, 2.0, 0.3, 0.3], rel=0.01)
    assert "L" not in np.ravel([layers[1][1]["metadata"]])[0]["ibif_axes"]


# ---- the panel ------------------------------------------------------------------------------------------

def viewer_with(images, prefix="s", names=FILTERS, **meta):
    from napari.components import ViewerModel

    v = ViewerModel()
    add(v, images, prefix, names, **meta)
    return v


def add(v, images, prefix, names=FILTERS, **meta):
    for n, d in zip(names, images):
        v.add_image(d, name=f"{prefix} {n}", metadata={"ibif_axes": "TYX"[-d.ndim:], **meta})


def panel(v, qtbot, ticked):
    from ibif_napari._processing_widget import ProcessingWidget

    w = ProcessingWidget(v)
    qtbot.addWidget(w)
    w.check_channels(ticked)
    assert w.unmixing_box.isHidden()
    w.add_step("unmixing")
    assert not w.unmixing_box.isHidden()
    w.pipeline.set_params(0, gpu=False)
    return w, w.unmixing_box


def finish(w, qtbot):
    before = len(w.viewer.layers)
    w.run()
    qtbot.waitUntil(lambda: len(w.viewer.layers) > before and w._worker is None, timeout=30000)


def test_panel_without_controls(qtbot):
    x = dyes_scene()
    v = viewer_with(mix(M3, x))
    w, box = panel(v, qtbot, ["s DAPI", "s GFP", "s RFP"])
    w.run()
    assert "needs a mixing matrix" in w.status.text()
    box.count.setValue(3)
    box.get_btn.click()
    assert box.matrix["dyes"] == ["DAPI", "GFP", "RFP"] and "Estimated 3" in w.status.text()
    assert (cosine(np.array(box.matrix["values"]), M3) > 0.99).all()
    box.table.item(0, 0).setText("Hoechst")
    box.table.item(1, 0).setText("Hoechst")
    assert box.matrix["dyes"] == ["Hoechst", "GFP", "RFP"] and "own name" in w.status.text()
    box.table.item(0, 3).setText("0,05")
    assert box.matrix["values"][2][0] == 0.05
    box.table.item(0, 3).setText("x")
    assert box.matrix["values"][2][0] == 0.05 and "number" in w.status.text()
    finish(w, qtbot)
    assert [q.name for q in v.layers[-3:]] == ["Hoechst [unmixed]", "GFP [unmixed]", "RFP [unmixed]"]
    assert np.corrcoef(v.layers["GFP [unmixed]"].data.ravel(), x[1].ravel())[0, 1] > 0.98
    w.remove_selected()
    assert box.isHidden()


def test_panel_with_controls_and_regions(qtbot):
    x = dyes_scene()
    v = viewer_with(np.stack([mix(M3, x, seed=t) for t in range(2)], 1))
    for k in range(3):
        c = np.zeros_like(x)
        c[k, 20:60, 20:60] = 500
        add(v, np.stack([mix(M3, c)] * 2, 1), f"control{k}")
    w, box = panel(v, qtbot, ["s DAPI", "s GFP", "s RFP"])
    box.source.setCurrentText("A single-stained control")
    assert [box.control.itemText(i) for i in range(box.control.count())] == ["control0", "control1", "control2"]
    for k in range(3):
        box.control.setCurrentText(f"control{k}")
        box.dye.setText(f"dye:{k}")
        box.get_btn.click()
    assert box.matrix["dyes"] == ["dye 0", "dye 1", "dye 2"]
    assert np.allclose(box.matrix["values"], M3, atol=0.02)
    # The same dye again replaces it; one can be removed; and one typed in.
    box.dye.setText("dye 2")
    box.get_btn.click()
    assert len(box.matrix["dyes"]) == 3
    box.remove_dye(2)
    box.blank_btn.click()
    assert box.matrix["dyes"] == ["dye 0", "dye 1", "dye 3"]
    while box.matrix:
        box.remove_dye(0)
    box.source.setCurrentText("Marked regions (labels layer)")
    box.get_btn.click()
    assert "labels layer" in w.status.text()
    marks = np.zeros((96, 96), int)
    marks[10:20, 8:18], marks[60:80, 10:40], marks[60:70, 62:80] = 1, 2, 5
    v.add_labels(marks, name="pure")
    assert box.labels.currentText() == "pure"
    box.get_btn.click()
    assert box.matrix["dyes"] == ["label 1", "label 2", "label 5"], w.status.text()
    assert np.allclose(box.matrix["values"], M3, atol=0.03)


def test_a_matrix_measured_on_beads_is_used_on_the_sample(qtbot):
    """Beads of three dyes in one image, marked with labels; then the sample is ticked."""
    x = dyes_scene()
    only = np.zeros_like(x)
    marks = np.zeros((96, 96), int)
    for k in range(3):
        only[k, 10 + 25 * k:20 + 25 * k, 40:50] = 800
        marks[12 + 25 * k:18 + 25 * k, 42:48] = k + 1
    v = viewer_with(mix(M3, only), "beads")
    add(v, mix(M3, x), "sample")
    v.add_labels(marks, name="marks")
    w, box = panel(v, qtbot, ["beads DAPI", "beads GFP", "beads RFP"])
    box.source.setCurrentText("Marked regions (labels layer)")
    box.get_btn.click()
    assert np.allclose(box.matrix["values"], M3, atol=0.03)
    w.check_channels(["sample DAPI", "sample GFP", "sample RFP"])
    finish(w, qtbot)
    got = v.layers["label 2 [unmixed]"].data
    assert np.corrcoef(got.ravel(), x[1].ravel())[0, 1] > 0.98


def lambda_layer(v, name, x, m, seed=0):
    return v.add_image(mix(m, x, seed=seed), name=name, metadata={
        "ibif_axes": "L" + "TYX"[-(x.ndim - 1):], "ibif_lambda_nm": BANDS, "ibif_channel": "lambda"})


def test_panel_unmixes_a_lambda_stack(qtbot):
    from napari.components import ViewerModel

    x, m = dyes_scene(), gaussian_spectra([450, 520, 600])
    v = ViewerModel()
    lambda_layer(v, "sample", np.stack([x, x * 0.5], 1), m)
    only = np.zeros_like(x)
    only[1, 30:60, 30:60] = 300
    lambda_layer(v, "one dye", np.stack([only, only], 1), m)
    w, box = panel(v, qtbot, ["sample"])
    box.count.setValue(3)
    box.get_btn.click()
    assert (cosine(np.array(box.matrix["values"]), m) > 0.97).all()
    box.source.setCurrentText("A single-stained control")
    box.dye.setText(box.matrix["dyes"][1])
    box.get_btn.click()
    assert cosine(np.array(box.matrix["values"]), m)[1] > 0.9995
    finish(w, qtbot)
    new = v.layers[-3:]
    assert all(q.name.endswith("[unmixed]") and q.data.shape == (2, 96, 96) for q in new)
    assert new[0].metadata["ibif_axes"] == "TYX"
    for q, truth in zip(new, x):
        assert np.corrcoef(np.asarray(q.data[1]).ravel(), truth.ravel())[0, 1] > 0.98


def test_other_steps_keep_a_lambda_stack_whole(qtbot):
    from napari.components import ViewerModel

    v = ViewerModel()
    x = dyes_scene()
    lambda_layer(v, "sample", np.stack([x, np.roll(x, 2, -1)], 1), gaussian_spectra([450, 520, 600]))
    from ibif_napari._processing_widget import ProcessingWidget

    w = ProcessingWidget(v)
    qtbot.addWidget(w)
    w.check_channels(["sample"])
    w.add_step("registration")
    finish(w, qtbot)
    q = v.layers["sample [processed]"]
    assert q.data.shape == (32, 2, 96, 96) and q.metadata["ibif_lambda_nm"] == BANDS


# ---- protocols ---------------------------------------------------------------------------------------------

def write_ome(path, data, axes, names, emissions=None):
    channel = {"Name": list(names)}
    if emissions:
        channel["EmissionWavelength"] = list(emissions)
    tifffile.imwrite(path, data, ome=True, metadata={"axes": axes, "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5,
                                                     "Channel": channel})
    return path


@pytest.mark.parametrize("is_lambda", [False, True])
def test_a_session_becomes_a_protocol_that_repeats_it(is_lambda, tmp_path, qtbot):
    """Open a file, unmix it, segment a dye; the protocol made of it gives the same objects."""
    from napari.components import ViewerModel

    from ibif_napari import _record
    from ibif_napari._classic_widget import ClassicWidget
    from ibif_napari._reader import napari_get_reader
    from ibif_napari.protocol import Protocol
    from ibif_napari.protocol.datasets import open_datasets
    from ibif_napari.protocol.make import make_protocol
    from ibif_napari.protocol.runner import run_protocol

    m = gaussian_spectra([450, 520, 600]) if is_lambda else M3
    names = [f"{b:g}" for b in BANDS] if is_lambda else FILTERS
    paths = [write_ome(tmp_path / f"{n}.ome.tif", mix(m, dyes_scene(), seed=i), "CYX", names,
                       BANDS if is_lambda else (455, 510, 600)) for i, n in enumerate(("day1", "day2"))]
    v = ViewerModel()
    tracker = _record.track(v)
    for ld in napari_get_reader(str(paths[0]))(str(paths[0])):
        v._add_layer_from_data(*ld)
    assert len(v.layers) == (1 if is_lambda else 3)
    w, box = panel(v, qtbot, [q.name for q in v.layers])
    box.count.setValue(3)
    box.get_btn.click()
    box.table.item(1, 0).setText("AF 488")
    finish(w, qtbot)
    entry = tracker.record.last()
    assert entry["step"] == "processing" and len(entry["outputs"]) == 3
    assert len(entry["inputs"]["images"]) == (1 if is_lambda else 3)
    classic = ClassicWidget(v)
    qtbot.addWidget(classic)
    classic.image.setCurrentText("AF 488 [unmixed]")
    worker = classic.run()
    with qtbot.waitSignal(worker.finished, timeout=30000):
        pass
    cells = v.layers[-1]
    p = make_protocol(tracker.record.entries, [_record.layer_id(cells)])
    p = Protocol.from_json(p.to_json())
    assert p.steps[1]["inputs"]["image"] == "s1:AF 488"
    for i, path in enumerate(paths):
        report = run_protocol(p, open_datasets(path)[0], tmp_path / f"out{i}")
        assert report["status"] == "finished", report.get("message")
        (made,) = (tmp_path / f"out{i}").glob("*threshold*.tif")
        labels = tifffile.imread(made)
        assert labels.max() > 0
        if i == 0:
            assert np.array_equal(labels, cells.data)


def test_methods_text_cites_the_poisson_method():
    from ibif_napari.protocol import methods

    for method, cited in ((U.POISSON, True), (U.LEAST_SQUARES, False)):
        refs = set()
        text = methods._sentence({"step": "processing", "settings": {"steps": [
            {"key": "unmixing", "title": U.TITLE, "params": {"method": method}}]}}, refs)
        assert "Spectral unmixing" in text and ("rlsu" in refs) is cited


def test_the_step_is_in_the_library():
    assert P.get("unmixing").available
