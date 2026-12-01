"""Restoration: model PSFs (checked against closed forms), measured PSFs, Richardson-Lucy
and Wiener-Butterworth deconvolution (CPU, PyTorch, tiles), and the Processing step."""
import math

import numpy as np
import pytest
from scipy import special
from scipy.signal import fftconvolve

from ibif_napari import _restoration as R
from ibif_napari._processing import Pipeline, Stack
from ibif_napari._processing import deconvolution as step
from ibif_napari._restoration import psf as P

OIL = P.optics_for("60× / 1.4 oil", modality="confocal", sample=1.515)
SP3 = (0.2, 0.065, 0.065)


# ---- the scalar field against closed forms ------------------------------------------------------


def test_in_focus_field_is_the_airy_pattern():
    o = P.Optics(na=0.5, immersion=1.0, sample=1.0, emission=500, modality="widefield")
    r = np.linspace(0.0, 2.0, 81)
    got = P.field_intensity(r, [0.0], 500, o, apodize=False)[:, 0]
    v = 2 * math.pi / 0.5 * 0.5 * r
    with np.errstate(invalid="ignore", divide="ignore"):
        airy = np.where(v > 0, (special.j1(v) / v) ** 2, 0.25)
    assert np.allclose(got / got[0], airy / airy[0], atol=2e-3)


def test_on_axis_defocus_matches_the_closed_form():
    # E(0, z) = ∫ exp(i k z sqrt(n² - NA²ρ²)) ρ dρ has a closed form (substitute c = sqrt(...)).
    n, na, lam = 1.515, 1.4, 520.0
    o = P.Optics(na=na, immersion=n, sample=n, emission=lam, modality="widefield")
    z = np.linspace(-1.5, 1.5, 61)
    got = P.field_intensity([0.0], z, lam, o, apodize=False)[0]
    k = 2 * math.pi / (lam / 1000)
    c0 = math.sqrt(n ** 2 - na ** 2)
    exact = []
    for zz in z:
        if abs(zz) < 1e-12:
            e = (n ** 2 - c0 ** 2) / 2
        else:
            a = k * zz
            f = (lambda c: np.exp(1j * a * c) * (c / (1j * a) + 1 / a ** 2))
            e = f(n) - f(c0)
        exact.append(abs(e / na ** 2) ** 2)
    exact = np.array(exact)
    assert np.allclose(got / got.max(), exact / exact.max(), atol=2e-3)


# ---- computed PSFs ---------------------------------------------------------------------------------


@pytest.mark.parametrize("modality", P.MODALITIES)
def test_psfs_are_normalised_centred_and_symmetric(modality):
    o = P.optics_for("60× / 1.4 oil", modality=modality, sample=1.515, disk_pinhole_um=50,
                     crosstalk=P.disk_crosstalk() if modality == "spinning disk" else 0.0)
    h = P.compute(SP3, o, max_shape=(31, 101, 101))
    assert h.dtype == np.float32 and all(n % 2 for n in h.shape)
    assert abs(h.sum() - 1) < 1e-5
    assert np.unravel_index(np.argmax(h), h.shape) == tuple(n // 2 for n in h.shape)
    assert np.allclose(h, h[:, ::-1, :], atol=1e-7) and np.allclose(h, np.swapaxes(h, 1, 2), atol=1e-7)
    assert np.allclose(h, h[::-1], atol=1e-7)  # no mismatch: symmetric in Z too


def test_psf_widths_are_those_of_the_textbooks():
    # Lateral FWHM of a widefield PSF ~ 0.51 λ/NA; of a confocal with a closed pinhole and
    # equal wavelengths, ~ 0.37 λ/NA (Wilson). Allow 10 % for the high-NA scalar model and pixels.
    lam = 520.0
    wf = P.compute((0.1, 0.02, 0.02), P.Optics(na=1.4, emission=lam, modality="widefield"), shape=(5, 81, 81))
    assert P.fwhm(wf, (0.1, 0.02, 0.02))[2] == pytest.approx(0.51 * lam / 1000 / 1.4, rel=0.10)
    cf = P.compute((0.1, 0.02, 0.02), P.Optics(na=1.4, emission=lam, excitation=lam, pinhole=0.0,
                                               modality="confocal"), shape=(5, 81, 81))
    assert P.fwhm(cf, (0.1, 0.02, 0.02))[2] == pytest.approx(0.37 * lam / 1000 / 1.4, rel=0.10)


def test_pinhole_limits():
    sp = (0.15, 0.04, 0.04)
    shape = (9, 61, 61)
    base = dict(na=1.4, emission=520, excitation=488)
    closed = P.compute(sp, P.Optics(modality="confocal", pinhole=0.0, **base), shape=shape)
    ex = P.compute(sp, P.Optics(modality="widefield", **{**base, "emission": 488}), shape=shape)
    em = P.compute(sp, P.Optics(modality="widefield", **base), shape=shape)
    product = ex.astype(float) * em
    product /= product.sum()
    # The model multiplies before summing sub-pixels into pixels; this multiplies pixels.
    assert np.abs(closed - product).max() < 0.03 * product.max()
    wide = P.compute(sp, P.Optics(modality="confocal", pinhole=10.0, **base), shape=shape)
    # A wide-open pinhole detects everything: the PSF is close to the excitation PSF.
    assert P.fwhm(wide, sp)[2] == pytest.approx(P.fwhm(ex, sp)[2], rel=0.08)
    assert P.fwhm(closed, sp)[2] < P.fwhm(wide, sp)[2]


def test_two_photon_is_the_squared_excitation():
    sp = (0.2, 0.05, 0.05)
    tp = P.compute(sp, P.Optics(na=1.0, immersion=1.33, sample=1.33, emission=520, excitation=920,
                                modality="two-photon"), shape=(9, 41, 41))
    ex = P.compute(sp, P.Optics(na=1.0, immersion=1.33, sample=1.33, emission=920,
                                modality="widefield"), shape=(9, 41, 41))
    assert not np.allclose(tp, ex / ex.sum(), atol=1e-4)
    # Squaring per sub-pixel then binning differs from squaring the binned PSF only slightly.
    sq = ex.astype(float) ** 2
    assert np.allclose(tp, sq / sq.sum(), atol=2e-3)


def test_refractive_index_mismatch_with_depth_stretches_and_skews_the_psf():
    sp = (0.1, 0.065, 0.065)
    near = P.optics_for("60× / 1.4 oil", modality="confocal", sample=1.33, depth=0.0)
    deep = P.optics_for("60× / 1.4 oil", modality="confocal", sample=1.33, depth=20.0)
    h0 = P.compute(sp, near, shape=(41, 31, 31))
    h20 = P.compute(sp, deep, shape=(41, 31, 31))
    assert P.fwhm(h20, sp)[0] > 1.3 * P.fwhm(h0, sp)[0]  # axially longer
    assert not np.allclose(h20, h20[::-1], atol=1e-4)  # no longer symmetric in Z


def test_two_d_psf_is_the_in_focus_plane():
    h2 = P.compute((0.065, 0.065), OIL, shape=(31, 31))
    h3 = P.compute(SP3, OIL, shape=(3, 31, 31))
    assert h2.shape == (31, 31) and abs(h2.sum() - 1) < 1e-5
    plane = h3[1] / h3[1].sum()
    assert np.allclose(h2, plane, atol=1e-6)


def test_spinning_disk_pinhole_and_crosstalk():
    assert P.disk_pinhole_au(50, 60, 520, 1.4) == pytest.approx(1.84, abs=0.01)
    assert P.disk_pinhole_au(50, 20, 520, 0.75) == pytest.approx(2.96, abs=0.01)
    assert P.disk_crosstalk(50, 253) == pytest.approx(0.0307, abs=1e-3)
    o = P.optics_for("20× / 0.75 air", modality="spinning disk", disk_pinhole_um=50, emission=520)
    assert o.pinhole == pytest.approx(2.96, abs=0.01) and o.na == 0.75 and o.immersion == 1.0


def test_bad_optics_are_refused():
    with pytest.raises(ValueError, match="NA"):
        P.Optics(na=1.4, immersion=1.33)
    with pytest.raises(ValueError, match="modality"):
        P.Optics(modality="sted")
    with pytest.raises(ValueError, match="odd"):
        P.compute(SP3, OIL, shape=(4, 31, 31))


def test_measured_psf_is_recentred_and_resampled():
    h = P.compute(SP3, OIL, shape=(15, 41, 41)).astype(float)
    from scipy import ndimage as ndi

    bead = ndi.shift(h, (1.3, -2.4, 3.1), order=3) * 5000 + 100.0  # off centre, on a background
    m = P.measured(bead, SP3, shape=(15, 41, 41))
    assert np.unravel_index(np.argmax(m), m.shape) == (7, 20, 20)
    assert abs(m.sum() - 1) < 1e-5
    assert np.abs(m - h / h.sum()).max() < 0.05 * h.max()
    coarse = P.measured(bead, SP3, target_spacing=(0.4, 0.13, 0.13))
    assert all(n % 2 for n in coarse.shape) and coarse.shape[1] < m.shape[1]
    # Resampling to 2x larger pixels widens the measured FWHM a little, never shrinks it.
    assert 0.95 <= P.fwhm(coarse, (0.4, 0.13, 0.13))[2] / P.fwhm(h, SP3)[2] <= 1.6


# ---- deconvolution ---------------------------------------------------------------------------------


def _beads(shape=(24, 96, 96), seed=0, n=12, psf=None):
    rng = np.random.default_rng(seed)
    truth = np.zeros(shape, np.float32)
    pts = []
    for _ in range(n):
        p = tuple(int(rng.integers(6, s - 6)) for s in shape)
        truth[p] = rng.uniform(500, 2000)
        pts.append(p)
    h = P.compute(SP3, OIL, max_shape=shape) if psf is None else psf
    return truth, np.clip(fftconvolve(truth, h, mode="same"), 0, None).astype(np.float32), h, pts


def test_richardson_lucy_sharpens_beads_and_keeps_their_intensity():
    truth, img, h, pts = _beads()
    out = R.deconvolve(img, h, "richardson-lucy", 20, be=R.backend(gpu=False))
    assert out.dtype == np.float32 and out.shape == img.shape
    before = np.median([P.fwhm(img[tuple(slice(c - 5, c + 6) for c in p)], SP3) for p in pts], axis=0)
    after = np.median([P.fwhm(out[tuple(slice(c - 5, c + 6) for c in p)], SP3) for p in pts], axis=0)
    assert after[2] < 0.6 * before[2] and after[0] < 0.7 * before[0]
    assert out.sum() == pytest.approx(img.sum(), rel=1e-4)


def test_wiener_butterworth_needs_fewer_iterations():
    truth, img, h, pts = _beads(seed=1)
    be = R.backend(gpu=False)
    wb = R.deconvolve(img, h, "wiener-butterworth", 2, be=be)
    rl2 = R.deconvolve(img, h, "richardson-lucy", 2, be=be)
    lateral = (lambda a: np.median([P.fwhm(a[tuple(slice(c - 5, c + 6) for c in p)], SP3)[2] for p in pts]))
    assert lateral(wb) < 0.85 * lateral(rl2)


def test_back_projector_is_normalised_and_classic_is_the_mirrored_psf():
    h = P.compute(SP3, OIL, shape=(9, 21, 21))
    shape = (16, 32, 32)
    wb = R.back_projector(h, shape)
    assert wb.flat[0] == pytest.approx(1.0)
    classic = R.back_projector(h, shape, "richardson-lucy")
    assert np.allclose(classic, np.conj(R.richardson_lucy.otf(h, shape)))
    with pytest.raises(ValueError, match="unknown method"):
        R.back_projector(h, shape, "magic")


def test_tiles_give_the_same_result():
    truth, img, h, _ = _beads(shape=(16, 120, 100), seed=2, n=20)
    be = R.backend(gpu=False)
    whole = R.deconvolve(img, h, "richardson-lucy", 10, be=be, tile=0)
    tiled = R.deconvolve(img, h, "richardson-lucy", 10, be=be, tile=40)
    assert np.abs(whole - tiled).max() <= 1e-4 * (whole.max() - whole.min())


def test_two_d_and_background():
    h = P.compute((0.065, 0.065), OIL, shape=(21, 21))
    img = np.full((64, 64), 100.0, np.float32)
    img[32, 32] += 1000
    img = fftconvolve(img - 100, h, mode="same").astype(np.float32) + 100
    out = R.deconvolve(img, h, iterations=10, background=100.0, be=R.backend(gpu=False))
    assert out.sum() == pytest.approx(1000, rel=1e-3) and np.argmax(out) == 32 * 64 + 32


def test_progress_and_bad_input():
    h = P.compute(SP3, OIL, shape=(5, 11, 11))
    seen = []
    R.deconvolve(np.ones((8, 32, 32), np.float32), h, iterations=3, be=R.backend(gpu=False),
                 progress=lambda f, m: seen.append((f, m)))
    assert [round(f, 3) for f, _ in seen] == [0.333, 0.667, 1.0] and "iteration 3 of 3" in seen[-1][1]
    with pytest.raises(ValueError, match="2D or 3D"):
        R.deconvolve(np.ones((8, 32, 32)), h[0])
    with pytest.raises(ValueError, match="odd"):
        R.deconvolve(np.ones((8, 32, 32)), np.ones((4, 5, 5)))


def test_auto_tile_follows_the_memory_budget():
    be = R.backend(gpu=False)
    assert R.richardson_lucy.auto_tile((20, 256, 256), (15, 37, 37), be, budget=2 ** 31) == 0
    t = R.richardson_lucy.auto_tile((60, 4096, 4096), (15, 37, 37), be, budget=2 ** 30)
    assert 32 <= t < 4096


def test_pytorch_gives_the_numpy_result():
    pytest.importorskip("torch")
    truth, img, h, _ = _beads(shape=(16, 64, 64), seed=3)
    for method in R.richardson_lucy.METHODS:
        a = R.deconvolve(img, h, method, 5, be=R.backend(name="numpy"))
        b = R.deconvolve(img, h, method, 5, be=R.backend(name="torch-cpu"))
        assert np.abs(a - b).max() <= 1e-4 * a.max()


def test_backend_without_a_gpu_is_numpy(monkeypatch):
    monkeypatch.setattr(R.richardson_lucy, "_torch_device", lambda: None)
    assert R.backend(gpu=True).name == "numpy" and R.backend(gpu=True).label == "CPU"


# ---- the Processing step ---------------------------------------------------------------------------


def _stack(emission=None):
    truth, img, h, _ = _beads(shape=(16, 48, 48), seed=4, n=6)
    data = np.stack([img, img * 0.5])  # T = 2
    return Stack({"GFP": data, "RFP": data[:, ::-1].copy()}, "TZYX", {"Z": 0.2, "Y": 0.065, "X": 0.065},
                 emission={"GFP": 510.0, "RFP": 610.0} if emission is None else emission)


def test_the_step_deconvolves_every_channel_and_time_point_with_its_own_wavelength():
    pipe = Pipeline()
    pipe.add("deconvolution", {"iterations": 3, "gpu": False})
    result = pipe.run(_stack())
    out = result.stack.channels
    assert set(out) == {"GFP", "RFP"} and out["GFP"].shape == (2, 16, 48, 48) and out["GFP"].dtype == np.float32
    rec = result.steps[0]["records"]
    assert [r["channel"] for r in rec] == ["GFP", "RFP"]
    assert [r["emission (nm)"] for r in rec] == [510.0, 610.0]
    assert rec[1]["PSF FWHM lateral (µm)"] > rec[0]["PSF FWHM lateral (µm)"]  # longer wavelength
    assert rec[0]["pinhole (AU)"] == 1.0 and rec[0]["run on"] == "CPU"
    assert "3 iterations" in result.steps[0]["summary"]
    # Time points are deconvolved separately: the dimmer one comes out half as bright.
    assert out["GFP"][1].sum() == pytest.approx(0.5 * out["GFP"][0].sum(), rel=1e-3)


def test_the_step_needs_a_wavelength_and_a_voxel_size():
    pipe = Pipeline()
    pipe.add("deconvolution", {"iterations": 1, "gpu": False})
    with pytest.raises(ValueError, match="emission wavelength of GFP"):
        pipe.run(_stack(emission={}))
    pipe.set_params(0, wavelength=520.0)
    assert pipe.run(_stack(emission={})).steps[0]["records"][0]["emission (nm)"] == 520.0
    s = _stack()
    with pytest.raises(ValueError, match="voxel size along Z"):
        pipe.run(Stack(s.channels, s.axes, {"Y": 0.065, "X": 0.065}, emission=s.emission))


def test_the_step_settings_make_the_optics():
    spec = step.STEP
    params = spec.check_params({"objective": "20× / 0.75 air", "modality": "Spinning disk"})
    o = step.optics_of(params, 520.0)
    assert (o.na, o.immersion, o.modality) == (0.75, 1.0, "spinning disk")
    assert o.pinhole == pytest.approx(2.96, abs=0.01) and o.crosstalk == pytest.approx(0.0307, abs=1e-3)
    custom = spec.check_params({"objective": step.CUSTOM, "na": 1.2, "immersion": 1.33,
                                "modality": "Two-photon"})
    o = step.optics_of(custom, 520.0)
    assert (o.na, o.immersion, o.excitation_nm) == (1.2, 1.33, 920.0)
    assert spec.check_params({})["objective"] == "60× / 1.4 oil"


def test_emission_travels_to_the_server_and_back():
    from ibif_napari._processing import remote

    s = _stack()
    pipe = Pipeline()
    pipe.add("deconvolution", {"iterations": 1, "gpu": False})
    body = remote.encode_request(s, pipe)
    import io

    with np.load(io.BytesIO(body), allow_pickle=False) as npz:
        stack, _ = remote.check_request(dict(npz), 2 ** 30)
    assert stack.emission == {"GFP": 510.0, "RFP": 610.0}
    part = remote.sub_stack(s, (0, slice(None), slice(None), slice(None)))
    assert part.emission == s.emission


def test_reader_keeps_the_emission_wavelength():
    from ibif_napari._reader import layer_data

    data = np.zeros((2, 4, 8, 8), np.uint16)
    out = layer_data(data, {"C": 2, "Z": 4, "Y": 8, "X": 8}, ["GFP", "Cy5"], [510.0, None],
                     (0.2, 0.1, 0.1), None, "s", "s.nd2")
    meta = out[0][1]["metadata"]
    assert meta[0]["ibif_emission_nm"] == 510.0 and "ibif_emission_nm" not in meta[1]
