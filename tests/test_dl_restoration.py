"""Deep-learning deconvolution (milestone D2): RLN, model files, the Processing step.

The network tests need PyTorch and are skipped without it; the model-file, synthetic
data and step-registration tests do not.
"""
import json

import numpy as np
import pytest

from ibif_napari import _processing
from ibif_napari._restoration import models as M
from ibif_napari._restoration import psf as P
from ibif_napari._restoration import synthetic as S

SPACING = (0.25, 0.08, 0.08)


@pytest.fixture
def model_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("IBIF_NAPARI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("IBIF_NAPARI_RESTORATION_MODELS", str(tmp_path / "extra"))
    monkeypatch.setattr(M, "BUNDLED", tmp_path / "bundled")
    return tmp_path / "extra"


def _card(name="Test RLN", spacing=SPACING, emission=520.0):
    return {"name": name, "architecture": {"name": "RLN", "config": {"fp_ch": 4, "bp_ch": 8, "merge_ch": 8}},
            "microscope": {"objective": "60× / 1.4 oil", "modality": "confocal", "emission_nm": emission,
                           "voxel_size_um": list(spacing)}}


# ---- synthetic data ------------------------------------------------------------------------------


def test_phantoms_have_each_structure():
    rng = np.random.default_rng(0)
    for s in S.STRUCTURES + S.HELD_OUT:
        v = S.phantom((16, 48, 48), SPACING, rng, structures=(s,))
        assert v.shape == (16, 48, 48) and v.max() > 0, s
    with pytest.raises(ValueError):
        S.phantom((8, 8, 8), SPACING, rng, structures=("cubes",))


def test_generator_pairs_are_noisy_blurred_and_flux_matched():
    gen = S.Generator(SPACING, P.optics_for("60× / 1.4 oil", modality="confocal", emission=520, sample=1.45),
                      background=(0.0, 0.0), read_noise=(0.0, 0.0))
    raw, target = gen.pair((24, 64, 64), np.random.default_rng(1), photons=200.0)
    assert raw.shape == target.shape == (24, 64, 64)
    assert raw.dtype == np.float32 and np.all(raw >= 0)
    assert np.allclose(raw, np.round(raw))  # Poisson counts
    # Same light, sharper: the target's sum matches, its peak is higher.
    assert abs(raw.sum() - target.sum()) < 0.05 * target.sum()
    assert target.max() > raw.max()
    assert all(s >= 0.35 for s in gen.target_sigma)


# ---- model files ----------------------------------------------------------------------------------


def test_model_files_round_trip_without_pickle(model_folder):
    arrays = {"a.weight": np.arange(6, dtype=np.float32).reshape(2, 3)}
    path = M.save(model_folder / "test", arrays, _card())
    assert path.suffix == ".npz"
    with np.load(path, allow_pickle=False) as z:  # opening runs no code
        card = json.loads(bytes(z[M.CARD_KEY]).decode())
    assert card["name"] == "Test RLN" and "MeatyPlus" in card["credit"]
    found = M.available()
    assert list(found) == ["Test RLN"]
    m = found["Test RLN"]
    assert m.spacing == SPACING and m.emission == 520.0
    assert np.array_equal(m.weights()["a.weight"], arrays["a.weight"])
    assert len(m.sha256()) == 64
    assert "60× / 1.4 oil confocal" in m.describe()
    with pytest.raises(KeyError, match="Test RLN"):
        M.get("missing")


def test_registry_order_and_broken_files(model_folder):
    M.save(M.user_folder() / "a", {}, _card("Same", emission=500.0))
    M.save(model_folder / "b", {}, _card("Same", emission=600.0))
    model_folder.joinpath("broken.npz").write_bytes(b"not a model")
    found = M.available()
    assert list(found) == ["Same"] and found["Same"].emission == 600.0  # the later folder wins


# ---- the Processing step --------------------------------------------------------------------------


def test_step_lists_installed_models(model_folder):
    from ibif_napari._processing import dl_deconvolution as D
    spec = _processing.get(D.KEY)
    assert spec.params[0].options == (D.NO_MODEL,)
    M.save(model_folder / "m", {}, _card("RLN test model"))
    titles = [s.key for s in _processing.library()]
    assert D.KEY in titles
    spec = _processing.get(D.KEY)
    assert spec.params[0].options == ("RLN test model",) and spec.params[0].default == "RLN test model"
    pipe = _processing.Pipeline()
    pipe.add(D.KEY)
    stack = _processing.Stack({"GFP": np.zeros((4, 8, 8), np.float32)}, "ZYX", {"Z": .25, "Y": .08, "X": .08})
    with pytest.raises(ValueError, match="no restoration model"):
        D.restore_stack(stack, {"model": D.NO_MODEL}, None)
    with pytest.raises(ValueError, match="not one of"):
        _processing.Pipeline().add(D.KEY, {"model": D.NO_MODEL})


def test_mismatch_warnings(model_folder):
    from ibif_napari._processing import dl_deconvolution as D
    m = M.Model(model_folder / "x.npz", _card())
    assert D._mismatch(m, SPACING, 525.0) == []
    w = D._mismatch(m, (0.5, 0.08, 0.1), 610.0)
    assert any("Z voxel 0.5" in s for s in w) and any("X voxel 0.1" in s for s in w)
    assert any("emission 610" in s for s in w)


def test_measuring_a_restored_image_warns():
    from ibif_napari import _measure

    class Layer:
        metadata = {"ibif_processing": [{"key": "registration", "title": "Registration"},
                                        {"key": "dl_deconvolution", "title": "Deep-learning deconvolution (RLN)"}]}
    assert _measure.restored_by_network(Layer()) == ["Deep-learning deconvolution (RLN)"]
    Layer.metadata = {}
    assert _measure.restored_by_network(Layer()) == []


# ---- the network (PyTorch) ------------------------------------------------------------------------


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def test_rln_shapes_parameters_and_gradients(torch):
    from ibif_napari._restoration import rln
    torch.manual_seed(0)
    net = rln.RLN()
    assert 15000 < rln.n_parameters(net) < 17000  # "about 16,000" in the paper
    x = torch.rand(2, 1, 8, 16, 16)
    outs = net(x)
    assert [tuple(o.shape) for o in outs] == [(2, 1, 8, 16, 16)] * 3
    loss = rln.loss(outs, x, x)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_divide_keeps_the_original_gradient(torch):
    from ibif_napari._restoration import rln
    a = torch.tensor([2.0], requires_grad=True)
    x = torch.tensor([4.0], requires_grad=True)
    y = rln.divide(a, x)
    y.backward()
    m = 2.0 / (4.0 + rln.DIV_EPS)
    assert abs(float(y) - m) < 1e-6
    assert abs(float(a.grad) - 1.0) < 1e-6 and abs(float(x.grad) + m * m) < 1e-5


def test_weights_round_trip_through_a_model_file(torch, model_folder):
    from ibif_napari._restoration import rln
    net = rln.RLN().eval()
    path = M.save(model_folder / "rt", rln.state_arrays(net), _card("Round trip"))
    again = M.Model(path, M.read_card(path)).network()
    x = torch.rand(1, 1, 8, 16, 16)
    with torch.no_grad():
        assert torch.allclose(net(x)[2], again(x)[2], atol=1e-6)
    with pytest.raises(ValueError, match="do not fit"):
        rln.from_arrays({}, {})


def test_tiled_prediction_matches_whole(torch):
    from ibif_napari._restoration import rln
    torch.manual_seed(0)
    net = rln.RLN().eval()
    vol = np.random.default_rng(0).random((8, 96, 80)).astype(np.float32)
    whole = rln.predict(net, vol)
    tiled = rln.predict(net, vol, tile=64, overlap=32)
    assert tiled.shape == whole.shape
    # Tiles use the whole volume's layer statistics, so they match the whole up to edges.
    assert np.abs(tiled - whole).max() < 0.05 * whole.max()
    assert np.corrcoef(whole.ravel(), tiled.ravel())[0, 1] > 0.999
    odd = rln.predict(net, vol[:7, :45, :33])  # odd sizes are padded
    assert odd.shape == (7, 45, 33)


def test_restore_keeps_flux_and_resample_round_trips(torch):
    from ibif_napari._restoration import predict as Pr
    from ibif_napari._restoration import rln
    net = rln.RLN().eval()
    vol = np.random.default_rng(1).poisson(5.0, (8, 32, 32)).astype(np.float32)
    out = Pr.restore(net, vol)
    lo = np.percentile(vol, 0.2)
    assert out.min() >= 0 and abs(out.sum() - np.maximum(vol - lo, 0).sum()) < 1e-3 * out.sum()
    net.gain = 2.0  # a calibrated model: fixed gain, so dark output stays dark
    x, lo, hi = rln.normalise(vol, *Pr.PERCENTILES)
    expected = np.maximum(rln.predict(net, x), 0) * (hi - lo) * 2.0
    assert np.allclose(Pr.restore(net, vol), expected, rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="Z stack"):
        Pr.restore(net, vol[0][None])
    small = Pr.resample(vol, (0.5, 0.1, 0.1), (1.0, 0.2, 0.2))
    assert small.shape == (4, 16, 16)
    assert Pr.resample(small, (1.0, 0.2, 0.2), (0.5, 0.1, 0.1), shape=vol.shape).shape == vol.shape


def test_training_lowers_the_loss(torch):
    from ibif_napari._restoration import training as T
    gen = S.Generator(SPACING, P.optics_for("60× / 1.4 oil", modality="confocal", emission=520, sample=1.45))
    data = T.pool(gen, 2, (16, 32, 32))
    _, history = T.train(data, steps=30, crop=(16, 32, 32), log_every=10)
    assert len(history) == 3 and history[-1][1] < history[0][1]


def test_step_runs_a_model_and_records_it(torch, model_folder):
    from ibif_napari._processing import dl_deconvolution as D
    from ibif_napari._restoration import rln
    torch.manual_seed(0)
    M.save(model_folder / "m", rln.state_arrays(rln.RLN().eval()), _card("RLN step test"))
    data = np.random.default_rng(2).poisson(4.0, (2, 8, 32, 32)).astype(np.float32)
    stack = _processing.Stack({"GFP": data}, "TZYX", {"Z": 0.5, "Y": 0.08, "X": 0.08}, emission={"GFP": 610.0})
    pipe = _processing.Pipeline()
    pipe.add(D.KEY, {"model": "RLN step test", "gpu": False})
    result = pipe.run(stack)
    out = result.stack.channels["GFP"]
    assert out.shape == data.shape and out.dtype == np.float32
    step = result.steps[0]
    rec = step["records"][0]
    assert rec["model"] == "RLN step test" and rec["resampled"] and len(rec["model sha256"]) == 16
    assert "emission 610" in rec["warnings"]
    assert "resampled" in step["summary"] and "neural network" in step["summary"]
    pipe.set_params(0, resample=False)
    rec = pipe.run(stack).steps[0]["records"][0]
    assert not rec["resampled"] and "Z voxel 0.5" in rec["warnings"]
