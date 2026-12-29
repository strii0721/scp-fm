import numpy as np
import pytest

from src.nn.pop_fm.beta.cross_moments import Basis
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.copula import Copula, gaussian_scores


def test_ranks_noise_and_integers(tmp_path):
    g = 80
    rng = np.random.default_rng(3)
    c = rng.poisson(np.exp(rng.normal(size=(256, 1)) * 0.4 + 0.8), size=(256, g))
    basis = Basis(np.ones(g), np.linalg.qr(rng.normal(size=(g, 6)))[0], 5)
    model = Copula.fit(c, basis)
    model.save(tmp_path / "test.npz")
    model = Copula.load(tmp_path / "test.npz")
    assert np.allclose(np.mean(gaussian_scores(127) ** 2), 1)
    assert np.all(np.diff(model.quantiles, axis=0) >= 0)
    assert np.all(np.linalg.norm(model.loadings, axis=0) <= 1)
    z = basis.encode(pad(c[:32]))
    for m in ["independent", "depth", "factor"]:
        d = model.decoder(basis, 32, 17, m)
        y = d.decode(z)
        assert y.shape == (32, g) and (y >= 0).all() and y.dtype.kind == "i"
        np.testing.assert_array_equal(y, model.decoder(basis, 32, 17, m).decode(z))
        assert not np.array_equal(y, model.decoder(basis, 32, 89, m).decode(z))
    with pytest.raises(ValueError):
        model.draw(0)


def test_distinct_positive_and_detection(tmp_path):
    from src.nn.pop_fm.beta.copula.hurdle import Hurdle

    g = 128
    rng = np.random.default_rng(13)
    c = rng.poisson(np.exp(rng.normal(size=(512, 1)) * 0.4), size=(512, g))
    c[:, 0] = 0
    c[:, 1] += 1
    basis = Basis(np.ones(g), np.linalg.qr(rng.normal(size=(g, 6)))[0], 5)
    model = Hurdle.fit(c, basis)
    model.save(tmp_path / "test.npz")
    model = Hurdle.load(tmp_path / "test.npz")
    assert np.all(np.diff(model.table, axis=0) >= 0)
    z = basis.encode(pad(c[:32]))
    for mode in ["mixture", "normal"]:
        d = model.decoder(basis, 32, 17, mode)
        m = d.feasible(z)[0]
        y = d.template.decode(m)
        np.testing.assert_array_equal(
            (y[:, :-1] > 0).sum(0), np.rint(32 * m[g : 2 * g])
        )
        np.testing.assert_array_equal(d.decode(z), d.decode(z))
        assert not np.any(y[:, 0])
