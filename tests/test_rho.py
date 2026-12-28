import numpy as np
import pytest

from src.nn.pop_fm.lambda_pop import Basis
from src.nn.pop_fm.mu import pad
from src.nn.pop_fm.rho import Copula, gaussian_scores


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
