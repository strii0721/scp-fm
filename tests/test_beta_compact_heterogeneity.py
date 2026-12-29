import numpy as np
import pytest

from src.nn.pop_fm.beta.compact.heterogeneity import Dispersion, completion, schur


def test_conditional_only():
    rng = np.random.default_rng(122)
    x = rng.normal(size=(7, 32, 13))
    m = x.mean(1)
    v = x - m[:, None]
    cov = v.transpose(0, 2, 1) @ v / 32
    corr = np.eye(10)
    model = Dispersion.fit(m, cov, corr)
    ix = 3 + np.array(np.triu_indices(10, 1))
    c = cov.copy()
    c[:, ix[0], ix[1]] = np.nan
    c[:, ix[1], ix[0]] = np.nan
    for key in ("shared", "diagonal_raw_1", "fit_cond_1", "fixed_raw_0.25"):
        y = model.restore(m + 1, c, key)
        np.testing.assert_allclose(y, model.restore(m + 1, cov, key))
        np.testing.assert_allclose(y[:, :3], cov[:, :3])
        np.testing.assert_allclose(
            np.diagonal(y, axis1=1, axis2=2), np.diagonal(cov, axis1=1, axis2=2)
        )
        assert np.linalg.eigvalsh(y).min() >= -1e-10
        np.testing.assert_allclose(y[0], model.restore(m[0] + 1, c[0], key))
    with pytest.raises(ValueError):
        completion(c, corr, np.ones((7, 10)) * 1.1)


def test_exact_one_factor():
    v = np.array([1.0, -1.0, 2.0])
    z = np.eye(4)
    z[1:, 1:] += np.outer(v, v)
    s = schur(z, 1)[2]
    y = completion(z, np.eye(3), v / s)
    np.testing.assert_allclose(y, z)
