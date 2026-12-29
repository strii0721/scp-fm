from dataclasses import replace

import numpy as np
import pytest

from src.nn.pop_fm.beta.local.mixed import DepthLocal
from src.nn.pop_fm.beta.compact.matching import Dictionary


@pytest.mark.parametrize("mode", ["soft", "wave", "radial"])
def test_empirical_mixture_derivative_and_reload(mode, tmp_path):
    rng = np.random.default_rng(19801)
    p = rng.normal(size=(288, 8))
    st = DepthLocal.fit(p, np.column_stack([p, np.ones(len(p))]), seed=19801)
    s = Dictionary.make(st, mode, p)
    x = rng.normal(size=(45, 8))
    target = s.vector(rng.normal(size=(37, 8)))
    h = rng.normal(size=x.shape)
    h[:, 0] = 0
    a = s.vector(x[:15])
    b = s.vector(x[15:])
    np.testing.assert_allclose(s.vector(x), (a + 2 * b) / 3, atol=1e-10)
    q = np.linalg.qr(rng.normal(size=(224, 128)))[0]
    for projected in [False, True]:
        v = replace(s, retained=q, projected=projected)
        v.save(tmp_path / "stats.npz")
        alt = Dictionary.load(tmp_path / "stats.npz")
        np.testing.assert_array_equal(alt.vector(x), v.vector(x))
        if mode == "soft" and not projected:
            np.testing.assert_array_equal(v.vector(x), st.vector(x, "mixed"))
            np.testing.assert_allclose(
                st.mixed_loss(x, target[32:])[1], v.mixed_loss(x, target[32:])[1]
            )
        eps = 1.0e-6

        def obj(y):
            pred = alt.vector(y)[32:] - target[32:]
            return np.square(pred @ q if projected else pred).sum()

        loss, g = v.mixed_loss(x, target[32:])
        np.testing.assert_allclose(loss, obj(x))
        np.testing.assert_allclose(
            2 * (g * h[:, 1:]).sum() / len(x),
            (obj(x + eps * h) - obj(x - eps * h)) / (2 * eps),
            atol=1e-7,
        )
        goal = v.solve(x, np.zeros(8), np.eye(8), target, "mixed", 12)
        np.testing.assert_allclose(goal.mean(0), 0.0, atol=1.0e-7)
        np.testing.assert_allclose(goal.T @ goal / len(x), np.eye(8), atol=1.0e-7)
