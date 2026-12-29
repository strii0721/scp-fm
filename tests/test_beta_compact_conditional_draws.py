import numpy as np
import pytest

from src.evaluation.pop_fm.ensemble import crps, energy
from src.nn.pop_fm.beta.compact.conditional_draws import bounded


def test_projection_symmetry():
    rng = np.random.default_rng(208)
    x = rng.normal(size=(38, 65))
    q = np.linalg.qr(rng.normal(size=(65, 7)))[0]
    b = rng.uniform(0, 1, size=65)

    def project(y):
        return y - (y @ q) @ q.T

    v = bounded(x, b, project, 200)
    np.testing.assert_allclose(v, -bounded(-x, b, project, 200), atol=1e-14)
    np.testing.assert_allclose(v @ q, 0, atol=1e-6)
    assert np.all(abs(v) <= b)


def test_distribution_scores():
    x = np.array([[1.0, 2.0], [2.0, 1.0], [5.0, 6.0]])
    v = np.array([3.0, 1.0])
    pair = x[:, None] - x
    np.testing.assert_allclose(
        crps(x, v), abs(x - v).mean(0) - abs(pair).sum((0, 1)) / 12
    )
    np.testing.assert_allclose(
        energy(x, v),
        np.linalg.norm(x - v, axis=1).mean() - np.linalg.norm(pair, axis=-1).sum() / 12,
    )
    for k in range(2):
        np.testing.assert_allclose(crps(x, v)[k], energy(x[:, k], v[k]))
    with pytest.raises(ValueError):
        crps(x[:1], v)


def test_two_draw_energy():
    from src.evaluation.pop_fm.ensemble import paired_statistic

    rng = np.random.default_rng(0)

    def draw():
        return {
            k: rng.normal(size=8)
            for k in [
                "mean",
                "zero",
                "var",
                "corr",
                "props",
                "local",
                "detected",
                "proj",
            ]
        }

    a, b, c, d = [draw() for i in range(4)]
    x = np.stack([a["mean"], b["mean"]])
    v = paired_statistic(a, b, c, d, np.array_split(np.arange(8), 4))
    np.testing.assert_allclose(v[0], (energy(x, c["mean"]) + energy(x, d["mean"])) / 2)
    np.testing.assert_allclose(
        v[1], (crps(x, c["mean"]) + crps(x, d["mean"])).mean() / 2
    )
