import numpy as np
import pytest

from src.nn.pop_fm.beta.compact.ordered import (
    coordinates,
    inverse,
    probabilities,
    simplex,
    styles,
)


@pytest.mark.parametrize("style", styles)
def test_round_trip(style):
    rng = np.random.default_rng(123)
    p = rng.dirichlet(np.full(33, 0.08), size=(3, 2, 4))
    p[0, 0, 0] = np.eye(33)[-1]
    a = p[..., :-1].reshape(3, 2, -1)
    y = coordinates(a, style)
    np.testing.assert_allclose(a, inverse(y, style), atol=1e-8)
    w = inverse((y[0] + y[1]) * 0.5, style, project=False)
    assert probabilities(w).min() >= 0
    v = inverse(rng.normal(size=(16, 128)), style)
    assert v.min() >= -1e-10 and probabilities(v).min() >= 0


def test_simplex_nearest():
    x = np.array([[2.0, 0.4, 0.5], [0.6, 0.5, -0.1]])
    np.testing.assert_allclose(simplex(x), [[1, 0, 0], [0.55, 0.45, 0]])
