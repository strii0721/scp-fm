import numpy as np

from src.cli.pop_fm.exp_268 import (
    audit_pair,
    bootstrap_weights,
    contrast,
    pairs,
)
from src.cli.pop_fm.exp_268 import test_pair as score
from src.nn.pop_fm.beta.template import expression


def test_matched_marginals_and_true_interactions():
    rng = np.random.default_rng(5)
    x = rng.integers(1, 5, (32, 99))
    idx = pairs(98, 5, 8)
    for deg in (2, 3):
        a, b = [contrast(x, idx, deg, s) for s in (1, -1)]
        u, v = audit_pair(a, b, idx, deg)
        assert u[0] == 1 and v[0] == -1
        e, f = [expression(c).astype(float) for c in (a, b)]
        if deg == 3:
            np.testing.assert_allclose(e.T @ e, f.T @ f, atol=1e-9, rtol=0)
        else:
            assert np.linalg.norm(e.T @ e - f.T @ f) > 10


def test_ties_null_direction_and_source_weights():
    x = np.array([[[1.0, 0]], [[-1.0, 0]]])
    assert score(x, x)[0, 0] == 1.0
    assert score(x, x[::-1])[0, 0] == 0.0
    assert score(x, np.ones_like(x))[0, 0] == 0.5
    labels = np.arange(20)
    w = bootstrap_weights(np.tile(labels, 2), np.repeat([0, 1], len(labels)), 5, 40)
    np.testing.assert_array_equal(w[:, :20], w[:, 20:])
    np.testing.assert_allclose(w.sum(1), 1.0)


def test_paired_readout():
    from src.cli.pop_fm.exp_268 import paired_match

    a = np.array([[[1.0, 0]], [[-1.0, 0]]])
    b = a + np.array([100.0, 0])
    assert score(a, b)[0, 0] == 0.5
    assert paired_match(a, b)[0] == 1
    assert paired_match(a, b[::-1])[0] == 0
    assert paired_match(a, a * 1e-10 + 1)[0] == 0.5
