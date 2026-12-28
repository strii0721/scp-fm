import numpy as np
import pytest

from src.nn.sc_fm.fingerprints import Inputs, grid, weights
from src.nn.sc_fm.nu_condition import predict


def test_train_rows_are_not_descriptors_of_themselves(tmp_path):
    rng = np.random.default_rng(196)
    n, g = 14, 40
    x = Inputs(
        np.arange(n),
        rng.normal(size=(n, g, 3)),
        np.arange(n) + 5,
        rng.normal(size=(g, 6)),
        rng.normal(size=(g, 7)),
    )
    x.save(tmp_path / "inputs.npz")
    u = Inputs.load(tmp_path / "inputs.npz")
    q = np.arange(n, n + 3)
    u.contrast[u.idx, u.idx] += 1.0e6
    spec = grid()
    a = weights(x, q, spec)
    b = weights(u, q, spec)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(a.sum(-1), 0.0, atol=1.0e-10)
    y = rng.normal(size=(n, 6))
    old = predict(
        None, x.contrast[..., 0], x.idx, y - y.mean(0), q, "profile", "linear", 3.0
    )
    np.testing.assert_allclose(a[1] @ y, 0.5 * old, atol=1.0e-8)
    with pytest.raises(ValueError):
        weights(x, np.arange(2), spec)


def test_heldout_data_cannot_affect_descriptors():
    rng = np.random.default_rng(19)
    n, g = 16, 30
    x = Inputs(
        np.arange(n),
        rng.normal(size=(n, g, 3)),
        np.arange(n) + 5,
        rng.normal(size=(g, 6)),
        rng.normal(size=(g, 7)),
    )
    q = np.arange(4)
    train = np.arange(4, n)
    a = weights(x.select(train), q, grid())
    x.contrast[q] = np.nan
    np.testing.assert_array_equal(a, weights(x.select(train), q, grid()))
