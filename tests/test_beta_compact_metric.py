from types import SimpleNamespace

import numpy as np
import pytest

from src.nn.pop_fm.beta.compact.metric import bank, row_rms


def test_positive_metric():
    rng = np.random.default_rng(189)
    q = np.linalg.qr(rng.normal(size=(64, 16)), mode="reduced")[0].T
    b = SimpleNamespace(
        avg=rng.random(192),
        noise=rng.uniform(0.01, 0.3, size=192),
        order=rng.permutation(192),
        limit=192,
        exact=64,
        sections=[(64, 192, q)],
        n_mean=102,
        depth_index=150,
        extra=np.zeros((192, 6)),
    )
    np.testing.assert_allclose(row_rms(b, np.ones(192)), 1.0)
    with pytest.raises(ValueError):
        row_rms(b, np.ones(191))
    x = rng.normal(size=(250, 152))
    a = bank(b, x, np.full(170, 0.09))
    assert len(a) == 75
    assert all(v.min() > 0 and len(v) == 170 for v in a.values())
    w = rng.normal(size=170)
    for v in a.values():
        np.testing.assert_allclose(w * v / v, w)
