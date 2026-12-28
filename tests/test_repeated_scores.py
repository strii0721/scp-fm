import numpy as np

from src.evaluation.pop_fm.refine_scores import score_batch
from src.evaluation.pop_fm.reports.repeated_scores import (
    combine,
    marginal_and_sliced,
    transport_and_mmd,
)


def test_equivalent_to_direct_scoring():
    gen = np.random.default_rng(5)
    x = gen.random((14, 30), dtype="f4")
    x[x < 0.3] = 0
    x[:, 0] = 0
    x[:, 1] = 1
    y = gen.random(x.shape, dtype="f4")
    y[y < 0.3] = 0
    y[:, 3] = 0
    idx = gen.integers(0, len(x), size=(7, len(x)))
    idx[0] = np.arange(len(x))
    idx[1] = 0
    stats = {
        "mean": np.zeros(30, dtype="f4"),
        "components": gen.standard_normal((5, 30)).astype("f4"),
        "directions": gen.standard_normal((5, 7)),
        "selected": np.arange(10),
        "mmd_bandwidths": np.array([2.0, 4.0, 8.0]),
    }
    z = np.tile(x[None], (len(idx), 1, 1))
    for p in (x, y):
        expected = score_batch(
            {"a": p[idx]}, z, stats, np.ptp(z[:, :, stats["selected"]], axis=1) > 0
        )["a"]
        actual = combine(
            transport_and_mmd(x, p, idx, stats),
            marginal_and_sliced(x, p, idx, stats, "cpu", 3),
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8)
