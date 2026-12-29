import numpy as np
import pytest
import torch
from scipy.spatial.distance import cdist

from src.evaluation.pop_fm.checks_270 import (
    Encoder,
    change,
    dissimilarities,
    exact_bias,
    matches,
    noise_check,
    pairs,
    permutation,
    synthetic,
    triple_row,
)
from src.nn.pop_fm.alpha.neural_population import CellNetwork, NeuralPopulation


def test_three_way_only():
    rng = np.random.default_rng(92)
    x = np.log1p(rng.poisson(1, (128, 200))).astype("f")
    idx = pairs(200, 32, 1)
    a, b = [synthetic(x[:32], idx, s).astype(float) for s in (1, -1)]
    np.testing.assert_array_equal(np.sort(a, axis=0), np.sort(b, axis=0))
    np.testing.assert_allclose(a.T @ a, b.T @ b, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        np.expm1(a).sum(1),
        np.repeat(np.expm1(x[:32].astype(float)).sum(1), 4),
        rtol=1e-6,
    )
    enc = Encoder("mean", "mean")
    assert triple_row(enc, x, 0, 3)["ordinary"] == 0.5
    assert exact_bias(enc, x) < 1e-10


def test_permutation_and_sensitivity_scale():
    rng = np.random.default_rng(1)
    x, y = [rng.normal(size=(10, 18001)).astype("f") for _ in range(2)]
    np.testing.assert_allclose(dissimilarities(x, y), cdist(x, y), rtol=1e-12)
    assert permutation(matches(np.ones((12, 12))), 1)["p"] == 1
    assert permutation(matches(1 - np.eye(16)), 1)["corrected"] < 0.05
    base = (np.eye(3), np.ones(3) / 3)
    assert change(base, base) == 0.0
    assert change((1.01 * np.eye(3), base[1]), base) == pytest.approx(0.01)


def test_bias_check_detects_balancing():
    rng = np.random.default_rng(424)
    torch.manual_seed(10)
    x = np.log1p(rng.poisson(1, (128, 64))).astype("f")
    n = CellNetwork(64, 32, 8)
    n.fit_location(torch.from_numpy(x))
    net = NeuralPopulation(n, rng.normal(size=(128, 8)), 0.4, list(map(str, range(64))))
    for method in ("nearest", "soft", "balanced"):
        enc = Encoder(method, method, net)
        row = noise_check(enc, x, 1, 2)
        assert row["copy"] < 1e-6 and row["order"] < 1e-6
        assert np.isfinite(row["decode_1"])
        if method == "balanced":
            assert exact_bias(enc, x) > 1e-3 and row["halves"] > 1e-3
        else:
            assert exact_bias(enc, x) < 1e-6 and row["halves"] < 1e-6
