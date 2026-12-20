"""Regression tests for the independent Pop-FM validation protocol."""

from itertools import combinations

import numpy as np
import pytest
import torch

from src.data.simulation import draw, fixed_pair
from src.evaluation.simulation import distances, ratio, stats
from src.nn.pop_autoencoder import PopAutoencoder

SPEC = {
    "num_centers": 3,
    "latent_dim": 12,
    "enc_hidden_dim": 16,
    "dec_model_dim": 16,
    "dec_layers": 1,
    "dec_heads": 2,
    "dec_param_mode": "v_skip",
}


def test_fixed_pair_and_anchors():
    a, b = fixed_pair()
    np.testing.assert_array_equal(a.mean(0), b.mean(0))
    np.testing.assert_array_equal(np.cov(a.T), np.cov(b.T))
    for i, j in combinations(range(5), 2):
        left = np.unique(a[:, [i, j]], axis=0, return_counts=True)
        right = np.unique(b[:, [i, j]], axis=0, return_counts=True)
        for l, r in zip(left, right):
            np.testing.assert_array_equal(l, r)
    for sign, x in [(-1, a), (1, b)]:
        assert np.mean((x[:, :3] - 2).prod(1)) == sign * 0.75
        np.testing.assert_array_equal(x[0, -2:], [0, 1])


@pytest.mark.parametrize("case", ["shape", "variance", "correlation", "state"])
def test_simulated_moments(case):
    eta = np.asarray([-0.75, 0.75])
    x = draw(case, eta, 100000, np.random.default_rng(103))[:, :, :-2] - 2
    np.testing.assert_allclose(x.mean(1), 0, atol=0.015)
    if case == "shape":
        np.testing.assert_allclose(x.var(1).ravel(), 1, atol=0.015)
        np.testing.assert_allclose((x**4).mean(1).ravel(), 4 / (3 + eta), atol=0.025)
    elif case == "variance":
        np.testing.assert_allclose(x.var(1).ravel(), (1 + eta / 2) ** 2, atol=0.015)
    else:
        np.testing.assert_allclose(x.prod(2).mean(1), eta, atol=0.015)


def test_distances_and_degenerate_case():
    p = np.array([0, 2, 4, 6]).reshape(1, 4, 1)
    x = distances(p)
    np.testing.assert_equal(x, [[4, 18]])
    assert ratio(x) == 3.5
    assert stats(np.zeros((2, 2)), np.array([[0, 1]]))["R"] is None
    assert ratio(np.array([[4.0, 2.0]])) == -0.5


@pytest.mark.parametrize("method", ["pop", "raw", "nonlinear"])
def test_population_and_velocity(method):
    torch.manual_seed(11)
    m = PopAutoencoder(7, SPEC, method)
    x = torch.rand(2, 9, 7)
    p = m.encode(x)
    assert p.shape == (2, 4, 12)
    torch.testing.assert_close(p[:, 0, 0], torch.ones(2))
    torch.testing.assert_close(p, m.encode(x.flip(1)))
    torch.testing.assert_close(p, m.encode(x[:, :3]) / 3 + m.encode(x[:, 3:]) * 2 / 3)
    if method == "pop":
        _, weights = m.encode(x, return_weights=True)
        torch.testing.assert_close(p[:, 1:, 0], weights.mean(1))
        _, v = m.encoder.compute_keys_and_values(x)
        torch.testing.assert_close(p[:, 0, 1:], v.mean(1))
        torch.testing.assert_close(p[:, 1:, 1:], weights.transpose(1, 2) @ v / 9)
    if method == "raw":
        torch.testing.assert_close(p.flatten(1)[:, 1:8], x.mean(1))
    dec, orth = m.losses(x, torch.Generator().manual_seed(8))
    (dec + orth).backward()
    assert m.decoder.velocity_gate.weight.grad.abs().sum() > 0
    assert all(torch.isfinite(param.grad).all() for param in m.parameters() if param.grad is not None)
    z = torch.randn(2, 4, 7)
    y = m.reconstruct_from_population(x, 4, 2, noise=z)
    assert y.min() >= 0
    torch.testing.assert_close(y, m.reconstruct_from_population(x, 4, 2, noise=z))
