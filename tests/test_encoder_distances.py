"""Cross-check blocked full-gene distances independently of the study's models."""

from types import SimpleNamespace

import numpy as np
from scipy.spatial.distance import cdist

from src.evaluation.pop_fm.encoder.distances import (
    covariance_gram,
    gram_distances,
    wasserstein_matrix,
)
from src.evaluation.pop_fm.encoder.reference import compute_round, plans
from src.evaluation.pop_fm.metrics.pop_w2 import full_w2
from src.utils.config import load_config


def test_blocked_assignment_and_symmetry():
    rng = np.random.default_rng(1832)
    x = rng.normal(size=(5, 8, 16))
    y = rng.normal(size=x.shape)
    x[2, 0] = y[3, 0]
    for other in (x, y):
        got = wasserstein_matrix(x, other, block=3, symmetric=other is x)
        for i in range(5):
            exact = full_w2(np.repeat(x[i : i + 1], 5, axis=0), other)
            np.testing.assert_allclose(got[i], exact, atol=1e-12)


def test_covariance_without_gene_square_matrix():
    rng = np.random.default_rng(32)
    x = rng.normal(size=(6, 18, 10))
    x -= x.mean(1, keepdims=True)
    mask = np.arange(10) % 2 == 0
    dense = (x[:, :, mask].transpose(0, 2, 1) @ x[:, :, ~mask] / 18).reshape(6, -1)
    actual = gram_distances(covariance_gram(x, mask))
    np.testing.assert_allclose(actual, cdist(dense, dense), atol=1e-12)


def test_reference_round():
    cfg = load_config("configs/experiments/exp_079.yaml")
    cfg["cells"] = 16
    cfg["study"]["rounds"] = 1
    data = np.random.default_rng(21).random((128, 20), dtype=np.float32)
    entries = SimpleNamespace(
        validation={"a": np.arange(96, 112), "b": np.arange(112, 128)},
        draws={
            k: np.arange(i * 32, i * 32 + 32).reshape(2, 1, 16)
            for i, k in enumerate("ABC")
        },
    )
    line = SimpleNamespace(
        name=cfg["preprocess"]["datasets"][0]["name"], x=data, part=entries
    )
    from src.data.pop_fm.encoder_inputs import Line

    line = Line(line.name, line.part, line.x)
    ids = plans(line, 0, cfg)
    results = compute_round(line, ids, cfg, 0)
    assert results["sim_w2"].shape == (3, 3, 4, 4)
    assert results["valid_w2"].shape == (2, 2)
    assert results["statistics"].shape == (3, 3, 3, 3)
    assert results["checks"][:, 0].max() < 1e-12
    assert results["checks"][:, 3:].min() > 0
