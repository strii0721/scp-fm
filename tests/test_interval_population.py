import numpy as np
import torch

from src.evaluation.pop_fm.reconstruction.interval_population import (
    metrics,
    sw_centered,
)
from src.evaluation.pop_fm.reconstruction.pop_diagnosis import Sample, moments
from src.nn.pop_fm.beta.grouped.fit_interval import pc_basis


def test_basis_and_centered_distance():
    x = np.random.default_rng(17).normal(size=(105, 10)).astype(np.float32)
    basis = pc_basis(x, [x[:20], x[20:]], 21, "cpu")
    v = basis["loadings"]
    assert v.shape == (10, 5)
    within = (np.cov(x[:20].T) * 19 + np.cov(x[20:].T) * 84) / 105
    var = np.diag(within)
    np.testing.assert_allclose(
        (v**2) @ basis["variance"] + basis["residual"], var, atol=1e-5
    )
    assert sw_centered(x, x[::-1].copy() + 1, torch.tensor(v)) < 1.0e-6


def test_no_de_and_ranked_comparison():
    x = np.random.default_rng(22).random((63, 10), dtype=np.float32)
    control = Sample.from_cells(x, "cpu")
    proj = torch.eye(x.shape[1])
    m, ids = metrics(
        x, x, moments(x), control, np.arange(10), np.zeros((2, 10)), 0.05, "cpu", proj
    )
    assert not len(ids) and m["ov100"] == 0 and m["sig100"] is None
    y = x + 2.0
    m, ids = metrics(
        y, y, moments(y), control, np.arange(10), np.zeros((2, 10)), 0.05, "cpu", proj
    )
    assert len(ids) == 10 and m["sw"] == 0 and m["both_zero"] == 0
