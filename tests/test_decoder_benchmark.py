import numpy as np
import pytest
import torch

from src.evaluation.pop_fm.reconstruction.decoder_benchmark import (
    aggregate,
    corr_rmse,
    task_metrics,
)
from src.evaluation.pop_fm.reconstruction.pop_diagnosis import Sample


def test_identity_and_empty_generator():
    rng = np.random.default_rng(57)
    c = rng.random((100, 10), dtype=np.float32)
    x = rng.random((100, 10), dtype=np.float32)
    x[:, 0] += 1
    x[:, 1] = c[:, 1] = 0
    sample = Sample.from_cells(x, "cpu")
    ref = Sample.from_cells(c, "cpu")
    hv = np.arange(10)
    stats, _ = task_metrics(
        x, x, sample, sample, ref, hv, np.zeros((2, 10)), 0.05, "cpu"
    )
    assert (
        stats["ov100"] == stats["sig100"] == 1 and stats["corr"] == stats["zero"] == 0
    )
    assert stats["both_zero"] == 0
    corr = np.corrcoef(x[:, [0, *range(2, 10)]].T)
    expected = np.sqrt(np.mean(corr[np.triu_indices(len(corr), k=1)] ** 2))
    assert corr_rmse(x, np.zeros_like(x), hv, torch.device("cpu")) == pytest.approx(
        expected
    )


def test_ratio_after_condition_pooling():
    values = {
        k: np.array([[4.0, 8.0]])
        for k in (
            "K",
            "control_zero",
            "zero",
            "mu",
            "variance",
            "corr",
            "ov100",
            "sig100",
            "both_zero",
            "r_delta",
        )
    }
    values.update(ref_mu=np.array([[1.0, 2.0]]), ref_variance=np.array([[3.0, 9.0]]))
    a = aggregate(values, np.array([[0.5, 0.5], [1.0, 0.0]]))
    assert a["variance"][0, 0] == pytest.approx(1.0)
    assert a["mu"][0, 0] == 2
    assert a["K"][0, 0] == 6
