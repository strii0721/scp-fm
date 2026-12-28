import numpy as np
import pytest
import torch

from src.evaluation.pop_fm.bootstrap.pop_bootstrap_gpu import bootstrap_gpu
from src.evaluation.pop_fm.pop_fm_eval import METRIC_FIELDS, ReconstructionEvaluator

METRICS = ("sw2", "centered_sw2", "variance_mae", "zero_mae", "corr_rmse")


def sample_case():
    # Gene 2 is constant only in draws that omit cell 3. Gene 3 is constant
    # in the reference. Gene 4 is outside the selected set but affects marginals.
    x = np.array(
        [[0, 0, 0, 1, 2], [1, 2, 0, 1, 0], [2, 4, 0, 1, 0], [3, 6, 1, 1, 8]],
        dtype=np.float32,
    )
    positions = np.array(
        [[0, 0, 1, 2], [1, 1, 1, 1], [3, 2, 1, 0], [0, 3, 0, 3], [0, 0, 1, 2]],
        dtype=np.uint8,
    )
    stats = {
        "selected": np.array([2, 0, 3, 1]),
        "mean": x.mean(0),
        "components": np.eye(3, 5, dtype=np.float32),
        "directions": np.array([[1, 0, 0.6], [0, 1, 0], [0, 0, 0.8]]),
    }
    return x, positions, stats


def check_against_direct(x, positions, stats, device, batch_size):
    actual = bootstrap_gpu(x, positions, stats, device=device, batch_size=batch_size)
    expected = ReconstructionEvaluator.score(
        x[positions],
        y=np.broadcast_to(x, (len(positions), *x.shape)),
        stats=stats,
        metrics=METRICS,
    )
    assert set(actual) == set(METRICS)
    for name in METRICS:
        assert actual[name].dtype == np.float64
        assert actual[name].shape == (len(positions),)
        np.testing.assert_allclose(
            actual[name],
            expected[METRIC_FIELDS[name][0]],
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
            err_msg=name,
        )
    return actual


@pytest.mark.parametrize("batch_size", [1, 3, 8])
def test_bootstrap_repeated_cells(batch_size):
    actual = check_against_direct(*sample_case(), "cpu", batch_size)
    assert actual["corr_rmse"][1] > 0
    for values in actual.values():
        assert values[2] == pytest.approx(0)
        assert values[0] == pytest.approx(values[-1])


@pytest.mark.parametrize("constant", [False, True])
def test_bootstrap_no_eligible_pairs(constant):
    x, positions, stats = sample_case()
    stats["selected"] = np.array([0, 3])
    if constant:
        x.fill(1)
    actual = check_against_direct(x, positions, stats, "cpu", 2)
    assert np.isnan(actual["corr_rmse"]).all()


@pytest.mark.parametrize(
    "positions", [[[-1, 0, 0, 0]], [[0, 1, 2, 4]], [[0, 1]], [[0.5] * 4]]
)
def test_bootstrap_rejects_invalid_positions(positions):
    x, _, stats = sample_case()
    with pytest.raises(ValueError, match="positions"):
        bootstrap_gpu(x, np.array(positions), stats, device="cpu", batch_size=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_bootstrap_cuda():
    rng = np.random.default_rng(13)
    x = np.log1p(rng.poisson(0.5, (128, 6836)).astype(np.float32))
    positions = rng.integers(0, len(x), (5, len(x)), dtype=np.uint8)
    positions[0].fill(12)
    stats = {
        "selected": rng.choice(x.shape[1], size=200, replace=False),
        "mean": x.mean(0),
        "components": np.eye(50, x.shape[1], dtype=np.float32),
        "directions": rng.normal(size=(50, 128)),
    }
    check_against_direct(x, positions, stats, "cuda", 3)
