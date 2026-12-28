from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from src.data.pop_fm.pop_shared import SharedDraws
from src.evaluation.pop_fm.bootstrap.pop_bootstrap import (
    METRICS,
    line_average,
    reference_limits,
    score_line,
)
from src.evaluation.pop_fm.pop_fm_eval import METRIC_FIELDS, ReconstructionEvaluator


def test_reference_weighting_and_rank():
    first = np.arange(1000.0)
    second = np.arange(1000.0)[::-1] * 2
    # Unequal condition counts must not affect the line weights.
    means = []
    for c, values in [(1, first), (4, second)]:
        shape = (c, 2, 3, 1000, len(METRICS))
        data = np.broadcast_to(values[None, None, None, :, None], shape).copy()
        data[:, 1] += 2
        data[:, :, 0] += 3
        means.append(line_average(data, np.ones((c, 2, 5), dtype=bool)))
    rows, limits = reference_limits(means, 0.95)
    expected = (first + second) / 2 + 2
    np.testing.assert_array_equal(rows[:, 0], expected)
    np.testing.assert_array_equal(limits, np.full(len(METRICS), np.sort(expected)[949]))


def test_exclude_only_undefined_pairs():
    valid = np.array([[[True, True], [True, False]]])
    data = np.ones((1, 2, 2, 3, len(METRICS)))
    data[:, 1] = 3
    corr = METRICS.index("corr_rmse")
    data[:, 1, :, :, corr] = np.nan
    expected = np.full((3, len(METRICS)), 2.0)
    expected[:, corr] = 1
    np.testing.assert_array_equal(line_average(data, valid), expected)
    data[:, 0, :, :, corr] = np.nan
    with pytest.raises(ValueError, match="missing"):
        line_average(data, valid)


def test_match_direct_scores_and_order():
    rng = np.random.default_rng(11)
    matrix = rng.integers(0, 5, (15, 6)).astype(np.float32)
    ids = np.arange(12).reshape(1, 2, 6)
    pos = rng.integers(0, 6, (1, 2, 3, 7, 6), dtype=np.uint8)
    inputs = SharedDraws(("test",), (17, 43, 89), ids, pos, np.empty(0))
    stats = {
        "mmd_bandwidths": [1, 2, 4],
        "selected": np.array([2, 3, 4]),
        "mean": np.zeros(6),
        "components": np.eye(6),
        "directions": np.eye(6),
    }
    with ThreadPoolExecutor(max_workers=1) as pool:
        scores, valid = score_line(
            matrix, inputs, stats, pool, workers=1, device="cpu", batch_size=4
        )
    for r in [0, 1]:
        x = matrix[ids[0, r]]
        pred = x[pos[0, r].reshape(-1, 6)]
        y = np.broadcast_to(x, pred.shape)
        baseline = ReconstructionEvaluator.score(pred, y=y, stats=stats)
        expected = np.stack([baseline[METRIC_FIELDS[m][0]] for m in METRICS], axis=1)
        np.testing.assert_allclose(
            scores[0, r].reshape(expected.shape), expected, atol=1e-12
        )
        np.testing.assert_array_equal(
            valid[0, r], np.ptp(x[:, stats["selected"]], axis=0) > 0
        )
