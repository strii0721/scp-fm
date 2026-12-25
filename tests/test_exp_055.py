import numpy as np

from src.evaluation.block_sampling import summarize
from src.evaluation.pop_bootstrap import METRICS


def test_repeat_threshold_and_conjunction():
    samples = np.ones((10, len(METRICS)))
    samples[0, 0] = 2
    samples[1, 1] = 3
    samples[2, 0] = 0
    ref = np.ones((20, len(METRICS)))
    stats, n = summarize(samples, ref, np.ones(len(METRICS)))
    assert n == {"model": 8, "real": 20}
    np.testing.assert_allclose(stats["model"][:2], [0.9, 0.9])
    np.testing.assert_allclose(stats["average"][:2], [1.0, 1.2])
