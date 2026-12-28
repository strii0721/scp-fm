import numpy as np

from src.evaluation.pop_fm.bootstrap.pop_bootstrap import METRICS
from src.evaluation.pop_fm.epsilon.block_accuracy import samples, summarize
from src.evaluation.pop_fm.reconstruction.pop_diagnosis import rng


def test_primary_and_secondary_sampling_streams():
    cfg = {"evaluation": {"seed": 348}}
    seeds = [17, 43, 89]
    a = samples(cfg, 9, 6, seeds, 1, 2, 3)
    assert a.shape == (22, 9)
    np.testing.assert_array_equal(a[0], np.arange(9))
    for k, s in enumerate(seeds):
        np.testing.assert_array_equal(
            a[k + 1], rng(cfg, 51, s, 1, 2, 3).integers(9, size=9)
        )
        np.testing.assert_array_equal(
            a[4 + 6 * k : 10 + 6 * k], rng(cfg, 55, s, 1, 2, 3).integers(9, size=(6, 9))
        )
    scores = np.zeros((9, len(METRICS)))
    _stats, counts = summarize(scores, scores, np.zeros(len(METRICS)))
    assert counts["model"] == counts["real"] == 9
