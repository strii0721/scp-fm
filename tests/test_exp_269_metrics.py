import numpy as np
import pytest
import torch

from src.cli.pop_fm.score_269 import METRICS, reference, score, summarize
from src.data.pop_fm.observed import draw_groups


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
def test_same_metrics_and_bound(device):
    rng = np.random.default_rng(58)
    x = rng.poisson(2, (16, 120)).astype("f")
    x[:, 1] = 0
    d = rng.normal(size=(8, 17))
    s = {
        "selected": np.arange(21),
        "directions": d / np.linalg.norm(d, axis=0),
        "components": rng.normal(size=(8, 120)).astype("f") / 11,
        "mean": x.mean(0),
        "mmd_bandwidths": [8.0, 16.0, 32.0],
    }
    idx = rng.integers(len(x), size=(9, len(x)))
    a = reference(x, idx, s, device)
    b = score(x, x[idx], s)
    np.testing.assert_allclose(a, b[:, :-1], rtol=1e-7, atol=1e-8)
    np.testing.assert_array_equal(b[:, -1], 0.0)
    y = score(x, x[idx] + 1, s)
    assert np.all(y[:, -1] <= y[:, METRICS.index("w2")] + 1e-8)
    assert np.all(y[:, -1] > 0.0)


def test_independent_sampling_and_rounds():
    names = np.repeat(["a", "b", "c"], [255, 127, 800])
    idx = draw_groups(names, "rpe1", "test", 26900)
    assert list(idx) == ["a", "c"] and len(idx["a"]) == 255 and len(idx["c"]) == 256
    assert len(np.unique(np.concatenate(list(idx.values())))) == 511
    a = np.zeros((3, 4, len(METRICS) + 1))
    a[:, 0, 1] = 8
    v = summarize(a, np.ones(len(METRICS)))
    assert v["count"] == 8 and v["joint"] == 3
