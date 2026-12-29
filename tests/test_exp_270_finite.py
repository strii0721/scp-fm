import numpy as np

from src.evaluation.pop_fm.bias_270 import exact_pair
from src.evaluation.pop_fm.checks_270 import Encoder


def test_finite_population_correction():
    x = np.array([[0.0], [1.0]])
    linear = Encoder("mean", "mean")
    assert max(exact_pair(linear, x).values()) < 1e-12

    class Quadratic:
        @staticmethod
        def encode(x):
            return x.mean(axis=0) ** 2

    result = exact_pair(Quadratic(), x)
    np.testing.assert_allclose(result["iid"], 1 / 128, atol=1e-12)
    np.testing.assert_allclose(result["finite"], 1 / 255, atol=1e-12)
    assert result["duplication"] == 0
