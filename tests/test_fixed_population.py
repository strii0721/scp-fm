import numpy as np

from src.nn.pop_fm.beta.grouped.fit_interval import pc_basis
from src.nn.pop_fm.shared.projection import training_components


def test_streamed_covariance_retains_training_statistics():
    x = np.random.default_rng(143).random((140, 20), dtype="f4")
    groups = [x[:34], x[34:73], x[73:]]
    expected = pc_basis(x, groups, 78, "cpu")
    actual, lengths = training_components(x, groups, 78, "cpu", 13)
    for key in actual:
        np.testing.assert_allclose(
            abs(expected[key]), abs(actual[key]), atol=1e-6, rtol=1e-5
        )
    np.testing.assert_allclose(
        lengths,
        np.linalg.norm((x - expected["location"]) @ expected["loadings"], axis=1),
        atol=1e-6,
    )
