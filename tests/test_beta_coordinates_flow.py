import numpy as np
import pytest

from src.nn.scp_fm.phi import matrix_path


def test_gaussian_operator():
    rng = np.random.default_rng(11)
    c = rng.normal(size=(2, 6, 8))
    a, b = c @ c.transpose(0, 2, 1) + np.eye(6)
    for k, pair in [
        ("ot", (a, b)),
        ("pooled", (0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b)),
        ("flow", (a, b)),
    ]:
        path = matrix_path(a, b, k, 128)
        np.testing.assert_allclose(path[0], np.eye(6))
        assert np.all(np.linalg.det(path) > 0)
        end = path[-1]
        x, y = pair
        np.testing.assert_allclose(
            end.T @ x @ end, y, atol=0.002 if k != "ot" else 1e-12
        )
    np.testing.assert_allclose(matrix_path(a, b, "translation", 2)[-1], np.eye(6))
    assert not matrix_path(a, b, "mean", 2)[-1].any()
    with pytest.raises(ValueError):
        matrix_path(a, b, "unknown", 2)
