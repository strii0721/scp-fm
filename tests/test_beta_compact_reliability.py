import numpy as np
import pytest

from src.nn.pop_fm.beta.compact.reliability import Reliability


def test_response_and_noise(tmp_path):
    x = np.ones((9, 5, 2))
    x[:, :, 0] = np.arange(9)[:, None]
    x[:, 1:, 1] = np.arange(4)
    r = Reliability.fit(x)
    r.save(tmp_path / "r.npz")
    r = Reliability.load(tmp_path / "r.npz")
    np.testing.assert_allclose(r.ratio, [1, 0])
    y = x[:, 3]
    np.testing.assert_allclose(r.blend(y, "adaptive", 1.0), y)
    np.testing.assert_allclose(r.blend(y, "adaptive", 0.0), x[:, 0])
    np.testing.assert_allclose(r.blend(y, "fixed", 0.5), y * 0.5)
    np.testing.assert_array_equal(
        r.prefix(1).blend(y[:, :1], "shared", 0.0), np.full((9, 1), 4.0)
    )
    with pytest.raises(ValueError):
        r.blend(y, "fixed", 1.1)
    with pytest.raises(ValueError):
        Reliability.fit(x[:, :1])
