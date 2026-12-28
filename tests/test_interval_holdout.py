import numpy as np
import pytest

from src.data.pop_fm.interval_holdout import partition


def test_controls_and_heldout_background():
    labels = np.array(
        ["control"] * 7 + ["a", "b", "c", "c", "other::c", "other::control"]
    )
    roles = np.array([0] * 8 + [1, 2, 2, 0, 0])
    spec = {"targets": [1, 1, 1], "reference": 2, "controls": 7, "control_seed": 42}
    t, v, d, c1, c2 = partition(labels, roles, np.array([3, 1]), spec)
    assert list(t) == ["a", "control"] and list(d) == ["c"] and list(v) == ["b"]
    assert len(c1) == len(c2) == 2 and len(t["control"]) == 3
    assert set(t["control"]) | set(c1) | set(c2) == set(range(7))
    np.testing.assert_array_equal(d["c"], [9, 10])
    with pytest.raises(ValueError, match="controls"):
        partition(labels, roles, np.array([3, 3]), spec)
    labels[8] = "c"
    with pytest.raises(ValueError, match="more than one"):
        partition(labels, roles, np.array([3, 1]), spec)
