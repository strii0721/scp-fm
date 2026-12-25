import numpy as np
from src.data.state_replogle import condition_split


def test_holdout_only_in_target_cell_line():
    c = np.repeat(["a", "b", "c", "d"], 9)
    g = np.tile(["A", "A", "B", "B", "C", "C", "D", "D", "NT"], 4)
    fit, val, test, ctrl = condition_split(c, g, "a", {"B"}, "NT", 0.1, 6427)
    assert set(test) == {"a::B"} and set(ctrl) == {"a"}
    assert "a::A" in fit and len(val) == 3 and len(fit) == 12
    assert "b::B" in fit or "b::B" in val
    assert all("::NT" not in k for k in [*fit, *val, *test])
    np.testing.assert_array_equal(test["a::B"], [2, 3])
