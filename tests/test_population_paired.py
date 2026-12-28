import json

import numpy as np
import pytest

from src.cli.scp_fm.paired import Paired, identify


def test_nested_backgrounds():
    q = Paired(["A", "A", "A", "B", "B"], ["a", "a", "b", "a", "c"], 2000)
    np.testing.assert_allclose(q.weights[0], [0.125, 0.125, 0.25, 0.25, 0.25])
    assert (q.weights[:, 0] == q.weights[:, 1]).all()
    np.testing.assert_array_equal(q.weights[:, 0] > 0, q.weights[:, 3] > 0)
    a = q.compare(
        np.array([[2, 3], [4, 5], [6, 7], [8, 9], [10, 11]]), ["x", "y"], [("y", "x")]
    )
    np.testing.assert_allclose(a, 1.0)
    assert q.summarize([2, 4, 6, 8, 10])[0] == 6.75


def test_unique_vocabulary(tmp_path):
    p = tmp_path / "lock"
    p.write_text(json.dumps({"i": {"aliases": ["a", "b"], "role": "validation"}}))
    np.testing.assert_array_equal(identify(p, ["b"], "validation"), ["i"])
    with pytest.raises(ValueError):
        identify(p, ["a", "b"], "validation")
    with pytest.raises(ValueError):
        identify(p, ["a"], "test")
