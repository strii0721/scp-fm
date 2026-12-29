import numpy as np

from src.evaluation.pop_fm.zero_audit_270 import zero_diagnostic


def test_zero_diagnostic_is_invariant_to_permutation():
    x = np.array([[1.0, 0, 0], [0, 2.0, 0], [0, 0, 3.0]])
    y = x[[2, 0, 1]]
    y[1, 2] = 0.003
    a = zero_diagnostic(x, y, np.ones(3) / 3, [17, 43, 89])
    assert a["false_positive"] == 1 and a["small_positive"] == 1
    assert a["false_negative"] == 0 and a["zeros"] == 6
    np.testing.assert_allclose(a["unaltered"], 1 / 9)
    b = zero_diagnostic(x, x[[2, 0, 1]], np.ones(3) / 3, [17, 43, 89])
    np.testing.assert_allclose(
        np.asarray(b["replay"])[:, 0], np.asarray(a["replay"])[:, 1]
    )
