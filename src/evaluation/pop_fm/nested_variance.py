"""Trace decompositions for two independent codes and two outputs per code."""

import numpy as np

names = [
    "within_code",
    "across_codes",
    "total",
    "real",
    "mean_bias2",
    "same_input",
    "other_input",
]


def components(real, pred):
    """Summaries in arbitrary matching Euclidean coordinates. Entries may be negative."""
    if real.ndim < 2 or len(real) != 2 or pred.shape != (2, 2, *real.shape[1:]):
        raise ValueError("Expected empirical pairs and two outputs at each code")
    x, y = real.reshape(2, -1).astype(float)
    (p, q), (r, s) = pred.reshape(2, 2, -1).astype(float)

    def norm(a):
        return np.sum(np.square(a))

    w = (norm(p - q) + norm(r - s)) / 4
    b = np.sum((p - r) * (q - s) + (p - s) * (q - r)) / 4
    v = (norm(p - r) + norm(p - s) + norm(q - r) + norm(q - s)) / 8
    if not np.isclose(w + b, v, rtol=1e-10, atol=1e-12):
        raise ArithmeticError("Inconsistent variance decomposition")
    bias = np.sum(((p + q) * 0.5 - x) * ((r + s) * 0.5 - y))
    same = sum(norm(u - t) for u, t in zip([p, q, r, s], [x, x, y, y], strict=True)) / 4
    other = (
        sum(norm(u - t) for u, t in zip([p, q, r, s], [y, y, x, x], strict=True)) / 4
    )
    true = norm(x - y) / 2
    # Cross-code decoding disturbances and empirical sampling cancel in expectation.
    if not np.isclose(bias + v + true, other, rtol=1.0e-9, atol=1.0e-9):
        # The prediction mean uses two members per input, so use the full cross
        # identity. A mismatch indicates non-Euclidean input or nonfinite data.
        raise ArithmeticError("Inconsistent cross-error decomposition")
    return np.array([w, b, v, true, bias, same, other])
