"""Shared test draws from all eligible cells of one held-out condition."""

import numpy as np


def draw_pairs(rows, cells, rounds, *, seed, fold, line, condition):
    """Return row indices [query/candidate, round, cell] in permutation order.

    Fold, cell line and condition are zero-based. The test seed is independent
    of the training seed. Both evaluations use the same prefixes of these draws.
    """
    rows = np.asarray(rows)
    if rows.ndim != 1 or rows.dtype.kind not in "iu":
        raise ValueError("Expected one-dimensional integer row indices")
    ordered = np.sort(rows.astype(np.int64, copy=False))
    if np.any(ordered < 0) or np.any(ordered[1:] == ordered[:-1]):
        raise ValueError("Expected distinct nonnegative int64 row indices")

    stream = (seed, fold, line, condition)
    for value in (*stream, cells, rounds):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 0
        ):
            raise ValueError("Expected nonnegative integer sizes and stream indices")
    cells, rounds = int(cells), int(rounds)
    if cells == 0 or rounds == 0 or len(ordered) < 2 * cells:
        raise ValueError(
            "Need positive sizes and enough cells for two disjoint samples"
        )

    result = np.empty((2, rounds, cells), dtype=np.int64)
    for r in range(rounds):
        rng = np.random.default_rng([*stream, r])
        result[:, r] = rng.permutation(ordered)[: 2 * cells].reshape(2, cells)
    return result
