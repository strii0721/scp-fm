"""Resampling used by the grouped and spectral population models."""

import numpy as np


def systematic(p, n, gen):
    """Use one random shift and random output order; handle empty groups."""
    c = np.cumsum(p, dtype=np.float64)
    if n < 1 or np.any(p < 0) or not np.isfinite(c[-1]) or c[-1] <= 0:
        raise ValueError("Invalid population")
    return np.searchsorted(
        c / c[-1], (gen.permutation(n) + gen.random()) / n, side="right"
    ).clip(max=len(p) - 1)
