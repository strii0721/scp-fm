"""Control cross-series weighting and per-draw decomposition."""

import numpy as np
import pytest

from scripts.compare_pop_series import decomposition


def test_decomposition():
    full, centered = {}, {}
    for i, (a, b) in enumerate([(5, 3), (13, 5), (10, 8)]):
        key = ("B1", "1", "a" if i < 2 else "b", str(i), "0")
        full[key] = {"draw_hash": "x", "noise_hash": "z", "generated_holdout_sw2": a}
        centered[key] = {"draw_hash": "x", "noise_hash": "z", "pop_centered_sw2": b}
    overall = list(decomposition(full, centered, centered))[-1]
    assert overall["line"] == "overall"
    assert overall["projected_mean"] == pytest.approx(((4 + 12) / 2 + 6) / 2)
    assert overall["mean_share"] == pytest.approx((16 + 144 + 2 * 36) / (25 + 169 + 2 * 100))
    assert np.isclose(overall["mean_square"] + overall["centered_square"], overall["full_square"])
    full[key]["noise_hash"] = "other"
    with pytest.raises(ValueError, match="Different cells or noise"):
        list(decomposition(full, centered, centered))
