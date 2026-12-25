"""Separate reconstruction and resampling contributions to a DE overlap difference."""

import numpy as np

from src.cli.aligned_reconstruction import mean_contrast


def summarize(table, draws):
    result = {k: np.mean([row[k] for row in table]) for k in ["d32", "aligned", "real"]}
    for name, left, right in [
        ("restoration", "d32", "aligned"),
        ("sampling", "aligned", "real"),
        ("total", "d32", "real"),
    ]:
        result.update(
            {
                f"{name}_{k}": v
                for k, v in mean_contrast(table, left, right, draws).items()
            }
        )
    np.testing.assert_allclose(
        result["restoration_delta"] + result["sampling_delta"],
        result["total_delta"],
        atol=1.0e-14,
    )
    return [result]
