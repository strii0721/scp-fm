import numpy as np
import pytest

from src.evaluation.fixed_reconstruction import summarize
from src.evaluation.pop_bootstrap import METRICS


def test_equal_line_weighting_and_completeness():
    parts = [
        [
            dict(
                target=str(i),
                arm="iid",
                round=r,
                seed=17,
                **dict.fromkeys(METRICS, float(n)),
            )
            for i in range(n)
            for r in range(2)
        ]
        for n in [2, 4, 9]
    ]
    out = summarize(parts, ["iid"], [17], 2, [2, 4, 9])
    np.testing.assert_allclose(out["iid"], 5.0)
    parts[0].append(parts[0][0])
    with pytest.raises(ValueError):
        summarize(parts, ["iid"], [17], 2, [2, 4, 9])
