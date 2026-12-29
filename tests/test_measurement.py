import numpy as np

from src.nn.pop_fm.beta.imputation.integers import support_limit


def test_exact_single_count_budget():
    rng = np.random.default_rng(92)
    n, g = 128, 50
    ld = rng.integers(1000, 90000, n)
    order = rng.random((n, g)).argsort(0)
    m = rng.uniform(0, 0.4, g)
    p = rng.uniform(0.5, 1.0, g)
    k, limit = support_limit(m, p, ld, order)
    value = np.log1p(1e4 / ld)
    assert (limit <= k).all() and (limit < k).any()
    for j in range(g):
        s = order[::-1, j]
        total = m[j] * n + np.median(value) / 2
        assert value[s[: limit[j]]].sum() <= total
        assert k[j] == limit[j] or value[s[: limit[j] + 1]].sum() > total
