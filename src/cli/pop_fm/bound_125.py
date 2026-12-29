"""Audit finite-alphabet feasibility on balanced random binary counts.

No fitted H1 model, test observations, learned signal model or biological
regularity is assumed here. All logs used in probability bounds are natural.
"""

import json
from math import comb, lgamma, log, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def bound(width, n=128, g=18080, groups=300, rho=0.21, delta=0.54, epsilon=0.02):
    if g % 2 or not 0 < rho < 0.25:
        raise ValueError("Unexpected binary family")
    logbalance = log(comb(g, g // 2)) - g * log(2)
    mass = n * g
    possible = 32 * width * log(2) + lgamma(n + 1)
    lower = log(groups) + possible - n * logbalance - 0.5 * mass * (1 - 4 * rho)
    mismatch = log(groups * comb(n, 2)) - 2 * g * (delta - 0.5) ** 2 - logbalance
    duplicates = (1 - 1 / n) ** n
    upper = delta * (duplicates + epsilon)
    logfail = -groups * n * epsilon**2 / 2
    replicate = log(comb(1000, 51)) + 51 * logfail
    return dict(
        width=width,
        log_probability_small_error=lower,
        log_probability_distant_pair=mismatch,
        log_probability_bad_percentile=replicate,
        normalized_upper=upper,
        normalized_lower=rho,
        w2_upper=sqrt(upper * g) * np.log1p(20000 / g),
        w2_lower=sqrt(rho * g) * np.log1p(20000 / g),
        extreme_log_probability=max(lower, mismatch, replicate) + log(3),
    )


def trial(seed, n=128, g=18080):
    # For the numerical illustration only, match X to a bootstrap and to an
    # independently drawn group using the exact assignment in Hamming distance.
    rng = np.random.default_rng(seed)
    x = np.zeros((n * 2, g), dtype="f")
    for a in x:
        a[rng.choice(g, g // 2, replace=False)] = 1
    A, B = np.split(x, 2)
    ids = rng.integers(n, size=n)
    unique = np.unique(ids)

    def distance(q):
        i, j = linear_sum_assignment(q)
        return q[i, j].mean()

    cost = 1 - 2 * (A @ A.T) / g
    return [
        distance(cost[ids]),
        1 - len(unique) / n,
        cost.max(),
        distance(1 - 2 * (B @ A.T) / g),
    ]


def main():
    path = Path("../scp-fm/outputs/exp_125")
    path.mkdir(exist_ok=True, parents=True)
    rows = [bound(d) for d in [3940, 4708, 5476, 5860, 6886]]
    assert all(
        v["normalized_upper"] < v["normalized_lower"]
        and v["extreme_log_probability"] < -20
        for v in rows
    )
    draws = np.array([trial([12520, i]) for i in range(80)])
    results = dict(
        bound=rows,
        columns=["bootstrap", "unmatched", "max_pair", "independent"],
        mean=draws.mean(0).tolist(),
        maximum=draws.max(0).tolist(),
    )
    (path / "bound.json").write_text(json.dumps(results, indent=2))
    np.save(path / "balanced.npy", draws)
    print(rows[-1], results["mean"], results["maximum"])


if __name__ == "__main__":
    main()
