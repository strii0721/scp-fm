"""Uniform count-counterexample bounds and independent finite checks."""

import json
from itertools import combinations, permutations, product
from math import exp, lgamma, log, sqrt
from pathlib import Path

import numpy as np

out = Path("../scp-fm/outputs/exp_187")


def rate(rho):
    if not 0 < rho < 0.25:
        raise ValueError("Need a radius below 1/4")
    q = 0.5 - sqrt(0.25 - rho)
    return (log(2) + q * log(q) + (1 - q) * log(1 - q)) / log(2)


def upper(n):
    return (1 - 1 / n) ** n * n / (2 * (n - 1))


def compute(n=128, g=18080, rho=0.1935):
    m = n * g
    log_cases = n * (lgamma(g + 1) - 2 * lgamma(g // 2 + 1))
    ball = m * (1 - rate(rho)) * log(2.0)
    prior = log_cases - ball - lgamma(n + 1) - log(300)
    delta = rho - upper(n)
    if not delta > 0:
        raise ValueError("Upper tail radius must exceed mean bound")
    log_bad = -2 * 300 * n * delta * delta
    # Failure of the 950th order statistic requires at least 51 failures.
    replicates = lgamma(1001) - lgamma(52) - lgamma(950) + 51 * log_bad
    return dict(
        g=g,
        n=n,
        rho=rho,
        rate=rate(rho),
        bootstrap_mean=upper(n),
        single_prob=exp(log_bad),
        log_replicates=replicates,
        exact_bits=(log_cases - lgamma(n + 1)) / log(2),
        max_bits=prior / log(2),
        log_union={
            str(k): 32 * k * log(2) - prior
            for k in [3398, 5158, 5670, 6886, 8230, 10790, 12000, 16896]
        },
        dimensions={str(k): int(prior / log(2) / k) for k in [8, 12, 16, 24, 32]},
    )


def tiny():
    n = g = 4
    cells = np.eye(g, dtype=int)[np.array(list(combinations(range(g), g // 2)))].sum(1)
    rows = np.array(list(product(range(n), repeat=n)))
    fits = np.array(list(permutations(range(n))))
    worst = 0.0
    for ix in product(range(len(cells)), repeat=n):
        a = cells[list(ix)]
        d = np.mean(a[:, None, :] != a[None, :, :], axis=-1)
        cost = d[fits[:, None, :], rows[None, :, :]].mean(-1).min(0)
        worst = max(worst, cost.mean())
    assert worst <= upper(n) + 1e-14
    z = np.array(list(product([0.0, 1.0], repeat=8)))
    rng = np.random.default_rng(187)
    slack = []
    for center in np.vstack([rng.uniform(-0.1, 1.1, (128, 8)), z]):
        x = np.mean((z - center) ** 2, 1)
        for q in (0.08, 0.13, 0.1935, 0.23):
            k = (x <= q).sum()
            assert k <= 2 ** (8 * (1 - rate(q))) + 1.0e-8
            slack.append(k / 2 ** (8 * (1 - rate(q))))
    return dict(
        n=n,
        g=g,
        groups=len(cells) ** n,
        draws=len(rows),
        bound=upper(n),
        worst=worst,
        max_ball_fraction=max(slack),
    )


def simulate():
    rng = np.random.default_rng(18700)
    n, g = 128, 18080
    q = []
    for _ in range(300):
        x = np.zeros((n, g), dtype="f")
        mask = np.argpartition(rng.random((n, g)), g // 2, axis=1)[:, : g // 2]
        x[np.arange(n)[:, None], mask] = 1
        d = 1.0 - (2.0 / g) * (x @ x.T).astype(float)
        ids = rng.integers(n, size=(1000, n))
        row = np.arange(1000)[:, None] * n
        occ = np.bincount((ids + row).ravel(), minlength=1000 * n).reshape(1000, n)
        a, b = np.nonzero(occ == 0)
        c = np.repeat(np.tile(np.arange(n), 1000), np.maximum(occ - 1, 0).ravel())
        perm = np.argsort(a + rng.random(len(a)))
        np.testing.assert_array_equal(a[perm], a)
        cost = np.bincount(a, d[b, c[perm]], minlength=1000) / n
        q.append(cost)
    q = np.stack(q)
    v = np.sqrt(q).mean(0)
    return q, dict(
        rms_mean=float(np.sqrt(q.mean())),
        squared_w2_mean=float(q.mean(0).mean()),
        max_mean_square=float(q.mean(0).max()),
        ordered=float(np.sort(v)[949]),
        averaged=float(v.mean()),
    )


if __name__ == "__main__":
    out.mkdir(exist_ok=True, parents=True)
    bounds = compute()
    check = tiny()
    a, b = simulate()
    doc = dict(bounds=bounds, tiny=check, simulation=b)
    print(json.dumps(doc, indent=2))
    np.save(out / "coupling.npy", a)
    (out / "report.json").write_text(json.dumps(doc, indent=2))
