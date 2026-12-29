"""Bayesian recovery of two simultaneous, unlabelled changes in one group.

The standardized baseline noise has unit variance, W W' = I, and a change
has one of two Gaussian priors. The posterior is conditioned on a single
received vector. No training intervention or gene index is needed at readout.
"""

import numpy as np

from src.nn.pop_fm.beta.sparse import posterior


def support(u, gram, base, boost=1.0, pairs=True):
    """Return E[delta|W x] by integrating amplitude and summing supports of size <=2."""
    f = np.diag(gram)
    n = len(f)
    if (
        u.ndim != 2
        or u.shape[1] != n
        or base.shape != u.shape
        or gram.shape != (n, n)
        or boost <= 0
    ):
        raise ValueError("Invalid matched filter or prior")
    # The odds for a particular singleton vs zero coincide with the older
    # group-categorical model. Support weight for a pair is their product.
    p = np.asarray([1 / 12000, 1 / 4000]) * boost
    none = 1 - n * p.sum()
    if none <= 0:
        raise ValueError("Prior activation too large")
    mu = np.column_stack([-0.9 * base.clip(0), np.zeros_like(base)])
    var = np.column_stack([1 + (0.14 * base.clip(0)) ** 2, np.full_like(base, 36.0)])
    prior = np.repeat(np.log(p / none), n)
    a = 1 / var + np.tile(f, 2)
    b = mu / var + np.tile(u, (1, 2))
    m = b / a
    h = prior - 0.5 * (np.log(var * a) + mu**2 / var)
    l = h + 0.5 * m * b
    high = l.max(1).clip(0)
    if pairs:
        # Each unordered pair occurs twice, once with each active coordinate
        # in the first position. Equal gene indexes are mutually exclusive.
        c = np.tile(gram, (2, 2))
        inv = 1 / (a[:, :, None] * a[:, None, :] - c * c)
        means = (b[:, :, None] * a[:, None, :] - b[:, None, :] * c) * inv
        e = means * b[:, :, None]
        score = (
            h[:, :, None]
            + h[:, None, :]
            + 0.5
            * (np.log(inv * a[:, :, None] * a[:, None, :]) + e + e.transpose(0, 2, 1))
        )
        score[:, np.tile(np.eye(n, dtype=bool), (2, 2))] = -np.inf
        high = np.maximum(high, score.max((1, 2)))
    w = np.exp(l - high[:, None])
    z = np.exp(-high) + w.sum(1)
    est = m * w
    if pairs:
        joint = np.exp(score - high[:, None, None])
        z += 0.5 * joint.sum((1, 2))
        est += (means * joint).sum(2)
    return (est[:, :n] + est[:, n:]) / z[:, None]


def recover_pairs(y, w, expected, threshold=3.8, boost=1.0):
    """A deterministic screen avoids expanding all 8,064 pairs for quiet groups."""
    k, n = w.shape
    if not k:
        return np.zeros((*y.shape[:-1], n))
    if k == n:
        return y @ w
    a = y.reshape(-1, k).astype(float)
    v = expected.reshape(-1, n).astype(float)
    x = a @ w
    gate = np.max(abs(x), axis=1) >= threshold * np.sqrt(k / n)
    ix = np.flatnonzero(gate)
    answer = posterior(a, w, v, rate=boost / 12000, tail=boost / 4000)
    g = w.T @ w
    for t in range(0, len(ix), 16):
        r = ix[t : t + 16]
        d = support(x[r], g, v[r], boost)
        answer[r] = x[r] + d - d @ g
    return answer.reshape(*y.shape[:-1], n)
