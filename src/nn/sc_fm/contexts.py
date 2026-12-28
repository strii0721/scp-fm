"""Condition kernel mixtures from controls and nonoverlapping response landmarks."""

import numpy as np

from src.nn.sc_fm.nu_condition import partitions, rows

groups = ("residual", "location", "depth", "covariance", "shape")
features = ("profile", "h1", "cross", "abundance", "shape", "ensemble", "joint")
grid = [("none", "linear", 1.0, 0.0)] + [
    (k, l, r, f)
    for k in features
    for l in ["linear", "rbf"]
    for r in [0.3, 3.0, 10.0]
    for f in [0.5, 1.0]
]


def blocks(m):
    return np.split(
        np.arange(m.width), [m.chart.start, m.chart.j, m.chart.j + 1, m.chart.main]
    )


def descriptors(bank, idx, landmarks):
    a = bank["profiles"][landmarks][:, idx].T.astype(float)
    h = rows(bank["h1"][idx])
    cross = rows(np.hstack([h, *[rows(v[idx]) for v in bank["other"]]]))
    par = rows(bank["abundance"][idx])
    s = rows(bank["shape"][idx])
    p = rows(a - a.mean(1, keepdims=True))
    return {
        "profile": p,
        "h1": h,
        "cross": cross,
        "abundance": par,
        "shape": s,
        "ensemble": rows(np.hstack([cross, p, s, par])),
        "joint": rows(np.hstack([p, cross])),
    }


def estimator(bank, train, query, weights, choices=grid):
    """Return one coefficient vector per specification and per query."""
    genes = bank["idx"]
    center = np.zeros(len(genes), float)
    center[train] = weights[train] / weights[train].sum()
    w = np.broadcast_to(center, (len(choices), len(query), len(genes))).copy()
    parts = list(partitions(len(train), "profile"))
    for split, held in parts:
        sup = train[split]
        lm = train[held]
        assert not set(lm) & set(sup)
        if set(genes[lm]) & set(query):
            raise ValueError("Query leakage in response descriptor")
        x = descriptors(bank, np.r_[genes[sup], query], lm)
        n = len(sup)
        saved = {}
        for j, (key, kernel, ridge, gain) in enumerate(choices):
            if key == "none":
                continue
            name = (key, kernel, ridge)
            if name not in saved:
                K = x[key] @ x[key][:n].T
                if kernel == "rbf":
                    K = np.exp(2 * (K - 1))
                alpha = np.linalg.solve(K[:n] + np.eye(n) * ridge, K[n:].T).T
                saved[name] = alpha
            v = saved[name] * gain / len(parts)
            w[j][:, sup] += v
            # Match the original centered response dictionary.
            w[j][:, train] -= v.sum(1, keepdims=True) / len(train)
    np.testing.assert_allclose(w.sum(-1), 1.0, atol=1.0e-9)
    return w


def errors(w, truth, parts):
    eye = np.eye(len(truth))
    result = []
    for ix in parts:
        t = truth[:, ix].astype(float)
        gram = t @ t.T
        err = w - eye
        residual = (err @ gram * err).sum(-1)
        result.append(residual)
    return np.stack(result, axis=-1)


def crossfit(bank, w, truth, parts):
    o = []
    for seed in [13501, 13502]:
        ids = np.random.default_rng(seed).permutation(len(truth))
        r = np.zeros((len(grid), len(truth), len(truth)))
        for val in np.array_split(ids, 5):
            train = np.setdiff1d(ids, val)
            z = estimator(bank, train, bank["idx"][val], w)
            assert not np.any(z[:, :, val])
            r[:, val, :] = z
        o.append(r)
    loss = np.stack([errors(a, truth, parts) for a in o])
    avg = loss.mean((0, 2))
    rel = avg / avg[0]
    return (
        int(np.argmin(rel.mean(-1))),
        np.argmin(rel, axis=0).tolist(),
        np.stack(o),
        loss,
        rel,
    )


def combine(coeff, truth, parts, ids):
    if isinstance(ids, (int, np.integer)):
        ids = [int(ids)] * len(parts)
    y = np.zeros((len(coeff[0]), len(truth[0])))
    for key, k in zip(parts, ids, strict=True):
        y[:, key] = coeff[k] @ truth[:, key]
    return y
