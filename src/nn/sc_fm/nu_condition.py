"""Cross-fitted descriptors made solely from training controls and training interventions."""

import numpy as np


def rows(x):
    x = np.asarray(x, dtype=float)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)


def gram(x, y, kind):
    v = rows(x) @ rows(y).T
    if kind == "linear":
        return v
    if kind == "poly":
        return (v + v * v) * 0.5
    if kind == "rbf":
        return np.exp(2 * (v - 1))
    raise ValueError(kind)


def partitions(n, style):
    if style == "control":
        yield np.arange(n), np.empty(0, dtype=int)
        return
    for seed in [10001, 10002]:
        ids = np.random.default_rng(seed).permutation(n)
        for landmark in np.array_split(ids, 3):
            fit = np.setdiff1d(ids, landmark)
            assert not set(landmark) & set(fit)
            yield fit, landmark


def features(control, profiles, query, landmarks, style):
    parts = []
    if style in ["control", "both"]:
        parts.append(rows(control[query]))
    if style in ["both", "profile"]:
        z = profiles[landmarks][:, query].T.astype(float)
        parts.append(rows(z - z.mean(1, keepdims=True)))
    return np.hstack(parts)


def predict(control, profiles, idx, y, query, style, kind, ridge):
    results = []
    for a, b in partitions(len(idx), style):
        train = features(control, profiles, idx[a], b, style)
        test = features(control, profiles, query, b, style)
        k = gram(train, train, kind)
        w = np.linalg.solve(k + ridge * np.eye(len(a)), y[a])
        results.append(gram(test, train, kind) @ w)
    return np.mean(results, axis=0)
