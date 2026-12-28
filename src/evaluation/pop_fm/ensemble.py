"""Finite-ensemble proper scores for stochastic population summaries."""

import numpy as np


def crps(samples, target):
    """Fair CRPS with independent ensemble members. Axis 0 indexes draws."""
    n = len(samples)
    if (
        n < 2
        or samples.shape[1:] != target.shape
        or not np.isfinite(samples).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("Expected >=2 finite draws and one matching observation")
    x = np.sort(samples.astype(float), axis=0)
    weight = (2 * np.arange(n) + 1 - n) / (n * (n - 1))
    return abs(x - target).mean(0) - np.tensordot(weight, x, axes=(0, 0))


def energy(samples, target):
    """Euclidean energy score. No independent-observation term is subtracted."""
    n = len(samples)
    if (
        n < 2
        or samples.shape[1:] != target.shape
        or not np.isfinite(samples).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("Expected >=2 finite draws and one matching observation")
    x = samples.astype(float).reshape(n, -1)
    y = x - target.ravel()
    s = np.linalg.norm(y, axis=1).mean()
    i, j = np.triu_indices(n, 1)
    return s - 0.5 * np.linalg.norm(x[i] - x[j], axis=1).mean()


paired_labels = [
    "mean_energy",
    "mean_crps",
    "zero_crps",
    "variance_crps",
    "corr_energy",
    "props_energy",
    "local_energy",
    "detected_energy",
    "projected_energy",
    "centered_energy",
    "mean_bias2",
    "lo_crps",
    "second_crps",
    "third_crps",
    "hi_crps",
    "lo_scatter",
    "second_scatter",
    "third_scatter",
    "hi_scatter",
    "lo_real",
    "second_real",
    "third_real",
    "hi_real",
]


def paired_statistic(a, b, c, d, groups):
    """Two forecast draws and two independent observed populations, sorted in projection space."""

    def distance(x, y, u, v, fn):
        return 0.25 * (fn(x - u) + fn(x - v) + fn(y - u) + fn(y - v)) - 0.5 * fn(x - y)

    rows = (a, b, c, d)
    joint = lambda k: distance(*(r[k] for r in rows), np.linalg.norm)
    marginal = lambda k: distance(*(r[k] for r in rows), np.abs)
    proj = [r["proj"] for r in rows]
    norm = lambda x: np.sqrt(np.mean(x * x))
    cr = marginal("mean")
    x, y, u, v = [r["mean"] for r in rows]
    vec = np.r_[
        joint("mean"),
        cr.mean(),
        marginal("zero").mean(),
        marginal("var").mean(),
        joint("corr"),
        joint("props"),
        joint("local"),
        joint("detected"),
        distance(*proj, norm),
        distance(*(r - r.mean(0) for r in proj), norm),
        np.dot(x - u, y - v),
        [cr[j].mean() for j in groups],
        [0.5 * np.square(x[j] - y[j]).sum() for j in groups],
        [0.5 * np.square(u[j] - v[j]).sum() for j in groups],
    ]
    if vec.shape != (len(paired_labels),) or not np.isfinite(vec).all():
        raise ArithmeticError("Invalid scores for two population draws")
    return vec
