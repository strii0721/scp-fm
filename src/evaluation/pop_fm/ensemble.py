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
