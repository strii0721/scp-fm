"""Paired distances and diagnostic statistics. No model fits use these values."""

from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from src.evaluation.pop_fm.metrics.pop_w2 import _squared_distances, _w2
from src.review.epsilon.shared import hash_array, tag


def identity(names, test_ids, masks, valid_names, valid_ids):
    return tag(
        [
            names,
            hash_array(test_ids),
            hash_array(masks),
            valid_names,
            hash_array(valid_ids),
        ]
    )


def save_arrays(dest, **arrays):
    dest = Path(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(dest)


def wasserstein_matrix(a, b, block=4, symmetric=False):
    """Exact matching for 128 equally weighted cells. A diagonal block reuses costs."""
    n, cells, genes = a.shape
    if a.shape != b.shape or block < 1 or (symmetric and a is not b):
        raise ValueError("Expected paired batches; symmetric mode uses the same array")
    result = np.empty((n, n), dtype="f8")
    for i in range(0, n, block):
        lhs = a[i : i + block].reshape(-1, genes)
        for j in range(i if symmetric else 0, n, block):
            rhs = lhs if symmetric and i == j else b[j : j + block].reshape(-1, genes)
            d = _squared_distances(lhs, rhs).reshape(
                len(lhs) // cells, cells, len(rhs) // cells, cells
            )
            for u in range(d.shape[0]):
                for v in range(d.shape[2]):
                    if symmetric and i + u >= j + v:
                        continue
                    val = _w2(d[u, :, v, :])
                    result[i + u, j + v] = val
                    if symmetric:
                        result[j + v, i + u] = val
    if symmetric:
        np.fill_diagonal(result, 0.0)
    return result


def gram_distances(gram):
    d = np.diag(gram)
    return np.sqrt(np.maximum(d[:, None] + d[None, :] - 2 * gram, 0))


def covariance_gram(x, mask):
    """Inner products of cross-covariances via small cell Gram matrices.

    tr((A'B)'(C'D)) = sum((AC')*(BD')), for centered gene blocks.
    """
    k, n, g = x.shape
    flat = x.reshape(-1, g)
    a, b = flat[:, mask], flat[:, ~mask]
    s = (a @ a.T) * (b @ b.T)
    return s.reshape(k, n, k, n).sum(axis=(1, 3)) / (n * n)


def audit_simulation(pop, mask, levels):
    """Check design constraints in float64, return control distances and maximum errors."""
    # dimensions: task, side, level, cells, genes
    _, sides, k, n, g = pop.shape
    means = pop.mean(-2)
    err_mean = float(np.max(np.abs(means - means[:, :, :1])))
    if err_mean > 1e-10 or not np.isfinite(pop).all() or pop.min() < -1e-10:
        raise ArithmeticError("Invalid simulated expression or unequal gene means")
    # A permutation in the second gene set may not alter gene-wise marginals.
    marg = np.sort(pop[1].reshape(sides, k, n // 4, 4, g), axis=3)
    err_marg = float(np.max(np.abs(marg - marg[:, :1])))
    if err_marg > 1e-12:
        raise ArithmeticError("Changed a marginal in the covariance task")
    centered = pop - means[..., None, :]
    # Equality of every covariance entry via the Frobenius norm. Avoid G by G arrays.
    max_cov = 0.0
    for side in range(sides):
        flat = centered[2, side].reshape(k * n, g)
        grams = (flat @ flat.T).reshape(k, n, k, n)
        gram = np.einsum("abcd,abcd->ac", grams, grams) / (n * n)
        err = np.max(gram_distances(gram)) / max(1, np.sqrt(gram.max()))
        max_cov = max(max_cov, float(err))
    if max_cov > 1e-6:
        raise ArithmeticError("Covariance mismatch in shape task")
    var = (centered[0] ** 2).mean(-2)
    standardized = centered[0] / np.asarray(levels)[None, :, None, None]
    if np.max(np.abs(standardized - standardized[:, :1])) > 1e-10:
        raise ArithmeticError("Unequal standardized profiles in variance task")
    fourth = (centered[2] ** 4).mean(-2)
    cov = gram_distances(covariance_gram(centered[1].reshape(2 * k, n, g), mask))

    def direct(y):
        return cdist(y[0], y[1])

    def min_diff(y):
        return min(np.min(np.linalg.norm(np.diff(z, axis=0), axis=1)) for z in y)

    i, j = np.triu_indices(k, k=1)
    differences = [
        min_diff(var),
        min(cov[i, j].min(), cov[i + k, j + k].min()),
        min_diff(fourth),
    ]
    if min(differences) <= 0:
        raise ArithmeticError("A target statistic did not change")
    return (
        np.stack([direct(var), cov[:k, k:], direct(fourth)]),
        np.array([err_mean, err_marg, max_cov, *differences]),
    )
