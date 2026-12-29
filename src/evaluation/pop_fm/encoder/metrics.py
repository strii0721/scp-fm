"""Query-level scores, validation-fitted stress and paired target bootstrap."""

import math
from itertools import combinations

import numpy as np

KEYS = ("R_v", "R_c", "R_4", "R_real", "C_v", "C_c", "C_4", "C_real")


def nearest(distances):
    """Nearest correct-label credit for each query. Rows and columns have aligned IDs."""

    def one(d):
        equal = d == d.min(axis=-1, keepdims=True)
        return equal.diagonal(axis1=-2, axis2=-1) / equal.sum(axis=-1)

    return (one(distances) + one(distances.swapaxes(-1, -2))) / 2


def order_counts(d, delta, *, repeat=False):
    """Exclude the matching candidate. Count exact ties before any averaging."""
    if d.shape != delta.shape or d.shape[-1] != d.shape[-2] or d.shape[-1] < 3:
        raise ValueError(
            "Need corresponding distance matrices and at least three labels"
        )
    n = d.shape[-1]
    total = np.zeros(d.shape[:-1], np.int64)
    hits = np.zeros_like(total, dtype=float)
    for q in range(n):
        # Query q and the two candidate labels are all different.
        j, k = np.array(list(combinations([i for i in range(n) if i != q], 2))).T
        ranks = d[..., q, j] - d[..., q, k]
        estimated = delta[..., q, j] - delta[..., q, k]
        valid = ranks != 0
        if repeat:
            valid &= estimated != 0
        agree = np.sign(ranks) == np.sign(estimated)
        total[..., q] = valid.sum(-1)
        hits[..., q] = ((agree + 0.5 * (estimated == 0)) * valid).sum(-1)
    return hits, total


def ordering(d, delta, *, simulation):
    h, n = order_counts(d, delta)
    hr, nr = order_counts(d.swapaxes(-1, -2), delta.swapaxes(-1, -2))
    h += hr
    n += nr
    k = d.shape[-1]
    possible = n.size * 2 * math.comb(k - 1, 2)
    if simulation:
        h, n = h.sum(-1), n.sum(-1)
    return fraction(h, n), int(possible - n.sum()), int((n == 0).sum())


def fraction(num, den):
    return np.divide(
        num, den, where=den > 0, out=np.full(num.shape, np.nan, dtype=float)
    )


def line_scores(ref, model):
    """One row per round and query condition. All models use identical expression pairs."""
    r = nearest(model["retrieval"]).mean(-1)
    r_real = nearest(model["real"])
    c, ties1, missing1 = ordering(ref["sim_w2"], model["ordering"], simulation=True)
    c_real, ties2, missing2 = ordering(ref["real_w2"], model["real"], simulation=False)
    scores = np.concatenate([r, r_real[..., None], c, c_real[..., None]], axis=-1)
    if np.any(np.isinf(scores)) or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Out of range scores")
    # The registered rule skips rounds with no non-tied comparison; never discard a target.
    if np.isnan(scores).all(axis=0).any():
        raise ValueError("No valid comparison for at least one condition")
    return scores, {
        "simulation_pairs_tied": ties1,
        "real_pairs_tied": ties2,
        "empty_simulation_rounds": missing1,
        "empty_real_rounds": missing2,
    }


def checks(ref):
    d = ref["real_w2"]
    h, n = order_counts(d, d.swapaxes(-1, -2), repeat=True)
    repeat = fraction(h, n)
    stats = nearest(ref["statistics"]).mean(-1)
    return np.concatenate([stats, repeat[..., None]], axis=-1)


def stress_terms(ref, model):
    """Means within a cell line, not a sum dominated by lines with many conditions."""
    vd = ref["valid_w2"]
    vi, vj = np.triu_indices(vd.shape[-1], 1)
    v, w = vd[:, vi, vj], model["validation"][:, vi, vj]
    td = ref["real_w2"]
    distinct = ~np.eye(td.shape[-1], dtype=bool)
    x, y = td[:, distinct], model["real"][:, distinct]
    return np.mean(v * w), np.mean(w * w), x, y


def stress(lines):
    numerator, denominator = np.mean([z[:2] for z in lines], axis=0)
    norm = np.mean([np.mean(x * x) for _, _, x, y in lines])
    if denominator == 0 or norm == 0:
        return {
            "scale": None,
            "stress": None,
            "issue": "zero validation codes" if denominator == 0 else "zero test W2",
        }
    scale = numerator / denominator
    error = np.mean([np.mean((x - scale * y) ** 2) for _, _, x, y in lines])
    return {"scale": float(scale), "stress": float(np.sqrt(error / norm))}


def aggregate(values, lines):
    return np.mean(
        [np.mean(values[lines == i], axis=0) for i in np.unique(lines)], axis=0
    )


def bootstrap(values, lines, targets, spec):
    """Fixed candidates, shared resampling of query targets across cell lines and models.

    values: [query condition, method, metric]. The last method is pseudobulk,
    not a structural control. Percentiles are empirical order statistics.
    """
    groups = np.unique(lines)
    names, index = np.unique(targets, return_inverse=True)
    total = spec["resamples"]
    rng = np.random.default_rng(spec["seed"])

    def contrasts(m):
        full = m[..., 0:1, :]
        return np.concatenate([full, full - m[..., 1:-1, :]], axis=-2)

    estimate = aggregate(values, lines)
    point = contrasts(estimate)
    lower_rank = math.ceil(total * spec["family_alpha"] / point.size)
    entries = np.empty((total, *point.shape), dtype=np.float64)
    for start in range(0, total, spec["chunk"]):
        b = min(total - start, spec["chunk"])
        weight = rng.multinomial(
            len(names), np.full(len(names), 1 / len(names)), size=b
        )[:, index]
        means = np.zeros((b, values.shape[1] * values.shape[2]))
        for group in groups:
            rows = lines == group
            w = weight[:, rows]
            count = w.sum(1, keepdims=True)
            if (count == 0).any():
                raise ArithmeticError(
                    "An entire cell line is missing from a bootstrap replicate"
                )
            means += w @ values[rows].reshape(rows.sum(), -1) / count
        entries[start : start + b] = contrasts(
            means.reshape(b, *values.shape[1:]) / len(groups)
        )
    lower = np.partition(entries, lower_rank - 1, axis=0)[lower_rank - 1]
    chances = np.array(
        [1 / 3, 1 / 3, 1 / 3, np.mean([1 / np.sum(lines == i) for i in groups])]
        + [0.5] * 4
    )
    threshold = np.zeros_like(lower)
    threshold[0] = chances
    return estimate, point, lower, threshold, lower_rank
