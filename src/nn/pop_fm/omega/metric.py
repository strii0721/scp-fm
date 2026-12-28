"""Train-only positive diagonal preconditioning of invertible population coordinates."""

from itertools import product

import numpy as np


def row_rms(b, v):
    """Root-mean-square gene scale on each observed row of the block operator."""
    if v.shape != b.avg.shape or not np.all(np.isfinite(v)) or v.min() < 0:
        raise ValueError("Expected a nonnegative scale per gene")
    q = v[b.order[: b.limit]]
    values = [q[: b.exact]]
    for lo, hi, w in b.sections:
        values.append(np.sqrt(q[lo:hi].reshape(-1, w.shape[1]) ** 2 @ (w.T**2)).ravel())
    return np.concatenate(values)


def bank(b, control, scale):
    # A scale multiplies a flow coordinate. Its squared effect on distance is
    # applied to the within-block squared distances in the calibration study.
    k = b.extra.shape[1]
    r = b.n_mean
    j = b.depth_index
    if not 0 < k < r < j < len(scale) or not np.all(scale > 0):
        raise ValueError("Invalid position coordinates")
    x = control[:, :j].astype(float) * scale[:j]
    var = x.var(0)
    vol = var.sum()
    noise = row_rms(b, b.noise)
    abundance = row_rms(b, (b.avg.clip(0) + 0.01) ** 0.25)
    noise = np.clip(noise / np.median(noise), 0.1, 10.0)
    abundance = np.clip(abundance / np.median(abundance), 0.2, 5.0)
    weights = {
        "flat": np.ones_like(noise),
        "noise": noise,
        "half": np.sqrt(noise),
        "abundance": abundance,
    }

    def norm(w, s):
        return w / np.sqrt(np.dot(w * w, var[s]).clip(1.0e-14))

    out = {"fixed": np.ones_like(scale, dtype=float)}
    exact = row_rms(b, b.noise)
    physical = norm(
        np.r_[np.ones(k), exact, np.ones(j - r)] / scale[:j], slice(0, j)
    ) * np.sqrt(vol)
    for tail in (1.0, 0.4):
        out[f"physical_{tail}"] = np.r_[physical, np.full(len(scale) - j, tail)]
    for key, head, axis, tail in product(
        weights, (None, 0.05, 0.20), (0.2, 0.05, 0.01), (1.0, 0.4)
    ):
        h = var[:k].sum() if head is None else head
        a = norm(np.ones(k), slice(0, k)) * np.sqrt(h)
        c = norm(weights[key], slice(k, r)) * np.sqrt(vol - h - axis)
        q = norm(np.ones(j - r), slice(r, j)) * np.sqrt(axis)
        v = np.r_[a, c, q, np.full(len(scale) - j, tail)]
        if not np.all(v > 0) or not np.isfinite(v).all():
            raise ValueError("Non-invertible weighting")
        np.testing.assert_allclose(np.dot(v[:j] ** 2, var), vol)
        out[f"{key}_{head if head is not None else 'keep'}_{axis}_{tail}"] = v
    return out
