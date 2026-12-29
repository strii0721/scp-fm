"""Multiple bounded tags, joint diagonalization and mixed precision for sparse expression."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MultiTagCode:
    mean: np.ndarray
    cross: np.ndarray
    symmetric: np.ndarray

    def flat(self):
        return np.concatenate((self.mean, self.cross.ravel(), self.symmetric.ravel()))

    @property
    def nbytes(self):
        return self.mean.nbytes + self.cross.nbytes + self.symmetric.nbytes


def joint(mats, steps=16):
    """Orthogonal joint diagonalization with damped parallel pair rotations."""
    _, q = np.linalg.eigh(mats[0])
    eye = np.eye(q.shape[0])
    for _ in range(steps):
        b = q.T @ mats @ q
        diag = np.diagonal(b, axis1=1, axis2=2)
        delta = diag[:, :, None] - diag[:, None, :]
        # Givens stationarity: tan(4 theta) = 4 sum(d * b_ij) / sum(d²-4b_ij²).
        h = 4 * (delta * b).sum(0)
        f = (delta * delta - 4 * b * b).sum(0)
        angle = 0.25 * np.arctan2(h, f)
        angle = np.triu(angle, 1)
        rot = angle.T - angle
        size = np.max(np.linalg.norm(rot, axis=0))
        if size < 1e-10:
            break
        rot *= 0.5 * min(1.0, 0.6 / size)
        q = q @ np.linalg.solve(eye - rot, eye + rot)
    return q


class MultiTagMoments:
    """Encode as a mean of per-cell features. Decode populations with <=128 distinct cells."""

    def __init__(self, genes, width=192, tags=5, seed=8601, cap=128):
        if cap >= width or tags < 2:
            raise ValueError("Incompatible support or tag count")
        self.cap = cap
        self.width = width
        self.tags = tags
        rng = np.random.default_rng(seed)
        self.omega = rng.normal(size=(genes, width - 1 + tags)) * 5 / np.sqrt(genes)
        self.phase = rng.uniform(-np.pi, np.pi, width - 1 + tags)
        self.tri = np.triu_indices(width)
        self.scale = 0.35 / np.sqrt(width - 1)

    def encode(self, x):
        if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
            raise ValueError("Invalid input")
        x = x.astype(float)
        features = np.cos(x @ self.omega + self.phase) * np.sqrt(2)
        key = np.column_stack((np.ones(len(x)), features[:, : self.width - 1]))
        tag = np.column_stack((np.ones(len(x)), features[:, self.width - 1 :]))
        cross = (key.T @ x) / len(x)
        grams = key.T @ (key[None] * tag.T[:, :, None])
        i, j = self.tri
        return MultiTagCode(
            cross[0].astype("f"),
            (cross[1:] * self.scale).astype("e"),
            (grams[:, i, j] / (self.width * len(x))).astype("f"),
        )

    def recover(self, c, *, equal=False, zero=0.002):
        i, j = self.tri
        mats = np.empty((self.tags + 1, self.width, self.width))
        mats[:, i, j] = mats[:, j, i] = c.symmetric.astype(float) * self.width
        g = mats[0]
        vals, basis = np.linalg.eigh(g)
        rank = min(self.cap, int((vals > vals[-1] * 1e-6).sum()))
        if not rank:
            raise ValueError("Empty support")
        w = basis[:, -rank:] / np.sqrt(vals[-rank:])
        h = w.T @ mats[1:] @ w
        q = joint((h + h.transpose(0, 2, 1)) / 2)
        t = q.T @ w.T
        a = t @ g[:, 0]
        if equal:
            a = np.where(a >= 0, 1, -1) / np.sqrt(rank)
        if np.min(abs(a)) < 1e-10:
            raise ValueError("Zero mass")
        p = a * a
        p /= p.sum()
        x = (t / a[:, None]) @ np.vstack((c.mean, c.cross.astype(float) / self.scale))
        x[x < zero] = 0
        return (
            x.astype("f"),
            p,
            {"rank": rank, "condition": float(vals[-1] / vals[-rank])},
        )

    def sample(self, c, n, rng):
        y, p, _ = self.recover(c)
        return y[rng.choice(len(y), n, p=p)]
