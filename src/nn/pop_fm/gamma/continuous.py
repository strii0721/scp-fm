"""Continuous population moments for real-valued cells with finite support."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Code:
    cross: np.ndarray
    symmetric: np.ndarray

    def flat(self):
        return np.concatenate((self.cross.ravel(), self.symmetric.ravel()))

    @property
    def nbytes(self):
        return self.cross.nbytes + self.symmetric.nbytes


class ContinuousMoments:
    """A random Fourier key and a real-valued cross moment; no cell IDs or dictionary.

    For r distinct atoms, let J be the array of their keys, pi their masses.
    Whiten G=J' diag(pi) J by W' G W=I. Then U=W' J' diag(sqrt(pi))
    is orthogonal and diagonalizes W' H W, where H uses one scalar tag.
    Consequently U' W' C recovers sqrt(pi) times each expression row.
    The first column of G plays the same role for the constant value one.
    """

    def __init__(self, genes, width=144, seed=8501, scale=0.5):
        if width < 2 or genes < 1 or scale <= 0:
            raise ValueError("Invalid dimensions or scale")
        rng = np.random.default_rng(seed)
        self.width = width
        self.omega = rng.standard_normal((genes, width)) * 4 / np.sqrt(genes)
        self.phase = rng.uniform(-np.pi, np.pi, width)
        self.tri = np.triu_indices(width)
        self.factor = np.full(width, scale / np.sqrt(width - 1))
        self.factor[0] = 1

    def encode(self, x):
        x = np.asarray(x, dtype=np.float64)
        if (
            x.ndim != 2
            or not len(x)
            or x.shape[1] != len(self.omega)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Expected a finite population")
        z = x @ self.omega + self.phase
        k = np.cos(z) * np.sqrt(2)
        tag = z[:, 0].copy()
        k[:, 0] = 1
        gram = k.T @ k / len(k)
        tagged = k.T @ (k * tag[:, None]) / len(k)
        cross = (k.T @ x / len(k)) * self.factor[:, None]
        return Code(
            cross.astype(np.float32),
            np.stack([a[self.tri] for a in (gram, tagged)]) / self.width,
        )

    def recover(self, code, cutoff=1e-11):
        if code.cross.shape != self.omega.T.shape or code.symmetric.shape != (
            2,
            len(self.tri[0]),
        ):
            raise ValueError("Incompatible moments")
        mats = np.empty((2, self.width, self.width))
        i, j = self.tri
        mats[:, i, j] = mats[:, j, i] = code.symmetric * self.width
        g, h = mats
        vals, basis = np.linalg.eigh(g)
        keep = vals > cutoff * vals[-1]
        r = int(keep.sum())
        if not 0 < r < self.width:
            raise ValueError("Unsupported rank")
        w = basis[:, keep] / np.sqrt(vals[keep])
        small = w.T @ h @ w
        tags, u = np.linalg.eigh((small + small.T) / 2)
        t = u.T @ w.T
        a = t @ g[:, 0]
        if np.min(abs(a)) < 1e-9:
            raise ValueError("Degenerate mass")
        p = a * a
        y = (t / a[:, None]) @ (code.cross / self.factor[:, None])
        # In the fixed log-CP10k study values within 1e-4 of zero are numerical zeros.
        y[y < 1e-4] = 0
        return (
            y.astype(np.float32),
            p / p.sum(),
            {
                "rank": r,
                "condition": float(vals[-1] / vals[keep][0]),
                "gap": float(np.min(np.diff(tags))) if r > 1 else None,
            },
        )

    def sample(self, code, n, rng):
        y, p, _ = self.recover(code)
        return y[rng.choice(len(y), size=n, replace=True, p=p)]
