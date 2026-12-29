"""Euclidean decomposition of a compressed gene-mean measurement."""

import numpy as np


class RowSpace:
    """Orthonormal bases per 64-gene block plus residual shared directions."""

    def __init__(self, b):
        self.genes = len(b.noise)
        self.exact = b.order[: b.exact]
        self.blocks = []
        if not np.all(np.isfinite(b.noise) & (b.noise > 0)):
            raise ValueError("Noise scale should be positive and finite")
        for lo, hi, w in b.sections:
            if not len(w) or lo == hi:
                continue
            ix = b.order[lo:hi].reshape(-1, w.shape[1])
            q = np.linalg.qr(w.T[None] / b.noise[ix][..., None], mode="reduced")[0]
            self.blocks.append((ix, q))
        c = b.directions.astype(float)
        r = c - self.local(c.T).T
        q, v = np.linalg.qr(r, mode="reduced")
        if np.min(abs(np.diag(v))) < 1e-7:
            q, l, _ = np.linalg.svd(r, full_matrices=False)
            q = q[:, l > 1e-7]
        self.shared = q

    @property
    def rank(self):
        return (
            len(self.exact)
            + sum(len(ix) * q.shape[2] for ix, q in self.blocks)
            + self.shared.shape[1]
        )

    def local(self, x):
        if x.shape[-1] != self.genes:
            raise ValueError("Wrong feature width")
        t = x.reshape(-1, self.genes).astype(float, copy=False)
        u = np.zeros_like(t)
        u[:, self.exact] = t[:, self.exact]
        for ix, q in self.blocks:
            a = t[:, ix].transpose(1, 0, 2)
            u[:, ix] = ((a @ q) @ q.swapaxes(-1, -2)).transpose(1, 0, 2)
        return u.reshape(x.shape)

    def project(self, x):
        return self.local(x) + (x @ self.shared) @ self.shared.T


def risk(space, x):
    """Total squared norm, squared norm of expected vector, trace of covariance."""
    if x.ndim != 3 or x.shape[1] < 2:
        raise ValueError("Need repeated observations per condition")
    a = x.astype(float)
    b = space.project(a)

    def split(y):
        total = np.einsum("ijk,ijk->i", y, y) / y.shape[1]
        var = y.var(1, ddof=1).sum(-1)
        bias = (y.mean(1) ** 2).sum(-1) - var / y.shape[1]
        np.testing.assert_allclose(total, bias + var, atol=1e-8)
        return np.stack((total, bias, var), axis=-1)

    all_ = split(a)
    seen = split(b)
    left = split(a - b)
    np.testing.assert_allclose(all_, seen + left, atol=2e-7)
    return np.stack((all_, seen, left), axis=1)
