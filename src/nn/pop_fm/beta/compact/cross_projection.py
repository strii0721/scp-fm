"""Linear population observations for adaptive covariance compression.

Keep all variances and a principal submatrix. For the remaining entries
observe linear combinations of uncentered products. The flow chart can then
subtract the known product of the means. Only the decoder completes the
unknown entries and enforces positive semidefiniteness.
"""

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from src.nn.pop_fm.beta.compact import sqrt_pair
from src.nn.pop_fm.beta.sparse.covariance import Cross, rotation, tr


def positive(x):
    e, u = np.linalg.eigh((x + tr(x)) * 0.5)
    return (u * e.clip(0)[..., None, :]) @ tr(u)


def complete(a, b, c, d):
    """Repair a block matrix with the given leading block and trailing diagonal.

    Project each cross row onto the ellipsoid implied by the leading
    covariance. Then repair the Schur complement of the trailing block
    and renormalize its diagonal. A singular head uses the Moore-Penrose
    inverse on its observed support. This is a feasible repair, not a
    nearest-PSD solver.
    """
    root, inv = sqrt_pair(a)
    v = b @ inv
    target = d.clip(0)
    norm = (v * v).sum(-1)
    v *= np.sqrt(np.minimum(1.0, target / norm.clip(1e-20)))[..., None]
    gram = v @ tr(v)
    remain = (target - norm).clip(0)
    sub = positive(c - gram)
    diag = np.diagonal(sub, axis1=-2, axis2=-1)
    gain = np.sqrt(
        np.divide(remain, diag, out=np.zeros_like(remain), where=diag > 1e-15)
    )
    sub *= gain[..., None] * gain[..., None, :]
    i = np.arange(gain.shape[-1])
    sub[..., i, i] = remain
    cross = v @ root
    return np.concatenate(
        [
            np.concatenate([root @ root, tr(cross)], -1),
            np.concatenate([cross, sub + gram], -1),
        ],
        -2,
    )


def off_indices(p, k):
    # Include every upper triangular entry except the diagonal and the head.
    a, b = np.triu_indices(p, 1)
    retain = b >= k
    return a[retain], b[retain]


def components(x, scale, mix, mode):
    """Unsupervised feature scatter, with explicit emphasis on intervention means."""
    u = x.mean((0, 1))
    v = (x - u) / scale
    if mode == "fixed":
        return np.eye(len(u))
    if mode == "select":
        v0 = (1 - mix) * (v * v).mean((0, 1)) + mix * (v.mean(1) ** 2).mean(0)
        return np.eye(len(u))[:, np.argsort(-v0, kind="stable")]
    if mode != "learned":
        raise ValueError("Unknown basis")
    t = v.mean(1)
    z = v.reshape(-1, len(u))
    gram = (1 - mix) * (z.T @ z) / len(z) + mix * (t.T @ t) / len(t)
    return np.linalg.eigh(gram)[1][:, ::-1]


@dataclass(frozen=True)
class CrossProjection(Cross):
    axes: np.ndarray
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def learn(cls, cov, ld, rank, *, k=8, mode="learned", mix=0.0, normalize=False):
        p = cov.shape[-1]
        if cov.ndim != 4 or cov.shape[-2] != p or not (0 < k < p and 0 <= mix < 1):
            raise ValueError(
                "Need conditions by populations by square covariance matrices"
            )
        r = rotation(cov.reshape(-1, p, p), "ordered")
        v = tr(r) @ cov @ r
        i, j = off_indices(p, k)
        if not 0 <= rank <= len(i):
            raise ValueError("Too many covariance measurements")
        x = v[..., i, j]
        if not np.isfinite(x).all():
            raise ValueError("Invalid covariance")
        if normalize:
            sd = np.sqrt(np.diag(v.mean((0, 1))).clip(1e-10))
            scale = sd[i] * sd[j]
        else:
            scale = np.ones(len(i))
        proj = components(x, scale, mix, mode)[:, :rank]
        return cls(
            r,
            np.eye(p - k),
            float(ld),
            np.ascontiguousarray(proj),
            x.mean((0, 1)) / scale,
            scale,
        )

    @property
    def rank(self):
        return self.axes.shape[-1]

    @property
    def size(self):
        return self.k * (self.k + 1) // 2 + self.rank + self.p - self.k

    @cached_property
    def indices(self):
        return off_indices(self.p, self.k)

    def shorten(self, n):
        if not 0 <= n <= self.rank:
            raise ValueError("Invalid rank")
        return replace(self, axes=self.axes[:, :n].copy())

    def parts(self, x):
        i, j = self.indices
        return (
            x[..., : self.k, : self.k],
            (x[..., i, j] / self.scale) @ self.axes,
            np.diagonal(x, axis1=-2, axis2=-1)[..., self.k :],
        )

    def pack(self, a, t, d):
        i, j = np.triu_indices(self.k)
        return np.concatenate([a[..., i, j], t, d], axis=-1)

    def unpack(self, z):
        if z.shape[-1] != self.size:
            raise ValueError("Unexpected covariance field count")
        k = self.k
        i, j = np.triu_indices(k)
        h = np.empty(z.shape[:-1] + (k, k), float)
        h[..., i, j] = h[..., j, i] = z[..., : len(i)]
        m = len(i) + self.rank
        return h, z[..., len(i) : m].astype(float), z[..., m:].astype(float)

    @cached_property
    def offset(self):
        return self.center @ self.axes

    def restore(self, a, v, d, fix=True):
        k = self.k
        x = np.empty(a.shape[:-2] + (self.p, self.p), float)
        idx = np.arange(k, self.p)
        x[..., :k, :k] = a
        x[..., idx, idx] = d
        i, j = self.indices
        x[..., i, j] = x[..., j, i] = (
            (v - self.offset) @ self.axes.T + self.center
        ) * self.scale
        if fix:
            x = complete(a, x[..., k:, :k], x[..., k:, k:], d)
        return self.rotation @ x @ tr(self.rotation)

    def matrix(self, z):
        a, b = self.block(z)
        return self.restore(*self.unpack(a - b))

    def approximate(self, cov, fix=True):
        return self.restore(
            *self.parts(tr(self.rotation) @ cov @ self.rotation), fix=fix
        )

    def convert(self, x, inverse=False):
        j = x.shape[-1] - 1 - self.size
        if not inverse:
            v, m = self.block(x)
            a, t, d = self.unpack(v - m)
            y = self.pack(sqrt_pair(a)[0], t - self.offset, np.sqrt(d.clip(0)))
        else:
            a, t, d = self.unpack(x[..., j + 1 :])
            y = self.pack(a @ tr(a), t + self.offset, d * d) + self.block(x)[1]
            y[..., 0] += 2 * self.ld * x[..., j] - self.ld**2
        return np.concatenate([x[..., : j + 1], y], -1)

    def save(self, path):
        np.savez(path, **{k: getattr(self, k) for k in self.__dataclass_fields__})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            data = dict(f)
        data["ld"] = float(data["ld"])
        op = cls(**data)
        n = len(op.indices[0])
        if (
            op.center.shape != (n,)
            or op.scale.shape != (n,)
            or not (op.scale > 0).all()
            or op.axes.shape[0] != n
            or not np.allclose(op.axes.T @ op.axes, np.eye(op.rank), atol=1e-6)
        ):
            raise ValueError("Incompatible cross-moment parameters")
        return op
