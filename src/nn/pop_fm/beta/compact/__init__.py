"""Additive compact shape coordinates with a sparse positive covariance completion."""

from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.beta.sparse.covariance import Cross, rotation, to_corr, tr


def sqrt_pair(a):
    d, u = np.linalg.eigh((a + tr(a)) / 2)
    s = np.sqrt(d.clip(0))
    inverse = np.divide(1.0, s, out=np.zeros_like(s), where=d > 1e-8)
    return (u * s[..., None, :]) @ tr(u), (u * inverse[..., None, :]) @ tr(u)


@dataclass(frozen=True)
class Graph(Cross):
    """All head moments, and q cross terms plus variance for each tail axis.

    The tail depends on the first q head scores. Its conditional correlation
    is learned once from centered training draws and held fixed at inference.
    """

    q: int

    @property
    def size(self):
        k = self.k
        return k * (k + 1) // 2 + (self.p - k) * (self.q + 1)

    @classmethod
    def learn(cls, cov, ld, q, k=8):
        p = cov.shape[-1]
        if not 0 <= q <= k < p or cov.shape[-2:] != (p, p) or cov.ndim < 3:
            raise ValueError("Invalid conditional covariance dimensions")
        r = rotation(cov.reshape(-1, p, p), "ordered")
        x = tr(r) @ cov.reshape(-1, p, p) @ r
        tail = x[:, k:, k:].copy()
        if q:
            inv = sqrt_pair(x[:, :q, :q])[1]
            h = x[:, k:, :q] @ inv
            tail -= h @ tr(h)
        t = tail.mean(0)
        d, u = np.linalg.eigh((t + t.T) / 2)
        t = (u * d.clip(1.0e-6)) @ u.T
        return cls(r, to_corr(t), float(ld), q)

    def parts(self, x):
        a = x[..., : self.k, : self.k]
        b = x[..., self.k :, : self.q]
        d = np.diagonal(x[..., self.k :, self.k :], axis1=-2, axis2=-1)
        return a, b, d

    def pack(self, a, t, d):
        i, j = np.triu_indices(self.k)
        return np.concatenate(
            [a[..., i, j], t.reshape(*t.shape[:-2], (self.p - self.k) * self.q), d],
            axis=-1,
        )

    def unpack(self, z):
        if self.size != z.shape[-1]:
            raise ValueError("Inconsistent covariance field count")
        k = self.k
        n = self.p - self.k
        i, j = np.triu_indices(k)
        a = np.empty((*z.shape[:-1], k, k), dtype=float)
        a[..., i, j] = a[..., j, i] = z[..., : len(i)]
        h = z[..., len(i) : -n].reshape(*z.shape[:-1], n, self.q).astype(float)
        return a, h, z[..., -n:].astype(float)

    def factors(self, v):
        a, t, d = self.unpack(v)
        head = sqrt_pair(a)[0]
        h = t @ sqrt_pair(a[..., : self.q, : self.q])[1] if self.q else t
        s = (h * h).sum(-1)
        h *= np.sqrt(np.minimum(1, d.clip(0) / s.clip(1e-16)))[..., None]
        residual = np.sqrt((d - (h * h).sum(-1)).clip(0))
        return head, h, residual

    def assemble(self, head, h, s):
        a = head @ tr(head)
        q = self.q
        if q:
            root, inv = sqrt_pair(a[..., :q, :q])
            load = inv @ a[..., :q, :]
            b = h @ load
        else:
            b = np.zeros((*a.shape[:-2], self.p - self.k, self.k))
        d = h @ tr(h) + self.corr * s[..., None, :] * s[..., :, None]
        v = np.concatenate(
            [np.concatenate([a, tr(b)], -1), np.concatenate([b, d], -1)], -2
        )
        return self.rotation @ v @ self.rotation.T

    def matrix(self, z):
        v, m = self.block(z)
        return self.assemble(*self.factors(v - m))

    def approximate(self, cov):
        return self.assemble(
            *self.factors(self.pack(*self.parts(self.rotation.T @ cov @ self.rotation)))
        )

    def convert(self, x, inverse=False):
        j = x.shape[-1] - 1 - self.size
        if not inverse:
            v, m = self.block(x)
            y = self.pack(*self.factors(v - m))
        else:
            # Only the moments that were observed have to be regenerated.
            head, h, s = self.unpack(x[..., j + 1 :])
            a = head @ tr(head)
            b = h @ sqrt_pair(a[..., : self.q, : self.q])[0] if self.q else h
            d = s * s + (h * h).sum(-1)
            y = self.pack(a, b, d) + self.block(x)[1]
            y[..., 0] += 2 * self.ld * x[..., j] - self.ld**2
        return np.concatenate([x[..., : j + 1], y], -1)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            obj = cls(f["rotation"], f["corr"], float(f["ld"]), int(f["q"]))
        if (
            not 0 <= obj.q <= obj.k < obj.p
            or np.linalg.eigvalsh(obj.corr).min() < -1e-7
        ):
            raise ValueError("Invalid covariance graph")
        return obj


@dataclass(frozen=True)
class LocalProjection:
    axes: np.ndarray

    @property
    def width(self):
        return self.axes.shape[1] + 32

    @classmethod
    def fit(cls, residual, rank):
        if residual.ndim != 2 or residual.shape[1] != 224 or not 0 <= rank <= 224:
            raise ValueError("Invalid local residual table")
        if rank in (0, 224):
            return cls(np.eye(224)[:, :rank])
        # No centering here. The common local moment reference is already removed.
        v = residual.astype(float)
        return cls(np.linalg.eigh(v.T @ v)[1][:, ::-1][:, :rank].copy())

    def take(self, h):
        if h.shape[-1] != 256:
            raise ValueError("Expected 32 depth and 224 local fields")
        return np.concatenate([h[..., :32], h[..., 32:] @ self.axes], -1)

    def save(self, path):
        np.savez(path, axes=self.axes)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            v = f["axes"]
        if (
            v.ndim != 2
            or v.shape[0] != 224
            or not np.allclose(v.T @ v, np.eye(v.shape[1]), atol=1e-6)
        ):
            raise ValueError("Invalid local projection")
        return cls(v)
