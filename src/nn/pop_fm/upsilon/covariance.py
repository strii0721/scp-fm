"""A positive covariance completion for a compressed additive population endpoint.

Keep the main block, every cross term with it, and the remaining diagonal.
The omitted conditional correlation is estimated solely on training populations.
Coordinate order is depth, main axes, other axes.
"""

from dataclasses import dataclass

import numpy as np

from src.nn.scp_fm.log_chart import unpack


def tr(x):
    return x.swapaxes(-1, -2)


def roots(x, floor=1e-7):
    a, u = np.linalg.eigh((x + tr(x)) / 2)
    w = np.sqrt(a.clip(floor))
    return (u * w[..., None, :]) @ tr(u), (u / w[..., None, :]) @ tr(u)


def rotation(cov, style):
    p = cov.shape[-1]
    if style == "learned":
        x = cov[..., :-1, :] - np.mean(cov[..., :-1, :], 0)
        energy = x @ tr(x)
        size = np.sqrt(np.trace(energy, axis1=-2, axis2=-1))
        weights = 1 / np.maximum(size, np.median(size).clip(1e-8))
        U = np.linalg.eigh(np.average(energy, axis=0, weights=weights))[1][:, ::-1]
    elif style == "ordered":
        U = np.eye(p - 1)
    else:
        raise ValueError("Unknown axis order")
    R = np.zeros((p, p))
    R[-1, 0] = 1
    R[:-1, 1:] = U
    return R


def conditional(x, k):
    a = x[..., :k, :k]
    _, inv = roots(a)
    h = x[..., k:, :k] @ inv
    return x[..., k:, k:] - h @ tr(h)


def to_corr(x):
    d = np.sqrt(np.diag(x).clip(1e-10))
    return x / np.outer(d, d)


@dataclass(frozen=True)
class Cross:
    rotation: np.ndarray
    corr: np.ndarray
    ld: float

    @property
    def p(self):
        return len(self.rotation)

    @property
    def k(self):
        return self.p - len(self.corr)

    @property
    def size(self):
        k = self.k
        return k * (k + 1) // 2 + (self.p - k) * (k + 1)

    @classmethod
    def fit(cls, axes, style, whole, draws, ld):
        k = axes + 1
        if not 1 <= k <= whole.shape[-1]:
            raise ValueError("Invalid number of axes")
        R = rotation(whole, style)
        x = tr(R) @ draws @ R
        Q = (
            conditional(x, k).reshape((-1,) + (len(R) - k, len(R) - k))
            if k < len(R)
            else None
        )
        if Q is None:
            corr = np.empty((0, 0))
        else:
            t = Q.mean(0)
            corr = to_corr((t + tr(t)) / 2 + 1e-6 * np.eye(len(t)))
        return cls(R, corr, float(ld))

    def parts(self, x):
        k = self.k
        return (
            x[..., :k, :k],
            x[..., k:, :k],
            np.diagonal(x[..., k:, k:], axis1=-2, axis2=-1),
        )

    def pack(self, a, t, d):
        i, j = np.triu_indices(self.k)
        return np.concatenate(
            (a[..., i, j], t.reshape(*t.shape[:-2], self.k * (self.p - self.k)), d),
            axis=-1,
        )

    def unpack(self, z):
        if z.shape[-1] != self.size:
            raise ValueError("Unexpected covariance width")
        k, p = self.k, self.p
        a = np.empty((*z.shape[:-1], k, k), dtype=float)
        i, j = np.triu_indices(k)
        a[..., i, j] = a[..., j, i] = z[..., : len(i)]
        k2 = len(i) + k * (p - k)
        return (
            a,
            z[..., len(i) : k2].reshape(*z.shape[:-1], p - k, k).astype(float),
            z[..., k2:].astype(float),
        )

    def split(self, a, t, d):
        root, inv = roots(a)
        h = t @ inv
        s = (d - (h * h).sum(-1)).clip(1e-7)
        return root, h, s

    def completion(self, root, h, s):
        """Assemble a PSD matrix via a rectangular factor and a positive residual."""
        k = self.k
        W = np.concatenate((root, h), axis=-2)
        C = W @ tr(W)
        sd = np.sqrt(s)
        C[..., k:, k:] += self.corr * sd[..., None, :] * sd[..., :, None]
        return self.rotation @ C @ tr(self.rotation)

    def approximate(self, cov):
        return self.completion(
            *self.split(*self.parts(tr(self.rotation) @ cov @ self.rotation))
        )

    def take(self, z):
        """Replace the full additive upper triangle by observed entries only."""
        j = z.shape[-1] - 1 - self.p * (self.p + 1) // 2
        raw = unpack(z.astype(float), j, self.p, self.ld)
        r = self.pack(*self.parts(tr(self.rotation) @ raw @ self.rotation))
        return np.concatenate((z[..., : j + 2], r[..., 1:]), axis=-1).astype(z.dtype)

    def block(self, x):
        j = x.shape[-1] - 1 - self.size
        v = x[..., j + 1 :].astype(float)
        v[..., 0] += self.ld**2 - 2 * self.ld * x[..., j].astype(float)
        m = x[..., j - self.p + 1 : j + 1].astype(float)
        m[..., -1] -= self.ld
        u = m @ self.rotation
        return v, self.pack(*self.parts(u[..., None, :] * u[..., :, None]))

    def matrix(self, z):
        v, m = self.block(z)
        return self.completion(*self.split(*self.unpack(v - m)))

    def expand(self, z):
        c = self.matrix(z)
        j = z.shape[-1] - 1 - self.size
        m = z[..., j - self.p + 1 : j + 1].astype(float)
        m[..., -1] -= self.ld
        raw = c + m[..., :, None] * m[..., None, :]
        i, l = np.triu_indices(self.p)
        # The PSD floor can also change depth variance at singular inputs.
        ld2 = c[..., -1, -1] + z[..., j].astype(float) ** 2
        return np.concatenate(
            (z[..., : j + 1], ld2[..., None], raw[..., i[:-1], l[:-1]]), axis=-1
        )

    def convert(self, x, inverse=False):
        """Keep the absolute depth coordinate layout of the linear velocity fitter."""
        from src.nn.scp_fm.log_chart import matrix_function

        v, m = self.block(x)
        if inverse:
            loga, h, d = self.unpack(v)
            if d.size and d.max() > 35:
                raise ValueError("Unbounded log variance")
            root = matrix_function(loga / 2, True)
            r = self.pack(root @ root, h @ root, np.exp(d) + np.sum(h * h, axis=-1)) + m
        else:
            a, t, d = self.unpack(v - m)
            _, h, s = self.split(a, t, d)
            r = self.pack(matrix_function(a), h, np.log(s))
        j = x.shape[-1] - 1 - self.size
        r[..., 0] += 2 * self.ld * x[..., j].astype(float) - self.ld**2
        return np.concatenate((x[..., : j + 1], r), axis=-1)

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls(z["rotation"], z["corr"], float(z["ld"]))
