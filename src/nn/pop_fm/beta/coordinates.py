"""Coordinates for the complete population velocity field.

These transformations follow averaging. No claim of unbiasedness is made
for matrix square roots, whitened cross moments or spherical coordinates.
"""

from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.beta.sparse.covariance import Cross, tr


def contrast(k):
    q = np.eye(k + 1)[:, :k]
    q[-1] = -1.0
    return np.linalg.qr(q, mode="reduced")[0]


def probabilities(z, k=32):
    if z.shape[-1] % k or not np.isfinite(z).all():
        raise ValueError("Invalid histogram")
    v = z.astype(float).reshape(*z.shape[:-1], -1, k)
    q = np.concatenate([v, 1 - v.sum(-1, keepdims=True)], axis=-1)
    if q.min() < -1e-5:
        raise ValueError("Negative histogram mass")
    q = q.clip(0)
    return q / q.sum(-1, keepdims=True)


def sphere(z, k=32):
    y = np.sqrt(probabilities(z, k))
    return (
        (y @ contrast(k)) / (1 + y.sum(-1, keepdims=True) / np.sqrt(k + 1))
    ).reshape(z.shape)


def mass(u, k=32):
    if u.shape[-1] % k or not np.isfinite(u).all():
        raise ValueError("Invalid sphere coordinates")
    a = u.reshape(*u.shape[:-1], -1, k).astype(float)
    # Inverse stereographic projection. Rescale first to avoid overflow.
    s = np.maximum(1.0, np.max(abs(a), axis=-1, keepdims=True))
    r = 1.0 / s
    z = a * r
    squared = (z * z).sum(-1, keepdims=True)
    q = ((r * r - squared) / np.sqrt(k + 1) + 2 * r * (z @ contrast(k).T)) / (
        r * r + squared
    )
    p = q * q
    p /= p.sum(-1, keepdims=True)
    return p[..., :-1].reshape(u.shape)


def root_fields(cross, z, inverse=False):
    """Factor E[xx^T] - E[x] E[x]^T with depth first in the main block."""
    j = z.shape[-1] - 1 - cross.size
    if inverse:
        # These coordinates are centered, not the original second moments.
        w = z.astype(float, copy=True)
        w[..., j + 1] += 2 * cross.ld * w[..., j] - cross.ld**2
        v, m = cross.block(w)
        a, h, r = cross.unpack(v)
        y = cross.pack(a @ tr(a), h @ tr(a), r * r + (h * h).sum(-1)) + m
        y[..., 0] += 2 * cross.ld * w[..., j] - cross.ld**2
    else:
        v, m = cross.block(z)
        a, t, d = cross.unpack(v - m)
        eig, u = np.linalg.eigh((a + tr(a)) / 2)
        root = np.sqrt(eig.clip(0))
        inv = np.divide(1.0, root, out=np.zeros_like(root), where=eig > 1e-6)
        h = t @ ((u * inv[..., None, :]) @ tr(u))
        norm = (h * h).sum(-1)
        # Roundoff can violate a Schur diagonal by a few ulps at tied rows.
        h *= np.sqrt(np.minimum(1.0, d.clip(0) / norm.clip(1e-16)))[..., None]
        r = np.sqrt((d - (h * h).sum(-1)).clip(0))
        y = cross.pack((u * root[..., None, :]) @ tr(u), h, r)
    return np.concatenate((z[..., : j + 1], y), axis=-1)


@dataclass
class StateChart:
    cross: Cross
    start: int
    j: int
    width: int
    root: bool = True

    @property
    def main(self):
        return self.j + 1 + self.cross.size

    @property
    def sections(self):
        return np.split(
            np.arange(self.width), [self.start, self.j, self.j + 2, self.main]
        )

    def original(self, x):
        y = x.astype(float)
        y[..., self.j + 1] += self.cross.ld**2 - 2 * self.cross.ld * y[..., self.j]
        return y

    def transform(self, x):
        if x.shape[-1] != self.width or not np.isfinite(x).all():
            raise ValueError("Unexpected population state")
        z = x[..., : self.main]
        h = x[..., self.main :]
        if self.root:
            return np.concatenate((root_fields(self.cross, z), sphere(h)), axis=-1)
        p = probabilities(h)
        y = (np.log(p + 1 / 2048) @ contrast(32)).reshape(h.shape)
        return np.concatenate((self.original(self.cross.convert(z)), y), axis=-1)

    def restore(self, u):
        if u.shape[-1] != self.width or not np.isfinite(u).all():
            raise ValueError("Unexpected velocity coordinates")
        z = u[..., : self.main]
        h = u[..., self.main :]
        if self.root:
            return np.concatenate((root_fields(self.cross, z, True), mass(h)), axis=-1)
        from src.nn.scp_fm.upsilon import hist_inverse

        w = z.astype(float, copy=True)
        w[..., self.j + 1] += 2 * self.cross.ld * w[..., self.j] - self.cross.ld**2
        return np.concatenate((self.cross.convert(w, True), hist_inverse(h)), axis=-1)

    def calibrate(self, control, draws, method):
        delta = np.var(control.astype(float), axis=0)
        within = np.var(draws, axis=1, ddof=1, dtype=float).mean(0)
        between = (
            np.var(draws.mean(1, dtype=float), axis=0, ddof=1) - within / draws.shape[1]
        )
        scale = np.ones(self.width)
        weights = []
        for i, sl in enumerate(self.sections):
            a = between[sl].sum().clip(0)
            b = within[sl].sum()
            signal = np.clip(a / max(a + b, 1e-12), 0.02, 1.0)
            w = {
                "equal": 1.0,
                "fixed": [1.0, 0.2, 0.01, 0.04, 0.04][i],
                "reliable": signal,
            }[method]
            scale[sl] = np.sqrt(w / delta[sl].sum().clip(1e-12))
            weights.append(float(w))
        return scale, weights

    @classmethod
    def of(cls, m, root=True):
        b = m.model.codec
        return cls(m.model.cross, b.n_mean, b.depth_index, m.width, root)
