"""Affine population flow matching with a low-rank block and a scalar complement."""

from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.beta.cross_moments.flow import centered_flow


@dataclass
class AffineFlow:
    center: np.ndarray
    mean: np.ndarray
    basis: np.ndarray
    index: int
    scale: np.ndarray
    coupling: np.ndarray
    tail: float
    c0: np.ndarray
    c1: np.ndarray
    v0: float
    v1: float
    direct: float

    def coordinates(self, z):
        x = z.astype(float) - self.center
        x[..., self.index + 1] -= 2 * self.center[self.index] * x[..., self.index]
        return x * self.scale

    def raw(self, x):
        z = x / self.scale
        z[..., self.index + 1] += 2 * self.center[self.index] * z[..., self.index]
        return self.center + z

    def predict(self, z, delta=None, method="flow"):
        if z.shape[-1] != len(self.center):
            raise ValueError("Unexpected population width")
        x = self.coordinates(z)
        m = self.mean if delta is None else self.mean + delta @ self.basis.T
        if method == "translation":
            y = m + x
        elif method == "mean":
            y = np.broadcast_to(m, x.shape)
        elif method == "flow":
            h = x @ self.basis
            y = (
                m
                + (h @ self.coupling) @ self.basis.T
                + self.tail * (x - h @ self.basis.T)
            )
        elif method == "projected":
            h = x @ self.basis
            y = m + (h @ self.coupling) @ self.basis.T
        elif method == "residual_mean":
            y = m + self.tail * (x - (x @ self.basis) @ self.basis.T)
        else:
            raise ValueError(method)
        return self.raw(y)

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            d = dict(f)
        d["index"] = int(d["index"])
        for k in ("tail", "direct", "v0", "v1"):
            d[k] = float(d[k])
        return cls(**d)

    @classmethod
    def fit(cls, codec, full, base, controls, idx, rank=64):
        k = len(codec.indices)
        j = codec.depth_index
        z = codec.take(full).astype(float)
        avg = z[:, 0].mean(0)
        w = codec.take(base).astype(float)
        a = base[idx]
        direct = float(
            np.clip((a @ full[np.arange(len(full)), 0, idx]) / (a @ a + 1e-10), 0, 1)
        )
        index = np.full(len(codec.avg), -1)
        index[codec.indices] = np.arange(k)
        ok = np.flatnonzero(index[idx] >= 0)
        z[ok, :, index[idx[ok]]] = avg[index[idx[ok]], None]
        f = cls(w, None, None, j, np.ones(len(w)), None, 0, None, None, 0, 0, direct)
        t = f.coordinates(z[:, 0])
        for part in np.split(np.arange(len(w)), [k, j, j + 2]):
            f.scale[part] = 1 / np.sqrt(max(np.sum(np.var(t[:, part], axis=0)), 1e-10))
        t = f.coordinates(z[:, 0])
        f.mean = f.coordinates(avg)
        q = f.mean / np.linalg.norm(f.mean)
        r = t - f.mean
        r -= np.outer(r @ q, q)
        u = np.linalg.eigh(r @ r.T)[1][:, -1:-rank:-1]
        f.basis = np.linalg.qr(np.column_stack((q, r.T @ u)), mode="reduced")[0]
        noise = f.coordinates(z[:, 1:]) - t[:, None, :]

        def cov(x):
            x = x.reshape(-1, len(w))
            x = x - x.mean(0)
            h = x @ f.basis
            c = np.cov(h.T)
            e = (np.sum(x * x) - np.sum(h * h)) / (len(x) - 1)
            return c + np.eye(rank) * 1e-4 * np.trace(c) / rank, float(e)

        f.c0, f.v0 = cov(f.coordinates(codec.take(controls)))
        f.c1, f.v1 = cov(noise)
        f.coupling = centered_flow(f.c0, f.c1)
        f.tail = float(centered_flow(np.array([[f.v0]]), np.array([[f.v1]]))[0, 0])
        return f, (t - f.mean) @ f.basis
