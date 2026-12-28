"""Strong target-free population readouts for mean and nonlinear control states."""

from dataclasses import dataclass

import numpy as np

from src.nn.scp_fm.log_chart import matrix_function
from src.nn.scp_fm.tau import softmax


def rff_parameters(d=50, seed=11801):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, 741)) / np.sqrt(d)


def rff(x, W):
    y = x @ W
    return np.column_stack((np.cos(y), np.sin(y))).astype("f")


def extra_genes(b, baseline):
    # In addition to directly represented expression, use the next 1482 largest levels.
    candidate = b.order[b.exact : b.split]
    return candidate[np.argsort(-baseline[candidate])[:1482]]


def assemble(codec, m, pc, harmonic, kind, extra):
    if kind == "full":
        return m
    more = m[..., extra] if kind == "linear" else harmonic
    return np.concatenate((pc[..., : codec.depth_index], more), axis=-1)


def block_scale(x, groups):
    scale = np.ones(x.shape[1])
    for s in groups:
        scale[s] = 1 / max(np.sqrt(np.var(x[:, s], axis=0, dtype=float).sum()), 1e-6)
    return scale


def fit(x, y, ids, kind, b, extra):
    x = x.astype(float)
    y = y.astype(float)
    cols = np.arange(x.shape[-1])
    slices = [cols] if kind == "full" else np.split(cols, [b.n_mean, b.depth_index])
    scale = block_scale(x, slices)
    center = x.mean(0)
    t = (x - center) * scale
    G = t @ t.T
    ycols = np.split(np.arange(y.shape[1]), [1, 1 + 49 * 50 // 2])
    s = block_scale(y, ycols)
    grid = [0.1, 1.0, 10.0, 100.0]
    errors = []
    for fold in np.array_split(
        np.random.default_rng(11802).permutation(np.unique(ids)), 5
    ):
        test = np.flatnonzero(np.isin(ids, fold))
        train = np.flatnonzero(~np.isin(ids, fold))
        # All draws of one treatment share the same side of the split.
        K = G[np.ix_(train, train)]
        mean = y[train].mean(0)
        A = G[np.ix_(test, train)]
        # Center both kernels on the current fold's training observations.
        B = A - A.mean(1, keepdims=True) - K.mean(0) + K.mean()
        K = K - K.mean(1, keepdims=True) - K.mean(0) + K.mean()
        eig, V = np.linalg.eigh(K)
        L = B @ V
        R = V.T @ (y[train] - mean)
        group = []
        for ridge in grid:
            e = (mean + (L / (eig + ridge)) @ R - y[test]) * s
            group.append([float(np.mean(np.sum(e[:, sl] ** 2, 1))) for sl in ycols])
        errors.append(group)
    ridge = grid[np.argmin(np.mean(errors, axis=(0, 2)))]
    avg = y.mean(0)
    w = np.linalg.solve(G + np.eye(len(G)) * ridge, y - avg)
    return Regression(kind, extra, center, scale, t.astype("f"), avg, w), dict(
        grid=grid, loss=np.mean(errors, 0).tolist(), ridge=ridge
    )


@dataclass
class Regression:
    kind: str
    extra: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    x: np.ndarray
    avg: np.ndarray
    w: np.ndarray

    def coordinates(self, z):
        return ((z - self.center) * self.scale).astype("f")

    def restore(self, z):
        return self.avg + (self.coordinates(z) @ self.x.T) @ self.w

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            d = dict(f)
        d["kind"] = str(d["kind"])
        return cls(**d)

    def lift(self, z, b):
        """No input group information except the vector z is used here."""
        if z.ndim != 1 or z.shape != self.center.shape:
            raise ValueError("Wrong population size")
        y = self.restore(z)
        ld = y[0]
        k = b.basis.axes.shape[1] + 1
        a, t = np.triu_indices(k)
        R = np.zeros((k, k))
        R[a, t] = R[t, a] = y[1 : 1 + len(a)]
        C = matrix_function(R, True)
        hist = softmax(y[1 + len(a) :])
        if self.kind == "full":
            m = z.copy()
        else:
            tmp = np.zeros(b.width)
            tmp[: b.depth_index] = z[: b.depth_index]
            m = b.restore_mean(tmp)
            if self.kind == "linear":
                m[self.extra] = z[b.depth_index :]
        q = (m.astype(float) - b.basis.center) @ b.basis.axes
        v = np.r_[q, ld - b.basis.log_depth]
        raw = C + np.outer(v, v)
        tail = np.r_[ld, C[-1, -1] + ld**2, raw[a[:-1], t[:-1]]]
        full = b.ref.marginal.expand(np.r_[m, tail]).astype(float)
        full[3 * len(m) :] = tail
        return full, hist, C
