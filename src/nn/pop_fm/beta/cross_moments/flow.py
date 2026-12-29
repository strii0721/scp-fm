"""Fixed affine count-population bottleneck and analytic conditional flow matching.

All inputs to a fitted flow are aggregate population coordinates and a
training-control descriptor. No cell-level pairing is estimated.
"""

from dataclasses import dataclass

import numpy as np


def kernel(a, b, kind):
    a = np.atleast_2d(a).astype(float)
    b = np.atleast_2d(b).astype(float)
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-8)
    k = a @ b.T
    if kind == "linear":
        return k
    if kind == "poly":
        return (k + k * k) / 2
    if kind == "rbf":
        return np.exp(2 * (k - 1))
    raise ValueError(kind)


def centered_flow(c0, c1, steps=16):
    """Independent coupling, row states. Return the midpoint integration operator."""
    if steps <= 0 or c0.shape != c1.shape or c0.shape != (len(c0), len(c0)):
        raise ValueError("Invalid solver shapes or steps")

    def velocity(t):
        # Normal equations for d/dt[(1-t)x0 + t x1] on centered states.
        return np.linalg.solve((1 - t) ** 2 * c0 + t * t * c1, t * c1 - (1 - t) * c0)

    x = np.eye(len(c0))
    for i in range(steps):
        mid = x + x @ velocity(i / steps) / (2 * steps)
        x += mid @ velocity((i + 0.5) / steps) / steps
    return x


def shift_depth(z, g, m, sign=-1):
    z = np.array(z, copy=True)
    j = 3 * g
    z[..., j + 1] += sign * 2 * m * z[..., j]
    return z


@dataclass(frozen=True)
class Chart:
    center: np.ndarray
    scale: np.ndarray
    directions: np.ndarray
    log_depth: float
    genes: int

    def encode(self, z):
        v = shift_depth(z - self.center, self.genes, self.log_depth)
        return (v * self.scale) @ self.directions

    def restore(self, h):
        p = self.directions
        if h.shape[-1] != p.shape[1]:
            raise ValueError("Wrong number of population coordinates")
        delta = (h @ p.T) / self.scale
        return self.center + shift_depth(delta, self.genes, self.log_depth, 1)

    def truncate(self, r):
        if not (1 <= r <= self.directions.shape[1]):
            raise ValueError("Invalid rank")
        return Chart(
            self.center,
            self.scale,
            self.directions[:, :r].copy(),
            self.log_depth,
            self.genes,
        )

    @classmethod
    def fit(cls, control, average, fit, draws, sizes, genes, rank):
        """Condition means and within-condition draws, each of 128 cells."""
        g = genes
        if fit.shape[0] < rank or np.min(sizes) <= 1:
            raise ValueError("Insufficient training data")
        m = float(control[3 * g])
        x = shift_depth(fit - average, g, m)
        d = shift_depth(average - control, g, m)
        # Estimate the variation of a 128-cell mean and remove finite-pool noise.
        emp = shift_depth(draws - fit[:, None], g, m)
        within = (
            np.mean(emp * emp, axis=1, dtype=float) * (sizes / (sizes - 1))[:, None]
        )
        total = np.mean(x * x, axis=0, dtype=float)
        signal = np.maximum(total - (128 / sizes) @ within / len(fit), 0)
        rel = signal / np.maximum(signal + within.mean(0), 1e-12)
        scale = np.sqrt(0.05 + 0.95 * rel)
        for idx in np.split(np.arange(len(scale)), [g, 2 * g, 3 * g, 3 * g + 2]):
            scale[idx] /= np.sqrt(max(total[idx].sum(), 1e-12))
        axis = d * scale
        if np.linalg.norm(axis) < 1e-12:
            raise ValueError("Control and condition average coincide")
        axis /= np.linalg.norm(axis)
        mat = x * scale
        mat -= np.outer(mat @ axis, axis)
        eig, u = np.linalg.eigh(mat @ mat.T)
        if rank > 1:
            v = mat.T @ u[:, -1:-rank:-1]
            # QR also handles a rank-deficient basis without dividing by a tiny eigenvalue.
            q = np.linalg.qr(np.column_stack((axis, v)), mode="reduced")[0]
        else:
            q = axis[:, None]
        return cls(control.copy(), scale.astype("f"), q.astype("f"), m, g)


@dataclass(frozen=True)
class PopulationFlow:
    chart: Chart
    average: np.ndarray
    descriptors: np.ndarray
    coef: np.ndarray
    kind: str
    ratios: np.ndarray
    coupling: np.ndarray

    def location(self, descriptor):
        if descriptor is None:
            return self.average.copy()
        return (
            self.average
            + (kernel(descriptor, self.descriptors, self.kind) @ self.coef)[0]
        )

    def move(self, h, descriptor, method="flow"):
        m = self.location(descriptor)
        if method == "flow":
            return m + h @ self.coupling
        if method == "translation":
            return m + h
        if method == "mean":
            return m
        raise ValueError(method)

    def readout(self, h, target=-1):
        z = self.chart.restore(h)
        if target >= 0:
            if target >= self.chart.genes:
                raise ValueError("Target index outside feature panel")
            ix = target + np.arange(3) * self.chart.genes
            z[..., ix] = self.chart.center[ix] * self.ratios
        return z

    def save(self, path):
        np.savez(
            path,
            **vars(self.chart),
            **{k: v for k, v in vars(self).items() if k != "chart"},
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            b = Chart(
                f["center"],
                f["scale"],
                f["directions"],
                float(f["log_depth"]),
                int(f["genes"]),
            )
            return cls(
                b,
                f["average"],
                f["descriptors"],
                f["coef"],
                str(f["kind"]),
                f["ratios"],
                f["coupling"],
            )
