"""Compact additive readout of detection and expression dispersion at fixed means."""

from dataclasses import dataclass

import numpy as np

modes = ("joint", "detection", "second", "raw")


def marginal_errors(real, base, g):
    v = real[..., 2 * g : 3 * g] - real[..., :g] ** 2
    u = base[..., 2 * g : 3 * g] - base[..., :g] ** 2
    return np.stack([real[..., g : 2 * g] - base[..., g : 2 * g], v - u], -1)


def enforce(m, p, s):
    prob = np.maximum(p.clip(0, 1), m / 9.211)
    second = np.minimum(np.maximum(s, m * m / np.maximum(prob, 1.0e-9)), 9.211 * m)
    return prob, second


def design(z, g, ix):
    return np.stack([z[..., i * g + ix] for i in range(3)], -1).astype(float)


def obs(x, ld, coef, depth):
    # Each channel is a linear functional of population sums.
    return (
        (x * coef[:, :3]).sum(-1)
        + ld[..., 0, None] * coef[:, 3]
        + (ld[..., 1, None] - 2 * depth * ld[..., 0, None]) * coef[:, 4]
    )


def estimate(x, h, ld, k, depth, weight, mode):
    # x, h shape n x block x (mean, detected, uncentered second moment)
    y = x[..., 1:] - h[..., 1:]
    y[..., 1] -= x[..., 0] ** 2 - h[..., 0] ** 2
    u = np.zeros((len(k), 5, 2))
    u[:, 1:3, :] = np.eye(2)
    if mode == "raw":
        u[:, 0, 1] = -2 * x[..., 0].mean(0)
    else:
        u[:, [0, 3, 4], :] = -k[:, 1:, :]
    v = np.stack([obs(x, ld, u[..., j], depth) for j in range(2)], -1) / weight
    w = np.stack([obs(h, ld, u[..., j], depth) for j in range(2)], -1) / weight
    e = v - w
    if mode == "joint":
        z = (v - v.mean(0)).transpose(1, 0, 2)
        axis = np.linalg.eigh(z.transpose(0, 2, 1) @ z)[1][:, :, -1]
    elif mode in ("detection", "second"):
        axis = np.eye(2)[np.full(len(k), int(mode == "second"))]
    elif mode == "raw":
        z = e.transpose(1, 2, 0)
        r = z @ e.swapaxes(0, 1) / len(e)
        q = z @ (y / weight).swapaxes(0, 1) / len(e)
        d, a = np.linalg.eigh(r)
        inv = (a * (d + 1.0e-7).clip(1.0e-7)[:, None, :] ** (-0.5)) @ a.transpose(
            0, 2, 1
        )
        s = inv @ q
        best = np.linalg.eigh(s @ s.transpose(0, 2, 1))[1][:, :, -1]
        axis = (inv @ best[..., None])[..., 0]
        axis /= np.linalg.norm(axis, axis=1, keepdims=True).clip(1.0e-9)
    else:
        raise ValueError("Unknown marginal observation")
    axis *= np.where(axis[:, 0] < 0, -1.0, 1.0)[:, None]
    coef = (u @ (axis / weight)[..., None])[..., 0]
    # Center for conditioning; do not normalize low-signal genes independently.
    offset = obs(x, ld, coef, depth).mean(0)
    delta = np.sum(e * axis, axis=-1)
    gain = (delta[..., None] * y).mean(0) / ((delta**2).mean(0)[:, None] + 1.0e-6)
    a = h[..., 1:] + delta[..., None] * gain
    p, s = enforce(h[..., 0], a[..., 0], a[..., 1])
    change = np.stack([p, s], axis=-1) - h[..., 1:]
    benefit = ((abs(y) - abs(y - change)) / weight).mean((0, 2))
    return coef, gain, offset, benefit


@dataclass(frozen=True)
class Margins:
    genes: int
    indices: np.ndarray
    coef: np.ndarray
    gain: np.ndarray
    offset: np.ndarray
    benefit: np.ndarray
    depth: float
    mode: str

    def __post_init__(self):
        q = self.width
        if (
            self.genes < q
            or self.indices.shape != (q,)
            or self.indices.dtype.kind not in "iu"
            or q < 1
            or min(self.indices) < 0
            or max(self.indices) >= self.genes
            or len(np.unique(self.indices)) != q
            or self.coef.shape != (q, 5)
            or self.gain.shape != (q, 2)
            or self.offset.shape != (q,)
            or self.benefit.shape != (q,)
            or self.mode not in modes
            or not np.isfinite(self.depth)
            or not all(
                np.isfinite(v).all()
                for v in (self.coef, self.gain, self.offset, self.benefit)
            )
        ):
            raise ValueError("Invalid marginal projection")

    @property
    def width(self):
        return len(self.indices)

    @classmethod
    def fit(cls, real, base, reference, mode):
        g = reference.genes
        if (
            real.ndim != 2
            or len(real) < 4
            or base.shape != real.shape
            or real.shape[1] < 3 * g + 2
            or reference.coef.shape != (g, 4, 2)
            or mode not in modes
            or not np.isfinite(real).all()
            or not np.isfinite(base).all()
        ):
            raise ValueError("Expected aligned training marginal statistics")
        weight = (
            abs(marginal_errors(real.astype(float), base.astype(float), g))
            .mean((0, 1))
            .clip(1e-7)
        )
        ld = real[:, 3 * g : 3 * g + 2].astype(float)
        r = []
        for i in range(0, g, 512):
            ix = np.arange(i, min(i + 512, g))
            r.append(
                estimate(
                    design(real, g, ix),
                    design(base, g, ix),
                    ld,
                    reference.coef[ix].astype(float),
                    reference.depth,
                    weight,
                    mode,
                )
            )
        coef, gain, offset, benefit = [np.concatenate(h) for h in zip(*r, strict=True)]
        o = np.argsort(-benefit, kind="stable")
        return cls(g, o, coef[o], gain[o], offset[o], benefit[o], reference.depth, mode)

    def prefix(self, n):
        if not 0 < n <= self.width:
            raise ValueError("Invalid marginal budget")
        return Margins(
            self.genes,
            self.indices[:n],
            self.coef[:n],
            self.gain[:n],
            self.offset[:n],
            self.benefit[:n],
            self.depth,
            self.mode,
        )

    def take(self, full):
        g = self.genes
        if full.shape[-1] < 3 * g + 2 or not np.isfinite(full).all():
            raise ValueError("Expected finite raw summary")
        x = design(full, g, self.indices)
        y = (
            obs(x, full[..., 3 * g : 3 * g + 2].astype(float), self.coef, self.depth)
            - self.offset
        )
        return y.astype("f")

    def features(self, x):
        """Form the per-cell linear combination before any rounding of moments."""
        if (
            x.ndim != 2
            or x.shape[1] != self.genes
            or not len(x)
            or x.dtype.kind not in "iu"
            or np.any(x < 0)
        ):
            raise ValueError("Expected count population")
        d = x.sum(1, dtype=float)
        if np.any(d <= 0):
            raise ValueError("Empty cell")
        ld = np.log(d)[:, None]
        h = (
            np.log1p(x[:, self.indices] * (10000.0 / d[:, None]))
            .astype("f")
            .astype(float)
        )
        a, b, c, u, v = self.coef.T
        return (
            h * (a + c * h)
            + b * (h > 0)
            + ld * (u + v * (ld - 2 * self.depth))
            - self.offset
        )

    def encode(self, x):
        return self.features(x).mean(0, dtype=float).astype("f")

    def apply(self, full, code, strength=1.0, *, report=False):
        if (
            code.shape != (*full.shape[:-1], self.width)
            or not np.isfinite(code).all()
            or not 0 <= strength <= 1
        ):
            raise ValueError("Inconsistent marginal target")
        g = self.genes
        j = self.indices
        result = full.astype(float, copy=True)
        gap = (code.astype(float) - self.take(full)) * strength
        p = full[..., j + g] + gap * self.gain[:, 0]
        s = full[..., j + 2 * g] + gap * self.gain[:, 1]
        a, b = enforce(full[..., j].astype(float), p, s)
        result[..., j + g] = a
        result[..., j + 2 * g] = b
        if report:
            return result, (abs(p - a) > 1.0e-8) | (abs(s - b) > 1.0e-8)
        return result

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as a:
            return cls(**{k: (v.item() if not v.ndim else v) for k, v in a.items()})
