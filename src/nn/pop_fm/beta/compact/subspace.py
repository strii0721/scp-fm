"""Project measured marginal residuals onto a shared training-only subspace."""

from dataclasses import dataclass, replace

import numpy as np

from src.nn.pop_fm.beta.compact.moments import enforce, marginal_errors


def features(z, b, cross):
    """Existing depth, location scores and 49 graph-completed standard deviations."""
    cov = cross.matrix(cross.take(z))
    sd = np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1).clip(0))
    return np.concatenate((z[..., b.n_mean : b.depth_index + 2], sd), -1).astype(float)


def channels(x, mu, both):
    """Linear measurements. The training reference mu is fixed."""
    g = len(mu)
    s = x[..., 2 * g : 3 * g] - 2.0 * mu * x[..., :g]
    if both:
        return np.concatenate([x[..., g : 2 * g], s], -1)
    return s


def residuals(real, base, mu, weight, both):
    a = channels(real, mu, both)
    a -= channels(base, mu, both)
    return a / weight


def sample_axes(z, k):
    """Leading right singular vectors using the observation Gram matrix."""
    if not 0 < k < min(z.shape):
        raise ValueError("Unsupported rank")
    s, u = np.linalg.eigh(z @ z.T)
    if s[-k] < 1e-12 * s[-1] or s[-1] <= 0:
        raise ValueError("Insufficient data rank")
    return (z.T @ u[:, -1 : -k - 1 : -1]) / np.sqrt(s[-1 : -k - 1 : -1])


@dataclass(frozen=True)
class Subspace:
    both: bool
    mu: np.ndarray
    weight: np.ndarray
    axes: np.ndarray
    center: np.ndarray
    offset: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    beta: np.ndarray
    gain: np.ndarray

    @property
    def width(self):
        return len(self.gain)

    def __post_init__(self):
        g = len(self.mu)
        p = g * (1 + int(self.both))
        if (
            not all(np.isfinite(v).all() for v in vars(self).values())
            or self.axes.shape != (p, self.width)
            or self.weight.shape != (p,)
            or self.center.shape != (p,)
            or self.offset.shape != (p,)
            or self.mean.shape != self.scale.shape
            or self.beta.shape != (len(self.mean), self.width)
            or min(self.scale) <= 0
            or min(self.weight) <= 0
            or not np.all((self.gain >= 0) & (self.gain <= 1))
        ):
            raise ValueError("Inconsistent subspace")

    @classmethod
    def fit(cls, real, base, f, targets, curve, k, both):
        """Columns are the whole condition and independent draws from its cell bank."""
        n, d, h = real.shape
        mu = curve.mean
        g = len(mu)
        if (
            base.shape != real.shape
            or f.shape[:2] != (n, d)
            or targets.shape != (n,)
            or h < g * 3
            or d < 3
        ):
            raise ValueError("Expected aligned training summaries")
        w = np.mean(
            abs(marginal_errors(real[:, 1:], base[:, 1:], g)), axis=(0, 1, 2)
        ).clip(1e-7)
        weight = np.repeat(w if both else w[-1:], g)
        v = residuals(real, base, mu, weight, both)
        for j in range(1 + int(both)):
            v[np.arange(n), :, targets + j * g] = 0
        center = v[:, 0].mean(0)
        v -= center
        axes = sample_axes(np.vstack([v[:, 0], v[:, 1:].mean(1)]), k)
        coeff = v @ axes
        mean = f[:, 0].mean(0)
        scale = f[:, 0].std(0).clip(1e-6)
        a = (f - mean) / scale
        x = a[:, 0]
        beta = np.linalg.solve(x.T @ x + np.eye(x.shape[-1]) * n, x.T @ coeff[:, 0])
        r = coeff - a @ beta
        signal = np.mean(r[:, 0] ** 2, axis=0)
        noise = r[:, 1:].var(axis=1, ddof=1).mean(0)
        gain = signal / (signal + noise).clip(1e-10)
        offset = curve.variance - mu**2
        if both:
            offset = np.r_[curve.probability, offset]
        return cls(both, mu, weight, axes, center, offset, mean, scale, beta, gain)

    def take(self, x):
        return (
            (channels(x, self.mu, self.both) - self.offset) / self.weight
        ) @ self.axes

    def predict(self, f):
        return ((f - self.mean) / self.scale) @ self.beta

    def shorten(self, k):
        if not 0 < k <= self.width:
            raise ValueError("Unknown rank")
        return replace(
            self, axes=self.axes[:, :k], beta=self.beta[:, :k], gain=self.gain[:k]
        )

    def correction(self, residual, f, kind):
        if kind == "center":
            return self.center
        if kind == "project":
            return residual @ self.axes.T
        beta = self.predict(f)
        if kind == "regress":
            return self.center + beta @ self.axes.T
        shrink = {"raw": 1.0, "half": 0.5, "adapt": self.gain}
        if kind not in shrink:
            raise ValueError("Unknown readout")
        c = beta + (residual - self.center @ self.axes - beta) * shrink[kind]
        return self.center + c @ self.axes.T

    def restore(self, base, residual, f, kind, protect):
        g = len(self.mu)
        x = base.astype(float, copy=True)
        correction = self.correction(residual, f, kind) * self.weight
        m = x[..., :g]
        p = x[..., g : 2 * g]
        s = x[..., 2 * g : 3 * g]
        if self.both:
            p += (1.0 - protect) * correction[..., :g]
        s += (1.0 - protect) * correction[..., -g:]
        x[..., g : 2 * g], x[..., 2 * g : 3 * g] = enforce(m, p, s)
        return x

    def save(self, path):
        np.savez(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(**{k: (v.item() if v.ndim == 0 else v) for k, v in f.items()})
