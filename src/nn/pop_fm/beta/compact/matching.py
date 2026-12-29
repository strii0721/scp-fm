"""Matched 224-channel dictionaries for the same eight leading cell variables."""

from dataclasses import dataclass

import numpy as np

from src.nn.pop_fm.beta.local import local, nearest
from src.nn.pop_fm.beta.local.mixed import DepthLocal
from src.nn.pop_fm.beta.histograms import histogram


@dataclass
class Dictionary(DepthLocal):
    family: str
    bandwidth2: float
    retained: np.ndarray
    projected: bool = True

    def __post_init__(self):
        self.family = str(self.family)
        self.projected = bool(self.projected)
        self.bandwidth2 = float(self.bandwidth2)
        if (
            self.family not in ("soft", "wave", "radial")
            or self.bandwidth2 <= 0
            or self.retained.ndim != 2
            or self.retained.shape[0] != 224
            or not np.isfinite(self.retained).all()
        ):
            raise ValueError("Invalid feature dictionary")

    @classmethod
    def make(cls, stats, family, points):
        p = nearest(points, stats.centers)[1]
        return cls(
            **vars(stats),
            family=family,
            bandwidth2=float(np.median(p).clip(1.0e-5)),
            retained=np.empty((224, 0)),
        )

    def weights(self, x):
        p, v = local(x, self.centers)
        if self.family == "radial":
            d = (
                (x * x).sum(1)[:, None]
                + np.square(self.centers).sum(1)
                - 2 * x @ self.centers.T
            )
            p = np.exp(-0.5 * d / self.bandwidth2)
        return p, v[:, :14]

    def vector(self, x, mode="mixed"):
        if (
            mode != "mixed"
            or x.ndim != 2
            or x.shape[1] != 8
            or not len(x)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Expected standardized depth and seven scores")
        if self.family == "wave":
            u = x @ self.directions[:, :112]
            h = np.r_[np.cos(u).mean(0), np.sin(u).mean(0)]
        else:
            p, r = self.weights(x)
            h = (p.T @ r / len(x)).ravel()
        return np.r_[histogram(x[:, :1], self.grid), h]

    def error(self, diff):
        if self.projected:
            residual = diff @ self.retained
            return residual @ residual, residual @ self.retained.T
        return diff @ diff, diff

    def mixed_loss(self, y, target):
        if self.family == "wave":
            q = self.directions[:, :112]
            u = y @ q
            a, b = np.cos(u), np.sin(u)
            err, e = self.error(np.r_[a.mean(0), b.mean(0)] - target)
            return err, (a * e[112:] - b * e[:112]) @ q[1:].T
        p, w = self.weights(y)
        err, e = self.error((p.T @ w / len(y)).ravel() - target)
        e = e.reshape(16, 14)
        r = w @ e.T
        if self.family == "soft":
            g = (p * (r - (p * r).sum(-1, keepdims=True))) @ self.centers[:, 1:]
        else:
            a = p * r
            g = (
                a @ self.centers[:, 1:] - y[:, 1:] * a.sum(1, keepdims=True)
            ) / self.bandwidth2
        dr = p @ e
        g += dr[:, 2:9]
        g[:, :5] += y[:, 1:6] * dr[:, 9:14]
        return err, g
