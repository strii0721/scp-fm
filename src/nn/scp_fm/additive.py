"""An invertible affine coordinate system for the entire FM state.

Sample means commute with this transform. A learned path may still leave
the set of valid population moments. Repair is separate from inversion.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.nn.scp_fm.composition import ProfileCoordinates, ProfileFlow
from src.nn.scp_fm.phi import Phi


def completed(a):
    u = a.reshape(*a.shape[:-1], -1, 32).astype(float)
    return np.concatenate([u, 1.0 - u.sum(-1, keepdims=True)], -1)


def simplex(a):
    """Euclidean simplex projection in all 33 bins, last bin implicit."""
    p = completed(a)
    d = np.sort(p, axis=-1)[..., ::-1]
    cut = (np.cumsum(d, axis=-1) - 1.0) / np.arange(1, 34)
    tau = cut.max(axis=-1, keepdims=True)
    return np.maximum(p - tau, 0.0)[..., :-1].reshape(a.shape)


@dataclass
class LinearCoordinates(ProfileCoordinates):
    origin: np.ndarray
    diag: np.ndarray
    inputs: np.ndarray
    linear: np.ndarray
    intercept: np.ndarray
    mode: str

    additive = True

    @property
    def loc(self):
        return slice(self.main + 32, self.core.width)

    def shift(self, x):
        c = self.cross
        u = x[..., self.j - c.p + 1 : self.j + 1].copy().astype(float)
        u[..., -1] -= c.ld
        a = u @ c.rotation
        b = self.origin
        t = a[..., None, :] * b[:, None] + a[..., :, None] * b[None, :] - np.outer(b, b)
        v = c.pack(*c.parts(t))
        v[..., 0] += 2 * c.ld * x[..., self.j].astype(float) - c.ld**2
        return v

    @classmethod
    def fit(cls, template, source, train, mode):
        if mode not in ("raw", "affine"):
            raise ValueError("Unexpected coordinate type")
        c = template.cross
        j = template.j
        diag = np.ones(template.width)
        m = template.main
        nloc = template.core.width - m - 32
        inputs = np.r_[
            j, np.arange(j - c.p + 1, j - c.p + 8), np.arange(j + 1, j + 1 + 36)
        ].astype(int)
        obj = cls(
            template.core,
            template.profile,
            np.zeros(c.p),
            diag,
            inputs,
            np.zeros((len(inputs), nloc)),
            np.zeros(nloc),
            mode,
        )
        if mode == "raw":
            return obj
        x = source.astype(float)
        u = x[:, j - c.p + 1 : j + 1].copy()
        u[:, -1] -= c.ld
        obj.origin = (u @ c.rotation).mean(0)
        r = x[:, j + 1 : m] - obj.shift(x)
        s = c.unpack(r.mean(0))
        var = np.r_[np.diag(s[0]), s[2]].clip(1.0e-6)
        w = np.sqrt(var[:, None] + var[None, :])
        diag[j + 1 : m] = 1.0 / c.pack(*c.parts(w))
        for sl in [slice(m, m + 32), slice(template.core.width, template.width)]:
            diag[sl] = 1.0 / np.sqrt(x[:, sl].mean(0).clip(0.002))
        # Approximate the nonlinear local reference by a fixed affine predictor.
        a = np.concatenate([x, train.reshape(-1, template.width)], axis=0)
        y = template.core.reference(a[:, :m]) @ template.core.projection.axes
        b = obj.transform(a)[:, inputs]
        avg = b.mean(0)
        sd = b.std(0).clip(1.0e-5)
        q = (b - avg) / sd
        op = np.linalg.solve(
            q.T @ q + 0.001 * len(q) * np.eye(len(inputs)), q.T @ (y - y.mean(0))
        )
        obj.linear = op / sd[:, None]
        obj.intercept = y.mean(0) - avg @ obj.linear
        return obj

    def transform(self, x):
        self.split(x)
        u = x.astype(float)
        u[..., self.j + 1 : self.main] -= self.shift(x)
        u *= self.diag
        u[..., self.loc] -= u[..., self.inputs] @ self.linear + self.intercept
        return u

    def restore(self, y, expand=False):
        self.split(y)
        v = y.astype(float)
        v[..., self.loc] += v[..., self.inputs] @ self.linear + self.intercept
        v /= self.diag
        v[..., self.j + 1 : self.main] += self.shift(v)
        return self.expand_code(v) if expand else v

    def project(self, x):
        self.split(x)
        u = x.astype(float)
        c = self.cross
        a = x[..., : self.main].astype(float)
        u[..., : self.main] = c.convert(c.convert(a), True)
        for sl in [
            slice(self.main, self.main + 32),
            slice(self.core.width, self.width),
        ]:
            u[..., sl] = simplex(u[..., sl])
        return u

    def repair_costs(self, x):
        u = self.project(x)
        a = x[..., : self.main]
        v, m = self.cross.block(a)
        r = np.linalg.norm(
            u[..., self.j + 1 : self.main] - x[..., self.j + 1 : self.main], axis=-1
        ) / np.linalg.norm(v - m, axis=-1).clip(1.0e-10)

        def neg(z):
            return (-completed(z)).clip(0.0).sum(-1).mean(-1)

        return np.stack(
            [
                r,
                neg(x[..., self.main : self.main + 32]),
                neg(x[..., self.core.width :]),
            ],
            -1,
        )

    def expand_code(self, x):
        v = self.project(x)
        b = self.core.reference(v[..., : self.main])
        a = self.core.projection.axes
        h = b + (v[..., self.loc] - b @ a) @ a.T
        return np.concatenate(
            [v[..., : self.main + 32], h, v[..., self.core.width :]], -1
        )

    def save(self, path):
        np.savez(
            path,
            **{k: v for k, v in vars(self).items() if k not in ("core", "profile")},
        )

    @classmethod
    def load(cls, path, template):
        with np.load(path, allow_pickle=False) as f:
            data = dict(f)
        data["mode"] = str(data["mode"].item())
        obj = cls(template.core, template.profile, **data)
        if (
            obj.diag.shape != (obj.width,)
            or np.any(obj.diag <= 0)
            or not np.isfinite(obj.diag).all()
            or obj.mode not in ("affine", "raw")
            or obj.origin.shape != (obj.cross.p,)
        ):
            raise ValueError("Invalid coordinate calibration")
        return obj


@dataclass
class AdditiveFlow(ProfileFlow):
    mapping: LinearCoordinates

    @property
    def chart(self):
        return self.mapping

    @classmethod
    def fit_from(cls, parent, train, profile_tables, mode="affine"):
        codec = parent.field.codec
        m = codec.model

        def raw(x, y, z):
            return np.concatenate(
                [m.cross.take(m.codec.take(x)), codec.hist.take(y), z], axis=-1
            ).astype("f")

        ctrl = raw(train["controls"], train["hc"], profile_tables["controls"])
        u = raw(train["full"], train["high"], profile_tables["full"])
        idx = m.train["idx"]
        direct = train["full"][np.arange(len(idx)), 0, idx]
        chart = LinearCoordinates.fit(parent.chart, ctrl, u, mode)
        field = Phi.fit(
            codec,
            ctrl,
            u[:, 1:],
            u[:, 0],
            direct,
            train["weights"],
            rank=parent.field.basis.shape[1],
            chart=chart,
        )
        return cls(
            field,
            parent.stats,
            parent.local_strength,
            parent.depth_strength,
            True,
            chart,
        )

    def expand(self, y):
        return self.chart.restore(
            y / self.field.scale + self.field.center, expand=True
        )[..., : -self.chart.profile.width].astype("f")

    def profile_at(self, y):
        return simplex(
            self.chart.split(
                self.chart.restore(y / self.field.scale + self.field.center)
            )[1]
        )

    def save(self, path):
        super().save(path)
        self.chart.save(Path(path) / "affine.npz")

    @classmethod
    def load(cls, path):
        m = ProfileFlow.load(path)
        chart = LinearCoordinates.load(Path(path) / "affine.npz", m.chart)
        return cls(m.field, m.stats, m.local_strength, m.depth_strength, True, chart)
