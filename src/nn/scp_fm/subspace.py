"""Transport additive projections of marginal shape relative to the base readout."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.compact.curve import Curve
from src.nn.pop_fm.beta.compact.subspace import Subspace, features
from src.nn.scp_fm.augmented import AugmentedFlow, Coordinates, Observations
from src.nn.scp_fm.composition import ProfileProjection


class Projection(Subspace):
    def features(self, x):
        if (
            x.ndim != 2
            or x.shape[1] != len(self.mu)
            or not len(x)
            or x.dtype.kind not in "iu"
            or x.min() < 0
            or np.any(x.sum(1, dtype=float) <= 0)
        ):
            raise ValueError("Expected integer count rows with positive depth")
        m = expression(pad(x)).astype(float)
        h = m * (m - 2 * self.mu)
        if self.both:
            h = np.concatenate([m > 0, h], -1)
        return ((h - self.offset) / self.weight) @ self.axes

    def encode(self, x):
        return self.features(x).mean(0, dtype=float).astype("f")


@dataclass(frozen=True)
class Projected(Observations):
    def __post_init__(self):
        if (
            self.spectrum is not None
            or not isinstance(self.margins, Projection)
            or self.reliability is not None
            or not np.array_equal(self.margins.mu, self.curve.mean)
        ):
            raise ValueError("Incompatible projected population measurements")

    def save(self, path):
        ProfileProjection.save(self, path)
        d = Path(path).parent
        self.curve.save(d / "curve.npz")
        self.margins.save(d / "projection.npz")

    @classmethod
    def load(cls, path):
        u = ProfileProjection.load(path)
        d = Path(path).parent
        return cls(
            u.axes,
            u.profile,
            Curve.load(d / "curve.npz"),
            None,
            Projection.load(d / "projection.npz"),
            None,
            "fixed",
            1.0,
        )


class Innovation(Coordinates):
    def reference(self, raw):
        cut = self.b.depth_index + 2
        y = raw[..., :cut].reshape(-1, cut)
        result = []
        for i in range(0, len(y), 64):
            z = np.pad(y[i : i + 64], ((0, 0), (0, self.b.width - cut)))
            h = self.op.curve.apply(self.b.lift(z), "moving", "large")
            result.append(self.op.margins.take(h))
        return np.concatenate(result).reshape(*raw.shape[:-1], self.op.nm)


class ProjectionFlow(AugmentedFlow):
    observation_type = Projected
    chart_type = Innovation

    def targets(self, y, fix=True, *, curve=True, margins="model"):
        if not curve or margins not in ("model", "off", "shared", "adapt"):
            raise ValueError("Unknown readout")
        full, h = self.lift(y, fix)
        op = self.chart.op
        sub = op.margins
        raw, sp, r = self.chart.parts(y / self.field.scale + self.field.center)
        base = op.curve.apply(full, "moving", "large")
        if margins == "off":
            return base, h, sp
        if margins == "shared":
            # The unscaled control/response difference of the fitted field.
            r = (
                self.field.mean[-sub.width :] / self.field.scale[-sub.width :]
                + self.field.center[-sub.width :]
            )
        f = None
        if margins == "adapt":
            f = features(
                self.chart.cross.expand(raw[: self.chart.main]),
                self.chart.b,
                self.chart.cross,
            )
        w = op.curve.weight(base, "large")
        target = sub.restore(
            base, r, f, "adapt" if margins == "adapt" else "project", w
        )
        return target, h, sp


def learn(model, train, curve, k):
    """Learn the basis from whole conditions and bootstrap draws 5-8 only."""
    b = model.field.codec.model.codec
    g = len(b.avg)
    real = []
    base = []
    f = []
    for i in (0, 5, 6, 7, 8):
        a = train["full"][:, i]
        z = b.take(a)
        real.append(a[:, : 3 * g].astype(float))
        base.append(curve.apply(b.lift(z), "moving", "large")[:, : 3 * g].copy())
        f.append(features(z, b, model.chart.cross))
    return Projection.fit(
        *[np.stack(v, axis=1) for v in (real, base, f)],
        model.field.codec.model.train["idx"],
        curve,
        k,
        False,
    )
