"""A single continuous population state for location, shape and marginal innovations."""

from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.local.mixed import DepthLocal
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.compact import Graph
from src.nn.pop_fm.beta.compact.curve import Curve
from src.nn.pop_fm.beta.compact.moments import Margins
from src.nn.pop_fm.beta.compact.reliability import Reliability
from src.nn.pop_fm.beta.compact.spectral import Spectrum
from src.nn.pop_fm.beta.compact.switches import adjust
from src.nn.pop_fm.beta.allocation.allocation import Allocated
from src.nn.scp_fm.composition import ProfileCoordinates, ProfileFlow, ProfileProjection
from src.nn.scp_fm.phi import Phi


@dataclass(frozen=True)
class Observations(ProfileProjection):
    curve: Curve
    spectrum: Spectrum | None
    margins: Margins | None
    reliability: Reliability | None
    blend: str
    level: float

    def __post_init__(self):
        if (
            (self.margins is None) != (self.reliability is None)
            or (
                self.margins is not None
                and (
                    self.margins.width != len(self.reliability.center)
                    or self.margins.genes != len(self.curve.mean)
                )
            )
            or self.blend not in ("fixed", "adaptive")
            or not 0 <= self.level <= 1
        ):
            raise ValueError("Inconsistent marginal projection")

    @property
    def ns(self):
        return 0 if self.spectrum is None else self.spectrum.width

    @property
    def nm(self):
        return 0 if self.margins is None else self.margins.width

    @property
    def width(self):
        return super().width + self.ns + self.nm

    def save(self, path):
        super().save(path)
        d = Path(path).parent
        self.curve.save(d / "curve.npz")
        if self.ns:
            self.spectrum.save(d / "spectrum.npz")
        if self.nm:
            self.margins.save(d / "margins.npz")
            self.reliability.save(d / "reliability.npz")
        np.savez(
            d / "extension.npz",
            ns=self.ns,
            nm=self.nm,
            blend=self.blend,
            level=self.level,
        )

    @classmethod
    def load(cls, path):
        u = ProfileProjection.load(path)
        d = Path(path).parent
        with np.load(d / "extension.npz", allow_pickle=False) as r:
            ns, nm, blend, level = (r[k].item() for k in ("ns", "nm", "blend", "level"))
        v = cls(
            u.axes,
            u.profile,
            Curve.load(d / "curve.npz"),
            Spectrum.load(d / "spectrum.npz") if ns else None,
            Margins.load(d / "margins.npz") if nm else None,
            Reliability.load(d / "reliability.npz") if nm else None,
            blend,
            level,
        )
        if ns != v.ns or nm != v.nm:
            raise ValueError("Wrong marginal or spectral width")
        return v


@dataclass
class Coordinates:
    primary: ProfileCoordinates
    b: Allocated
    op: Observations

    @property
    def width(self):
        return self.primary.width + self.op.ns + self.op.nm

    @property
    def sections(self):
        v = list(self.primary.sections)
        j = self.primary.width
        for n in (self.op.ns, self.op.nm):
            if n:
                v.append(np.arange(j, j + n))
                j += n
        return v

    @property
    def core(self):
        return self.primary.core

    @property
    def profile(self):
        return self.primary.profile

    @property
    def main(self):
        return self.primary.main

    @property
    def start(self):
        return self.primary.start

    @property
    def j(self):
        return self.primary.j

    @property
    def cross(self):
        return self.primary.cross

    def parts(self, x):
        if x.shape[-1] != self.width or not np.isfinite(x).all():
            raise ValueError("Invalid population state")
        j = self.primary.width
        return x[..., :j], x[..., j : j + self.op.ns], x[..., j + self.op.ns :]

    def split(self, x):
        return self.primary.split(self.parts(x)[0])

    def reference(self, raw):
        # Mean and log-depth moments are copied by the sparse graph. Its
        # unobserved covariances play no part in predicting gene margins.
        cut = self.b.depth_index + 2
        y = raw[..., :cut].reshape(-1, cut)
        v = []
        for start in range(0, len(y), 64):
            z = np.pad(y[start : start + 64], ((0, 0), (0, self.b.width - cut)))
            v.append(self.op.margins.take(self.b.lift(z)))
        return np.concatenate(v).reshape(*raw.shape[:-1], self.op.nm)

    def transform(self, x):
        a, s, r = self.parts(x)
        if self.op.nm:
            r = r.astype(float) - self.reference(a)
        return np.concatenate([self.primary.transform(a), s, r], -1)

    def restore(self, x, expand=False):
        a, s, r = self.parts(x)
        u = self.primary.restore(a, expand=expand)
        if self.op.nm:
            r = r.astype(float) + self.reference(u)
        return np.concatenate([u, s, r], -1)

    def calibrate(self, control, draws, method="fixed"):
        a, s, r = self.parts(control)
        scale, weights = self.primary.calibrate(a, self.parts(draws)[0], method)
        for v in (s, r):
            if v.shape[-1]:
                w = np.sqrt(0.04 / v.var(0, dtype=float).sum().clip(1.0e-12))
                scale = np.r_[scale, np.repeat(w, v.shape[-1])]
                weights = [*weights, 0.04]
        return scale, weights


class AugmentedFlow(ProfileFlow):
    position_type = Allocated
    cross_type = Graph
    stats_type = DepthLocal
    observation_type = Observations
    chart_type = Coordinates

    @cached_property
    def chart(self):
        u = self.field.codec
        return self.chart_type(
            ProfileCoordinates.build(u, self.stats), u.model.codec, u.hist
        )

    @classmethod
    def fit_from(
        cls,
        parent,
        train,
        profiles,
        curve,
        spectral=None,
        marginal=None,
        measurements=None,
        multiplier=None,
    ):
        if type(parent) is not ProfileFlow:
            raise ValueError("Expected a population profile flow")
        u = parent.field.codec
        g = u.model
        spectra, c, t = (None, None, None) if spectral is None else spectral
        margin, rel, style, level = (
            (None, None, "fixed", 1.0) if marginal is None else marginal
        )
        op = cls.observation_type(
            u.hist.axes, u.hist.profile, curve, spectra, margin, rel, style, level
        )
        codec = replace(u, hist=op)

        def raw(a, b, h, q, k):
            items = [g.cross.take(g.codec.take(a)), u.hist.take(b), h]
            if op.ns:
                items.append(q)
            if op.nm:
                if measurements is None or measurements[k].shape[-1] < op.nm:
                    raise ValueError("Need unrounded training measurements")
                items.append(measurements[k][..., : op.nm])
            return np.concatenate(items, axis=-1).astype("f")

        ctrl = raw(train["controls"], train["hc"], profiles["controls"], c, 0)
        target = raw(train["full"], train["high"], profiles["full"], t, 1)
        index = g.train["idx"]
        direct = train["full"][np.arange(len(index)), 0, index]
        chart = cls.chart_type(parent.chart, g.codec, op)
        field = Phi.fit(
            codec,
            ctrl,
            target[:, 1:],
            target[:, 0],
            direct,
            train["weights"],
            rank=parent.field.basis.shape[1],
            chart=chart,
            multiplier=multiplier,
        )
        return cls(
            field, parent.stats, parent.local_strength, parent.depth_strength, True
        )

    @classmethod
    def load(cls, path):
        p = Path(path)
        with np.load(p / "mixture.npz", allow_pickle=False) as f:
            u, v, r = [f[k].item() for k in ["local", "depth", "residual"]]
        if not r:
            raise ValueError("Expected residual shape chart")
        field = Phi.load(p, cls.position_type, cls.cross_type, cls.observation_type)
        m = cls(field, cls.stats_type.load(p / "local.npz"), u, v, True)
        if (
            m.width != m.chart.width
            or len(m.field.scale) != m.width
            or len(m.genes) != len(m.chart.op.curve.mean)
        ):
            raise ValueError("Incompatible model components")
        return m

    def encode(self, counts):
        op = self.chart.op
        a = [super().encode(counts)]
        if op.ns:
            v = self.codec.basis.projected(pad(counts)).astype(float)
            a.append(op.spectrum.encode(v))
        if op.nm:
            a.append(op.margins.encode(counts))
        return np.concatenate(a).astype("f")

    def targets(self, y, fix=True, *, curve=True, margins="model"):
        if margins not in ("model", "shared", "off", "full"):
            raise ValueError("Unknown marginal readout")
        full, h = self.lift(y, fix)
        op = self.chart.op
        _, s, r = self.chart.parts(y / self.field.scale + self.field.center)
        if op.nm and margins != "off":
            if margins != "full":
                style = op.blend if margins == "model" else "shared"
                r = op.reliability.blend(r, style, op.level)
            full = op.margins.apply(full, r + op.margins.take(full))
        if curve:
            full = op.curve.apply(full, "moving", "large")
        return full, h, s

    def decode(
        self,
        y,
        seed=17,
        n=128,
        sweeps=4,
        fix=True,
        strength=0.1,
        profile_sweeps=1,
        *,
        curve=True,
        margins="model",
        spectral=1.0,
        preserve=7,
    ):
        full, h, s = self.targets(y, fix, curve=curve, margins=margins)
        op = self.chart.op
        reader = self.codec.reader(h, seed, n)
        a = reader.marginal(full)

        def move(x, d):
            return op.spectrum.solve(x, d, s, spectral, preserve=preserve)[0]

        b = reader.shape(
            a, full, sweeps, projection=move if op.ns and spectral else None
        )
        if not strength or not profile_sweeps:
            return b
        return adjust(
            b,
            self.codec.basis.axes,
            self.chart.profile,
            self.profile_at(y),
            seed,
            strength,
            profile_sweeps,
        )[0]


def margin_bank(op, bg, x, train, workers=1):
    """Aggregate the same feature rows in training and at inference."""
    from concurrent.futures import ThreadPoolExecutor

    sizes = train["sizes"]
    seed = int(train["seed"])
    if sum(sizes) != len(x):
        raise ValueError("Wrong target panel")
    edges = np.r_[0, np.cumsum(sizes)]

    def control(i):
        rng = np.random.default_rng([seed, 3, i])
        return op.encode(bg[rng.integers(len(bg), size=128)])

    def group(i):
        rng = np.random.default_rng([seed, 2, i])
        a = x[edges[i] : edges[i + 1]]
        y = np.empty((len(a), op.width))
        for j in range(0, len(a), 256):
            y[j : j + 256] = op.features(a[j : j + 256])
        return np.stack(
            [y.mean(0)]
            + [
                y[rng.integers(len(a), size=128)].mean(0)
                for _ in range(train["full"].shape[1] - 1)
            ]
        )

    with ThreadPoolExecutor(workers) as pool:
        c = np.stack(list(pool.map(control, range(len(train["controls"])))))
        q = np.stack(list(pool.map(group, range(len(sizes)))))
    return c, q.astype("f")
