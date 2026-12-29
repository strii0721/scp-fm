"""Joint transport of an additive population state and cell composition CDFs."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.local.mixed import DepthLocal
from src.nn.pop_fm.beta.template import expression
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.compact import Graph, LocalProjection
from src.nn.pop_fm.beta.compact.composition import Composition, groups
from src.nn.pop_fm.beta.compact.switches import adjust
from src.nn.pop_fm.beta.coordinates import mass, sphere
from src.nn.pop_fm.beta.allocation.allocation import Allocated
from src.nn.scp_fm.omega import GraphCoordinates, OmegaFlow
from src.nn.scp_fm.phi import Phi


def expressions(counts, n):
    if counts.shape[1] == n:
        return expression(pad(counts))
    if counts.shape[1] == n + 1:
        return expression(counts)
    raise ValueError("Mismatched profile panel")


def profile_bank(
    basis,
    bg,
    x,
    sizes,
    train,
    mode="composition",
    *,
    workers=1,
    seed=13700,
    outside=False,
):
    """Evaluate statistics on the same training draws used by the main code."""
    center = basis.center[:-1] if outside else basis.center
    source = expressions(bg[train["factor_rows"][:2048]], len(center))
    p = Composition.fit(source, center, groups[mode])

    def features(data):
        def part(i):
            return p.values(expressions(data[i : i + 256], len(center)))

        with ThreadPoolExecutor(workers) as pool:
            return np.concatenate(list(pool.map(part, range(0, len(data), 256))))

    v = features(bg)
    controls = []
    for i in range(len(train["controls"])):
        rng = np.random.default_rng([seed, 3, i])
        controls.append(p.profile(v[rng.integers(len(v), size=128)]))
    v = features(x)
    if len(v) != sum(sizes):
        raise ValueError("Incorrect training group sizes")
    target = []
    start = 0
    for i, n in enumerate(sizes):
        w = v[start : start + n]
        rng = np.random.default_rng([seed, 2, i])
        target.append(
            [p.profile(w)]
            + [
                p.profile(w[rng.integers(len(w), size=128)])
                for _ in range(train["full"].shape[1] - 1)
            ]
        )
        start += n
    return p, np.stack(controls), np.array(target)


@dataclass(frozen=True)
class ProfileProjection(LocalProjection):
    profile: Composition

    @property
    def width(self):
        return super().width + self.profile.width

    def save(self, path):
        super().save(path)
        self.profile.save(Path(path).with_name("composition.npz"))

    @classmethod
    def load(cls, path):
        axes = LocalProjection.load(path).axes
        return cls(axes, Composition.load(Path(path).with_name("composition.npz")))


@dataclass
class ProfileCoordinates:
    core: GraphCoordinates
    profile: Composition

    @property
    def width(self):
        return self.core.width + self.profile.width

    @property
    def j(self):
        return self.core.j

    @property
    def main(self):
        return self.core.main

    @property
    def cross(self):
        return self.core.cross

    @property
    def start(self):
        return self.core.start

    @property
    def sections(self):
        return [*self.core.sections, np.arange(self.core.width, self.width)]

    def split(self, x):
        if x.shape[-1] != self.width or not np.isfinite(x).all():
            raise ValueError("Invalid joint code")
        return x[..., : self.core.width], x[..., self.core.width :]

    def transform(self, x):
        y, z = self.split(x)
        return np.concatenate([self.core.transform(y), sphere(z)], -1)

    def restore(self, x, expand=False):
        y, z = self.split(x)
        return np.concatenate([self.core.restore(y, expand=expand), mass(z)], -1)

    def calibrate(self, control, draws, method="fixed"):
        c, a = self.split(control)
        b, _ = self.split(draws)
        v, weights = self.core.calibrate(c, b, method)
        w = 0.04
        return np.r_[
            v,
            np.full(
                a.shape[-1], np.sqrt(w / a.var(0, dtype=float).sum().clip(1.0e-12))
            ),
        ], weights + [w]

    @classmethod
    def build(cls, codec, stats):
        core = replace(codec, hist=LocalProjection(codec.hist.axes))
        return cls(GraphCoordinates.build(core, stats), codec.hist.profile)


class ProfileFlow(OmegaFlow):
    @cached_property
    def chart(self):
        return ProfileCoordinates.build(self.field.codec, self.stats)

    @classmethod
    def fit_from(cls, parent, train, profile_data):
        if type(parent) is not OmegaFlow:
            raise ValueError("Expected an omega population model")
        op, c, t = profile_data
        h = parent.field.codec
        codec = replace(h, hist=ProfileProjection(h.hist.axes, op))
        m = h.model
        b = m.codec

        def raw(x, y, z):
            return np.concatenate(
                [m.cross.take(b.take(x)), h.hist.take(y), z], axis=-1
            ).astype("f")

        u = raw(train["full"], train["high"], t)
        control = raw(train["controls"], train["hc"], c)
        idx = m.train["idx"]
        direct = train["full"][np.arange(len(idx)), 0, idx]
        chart = ProfileCoordinates.build(codec, parent.stats)
        field = Phi.fit(
            codec,
            control,
            u[:, 1:],
            u[:, 0],
            direct,
            train["weights"],
            rank=parent.field.basis.shape[1],
            chart=chart,
        )
        return cls(
            field, parent.stats, parent.local_strength, parent.depth_strength, True
        )

    def encode(self, counts):
        p = self.chart.profile
        h = p.encode(expressions(counts, len(p.center)))
        return np.r_[super().encode(counts), h].astype("f")

    def expand(self, y):
        u = self.chart.split(y / self.field.scale + self.field.center)[0]
        return self.chart.core.restore(u, expand=True).astype("f")

    def profile_at(self, y):
        return mass(self.chart.split(y / self.field.scale + self.field.center)[1])

    def decode(
        self, y, seed=17, n=128, sweeps=4, fix=True, strength=1.0, profile_sweeps=1
    ):
        x = super().decode(y, seed, n, sweeps, fix)
        if not strength or not profile_sweeps:
            return x
        return adjust(
            x,
            self.field.codec.model.codec.basis.axes,
            self.chart.profile,
            self.profile_at(y),
            seed,
            strength,
            profile_sweeps,
        )[0]

    @classmethod
    def load(cls, path):
        p = Path(path)
        with np.load(p / "mixture.npz", allow_pickle=False) as f:
            u, v, r = [f[k].item() for k in ["local", "depth", "residual"]]
        if not r:
            raise ValueError("Expected a residual chart")
        field = Phi.load(p, Allocated, Graph, ProfileProjection)
        return cls(field, DepthLocal.load(p / "local.npz"), u, v, True)
