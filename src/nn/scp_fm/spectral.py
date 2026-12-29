"""Transport and read out higher-order measurements within a single latent state."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.local.mixed import DepthLocal
from src.nn.pop_fm.beta.full_panel import pad
from src.nn.pop_fm.beta.compact import Graph
from src.nn.pop_fm.beta.compact.spectral import Spectrum
from src.nn.pop_fm.beta.compact.switches import adjust
from src.nn.pop_fm.beta.allocation.allocation import Allocated
from src.nn.scp_fm.composition import ProfileCoordinates, ProfileFlow, ProfileProjection
from src.nn.scp_fm.phi import Phi


def spectral_bank(
    basis, bg, x, sizes, train, width=512, workers=1, mode="global", residual=True
):
    """Group exact per-cell feature sums using the shared training draw design."""
    seed = int(train["seed"])
    ids = train["factor_rows"][:4096]
    ref = basis.projected(pad(bg[ids])).astype(float)
    op = Spectrum.fit(ref, width, mode=mode, residual=residual)

    def features(data):
        z = np.empty((len(data), width), dtype="f")

        def one(start):
            y = basis.projected(pad(data[start : start + 256]))
            z[start : start + len(y)] = op.features(y.astype(float))

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(one, range(0, len(z), 256)))
        return z

    def pool(a, ix):
        return a[ix].mean(0, dtype=float)

    v = features(bg)
    controls = []
    for i in range(len(train["controls"])):
        rng = np.random.default_rng([seed, 3, i])
        controls.append(pool(v, rng.integers(len(bg), size=128)))
    v = features(x)
    if len(v) != sum(sizes):
        raise ValueError("Inconsistent group sizes")
    start = 0
    target = []
    for i, n in enumerate(sizes):
        rng = np.random.default_rng([seed, 2, i])
        w = v[start : start + n]
        target.append(
            [w.mean(0, dtype=float)]
            + [
                pool(w, rng.integers(n, size=128))
                for _ in range(train["full"].shape[1] - 1)
            ]
        )
        start += n
    return op, np.array(controls, dtype="f"), np.array(target, dtype="f")


def prefix(bank, width):
    op, a, b = bank
    if width < 2 or width > op.width or width % 2:
        raise ValueError("Expected an even prefix of the spectral bank")
    ix = np.r_[np.arange(width // 2), op.width // 2 + np.arange(width // 2)]
    return (
        replace(op, axes=np.ascontiguousarray(op.axes[:, : width // 2])),
        a[..., ix],
        b[..., ix],
    )


@dataclass(frozen=True)
class SpectralProjection(ProfileProjection):
    spectrum: Spectrum

    @property
    def width(self):
        return super().width + self.spectrum.width

    def save(self, path):
        super().save(path)
        self.spectrum.save(Path(path).with_name("spectrum.npz"))

    @classmethod
    def load(cls, path):
        u = ProfileProjection.load(path)
        return cls(
            u.axes, u.profile, Spectrum.load(Path(path).with_name("spectrum.npz"))
        )


@dataclass
class SpectralCoordinates:
    primary: ProfileCoordinates
    spectrum: Spectrum

    @property
    def width(self):
        return self.primary.width + self.spectrum.width

    @property
    def sections(self):
        return [*self.primary.sections, np.arange(self.primary.width, self.width)]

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
            raise ValueError("Invalid extended state")
        j = self.primary.width
        return x[..., :j], x[..., j:]

    def split(self, x):
        return self.primary.split(self.parts(x)[0])

    def transform(self, x):
        a, b = self.parts(x)
        return np.concatenate([self.primary.transform(a), b], -1)

    def restore(self, x, expand=False):
        a, b = self.parts(x)
        return np.concatenate([self.primary.restore(a, expand), b], -1)

    def calibrate(self, a, w, method="fixed"):
        x, h = self.parts(a)
        y, _ = self.parts(w)
        scale, weights = self.primary.calibrate(x, y, method)
        s = np.sqrt(0.04 / h.var(0, dtype=float).sum().clip(1e-12))
        return np.r_[scale, np.full(h.shape[-1], s)], weights + [0.04]


class SpectralFlow(ProfileFlow):
    @cached_property
    def chart(self):
        u = self.field.codec
        return SpectralCoordinates(
            ProfileCoordinates.build(u, self.stats), u.hist.spectrum
        )

    @classmethod
    def fit_from(cls, parent, train, profiles, spectral, *, chart=None):
        if type(parent) is not ProfileFlow:
            raise ValueError("Expected an existing profile flow")
        u = parent.field.codec
        g = u.model
        op, c, t = spectral
        codec = replace(u, hist=SpectralProjection(u.hist.axes, u.hist.profile, op))

        def raw(a, b, h, q):
            return np.concatenate(
                [g.cross.take(g.codec.take(a)), u.hist.take(b), h, q], axis=-1
            ).astype("f")

        ctrl = raw(train["controls"], train["hc"], profiles["controls"], c)
        target = raw(train["full"], train["high"], profiles["full"], t)
        index = g.train["idx"]
        direct = train["full"][np.arange(len(index)), 0, index]
        if chart is None:
            chart = SpectralCoordinates(parent.chart, op)
        field = Phi.fit(
            codec,
            ctrl,
            target[:, 1:],
            target[:, 0],
            direct,
            train["weights"],
            rank=parent.field.basis.shape[1],
            chart=chart,
        )
        return cls(
            field, parent.stats, parent.local_strength, parent.depth_strength, True
        )

    def encode(self, counts):
        a = super().encode(counts)
        y = self.codec.basis.projected(pad(counts)).astype(float)
        return np.r_[a, self.chart.spectrum.encode(y)].astype("f")

    def spectral_at(self, z):
        return self.chart.parts(z / self.field.scale + self.field.center)[1]

    def decode(
        self,
        y,
        seed=17,
        n=128,
        sweeps=4,
        fix=True,
        strength=0.1,
        profile_sweeps=1,
        spectral=1.0,
        steps=24,
        preserve=0,
    ):
        full, h = self.lift(y, fix)
        reader = self.codec.reader(h, seed, n)
        init = reader.marginal(full)

        def transform(v, depth):
            return self.chart.spectrum.solve(
                v, depth, self.spectral_at(y), spectral, steps, preserve
            )[0]

        u = reader.shape(init, full, sweeps, projection=transform if spectral else None)
        if not strength or not profile_sweeps:
            return u
        return adjust(
            u,
            self.codec.basis.axes,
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
            raise ValueError("Expected residual shape coordinates")
        field = Phi.load(p, Allocated, Graph, SpectralProjection)
        return cls(field, DepthLocal.load(p / "local.npz"), u, v, True)
