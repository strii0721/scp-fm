"""Flow over ordered histogram profiles. Gene, PCA and local measurements stay fixed."""

from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.compact.metric import bank
from src.nn.pop_fm.beta.compact.ordered import coordinates, inverse, styles
from src.nn.scp_fm.augmented import AugmentedFlow
from src.nn.scp_fm.composition import ProfileCoordinates
from src.nn.scp_fm.phi import Phi
from src.nn.scp_fm.population_model import METRIC


@dataclass
class OrderedProfile(ProfileCoordinates):
    style: str

    def transform(self, x):
        y, p = self.split(x)
        return np.concatenate(
            [self.core.transform(y), coordinates(p, self.style)], axis=-1
        )

    def restore(self, x, expand=False):
        y, p = self.split(x)
        return np.concatenate(
            [self.core.restore(y, expand=expand), inverse(p, self.style)], axis=-1
        )


def chart(base, style):
    if base.op.ns or base.op.nm or style not in styles:
        raise ValueError(
            "Expected compact composition model and known histogram geometry"
        )
    return replace(base, primary=OrderedProfile(base.core, base.profile, style))


@dataclass
class OrderedFlow(AugmentedFlow):
    style: str

    @cached_property
    def chart(self):
        return chart(super().chart, self.style)

    def profile_at(self, y):
        return inverse(
            self.chart.split(y / self.field.scale + self.field.center)[1], self.style
        )

    @classmethod
    def rebuild(cls, m, training, profile, style):
        old = m.field
        u = old.codec
        b = u.model.codec
        cross = u.model.cross

        def pool(x, h, p):
            return np.concatenate(
                [cross.take(b.take(x)), u.hist.take(h), p], axis=-1
            ).astype("f")

        a = pool(training["controls"], training["hc"], profile["controls"])
        b1 = pool(training["full"], training["high"], profile["full"])
        idx = u.model.train["idx"]
        direct = training["full"][np.arange(len(idx)), 0, idx]
        metric = chart(m.chart, style)

        def field(multiplier=None):
            return Phi.fit(
                u,
                a,
                b1[:, 1:],
                b1[:, 0],
                direct,
                training["weights"],
                rank=old.basis.shape[1],
                chart=metric,
                multiplier=multiplier,
            )

        base = field()
        multiplier = bank(b, b.take(training["controls"]), base.scale)[METRIC]
        fitted = field(multiplier)
        return cls(fitted, m.stats, m.local_strength, m.depth_strength, True, style)

    def save(self, path):
        super().save(path)
        np.savez(Path(path) / "order.npz", style=self.style)

    @classmethod
    def load(cls, path):
        a = AugmentedFlow.load(path)
        with np.load(Path(path) / "order.npz") as f:
            style = str(f["style"])
        return cls(a.field, a.stats, a.local_strength, a.depth_strength, True, style)
