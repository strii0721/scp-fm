"""Condition the Fourier coordinates on the transported mean or covariance."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from src.nn.pop_fm.beta.compact.phase import convert, modes, moments
from src.nn.scp_fm.spectral import ProfileCoordinates, SpectralCoordinates, SpectralFlow


@dataclass
class PhaseCoordinates(SpectralCoordinates):
    mode: str = "fixed"

    def expected(self, raw):
        z = raw[..., : self.main]
        cov = self.cross.matrix(z)[..., :48, :48]
        q = z[..., self.start : self.j]
        return moments(self.spectrum, q, cov)

    def change(self, a, b, inverse):
        if self.mode == "fixed":
            return b
        return convert(self.spectrum, b, *self.expected(a), self.mode, inverse)

    def transform(self, x):
        a, b = self.parts(x)
        return np.concatenate([self.primary.transform(a), self.change(a, b, False)], -1)

    def restore(self, x, expand=False):
        a, b = self.parts(x)
        primary = self.primary.restore(a, expand)
        return np.concatenate([primary, self.change(primary, b, True)], -1)


@dataclass
class PhaseFlow(SpectralFlow):
    mode: str = "fixed"

    @cached_property
    def chart(self):
        u = self.field.codec
        return PhaseCoordinates(
            ProfileCoordinates.build(u, self.stats), u.hist.spectrum, self.mode
        )

    @classmethod
    def fit_from(cls, parent, train, profiles, spectral, mode):
        if mode not in modes:
            raise ValueError("Unknown spectral transformation")
        chart = PhaseCoordinates(parent.chart, spectral[0], mode)
        m = super().fit_from(parent, train, profiles, spectral, chart=chart)
        m.mode = mode
        return m

    def spectral_at(self, z):
        a, b = self.chart.parts(z / self.field.scale + self.field.center)
        if self.mode == "fixed":
            return b
        return self.chart.change(self.chart.primary.restore(a), b, True)

    def save(self, path):
        super().save(path)
        np.save(Path(path) / "phase.npy", self.mode, allow_pickle=False)

    @classmethod
    def load(cls, path):
        m = super().load(path)
        m.mode = np.load(Path(path) / "phase.npy", allow_pickle=False).item()
        if m.mode not in modes:
            raise ValueError("Unknown saved spectral transformation")
        return m
