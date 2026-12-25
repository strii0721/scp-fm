"""Preserve first-order covariances after discretizing a Gaussian vector."""

import torch

from src.nn.gaussian_population import GaussianPopulation
from src.nn.interval_moments import factor_normal, normal_cross_moment


class AdjustedPopulation(GaussianPopulation):
    def __init__(self, cfg, basis, arm, device):
        super().__init__(cfg, basis, "adaptive", device)
        if arm not in ("adaptive", "linear", "adjusted"):
            raise ValueError(arm)
        self.adjustment = arm
        v = self.v.double()
        self.projection = (
            v.T @ (self.std.double().square()[:, None] * v)
            if arm == "adjusted"
            else None
        )

    def scores(self, code, n, seed, r, j):
        marg, joint = code
        if self.adjustment == "adaptive":
            return self.normal(joint, n, seed, r, j)
        design = self.loadings(joint, self.projection)
        slope = normal_cross_moment(self.marginal, marg)
        return factor_normal(*self.innovations(n, seed, r, j), design, slope)

    def decode(self, code, n, seed, r, j):
        return self.marginal.draw(
            code[0], torch.special.ndtr(self.scores(code, n, seed, r, j))
        )


def create(cfg, basis, arm, seed, device):
    return AdjustedPopulation(cfg, basis, arm, device)
