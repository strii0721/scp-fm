"""Stratification at fixed Gaussian score ranks. Cells are not iid."""

import numpy as np
import torch

from src.evaluation.pop_fm.reconstruction.pop_diagnosis import rng
from src.nn.pop_fm.beta.grouped.gaussian_population import GaussianPopulation
from src.nn.pop_fm.beta.grouped.interval_moments import factor_normal, normal_cross_moment


def stratify(scores, jitter):
    if scores.shape != jitter.shape or not len(scores):
        raise ValueError("Expected noise of shape [cells, genes]")
    # Scatter uniforms back to their original rows. Ranks are generated; no
    # measured-cell ordering or expression matrix is available to this function.
    order = torch.argsort(scores, dim=0)
    grid = torch.arange(len(scores), device=scores.device)[:, None]
    u = (grid + jitter.double()) / len(scores)
    return torch.empty_like(scores).scatter_(0, order, u.to(scores))


class StratifiedPopulation(GaussianPopulation):
    def __init__(self, cfg, basis, arm, device):
        super().__init__(cfg, basis, "adaptive", device)
        self.latin = arm.startswith("latin_")
        self.variant = arm.removeprefix("latin_")
        if self.variant not in ("raw", "adaptive", "linear", "adjusted"):
            raise ValueError(arm)
        v = self.v.double()
        self.minus = (
            v.T @ (self.std.double().square()[:, None] * v)
            if self.variant == "adjusted"
            else None
        )

    def scores(self, code, n, seed, r, j):
        if self.variant in ("raw", "adaptive"):
            return self.normal(code[1], n, seed, r, j)
        return factor_normal(
            *self.innovations(n, seed, r, j),
            self.loadings(code[1], self.minus),
            normal_cross_moment(self.marginal, code[0]),
        )

    def decode(self, code, n, seed, r, j):
        z = self.scores(code, n, seed, r, j)
        if self.latin:
            rnd = rng(self.cfg, 38, seed, r, j).random(tuple(z.shape), dtype=np.float32)
            u = stratify(z, torch.tensor(rnd, device=z.device))
        else:
            u = torch.special.ndtr(z)
        return self.marginal.draw(code[0], u)


def create(cfg, basis, arm, seed, device):
    return StratifiedPopulation(cfg, basis, arm, device)
