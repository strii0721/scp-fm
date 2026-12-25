"""Store only the probability, projected centroid and energy of each group."""

import numpy as np
import torch

from src.evaluation.pop_diagnosis import rng
from src.nn.gaussian_population import GaussianPopulation
from src.nn.grouped_population import GroupedPopulation
from src.nn.interval_moments import normal_cross_moment


def mixture_cdf(z, p, offset, sd, jitter):
    # Handle point masses explicitly: use a common randomized probability
    # integral transform for all atoms at the realized value.
    u = torch.zeros_like(z)
    for mass, loc, scale in zip(p, offset, sd, strict=True):
        d = z - loc
        cdf = torch.special.ndtr(d / torch.where(scale > 0, scale, 1.0))
        point = torch.where(d == 0, jitter, (d > 0).to(d))
        u.add_(mass * torch.where(scale > 0, cdf, point))
    return u.clamp(0.0, 1.0)


class Model(GroupedPopulation):
    def __init__(self, *args):
        super().__init__(*args)
        self.info["size"] = (
            self.info["context"] + self.info["marginal"] + self.k * (len(self.eig) + 2)
        )

    def aggregate(self, x, f, group):
        full = GaussianPopulation.encode(self, x)
        f = f.double()
        h = torch.cat(
            [torch.ones_like(f[:, :1]), f, f.square().sum(1, keepdim=True)], 1
        )
        summary = h.new_zeros((self.k, h.shape[1]))
        summary.index_add_(0, group, h)
        return *full, (summary / len(f)).float()

    def factors(self, code):
        marg, joint, summary = code
        p = summary[:, 0].double().clamp_min(0)
        if not (p.sum() > 0):
            raise ValueError("Empty population")
        m = summary[:, 1:].double() / torch.where(p > 0, p, 1.0)[:, None]
        p = p / p.sum()
        center = m[:, :-1]
        trace = (m[:, -1] - center.square().sum(1)).clamp_min(0)
        total = p @ trace
        relative = torch.where(
            total > 0,
            trace / total.clamp_min(torch.finfo(trace.dtype).tiny),
            torch.ones_like(trace),
        )
        center = center - p @ center
        between = center.T @ (p[:, None] * center)
        a = self.loadings(joint, self.projection + between)
        offset = center.float() @ self.v.T
        slope = normal_cross_moment(self.marginal, marg)
        ind = (
            (slope.square() - a.square().sum(1) - p.float() @ offset.square())
            .clamp_min(0)
            .sqrt()
        )
        return p.float(), offset, a, ind, relative.float().sqrt()

    def decode(self, code, n, seed, r, j):
        p, offset, a, ind, w = self.factors(code)
        noise, base = self.innovations(n, seed, r, j)
        ids = self.draw_group(p, n, seed, r, j)
        z = offset[ids] + (noise * ind + base @ a.T) * w[ids, None]
        sd = w[:, None] * (ind.square() + a.square().sum(1)).sqrt()
        jitter = torch.as_tensor(
            rng(self.cfg, 41, seed, r, j).random(tuple(z.shape), dtype=np.float32),
            device=z.device,
        )
        return self.marginal.draw(code[0], mixture_cdf(z, p, offset, sd, jitter))
