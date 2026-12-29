"""A separate weighted marginal and joint moment code for each learned interval."""

import torch

from src.nn.pop_fm.beta.grouped.gaussian_population import GaussianPopulation
from src.nn.pop_fm.beta.grouped.grouped_population import GroupedPopulation
from src.nn.pop_fm.beta.grouped.interval_moments import factor_normal, normal_cross_moment


class Model(GroupedPopulation):
    def __init__(self, *args):
        super().__init__(*args)
        self.info["size"] = self.k * (self.info["context"] + self.info["marginal"])

    def aggregate(self, x, f, group):
        marginal = x.new_zeros((self.k, *self.marginal.centers.shape, 2))
        joint = x.new_zeros((self.k, len(self.a)))
        for i in range(self.k):
            subset = x[group == i]
            if not len(subset):
                continue
            m, packed = GaussianPopulation.encode(self, subset)
            mass = len(subset) / len(x)
            marginal[i] = m * mass
            joint[i] = packed * mass
        return marginal, joint

    def decode(self, code, n, seed, r, j):
        groups, joints = code
        p = joints[:, 0]
        labels = self.draw_group(p, n, seed, r, j)
        noise, base = self.innovations(n, seed, r, j)
        y = torch.empty_like(noise)
        for i in range(self.k):
            ids = torch.nonzero(labels == i, as_tuple=True)[0]
            if not len(ids):
                continue
            marginal = groups[i] / p[i]
            design = self.loadings(joints[i] / p[i], self.projection)
            slope = normal_cross_moment(self.marginal, marginal)
            z = factor_normal(noise[ids], base[ids], design, slope)
            y[ids] = self.marginal.draw(marginal, torch.special.ndtr(z))
        return y
