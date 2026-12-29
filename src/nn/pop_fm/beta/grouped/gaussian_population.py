"""Decode a learned distribution code with fixed or population-specific dependence."""

from __future__ import annotations

import numpy as np
import torch

from src.evaluation.pop_fm.reconstruction.pop_diagnosis import rng
from src.nn.pop_fm.shared.interval_code import Marginal


class GaussianPopulation:
    def __init__(self, cfg, basis, arm, device):
        if arm not in ("adaptive", "static", "independent"):
            raise ValueError(arm)
        self.cfg = cfg
        self.marginal = Marginal.load(basis, device)
        self.arm = arm
        self.device = device
        self.v = torch.as_tensor(basis["loadings"], device=device)
        self.location = torch.as_tensor(basis["location"], device=device)
        self.std = torch.as_tensor(basis["residual"], device=device).sqrt()
        self.eig = torch.as_tensor(basis["variance"], device=device)
        r = len(self.eig) + 1
        self.a, self.b = torch.triu_indices(r, r, device=device)
        self.info = {
            "context": len(self.a) if arm == "adaptive" else 0,
            "genes": len(self.v),
            "marginal": self.marginal.centers.numel() * 2,
        }

    def encode(self, x):
        marginal = self.marginal.encode(x)
        if self.arm != "adaptive":
            return marginal, None
        f = (x - self.location) @ self.v
        extended = torch.cat((torch.ones_like(f[:, :1]), f), 1).double()
        matrix = (extended.T @ extended) / len(x)
        return marginal, matrix[self.a, self.b].float()

    def loadings(self, joint, subtract=None):
        if self.arm == "static":
            return self.v * self.eig.sqrt()
        r = len(self.eig) + 1
        z = torch.zeros((r, r), device=self.device, dtype=torch.float64)
        z[self.a, self.b] = joint.double()
        z[self.b, self.a] = joint.double()
        mean = z[1:, 0]
        cov = z[1:, 1:] - torch.outer(mean, mean)
        if subtract is not None:
            cov = cov - subtract
        # The compact factor may be singular for small N. Clamp roundoff.
        e, v = torch.linalg.eigh(cov)
        # Use the symmetric square root for common random numbers.
        return self.v @ ((v * e.clamp_min(0).sqrt()) @ v.T).float()

    def innovations(self, n, seed, r, j):
        gen = rng(self.cfg, 35, seed, r, j)
        noise = torch.as_tensor(
            gen.standard_normal((n, len(self.v)), dtype=np.float32), device=self.device
        )
        base = torch.as_tensor(
            gen.standard_normal((n, len(self.eig)), dtype=np.float32),
            device=self.device,
        )
        return noise, base

    def normal(self, joint, n, seed, r, j):
        noise, base = self.innovations(n, seed, r, j)
        if self.arm == "independent":
            normal = noise
        else:
            design = self.loadings(joint)
            y = base @ design.T + noise * self.std
            scale = (design.square().sum(1) + self.std.square()).sqrt()
            normal = torch.where(
                scale > 0, y / scale.clamp_min(torch.finfo(y.dtype).tiny), noise
            )
        return normal

    def uniform(self, joint, n, seed, r, j):
        return torch.special.ndtr(self.normal(joint, n, seed, r, j))

    def decode(self, code, n, seed, r, j):
        marg, joint = code
        return self.marginal.draw(marg, self.uniform(joint, n, seed, r, j))


def create(cfg, basis, arm, seed, device):
    return GaussianPopulation(cfg, basis, arm, device)
