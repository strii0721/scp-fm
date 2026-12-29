"""Independent Gaussian-to-cell conditional flow in measured score space.

The optional grouped count readout comes later. This module does not pair any
control cell with a perturbed one. The input contains neither intervention
identity nor the true cells of the group being generated.
"""

import math

import numpy as np
import torch
from torch import nn

from src.nn.pop_fm.beta.compact.cell_scores import FactorMap, condition

MODES = ("unconditional", "conditional", "physical")


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


class CellFlow(nn.Module):
    """Row-independent velocity conditioned on one fixed summary per group."""

    def __init__(self, mode, center, scale, offset, spread, matrix, hidden=192):
        super().__init__()
        if mode not in MODES or len(center) != 50 or len(offset) != 742:
            raise ValueError("Wrong population to cell mapping")
        self.mode = mode
        self.hidden = hidden
        for key, val in dict(
            center=center, scale=scale, offset=offset, spread=spread, matrix=matrix
        ).items():
            self.register_buffer(key, tensor(val))
        self.conditioning = nn.Sequential(
            nn.Linear(len(offset), 96), nn.SiLU(), nn.Linear(96, 64)
        )
        self.head = nn.Linear(len(center) + 64 + 5, hidden)
        self.blocks = nn.ModuleList(
            [nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(3)]
        )
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(hidden, len(center)))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    @property
    def factors(self):
        return FactorMap(
            self.center.detach().cpu().numpy(), self.matrix.detach().cpu().numpy()
        )

    def moments(self, mean, sd):
        if self.mode == "physical":
            return self.center, self.scale
        return mean[:, None, :], torch.maximum(sd, 0.03 * self.scale)[:, None, :]

    def standardize(self, x, mean, sd):
        a, b = self.moments(mean, sd)
        return (x - a) / b

    def context(self, h):
        if self.mode == "unconditional":
            return h.new_zeros((len(h), 64))
        return self.conditioning(((h - self.offset) / self.spread).clamp(-5, 5))

    def forward(self, x, t, ctx):
        q = 2 * t - 1
        theta = math.pi * q
        f = torch.cat([q, q.square(), q**3, torch.sin(theta), torch.cos(theta)], -1)
        c = ctx[:, None, :].expand(-1, x.shape[1], -1)
        var = (1 - t).square() + t.square()
        a = self.head(torch.cat([x / torch.sqrt(var), c, f], -1))
        for layer in self.blocks:
            a = a + layer(a)
        return x * (q / var) + self.out(a)

    @torch.no_grad()
    def sample(self, noise, h, mean, sd, steps=16):
        if (
            noise.ndim != 3
            or noise.shape[-1] != 50
            or mean.shape != sd.shape
            or mean.shape != (len(noise), 50)
            or h.shape != (len(noise), 742)
            or steps <= 0
        ):
            raise ValueError("Incompatible cell population dimensions or step count")
        ctx = self.context(h)
        x = noise
        for i in range(steps):
            t = x.new_full((*x.shape[:2], 1), i / steps)
            y = x + self(x, t, ctx) / (2 * steps)
            x = x + self(y, t + 0.5 / steps, ctx) / steps
        a, b = self.moments(mean, sd)
        return a + x * b

    def draw(self, m, z, seed, n=128, steps=16):
        h, mean, sd = condition(m, z)
        g = np.random.default_rng([24501, int(seed)])
        x = g.standard_normal((1, n, 50), dtype="f")
        y = self.sample(
            tensor(x), tensor(h[None]), tensor(mean[None]), tensor(sd[None]), steps
        )
        return y[0].numpy()

    def save(self, path):
        torch.save(
            dict(mode=self.mode, hidden=self.hidden, state=self.state_dict()), path
        )

    @classmethod
    def load(cls, path):
        w = torch.load(path, map_location="cpu", weights_only=True)
        f = w["state"]
        obj = cls(
            w["mode"],
            *(f[k] for k in ("center", "scale", "offset", "spread", "matrix")),
            w["hidden"],
        )
        obj.load_state_dict(f)
        return obj.eval()
