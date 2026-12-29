"""Train a conditional velocity on every population coordinate from scratch."""

import math

import numpy as np
import torch
from torch import nn

from src.nn.sc_fm.joint import tensor
from src.nn.sc_fm.structured import Structured


class BlockVelocity(nn.Module):
    """Learn a time-dependent full-rank diagonal plus a nonlinear low-rank field.

    In the frame x = sqrt(D)*(z-t*drift), no analytic Gaussian velocity is
    assumed here. A time-only gate is shared within each feature block.
    The second MLP sees the condition, current state and time. The projected
    component lives in the fitted *training* response axes.
    """

    time_width = 5

    def __init__(self, q, lengths, scale, hidden=96):
        super().__init__()
        width, rank = q.shape
        if sum(lengths) != width or min(lengths) < 1 or len(scale) != rank:
            raise ValueError("Invalid partition of population coordinates")
        self.lengths = tuple(map(int, lengths))
        self.register_buffer("q", tensor(q))
        self.register_buffer("s", tensor(scale).clamp_min(1e-5))
        self.register_buffer(
            "blocks",
            torch.repeat_interleave(
                torch.arange(len(lengths)), torch.tensor(self.lengths)
            ),
        )
        self.gates = nn.Sequential(
            nn.Linear(self.time_width, 48), nn.SiLU(), nn.Linear(48, len(lengths))
        )
        self.mlp = nn.Sequential(
            nn.Linear(2 * rank + len(lengths) + self.time_width, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, rank + len(lengths)),
        )
        for m in (self.gates, self.mlp):
            nn.init.zeros_(m[-1].weight)
            nn.init.zeros_(m[-1].bias)

    @classmethod
    def of(cls, model):
        s = np.sqrt(model.width * np.diag(model.field.c0))
        return cls(model.field.basis, [len(j) for j in model.chart.sections], s)

    def time_features(self, t, h):
        if h is not None:
            raise ValueError("BlockVelocity does not parameterize secants")
        t0 = 2 * t - 1
        u = torch.cat(
            (
                t0,
                t0.square(),
                t0.pow(3),
                torch.sin(math.pi * t0),
                torch.cos(math.pi * t0),
            ),
            dim=1,
        )
        return u

    def forward(self, x, t, h, c):
        u = self.time_features(t, h)
        v = x @ self.q / self.s
        w = torch.stack(
            [p.square().mean(1).log1p() for p in x.split(self.lengths, dim=1)], dim=1
        )
        r, delta = self.mlp(torch.cat([v, c, w, u], dim=1)).split(
            [len(self.s), len(self.lengths)], dim=1
        )
        return self.modulate(x, u, delta) + (r * self.s) @ self.q.T

    def modulate(self, x, u, delta):
        return (self.gates(u) + delta)[:, self.blocks] * x

    def integrate(self, x, c, mode="mid", steps=16):
        if mode != "mid" or steps < 1:
            raise ValueError("Expected positive midpoint steps")
        for i in range(steps):
            m = x + self(x, x.new_full((len(x), 1), i / steps), None, c) / (2 * steps)
            x = x + self(m, x.new_full((len(x), 1), (i + 0.5) / steps), None, c) / steps
        return x

    def save(self, path, scale):
        torch.save(
            dict(
                state=self.state_dict(),
                lengths=self.lengths,
                hidden=self.mlp[0].out_features,
                scale=tensor(scale),
            ),
            path,
        )

    @classmethod
    def load(cls, path):
        a = torch.load(path, weights_only=True, map_location="cpu")
        s = a["state"]
        obj = cls(s["q"].numpy(), a["lengths"], s["s"].numpy(), a["hidden"])
        obj.load_state_dict(s)
        return obj.eval(), a["scale"].numpy()


class IntervalBlocks(BlockVelocity):
    """Instantaneous and average velocities with identical parameters.

    The times and interval widths are the only path metadata. No analytic
    variance schedule or integration step appears in the forward operator.
    """

    time_width = 9

    def time_features(self, t, h):
        u = super().time_features(t, None)
        if h is None:
            h = torch.zeros_like(t)
        return torch.cat([u, h, h.square(), t * h, torch.cos(math.pi * h) - 1], dim=1)

    def integrate(self, x, c, mode="mid", steps=16):
        return Structured.integrate(self, x, c, mode, steps)


def instant(net, x, t, c):
    return net(x, t, None if isinstance(net, BlockVelocity) else torch.zeros_like(t), c)


def load_velocity(mode, path):
    if mode in ("estimated", "centered"):
        return BlockVelocity.load(path)
    if mode in ("affine", "residual"):
        return Structured.load(path)
    raise ValueError("Unknown velocity class")


class PopulationTransport:
    """Move a measured population in the same coordinate chart used for training."""

    def __init__(self, model, net, scale):
        self.model = model
        self.net = net
        self.scale = scale
        self.units = math.sqrt(model.width)
        if tuple(model.field.basis.shape) != tuple(net.q.shape) or not np.allclose(
            model.field.basis, net.q.numpy(), atol=1e-7
        ):
            raise ValueError("Velocity and population chart were not fit together")

    @torch.no_grad()
    def transport(self, z, ctx, steps=16):
        h, d = ctx
        if (
            z.shape != h.shape
            or d.shape != z.shape
            or z.shape[-1] != self.model.width
            or z.ndim not in (1, 2)
        ):
            raise ValueError("Expected aligned population states and conditions")
        x = tensor(z.reshape(-1, z.shape[-1]) * self.units)
        c = tensor((h.reshape(-1, z.shape[-1]) @ self.model.field.basis) / self.scale)
        delta = (
            self.net.integrate(x, c, steps=steps).numpy().reshape(z.shape) / self.units
        )
        result = (delta + self.model.field.mean + h + d).astype("f")
        if not np.isfinite(result).all():
            raise ArithmeticError("Unstable integration")
        return result
