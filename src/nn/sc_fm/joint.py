"""A neural residual velocity in the complete population state, including the tail."""

import math

import numpy as np
import torch
from torch import nn

from src.nn.sc_fm.nu_condition import features, gram, partitions


def training_prediction(model):
    """Leave out the query from both landmarks and the supervised kernel fit."""
    m = model.codec.model
    train = m.train
    idx = train["idx"]
    y = model.y
    result = np.zeros_like(y)
    assignments = np.zeros(len(y), dtype=int)
    for a, b in partitions(len(y), "profile"):
        x = features(train["control"], train["profiles"], idx[a], b, "profile")
        k = gram(x, x, "linear")
        inv = np.linalg.inv(k + 3 * np.eye(len(a)))
        # Exact ridge leave-one-out as an explicit zero-diagonal matrix.
        w = -inv / np.diag(inv)[:, None]
        np.fill_diagonal(w, 0)
        result[a] += w @ y[a]
        assignments[a] += 1
        assert not set(a) & set(b)
    if (assignments == 0).any():
        raise ValueError("Missing cross fit")
    return 0.5 * (result / assignments[:, None]) @ model.basis.T


class JointVelocity(nn.Module):
    """Flow in z(t) - t * drift. All dimensions use the same loss units."""

    def __init__(self, var0, var1, condition_dim=64, rank=32, hidden=96):
        super().__init__()
        n = len(var0)
        self.register_buffer("var0", var0.clamp_min(1e-7))
        self.register_buffer("var1", var1.clamp_min(1e-7))
        self.reduce = nn.Linear(n, rank, bias=False)
        self.hidden = nn.Sequential(
            nn.Linear(rank + condition_dim + 4, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, rank),
        )
        self.expand = nn.Linear(rank, n, bias=True)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x, t, h, c):
        smooth = (1 - t).square() * self.var0 + t.square() * self.var1
        inst = (t * self.var1 - (1 - t) * self.var0) / smooth
        future = (1 - t - h).square() * self.var0 + (t + h).square() * self.var1
        slope = torch.where(
            h > 0, ((future / smooth).sqrt() - 1) / h.clamp_min(1e-6), inst
        )
        r = self.reduce(x)
        w = torch.cat([r, c, t, 4 * t * (1 - t), h, t * h], dim=-1)
        return slope * x + self.expand(self.hidden(w))

    def integrate(self, x, c, mode="mid", steps=16):
        def field(z, time, width=0.0):
            return self(
                z, z.new_full((len(z), 1), time), z.new_full((len(z), 1), width), c
            )

        if mode == "one":
            return x + field(x, 0, 1)
        if mode == "tangent":
            return x + field(x, 0, 0)
        if mode != "mid" or steps < 1:
            raise ValueError("Invalid integration request")
        for k in range(steps):
            y = x + field(x, k / steps) / (2 * steps)
            x = x + field(y, (k + 0.5) / steps) / steps
        return x

    @classmethod
    def load(cls, path):
        state = torch.load(path, weights_only=True, map_location="cpu")
        obj = cls(state["var0"], state["var1"])
        obj.load_state_dict(state)
        return obj.eval()


def tensor(x):
    return torch.as_tensor(np.asarray(x, dtype=np.float32))


class NeuralField:
    """Shared Phi encoder, learned full-dimensional dynamics, independent readout."""

    def __init__(self, model, network, scale):
        self.model = model
        self.network = network
        self.scale = scale
        self.units = math.sqrt(model.width)

    def descriptor(self, indirect):
        return tensor((indirect @ self.model.basis) / self.scale)

    @torch.no_grad()
    def transport(self, x, ctx, mode="mid", steps=16):
        c, d = ctx
        self.model.codec._check(x)
        s = tensor(x[None] * self.units)
        y = self.network.integrate(s, self.descriptor(c[None]), mode, steps)[0].numpy()
        value = (y / self.units + (self.model.mean + c + d)).astype("f")
        self.model.codec._check(value)
        return value

    def predict(self, counts, target, seed=17, mode="mid", steps=16):
        if counts.shape != (128, len(self.model.genes)):
            raise ValueError("Use 128 controls in model gene order")
        ctx = tuple(a[0] for a in self.model.prepare([target]))
        x = self.model.coordinates(self.model.encode(counts))
        y = self.transport(x, ctx, mode, steps)
        return self.model.decode(y, seed), x, y
