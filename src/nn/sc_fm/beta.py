"""Cross-fitted conditional velocities for a standardized population subspace."""

import math

import torch
from torch import nn


class MultiLinear(nn.Module):
    def __init__(self, heads, d_in, d_out):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(heads, d_in, d_out))
        self.bias = nn.Parameter(torch.zeros(heads, 1, d_out))
        nn.init.uniform_(self.weight, -1 / math.sqrt(d_in), 1 / math.sqrt(d_in))

    def forward(self, x):
        return torch.bmm(x, self.weight) + self.bias


class Velocity(nn.Module):
    """One model per disjoint landmark/supervision split, trained in a single batch."""

    def __init__(self, variance0, variance1, heads=6, features=50, hidden=96):
        super().__init__()
        d = len(variance0)
        self.heads = heads
        self.register_buffer("var0", variance0.clamp_min(1e-5))
        self.register_buffer("var1", variance1.clamp_min(1e-5))
        self.embed = nn.Sequential(MultiLinear(heads, features, 48), nn.SiLU())
        self.mean = MultiLinear(heads, 48, d)
        self.local = nn.Sequential(
            MultiLinear(heads, d + 48 + 4, hidden),
            nn.SiLU(),
            MultiLinear(heads, hidden, hidden),
            nn.SiLU(),
            MultiLinear(heads, hidden, d),
        )
        nn.init.zeros_(self.local[-1].weight)

    def forward(self, x, t, h, cond, regression=False):
        c = self.embed(cond)
        m = self.mean(c)
        if regression:
            # Match parameter count, but prevent any access to the target via x_t.
            x, t, h = x * 0, t * 0, h * 0
        smooth = (1 - t) ** 2 * self.var0 + t**2 * self.var1
        inst = (t * self.var1 - (1 - t) * self.var0) / smooth
        future = (1 - t - h) ** 2 * self.var0 + (t + h) ** 2 * self.var1
        slope = torch.where(
            h > 0, ((future / smooth).sqrt() - 1) / h.clamp_min(1e-6), inst
        )
        local = self.local(torch.cat((x, c, t, t * (1 - t), h, h * t), dim=-1))
        # Analytic diagonal flow is the skip connection, not a fitted target.
        return m + slope * (x - t * m) + local

    def integrate(self, x, cond, mode="cfm", steps=8):
        """Use the same source population across all heads at each midpoint stage."""
        n = self.heads

        def field(x, t, h=0):
            time = x.new_full((n, len(x), 1), t)
            gap = x.new_full((n, len(x), 1), h)
            return self(
                x.unsqueeze(0).expand(n, -1, -1), time, gap, cond, mode == "reg"
            ).mean(0)

        if mode == "reg":
            return field(x, 0)
        if mode == "one":
            return x + field(x, 0, 1)
        if steps < 1:
            raise ValueError("Expected a positive number of integration steps")
        for j in range(steps):
            y = x + field(x, j / steps) / (2 * steps)
            x = x + field(y, (j + 0.5) / steps) / steps
        return x


def secant_loss(model, teacher, x0, x1, c, t, h):
    """h is half the span. The smallest teacher step uses instantaneous velocity."""
    with torch.no_grad():
        ht = torch.where(h == 0.0625, 0.0, h)
        x = torch.lerp(x0, x1, t)
        v = teacher(x, t, ht, c)
        w = teacher(x + h * v, t + h, ht, c)
        ref = (v + w) / 2
    return (model(x, t, 2 * h, c) - ref).square().mean()


def mmd(pred, y):
    """Average over heads and conditions; never treat different targets as replicates."""
    n = pred.shape[-2]
    if n < 2 or pred.shape != y.shape:
        raise ValueError("Paired group sizes of at least two are required")

    def kernel(x, v):
        return torch.exp(-(x.unsqueeze(-2) - v.unsqueeze(-3)).square().mean(-1) / 2)

    def within(x):
        gram = kernel(x, x)
        return (gram.sum((-1, -2)) - gram.diagonal(dim1=-2, dim2=-1).sum(-1)) / (
            n * (n - 1)
        )

    return (within(pred) + within(y) - 2 * kernel(pred, y).mean((-1, -2))).mean()
